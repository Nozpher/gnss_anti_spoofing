"""
Что это: навигатор робота, который учится на поле и потом ездит по памяти.
Зачем: связывает одометрию, ГНСС, фильтр спуфинга и карту поля в одну оценку
       положения и умеет довести робота до запомненной точки.

Два режима:
  LEARNING   — ГНСС честный. Положение = одометрия, подтягиваемая к ГНСС
               (комплементарный фильтр), курс уточняется по направлению движения
               из ГНСС. Каждое измерение поля переводится в мировые оси и пишется в карту.
  NAVIGATING — ГНСС под подозрением. Положение = одометрия + периодическая привязка
               к карте поля (FieldMap.localize), курс — одометрия + «картографический компас».

Если use_field=False, навигатор при атаке живёт только на одометрии —
это базовый вариант для сравнения.
"""

import math
from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

from .field_map import FieldMap, TrackSample, measurement_features, measurement_to_world
from .filter import WHEEL_BASE, _xy_from_latlon
from .models import EncoderData, FieldFix, FieldMeasurement, GNSSData

# --- оценка положения -------------------------------------------------------
GNSS_GATE_M: float     = 5.0   # ГНСС-скачки больше этого отбрасываем (как порог фильтра)
K_GNSS_POS: float      = 0.15  # доверие к ГНСС-координате на шаге
COURSE_WINDOW: int     = 10    # окно расчёта курса по ГНСС, шагов
COURSE_MIN_DIST_M: float = 5.0
COURSE_MAX_TURN: float = 0.5   # рад — на крутых разворотах курс по ГНСС не считаем
K_GNSS_COURSE: float   = 0.1
GATE_LOCKOUT_STEPS: int = 10   # столько отказов подряд при доверенном ГНСС → переинициализация
K_COMPASS: float       = 0.15  # доверие к «картографическому компасу»
LEARN_WARMUP_STEPS: int = 3    # первые шаги не пишем карту — оценка ещё не устоялась

# --- привязка к карте -------------------------------------------------------
MATCH_WINDOW: int      = 30    # сколько последних измерений сравниваем с картой
MATCH_EVERY: int       = 3     # как часто пытаемся привязаться, шагов
K_FIELD_FIX: float     = 0.6   # насколько сдвигаемся к найденной точке
SEARCH_RADIUS_MIN: float = 6.0
SEARCH_RADIUS_MAX: float = 20.0
SEARCH_GROWTH_PER_STEP: float = 0.1

# --- управление -------------------------------------------------------------
CRUISE_SPEED: float    = 0.8   # м за шаг
TURN_SPEED: float      = 0.2   # скорость при большом рассогласовании курса
MAX_TURN_RATE: float   = 0.4   # рад за шаг
K_STEER: float         = 1.0
WAYPOINT_TOL_M: float  = 1.0
LOOKAHEAD_M: float     = 3.0   # упреждение вдоль отрезка маршрута (pure pursuit)
GOAL_TOL_M: float      = 0.6

LEARNING = "LEARNING"
NAVIGATING = "NAVIGATING"


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class FieldNavigator:
    """Оценка положения, запись карты поля и движение по маршруту."""

    def __init__(
        self,
        field_map: FieldMap,
        origin_lat: float,
        origin_lon: float,
        x: float = 0.0,
        y: float = 0.0,
        heading: float = 0.0,
        use_field: bool = True,
    ) -> None:
        self.map = field_map
        self._lat0 = origin_lat
        self._lon0 = origin_lon
        self.x, self.y, self.heading = x, y, heading
        self.use_field = use_field
        self.mode = LEARNING

        self._steps = 0
        self._odo_heading = heading   # курс только по энкодерам (без коррекций)
        self._gate_rejects = 0
        self._course: Deque[Tuple[float, float, float]] = deque(maxlen=COURSE_WINDOW)
        self._track: Deque[List] = deque(maxlen=MATCH_WINDOW)
        self._steps_since_fix = 0
        self.last_fix: Optional[FieldFix] = None
        self.n_fixes = 0
        self.gnss_used = False

        self._route: List[Tuple[float, float]] = []
        self._wp = 0
        self._seg_start: Tuple[float, float] = (x, y)  # начало текущего отрезка
        self.passed_waypoint: Optional[int] = None  # индекс точки, пройденной на последнем шаге

    # ------------------------------------------------------------------ режимы
    def start_navigation(self) -> None:
        """Обучение закончено: дальше карта только читается."""
        self.mode = NAVIGATING
        self._track.clear()
        self._course.clear()

    @property
    def position(self) -> Tuple[float, float]:
        return self.x, self.y

    # ------------------------------------------------------------------ оценка
    def update(
        self,
        encoder: EncoderData,
        gnss: Optional[GNSSData],
        gnss_trusted: bool,
        meas: Optional[FieldMeasurement],
    ) -> None:
        """
        Один шаг оценки положения.

        gnss_trusted — вердикт фильтра спуфинга (обычно status == "NORMAL").
        """
        self._steps += 1
        self._steps_since_fix += 1

        # 1. Одометрия
        d_l, d_r = encoder.left_wheel_dist, encoder.right_wheel_dist
        d_theta = (d_r - d_l) / WHEEL_BASE
        self.heading = _wrap(self.heading + d_theta)
        self._odo_heading = _wrap(self._odo_heading + d_theta)
        d = (d_l + d_r) / 2.0
        self.x += d * math.cos(self.heading)
        self.y += d * math.sin(self.heading)

        # 2. ГНСС — только если фильтр доверяет и нет резкого скачка
        self.gnss_used = False
        if gnss is not None and gnss_trusted:
            gx, gy = _xy_from_latlon(gnss.lat, gnss.lon, self._lat0, self._lon0)
            if math.hypot(gx - self.x, gy - self.y) < GNSS_GATE_M:
                self.gnss_used = True
                self._gate_rejects = 0
                self.x += K_GNSS_POS * (gx - self.x)
                self.y += K_GNSS_POS * (gy - self.y)
                self._update_course(gx, gy)
            else:
                # Фильтр уверен, что атаки нет, а ГНСС всё равно «далеко» — значит,
                # разошлась наша собственная оценка. Долго так быть не может:
                # переинициализируемся по ГНСС.
                self._gate_rejects += 1
                if self._gate_rejects >= GATE_LOCKOUT_STEPS:
                    self.x, self.y = gx, gy
                    self._gate_rejects = 0
        else:
            self._gate_rejects = 0
        if not self.gnss_used:
            self._course.clear()

        if meas is None:
            return

        # 3. Обучение: пишем поле в карту
        if self.mode == LEARNING:
            if self.gnss_used and self._steps > LEARN_WARMUP_STEPS:
                self.map.add_sample(self.x, self.y, measurement_to_world(meas, self.heading))
            return

        # 4. Навигация по полю
        if not self.use_field:
            return
        h = self.map.compass_heading(self.x, self.y, meas.mag_x, meas.mag_y)
        if h is not None:
            self.heading = _wrap(self.heading + K_COMPASS * _wrap(h - self.heading))

        self._track.append([self.x, self.y, measurement_features(meas)])
        if (not self.gnss_used and len(self._track) == MATCH_WINDOW
                and self._steps % MATCH_EVERY == 0):
            self._try_field_fix()

    def _update_course(self, gx: float, gy: float) -> None:
        """
        Подправляет курс по направлению движения, видимому в ГНСС.

        Скорость оценивается линейной регрессией x(t), y(t) по окну — это заметно
        устойчивее к шуму ГНСС, чем разность двух точек. В окне хранится чистый
        одометрический курс, а текущая поправка (heading − odo) прибавляется при
        сравнении — иначе одна и та же ошибка учитывалась бы на каждом шаге заново.
        """
        self._course.append((gx, gy, self._odo_heading))
        if len(self._course) < COURSE_WINDOW:
            return
        h0 = self._course[0][2]
        if any(abs(_wrap(h - h0)) > COURSE_MAX_TURN for _, _, h in self._course):
            return
        n = len(self._course)
        t_mean = (n - 1) / 2.0
        x_mean = sum(p[0] for p in self._course) / n
        y_mean = sum(p[1] for p in self._course) / n
        s_tt = sum((i - t_mean) ** 2 for i in range(n))
        vx = sum((i - t_mean) * (p[0] - x_mean) for i, p in enumerate(self._course)) / s_tt
        vy = sum((i - t_mean) * (p[1] - y_mean) for i, p in enumerate(self._course)) / s_tt
        if math.hypot(vx, vy) * (n - 1) < COURSE_MIN_DIST_M:
            return
        course = math.atan2(vy, vx)
        mean_odo = math.atan2(sum(math.sin(h) for *_, h in self._course),
                              sum(math.cos(h) for *_, h in self._course))
        offset = _wrap(self.heading - self._odo_heading)
        self.heading = _wrap(self.heading + K_GNSS_COURSE * _wrap(course - (mean_odo + offset)))

    def _try_field_fix(self) -> None:
        radius = min(SEARCH_RADIUS_MAX,
                     SEARCH_RADIUS_MIN + SEARCH_GROWTH_PER_STEP * self._steps_since_fix)
        track: Sequence[TrackSample] = [tuple(s) for s in self._track]
        fix = self.map.localize(track, search_radius=radius)
        if fix is None:
            return
        dx = K_FIELD_FIX * (fix.x - self.x)
        dy = K_FIELD_FIX * (fix.y - self.y)
        self.x += dx
        self.y += dy
        # Окно хранится в той же системе, что и оценка, — сдвигаем и его
        for s in self._track:
            s[0] += dx
            s[1] += dy
        self.last_fix = fix
        self.n_fixes += 1
        self._steps_since_fix = 0

    # ------------------------------------------------------------------ маршрут
    def set_route(self, waypoints: Sequence[Tuple[float, float]]) -> None:
        self._route = list(waypoints)
        self._wp = 0
        self._seg_start = (self.x, self.y)

    def go_to(self, name: str) -> Optional[List[Tuple[float, float]]]:
        """Прокладывает путь к запомненной точке по изведанной территории."""
        if name not in self.map.places:
            raise KeyError(f"Точка «{name}» не запомнена")
        gx, gy, _ = self.map.places[name]
        route = self.map.plan_route((self.x, self.y), (gx, gy))
        if route is not None:
            self.set_route(route)
        return route

    @property
    def arrived(self) -> bool:
        return self._wp >= len(self._route)

    @property
    def current_waypoint(self) -> Optional[Tuple[float, float]]:
        return None if self.arrived else self._route[self._wp]

    def control(self) -> Tuple[float, float]:
        """
        Команда на колёса (путь левого и правого колеса за шаг) к текущей путевой точке.

        Следование по отрезку (pure pursuit): целимся не в саму путевую точку,
        а в точку на отрезке «предыдущая → текущая», упреждённую на LOOKAHEAD_M
        от проекции робота. Так робот возвращается на линию маршрута, а не
        срезает её, — это важно, чтобы полосы съёмки шли с заданным шагом.
        """
        self.passed_waypoint = None
        while not self.arrived:
            wx, wy = self._route[self._wp]
            is_last = self._wp == len(self._route) - 1
            dist = math.hypot(wx - self.x, wy - self.y)
            if dist < (GOAL_TOL_M if is_last else WAYPOINT_TOL_M):
                self.passed_waypoint = self._wp
                self._seg_start = (wx, wy)
                self._wp += 1
                continue
            tx, ty = self._lookahead_point(wx, wy)
            err = _wrap(math.atan2(ty - self.y, tx - self.x) - self.heading)
            omega = max(-MAX_TURN_RATE, min(MAX_TURN_RATE, K_STEER * err))
            v = CRUISE_SPEED if abs(err) < 0.6 else TURN_SPEED
            if is_last:
                v = min(v, dist)
            half = omega * WHEEL_BASE / 2.0
            return v - half, v + half
        return 0.0, 0.0

    def _lookahead_point(self, wx: float, wy: float) -> Tuple[float, float]:
        sx, sy = self._seg_start
        seg_x, seg_y = wx - sx, wy - sy
        seg_len = math.hypot(seg_x, seg_y)
        if seg_len < 1e-6:
            return wx, wy
        ux, uy = seg_x / seg_len, seg_y / seg_len
        along = (self.x - sx) * ux + (self.y - sy) * uy + LOOKAHEAD_M
        if along >= seg_len:
            return wx, wy
        along = max(along, 0.0)
        return sx + along * ux, sy + along * uy
