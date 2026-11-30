"""
Что это: память робота о полях на территории — карта поля, привязка к ней и маршруты.
Зачем: пока ГНСС честный, робот ездит и складывает показания магнитометра,
       датчика 50 Гц и радиоприёмника в карту. Когда ГНСС подменён, робот
       сравнивает последние показания с картой и находит, где он на самом деле,
       а по карте известной территории прокладывает путь к запомненной точке.

Устройство:
  FieldMap
    • add_sample()  — добавить измерение (в мировой системе координат) в ячейку 1×1 м;
    • растр 0.5 м   — сглаженная карта (ядерная регрессия Надарая–Ватсона, σ ≈ 1.3 м),
                      строится лениво при первом запросе после изменений;
    • remember_place() / places — именованные точки («БАЗА», «СКЛАД»…) со «слепком» поля;
    • localize()    — привязка короткого отрезка траектории к карте (аналог TERCOM/MAGCOM):
                      перебираем сдвиги (dx, dy) и ищем, где показания лучше всего
                      совпадают с картой;
    • compass_heading() — курс по магнитометру с учётом локального направления поля
                      (карта помнит вектор, поэтому аномалии не сбивают компас);
    • plan_route()  — A* по изведанной территории + спрямление участков.

Признаки для привязки не зависят от курса робота:
  |B_гориз|, B_верт, амплитуда 50 Гц, RSSI каждого маяка.
"""

import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

from .models import FieldFix, FieldMeasurement

# --- параметры карты -------------------------------------------------------
CELL_M: float          = 1.0   # ячейка накопления сырых измерений
RASTER_M: float        = 0.5   # шаг сглаженного растра
KERNEL_SIGMA_M: float  = 1.3   # ширина сглаживающего ядра
KERNEL_RADIUS_M: float = 3.5   # дальше этого радиуса ячейки не учитываются
MIN_WEIGHT: float      = 0.6   # минимальный суммарный вес, чтобы узел считался известным

# СКО признаков для нормировки невязок (шум датчика + погрешность карты)
SIGMA_BH_UT: float   = 1.0
SIGMA_BZ_UT: float   = 2.5   # вертикальная составляющая хуже всего интерполируется между полосами
SIGMA_EM_UT: float   = 0.2
SIGMA_RSSI_DB: float = 3.0

# --- параметры привязки ----------------------------------------------------
MATCH_MIN_COVERAGE: float  = 0.8   # доля точек окна, которые должны попасть на карту
MATCH_MAX_SCORE: float     = 1.5   # максимально допустимая средняя невязка
# Область неопределённости: все сдвиги с невязкой не хуже best·RATIO + MARGIN.
# Если она шире MATCH_MAX_SPREAD_M — совпадение неоднозначно (например, на длинной
# прямой с почти постоянным полем), и фикс отвергается.
MATCH_AMBIGUITY_RATIO: float  = 1.3
MATCH_AMBIGUITY_MARGIN: float = 0.15
MATCH_MAX_SPREAD_M: float     = 3.0

# --- параметры планировщика -------------------------------------------------
CLEARANCE_M: float = 1.0   # отступ от края изведанной территории

# Один элемент окна привязки: (x, y, признаки) — x, y в системе одометрии робота
TrackSample = Tuple[float, float, Sequence[float]]


def measurement_features(meas: FieldMeasurement) -> List[float]:
    """Инвариантные к курсу признаки измерения."""
    return [math.hypot(meas.mag_x, meas.mag_y), meas.mag_z, meas.em_50hz, *meas.rf_rssi]


def measurement_to_world(meas: FieldMeasurement, heading: float) -> List[float]:
    """
    Переводит измерение в мировые каналы карты: [B_вост, B_сев, B_верт, 50 Гц, RSSI...].
    heading — оценка курса робота (рад, 0 = восток).
    """
    c, s = math.cos(heading), math.sin(heading)
    be = meas.mag_x * c - meas.mag_y * s
    bn = meas.mag_x * s + meas.mag_y * c
    return [be, bn, meas.mag_z, meas.em_50hz, *meas.rf_rssi]


def _wrap(angle: float) -> float:
    """Приводит угол к диапазону (−π, π]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class FieldMap:
    """Карта магнитного и электромагнитного полей территории."""

    def __init__(self, n_beacons: int) -> None:
        self.n_beacons = n_beacons
        self._n_channels = 4 + n_beacons
        # Накопление: (ix, iy) -> [сумма каналов..., число измерений]
        self._cells: Dict[Tuple[int, int], List[float]] = {}
        self.places: Dict[str, Tuple[float, float, List[float]]] = {}
        self._sigmas = [SIGMA_BH_UT, SIGMA_BZ_UT, SIGMA_EM_UT] + [SIGMA_RSSI_DB] * n_beacons
        self._inv_var = [1.0 / (s * s) for s in self._sigmas]
        # Растр (строится лениво)
        self._dirty = True
        self._x0 = self._y0 = 0.0
        self._nx = self._ny = 0
        self._feat: List[List[Optional[Tuple[float, ...]]]] = []   # [ix][iy] -> признаки
        self._horiz: List[List[Optional[Tuple[float, float]]]] = []  # [ix][iy] -> (Be, Bn)
        self._safe: List[List[bool]] = []

    # ------------------------------------------------------------------ запись
    @property
    def n_samples(self) -> int:
        return int(sum(c[-1] for c in self._cells.values()))

    @property
    def n_cells(self) -> int:
        return len(self._cells)

    def add_sample(self, x: float, y: float, world_channels: Sequence[float]) -> None:
        """Добавляет измерение (в мировых каналах) в ячейку, где сейчас робот."""
        if len(world_channels) != self._n_channels:
            raise ValueError(f"ожидалось {self._n_channels} каналов, получено {len(world_channels)}")
        key = (math.floor(x / CELL_M), math.floor(y / CELL_M))
        acc = self._cells.get(key)
        if acc is None:
            acc = [0.0] * (self._n_channels + 1)
            self._cells[key] = acc
        for i, v in enumerate(world_channels):
            acc[i] += v
        acc[-1] += 1.0
        self._dirty = True

    def remember_place(self, name: str, x: float, y: float, features: Sequence[float]) -> None:
        """Запоминает именованную точку вместе со «слепком» поля в ней."""
        self.places[name] = (x, y, list(features))

    # ------------------------------------------------------------------ растр
    def _build_raster(self) -> None:
        """Пересчитывает сглаженный растр по накопленным ячейкам."""
        self._dirty = False
        if not self._cells:
            self._nx = self._ny = 0
            self._feat, self._horiz, self._safe = [], [], []
            return

        xs = [k[0] for k in self._cells]
        ys = [k[1] for k in self._cells]
        pad = KERNEL_RADIUS_M
        self._x0 = min(xs) * CELL_M - pad
        self._y0 = min(ys) * CELL_M - pad
        self._nx = int(((max(xs) + 1) * CELL_M + pad - self._x0) / RASTER_M) + 1
        self._ny = int(((max(ys) + 1) * CELL_M + pad - self._y0) / RASTER_M) + 1

        # Средние значения ячеек и их центры
        cell_means = {
            k: ([v / acc[-1] for v in acc[:-1]], acc[-1],
                (k[0] + 0.5) * CELL_M, (k[1] + 0.5) * CELL_M)
            for k, acc in self._cells.items()
        }
        reach = int(math.ceil(KERNEL_RADIUS_M / CELL_M))
        two_sigma2 = 2.0 * KERNEL_SIGMA_M ** 2
        r2_max = KERNEL_RADIUS_M ** 2

        self._feat = [[None] * self._ny for _ in range(self._nx)]
        self._horiz = [[None] * self._ny for _ in range(self._nx)]
        for ix in range(self._nx):
            px = self._x0 + ix * RASTER_M
            cx = math.floor(px / CELL_M)
            for iy in range(self._ny):
                py = self._y0 + iy * RASTER_M
                cy = math.floor(py / CELL_M)
                w_sum = 0.0
                acc = [0.0] * self._n_channels
                for kx in range(cx - reach, cx + reach + 1):
                    for ky in range(cy - reach, cy + reach + 1):
                        cell = cell_means.get((kx, ky))
                        if cell is None:
                            continue
                        mean, count, mx, my = cell
                        d2 = (mx - px) ** 2 + (my - py) ** 2
                        if d2 > r2_max:
                            continue
                        w = count * math.exp(-d2 / two_sigma2)
                        w_sum += w
                        for i in range(self._n_channels):
                            acc[i] += w * mean[i]
                if w_sum < MIN_WEIGHT:
                    continue
                ch = [v / w_sum for v in acc]
                self._horiz[ix][iy] = (ch[0], ch[1])
                self._feat[ix][iy] = (math.hypot(ch[0], ch[1]), ch[2], ch[3], *ch[4:])

        # «Безопасные» узлы для маршрутов: вокруг на CLEARANCE_M всё известно
        r = int(round(CLEARANCE_M / RASTER_M))
        self._safe = [[False] * self._ny for _ in range(self._nx)]
        for ix in range(r, self._nx - r):
            for iy in range(r, self._ny - r):
                self._safe[ix][iy] = all(
                    self._feat[jx][jy] is not None
                    for jx in range(ix - r, ix + r + 1)
                    for jy in range(iy - r, iy + r + 1)
                )

    def _ensure_raster(self) -> None:
        if self._dirty:
            self._build_raster()

    def _bilinear(self, grid, x: float, y: float) -> Optional[Tuple[float, ...]]:
        """Билинейная интерполяция по растру; None, если хоть один узел неизвестен."""
        fx = (x - self._x0) / RASTER_M
        fy = (y - self._y0) / RASTER_M
        ix, iy = int(math.floor(fx)), int(math.floor(fy))
        if ix < 0 or iy < 0 or ix + 1 >= self._nx or iy + 1 >= self._ny:
            return None
        v00 = grid[ix][iy]
        v10 = grid[ix + 1][iy]
        v01 = grid[ix][iy + 1]
        v11 = grid[ix + 1][iy + 1]
        if v00 is None or v10 is None or v01 is None or v11 is None:
            return None
        tx, ty = fx - ix, fy - iy
        w00 = (1 - tx) * (1 - ty)
        w10 = tx * (1 - ty)
        w01 = (1 - tx) * ty
        w11 = tx * ty
        return tuple(
            w00 * a + w10 * b + w01 * c + w11 * d
            for a, b, c, d in zip(v00, v10, v01, v11)
        )

    def features_at(self, x: float, y: float) -> Optional[Tuple[float, ...]]:
        """Ожидаемые признаки поля в точке или None, если там робот не был."""
        self._ensure_raster()
        return self._bilinear(self._feat, x, y)

    def horizontal_at(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        """Горизонтальный вектор магнитного поля (восток, север) по карте."""
        self._ensure_raster()
        return self._bilinear(self._horiz, x, y)

    def is_known(self, x: float, y: float) -> bool:
        return self.features_at(x, y) is not None

    def bounds(self) -> Tuple[float, float, float, float]:
        """(x_min, y_min, x_max, y_max) растра."""
        self._ensure_raster()
        return (self._x0, self._y0,
                self._x0 + (self._nx - 1) * RASTER_M, self._y0 + (self._ny - 1) * RASTER_M)

    # ------------------------------------------------------------------ привязка
    def _score(self, track: Sequence[TrackSample], dx: float, dy: float) -> Tuple[float, float]:
        """Средняя нормированная невязка окна при сдвиге (dx, dy) и доля покрытия."""
        total = 0.0
        known = 0
        inv_var = self._inv_var
        n_feat = len(inv_var)
        for x, y, feats in track:
            m = self._bilinear(self._feat, x + dx, y + dy)
            if m is None:
                continue
            known += 1
            s = 0.0
            for i in range(n_feat):
                d = feats[i] - m[i]
                s += d * d * inv_var[i]
            total += s / n_feat
        if known == 0:
            return math.inf, 0.0
        return total / known, known / len(track)

    def localize(
        self,
        track: Sequence[TrackSample],
        search_radius: Optional[float] = 12.0,
        coarse_step: float = 1.0,
    ) -> Optional[FieldFix]:
        """
        Привязывает отрезок траектории к карте.

        track         — последние измерения: (x, y, признаки) в системе одометрии робота;
        search_radius — в каком радиусе искать сдвиг; None — по всей карте (робот «потерялся»).

        Возвращает FieldFix с исправленным положением ПОСЛЕДНЕЙ точки окна
        или None, если совпадение плохое или неоднозначное.
        """
        self._ensure_raster()
        if not track or self._nx == 0:
            return None

        last_x, last_y = track[-1][0], track[-1][1]
        if search_radius is None:
            x_min, y_min, x_max, y_max = self.bounds()
            dx_range = (x_min - last_x, x_max - last_x)
            dy_range = (y_min - last_y, y_max - last_y)
        else:
            dx_range = dy_range = (-search_radius, search_radius)

        # Грубый проход по сетке сдвигов
        candidates: List[Tuple[float, float, float]] = []
        nx = int((dx_range[1] - dx_range[0]) / coarse_step) + 1
        ny = int((dy_range[1] - dy_range[0]) / coarse_step) + 1
        for i in range(nx):
            dx = dx_range[0] + i * coarse_step
            for j in range(ny):
                dy = dy_range[0] + j * coarse_step
                score, cov = self._score(track, dx, dy)
                if cov >= MATCH_MIN_COVERAGE:
                    candidates.append((score, dx, dy))
        if not candidates:
            return None
        candidates.sort()
        best_score, bdx, bdy = candidates[0]

        if best_score > MATCH_MAX_SCORE:
            return None

        # Проверка однозначности: все почти такие же хорошие сдвиги должны лежать рядом
        limit = best_score * MATCH_AMBIGUITY_RATIO + MATCH_AMBIGUITY_MARGIN
        for score, dx, dy in candidates[1:]:
            if score > limit:
                break
            if math.hypot(dx - bdx, dy - bdy) > MATCH_MAX_SPREAD_M:
                return None

        # Уточнение вокруг лучшего узла
        fine = coarse_step / 4.0
        best = (best_score, bdx, bdy)
        for i in range(-4, 5):
            for j in range(-4, 5):
                dx, dy = bdx + i * fine, bdy + j * fine
                score, cov = self._score(track, dx, dy)
                if cov >= MATCH_MIN_COVERAGE and score < best[0]:
                    best = (score, dx, dy)
        score, dx, dy = best
        if score > MATCH_MAX_SCORE:
            return None
        _, cov = self._score(track, dx, dy)
        return FieldFix(x=last_x + dx, y=last_y + dy, score=score, coverage=cov)

    def compass_heading(self, x: float, y: float, mag_x: float, mag_y: float) -> Optional[float]:
        """
        Курс робота по магнитометру.

        Карта знает, куда в этой точке направлено горизонтальное поле в мировой системе,
        магнитометр — куда оно направлено относительно корпуса. Разность углов — курс.
        """
        world = self.horizontal_at(x, y)
        if world is None or math.hypot(mag_x, mag_y) < 1.0:
            return None
        return _wrap(math.atan2(world[1], world[0]) - math.atan2(mag_y, mag_x))

    # ------------------------------------------------------------------ маршруты
    def _to_index(self, x: float, y: float) -> Tuple[int, int]:
        return (int(round((x - self._x0) / RASTER_M)), int(round((y - self._y0) / RASTER_M)))

    def _to_xy(self, ix: int, iy: int) -> Tuple[float, float]:
        return self._x0 + ix * RASTER_M, self._y0 + iy * RASTER_M

    def _nearest_safe(self, ix: int, iy: int, max_r: int = 8) -> Optional[Tuple[int, int]]:
        """Ближайший безопасный узел (на случай, если точка у самого края карты)."""
        for r in range(max_r + 1):
            best = None
            for jx in range(ix - r, ix + r + 1):
                for jy in range(iy - r, iy + r + 1):
                    if 0 <= jx < self._nx and 0 <= jy < self._ny and self._safe[jx][jy]:
                        d = (jx - ix) ** 2 + (jy - iy) ** 2
                        if best is None or d < best[0]:
                            best = (d, jx, jy)
            if best is not None:
                return best[1], best[2]
        return None

    def _line_is_safe(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2 + 1
        for k in range(n + 1):
            t = k / n
            ix = int(round(a[0] + (b[0] - a[0]) * t))
            iy = int(round(a[1] + (b[1] - a[1]) * t))
            if not self._safe[ix][iy]:
                return False
        return True

    def plan_route(
        self, start: Tuple[float, float], goal: Tuple[float, float],
    ) -> Optional[List[Tuple[float, float]]]:
        """
        Путь от start к goal только по изведанной территории (A*, 8-связность),
        спрямлённый до минимального набора путевых точек. Последняя точка — сама цель.
        None, если пути по известной территории нет.
        """
        self._ensure_raster()
        if self._nx == 0:
            return None
        s = self._nearest_safe(*self._to_index(*start))
        g = self._nearest_safe(*self._to_index(*goal))
        if s is None or g is None:
            return None

        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                 (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
        open_heap = [(0.0, 0.0, s)]
        came: Dict[Tuple[int, int], Tuple[int, int]] = {}
        cost = {s: 0.0}
        while open_heap:
            _, c, node = heapq.heappop(open_heap)
            if node == g:
                break
            if c > cost.get(node, math.inf):
                continue
            for mx, my, mc in moves:
                nb = (node[0] + mx, node[1] + my)
                if not (0 <= nb[0] < self._nx and 0 <= nb[1] < self._ny):
                    continue
                if not self._safe[nb[0]][nb[1]]:
                    continue
                nc = c + mc
                if nc < cost.get(nb, math.inf):
                    cost[nb] = nc
                    came[nb] = node
                    h = math.hypot(g[0] - nb[0], g[1] - nb[1])
                    heapq.heappush(open_heap, (nc + h, nc, nb))
        else:
            return None
        if g not in cost:
            return None

        cells = [g]
        while cells[-1] != s:
            cells.append(came[cells[-1]])
        cells.reverse()

        # Спрямление: из текущей точки прыгаем в самую дальнюю видимую
        simplified = [cells[0]]
        i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self._line_is_safe(cells[i], cells[j]):
                j -= 1
            simplified.append(cells[j])
            i = j

        route = [self._to_xy(*c) for c in simplified[1:]]
        route.append(goal)
        return route

    # ------------------------------------------------------------------ вывод
    def render_ascii(
        self,
        path: Optional[Sequence[Tuple[float, float]]] = None,
        robot: Optional[Tuple[float, float]] = None,
        cell_m: float = 2.0,
    ) -> str:
        """
        Текстовая карта: интенсивность магнитной аномалии (символы ' .:-=+*#%@'),
        '?' — неизвестная территория, буквы — запомненные места, 'o' — путь, 'R' — робот.
        """
        self._ensure_raster()
        if self._nx == 0:
            return "(карта пуста)"
        x_min, y_min, x_max, y_max = self.bounds()
        cols = int((x_max - x_min) / cell_m) + 1
        rows = int((y_max - y_min) / cell_m) + 1
        shades = " .:-=+*#%@"

        known_vals = [
            math.hypot(f[0], f[1])
            for column in self._feat for f in column if f is not None
        ]
        lo, hi = min(known_vals), max(known_vals)
        grid = [["?"] * cols for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                f = self.features_at(x_min + c * cell_m, y_min + r * cell_m)
                if f is not None:
                    level = (math.hypot(f[0], f[1]) - lo) / max(hi - lo, 1e-9)
                    grid[r][c] = shades[min(len(shades) - 1, int(level * len(shades)))]

        def put(x: float, y: float, ch: str) -> None:
            c = int(round((x - x_min) / cell_m))
            r = int(round((y - y_min) / cell_m))
            if 0 <= r < rows and 0 <= c < cols:
                grid[r][c] = ch

        if path:
            for (ax, ay), (bx, by) in zip(path, path[1:]):
                n = max(1, int(math.hypot(bx - ax, by - ay) / (cell_m / 2)))
                for k in range(n + 1):
                    put(ax + (bx - ax) * k / n, ay + (by - ay) * k / n, "o")
        for name, (px, py, _) in self.places.items():
            put(px, py, name[0])
        if robot is not None:
            put(robot[0], robot[1], "R")

        # Север сверху
        return "\n".join("".join(row) for row in reversed(grid))
