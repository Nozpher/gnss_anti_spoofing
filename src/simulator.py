"""
Что это: генератор тестовых данных — заменяет реальный робот и реальные датчики.
Зачем: нужно проверить фильтр на известном сценарии атаки, не выходя на улицу.
       Симулятор двигает виртуального робота, генерирует показания ГНСС и энкодеров,
       а в нужный момент подменяет ГНСС-координаты, изображая спуфинг.

Сценарий:
  шаги   0–29   — нормальная работа, ГНСС совпадает с реальным положением
  шаги  30–179  — атака: ГНСС "прыгает" на фиктивный якорь и замирает
  шаги 180+     — атака закончилась, ГНСС вернулся к реальным координатам

Геометрия: всё считается в локальных метрах (ось X — восток, Y — север)
           относительно начальной точки ORIGIN. В ГНСС-формат переводится
           через плоскостное приближение (flat-earth).
"""

import math
import random
from collections import deque
from typing import Deque, Optional, Tuple

from .field_model import FieldEnvironment
from .models import EncoderData, FieldMeasurement, GNSSData, OpticalData

# Начальная точка — центр Москвы (для наглядности координат в выводе)
ORIGIN_LAT: float = 55.7558
ORIGIN_LON: float = 37.6173

# Коэффициенты пересчёта градусов в метры для этой широты
LAT_M_PER_DEG: float = 111_320.0
LON_M_PER_DEG: float = 111_320.0 * math.cos(math.radians(ORIGIN_LAT))

# Границы фаз симуляции (в шагах, 1 шаг = 1 секунда)
PHASE_NORMAL_END: int    = 30    # с этого шага начинается атака
PHASE_SPOOF_END: int     = 180   # с этого шага атака заканчивается
OPTICAL_DELAY_STEPS: int = 60    # задержка оптической системы

# Параметры робота
VEHICLE_SPEED: float = 0.8   # скорость, м/с
WHEEL_BASE: float    = 0.5   # расстояние между колёсами, м
HEADING0: float      = 0.0   # начальный курс (0 = на восток)

# Шумы датчиков
GNSS_NOISE_M: float       = 1.5    # погрешность ГНСС, м (1-сигма)
ENCODER_NOISE_FRAC: float = 0.005  # относительный шум энкодера на шаг
OPTICAL_ACCURACY_M: float = 2.0    # погрешность оптической системы, м

# Смещение поддельного якоря от истинного положения в начале атаки
SPOOF_OFFSET_N_M: float = 60.0  # метров на север
SPOOF_OFFSET_E_M: float = 30.0  # метров на восток


def _xy_to_latlon(x_m: float, y_m: float) -> Tuple[float, float]:
    """Переводит локальные метры (восток, север) в градусы широты/долготы."""
    return ORIGIN_LAT + y_m / LAT_M_PER_DEG, ORIGIN_LON + x_m / LON_M_PER_DEG


def _gauss(sigma: float) -> float:
    """Гауссовский шум с нулевым средним и заданным СКО."""
    return random.gauss(0.0, sigma)


class Simulator:
    """
    Виртуальный робот с датчиками.

    Двигает точку по прямой с небольшим случайным виляньем курса,
    генерирует зашумлённые показания энкодеров и ГНСС.
    В фазе атаки ГНСС-координаты подменяются фиктивными.
    """

    def __init__(
        self,
        seed: int = 42,
        field_env: Optional[FieldEnvironment] = None,
        spoof_start: int = PHASE_NORMAL_END,
        spoof_end: int = PHASE_SPOOF_END,
    ) -> None:
        random.seed(seed)  # фиксируем случайность для воспроизводимости

        # Модель полей территории (нужна только для датчиков поля)
        self.field_env = field_env
        # Окно атаки [spoof_start, spoof_end) — можно менять на ходу
        self.spoof_start = spoof_start
        self.spoof_end = spoof_end

        # Истинное положение робота в локальных метрах
        self._x: float = 0.0
        self._y: float = 0.0
        self._heading: float = HEADING0

        # Координаты поддельного якоря (задаются один раз в начале атаки)
        self._spoof_x: Optional[float] = None
        self._spoof_y: Optional[float] = None

        # Очередь отложенных ответов оптической системы: (шаг_доставки, x, y)
        self._optical_queue: Deque[Tuple[int, float, float]] = deque()

    @property
    def true_xy(self) -> Tuple[float, float]:
        """Истинное положение робота в метрах (для отладки)."""
        return self._x, self._y

    @property
    def true_heading(self) -> float:
        """Истинный курс робота, рад (для отладки и оценки точности)."""
        return self._heading

    def drive(self, step: int, cmd_left: float, cmd_right: float) -> Tuple[GNSSData, EncoderData]:
        """
        Шаг с управлением: колёса проходят заданные расстояния (м за шаг).

        Модель движения совпадает с фильтром: сначала поворот на (R − L)/база,
        затем перемещение на (R + L)/2 по новому курсу.
        Энкодеры измеряют реальный путь колёс с относительным шумом.
        """
        self._heading += (cmd_right - cmd_left) / WHEEL_BASE
        dist = (cmd_left + cmd_right) / 2.0
        self._x += dist * math.cos(self._heading)
        self._y += dist * math.sin(self._heading)

        encoder = EncoderData(
            timestamp=float(step),
            left_wheel_dist=cmd_left * (1.0 + _gauss(ENCODER_NOISE_FRAC)),
            right_wheel_dist=cmd_right * (1.0 + _gauss(ENCODER_NOISE_FRAC)),
        )
        return self._build_gnss(step), encoder

    def read_field(self, step: int) -> FieldMeasurement:
        """Показания магнитометра, датчика 50 Гц и радиоприёмника в текущей точке."""
        if self.field_env is None:
            raise RuntimeError("Симулятор создан без модели поля (field_env=None)")
        bx, by, bz, em, rssi = self.field_env.sense(self._x, self._y, self._heading, random)
        return FieldMeasurement(
            timestamp=float(step), mag_x=bx, mag_y=by, mag_z=bz, em_50hz=em, rf_rssi=rssi,
        )

    def step(self, step: int) -> Tuple[GNSSData, EncoderData]:
        """
        Один шаг симуляции: двигаем робота и возвращаем показания датчиков.
        """
        # Небольшое случайное изменение курса — траектория чуть виляет
        self._heading += _gauss(0.005)
        dist = VEHICLE_SPEED  # за 1 секунду проезжает ровно VEHICLE_SPEED метров
        self._x += dist * math.cos(self._heading)
        self._y += dist * math.sin(self._heading)

        # Энкодеры: реальный путь плюс небольшой шум, отрицательного быть не может
        d_l = max(0.0, dist * (1.0 + _gauss(ENCODER_NOISE_FRAC)))
        d_r = max(0.0, dist * (1.0 + _gauss(ENCODER_NOISE_FRAC)))
        encoder = EncoderData(
            timestamp=float(step),
            left_wheel_dist=d_l,
            right_wheel_dist=d_r,
        )

        gnss = self._build_gnss(step)
        return gnss, encoder

    def _build_gnss(self, step: int) -> GNSSData:
        """
        Формирует ГНСС-измерение.
        В фазе атаки возвращает поддельные координаты вместо реальных.
        """
        if self.spoof_start <= step < self.spoof_end:
            # Атака активна: фиксируем якорь при первом атакующем шаге
            if self._spoof_x is None:
                self._spoof_x = self._x + SPOOF_OFFSET_E_M
                self._spoof_y = self._y + SPOOF_OFFSET_N_M
            # ГНСС "торчит" вблизи якоря, скорость около нуля
            gnss_x = self._spoof_x + _gauss(GNSS_NOISE_M)
            gnss_y = self._spoof_y + _gauss(GNSS_NOISE_M)
            speed  = abs(_gauss(0.05))
        else:
            # Нормальная работа: сбрасываем якорь и выдаём реальные координаты с шумом
            self._spoof_x = None
            self._spoof_y = None
            gnss_x = self._x + _gauss(GNSS_NOISE_M)
            gnss_y = self._y + _gauss(GNSS_NOISE_M)
            speed  = VEHICLE_SPEED + _gauss(0.05)

        lat, lon = _xy_to_latlon(gnss_x, gnss_y)
        return GNSSData(timestamp=float(step), lat=lat, lon=lon, speed=speed)

    def request_optical(self, step: int) -> None:
        """
        Запрос к оптической системе.
        Фотографирует истинное положение прямо сейчас,
        результат будет доставлен через OPTICAL_DELAY_STEPS шагов.
        """
        deliver_step = step + OPTICAL_DELAY_STEPS
        self._optical_queue.append((deliver_step, self._x, self._y))

    def get_optical_response(self, step: int) -> Optional[OpticalData]:
        """
        Возвращает готовый ответ оптики, если он подоспел к этому шагу.
        Нужно вызывать до step(), чтобы временны́е метки не съехали.
        """
        if self._optical_queue and self._optical_queue[0][0] <= step:
            _, snap_x, snap_y = self._optical_queue.popleft()
            # Добавляем погрешность оптической системы
            opt_x = snap_x + _gauss(OPTICAL_ACCURACY_M)
            opt_y = snap_y + _gauss(OPTICAL_ACCURACY_M)
            lat, lon = _xy_to_latlon(opt_x, opt_y)
            return OpticalData(
                timestamp=float(step), lat=lat, lon=lon, accuracy=OPTICAL_ACCURACY_M,
            )
        return None
