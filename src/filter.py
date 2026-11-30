"""
Что это: ядро системы — фильтр ГНСС-данных.
Зачем: принимает сырые данные от ГНСС и энкодеров, решает, можно ли доверять
       спутниковым координатам, и выдаёт наружу наилучшую оценку положения.

Логика работы:
  1. Каждую секунду считаем положение по энкодерам (dead reckoning).
  2. Сравниваем его с тем, что говорит ГНСС.
  3. Если расхождение больше 5 м — растёт уверенность в спуфинге.
  4. При уверенности > 0.80 переключаемся на энкодеры и запрашиваем оптику.
  5. Когда оптика отвечает (через ~60 с) — подтягиваем накопленную ошибку DR.

Геометрия плоскостная (flat-earth): все расстояния в метрах,
широта/долгота пересчитываются туда-обратно через линейное приближение.
"""

import logging
import math
from typing import Optional, Tuple

from .models import EncoderData, GNSSData, OpticalData, SystemOutput

logger = logging.getLogger(__name__)

# Ширина колёсной базы (должна совпадать с симулятором)
WHEEL_BASE: float = 0.5  # м

# Порог расхождения ГНСС и DR, при котором начинаем подозревать спуфинг
DIVERGENCE_THRESHOLD_M: float = 5.0

# На сколько меняется уверенность за один шаг
CONFIDENCE_RAISE: float = 0.15  # прибавляем, когда расхождение есть
CONFIDENCE_LOWER: float = 0.10  # убавляем, когда всё сходится

# Гистерезис: входим в режим атаки при >0.80, выходим при <0.30
SPOOF_CONFIRM_THRESHOLD: float = 0.80
SPOOF_CLEAR_THRESHOLD: float   = 0.30

# Сколько шагов держим статус CORRECTED после получения оптического фикса
CORRECTED_STEPS: int = 5


def _xy_from_latlon(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    """Переводит широту/долготу в локальные метры (восток, север) относительно origin."""
    dy = (lat - lat0) * 111_320.0
    dx = (lon - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    return dx, dy


def _latlon_from_xy(x: float, y: float, lat0: float, lon0: float) -> Tuple[float, float]:
    """Обратное преобразование: локальные метры → широта/долгота."""
    lat = lat0 + y / 111_320.0
    lon = lon0 + x / (111_320.0 * math.cos(math.radians(lat0)))
    return lat, lon


class SpoofingFilter:
    """
    Фильтр спутниковых координат с детекцией спуфинга.

    Параметры
    ---------
    origin_lat, origin_lon : начальная точка для плоскостной проекции
    heading0               : начальный курс робота в радианах (0 = на восток)
    realign_below          : DR выравнивается по ГНСС, пока уверенность не выше этого
                             значения. По умолчанию 0.0 — только при нулевой уверенности
                             (исходное поведение). Для манёвренного робота (повороты,
                             объезд территории) разумно SPOOF_CLEAR_THRESHOLD: одиночный
                             выброс ГНСС тогда не отрывает DR от ГНСС навсегда.
    """

    def __init__(
        self,
        origin_lat: float,
        origin_lon: float,
        heading0: float = 0.0,
        realign_below: float = 0.0,
    ) -> None:
        self._realign_below = realign_below
        self._lat0 = origin_lat
        self._lon0 = origin_lon

        # Текущее положение по dead reckoning (метры от origin)
        self._x: float = 0.0
        self._y: float = 0.0
        self._heading: float = heading0

        # Уверенность в спуфинге и флаг активной атаки
        self._confidence: float = 0.0
        self._spoof_active: bool = False

        # Состояние ожидания оптического ответа
        self._optical_pending: bool = False
        self._dr_x_snap: Optional[float] = None  # положение DR в момент запроса
        self._dr_y_snap: Optional[float] = None

        # Обратный отсчёт для статуса CORRECTED
        self._corrected_countdown: int = 0

    def process(
        self,
        step: int,
        gnss: GNSSData,
        encoder: EncoderData,
        optical: Optional[OpticalData] = None,
    ) -> Tuple[SystemOutput, bool]:
        """
        Обрабатывает один шаг: обновляет DR, считает расхождение,
        управляет уверенностью и при необходимости запрашивает оптику.

        Возвращает:
          output          — лучшая оценка положения на этом шаге
          request_optical — True, если нужно вызвать sim.request_optical(step)
        """
        request_optical = False

        # Шаг 1: обновляем dead reckoning по энкодерам
        d_l = encoder.left_wheel_dist
        d_r = encoder.right_wheel_dist
        d_center = (d_l + d_r) / 2.0        # путь центра
        d_theta  = (d_r - d_l) / WHEEL_BASE  # изменение курса
        self._heading += d_theta
        self._x += d_center * math.cos(self._heading)
        self._y += d_center * math.sin(self._heading)

        # Шаг 2: переводим ГНСС-координаты в те же метры
        gnss_x, gnss_y = _xy_from_latlon(gnss.lat, gnss.lon, self._lat0, self._lon0)

        # Шаг 3: расхождение между ГНСС и DR
        divergence = math.hypot(gnss_x - self._x, gnss_y - self._y)

        # Шаг 4: когда всё чисто и уверенность нулевая — выравниваем DR по ГНСС,
        # чтобы не накапливать дрейф в нормальном режиме.
        # Во время атаки divergence большой, поэтому этот блок не сработает.
        if divergence < DIVERGENCE_THRESHOLD_M and self._confidence <= self._realign_below:
            self._x = gnss_x
            self._y = gnss_y

        # Шаг 5: обновляем уверенность в спуфинге
        prev_conf = self._confidence
        if divergence > DIVERGENCE_THRESHOLD_M:
            self._confidence = min(1.0, self._confidence + CONFIDENCE_RAISE)
            logger.info(
                "[step %3d] Обнаружено расхождение: ГНСС/DR = %.1f м  "
                "confidence: %.2f -> %.2f",
                step, divergence, prev_conf, self._confidence,
            )
        else:
            self._confidence = max(0.0, self._confidence - CONFIDENCE_LOWER)

        # Шаг 6: гистерезис — входим в режим атаки и выходим из него
        if not self._spoof_active:
            if self._confidence > SPOOF_CONFIRM_THRESHOLD:
                self._spoof_active = True
                logger.info(
                    "[step %3d] Переключение на dead reckoning  "
                    "(confidence=%.2f > порог=%.2f)",
                    step, self._confidence, SPOOF_CONFIRM_THRESHOLD,
                )
        else:
            if self._confidence < SPOOF_CLEAR_THRESHOLD:
                self._spoof_active = False
                logger.info(
                    "[step %3d] Спуфинг завершён — возврат к ГНСС  "
                    "(confidence=%.2f < %.2f)",
                    step, self._confidence, SPOOF_CLEAR_THRESHOLD,
                )

        # Шаг 7: при подтверждённой атаке запрашиваем оптику (один раз на событие)
        if self._spoof_active and not self._optical_pending:
            self._optical_pending = True
            self._dr_x_snap = self._x  # запоминаем текущее положение DR
            self._dr_y_snap = self._y
            request_optical = True
            logger.info(
                "[step %3d] Запрос к оптике (ответ на шаге %d)",
                step, step + 60,
            )

        # Шаг 8: если пришёл ответ оптики — применяем коррекцию
        if optical is not None:
            self._apply_optical(step, gnss_x, gnss_y, optical)

        # Шаг 9: выбираем источник координат для выхода
        if self._spoof_active or self._confidence >= SPOOF_CLEAR_THRESHOLD:
            out_x, out_y = self._x, self._y  # доверяем DR
        else:
            out_x, out_y = gnss_x, gnss_y    # доверяем ГНСС

        out_lat, out_lon = _latlon_from_xy(out_x, out_y, self._lat0, self._lon0)

        return SystemOutput(
            timestamp=float(step),
            corrected_lat=round(out_lat, 8),
            corrected_lon=round(out_lon, 8),
            spoofing_confidence=round(self._confidence, 3),
            status=self._compute_status(),
        ), request_optical

    def _apply_optical(
        self,
        step: int,
        gnss_x: float,
        gnss_y: float,
        optical: OpticalData,
    ) -> None:
        """
        Применяет оптический фикс к текущему положению DR.

        Оптика сняла истинные координаты в момент запроса.
        Коррекция = (оптика − DR_на_момент_запроса).
        Прибавляем её к текущему DR, чтобы убрать накопленный дрейф.

        После коррекции проверяем, согласуется ли с ней ГНСС:
        - Да → атака уже закончилась, снижаем уверенность сильнее.
        - Нет → атака продолжается, снижаем уверенность умеренно.
        """
        logger.info("[step %3d] Получен ответ оптики", step)

        opt_x, opt_y = _xy_from_latlon(optical.lat, optical.lon, self._lat0, self._lon0)

        # Считаем смещение между тем, где оптика видела нас, и где был DR в тот момент
        if self._dr_x_snap is not None and self._dr_y_snap is not None:
            offset_x = opt_x - self._dr_x_snap
            offset_y = opt_y - self._dr_y_snap
            old_x, old_y = self._x, self._y
            self._x += offset_x
            self._y += offset_y
            correction_m = math.hypot(offset_x, offset_y)
        else:
            # Снимка не было — просто прыгаем в оптические координаты
            old_x, old_y = self._x, self._y
            self._x = opt_x
            self._y = opt_y
            correction_m = math.hypot(self._x - old_x, self._y - old_y)

        logger.info(
            "[step %3d] Коррекция координат: %.2f м  "
            "DR: (%.2f, %.2f) -> (%.2f, %.2f)",
            step, correction_m, old_x, old_y, self._x, self._y,
        )

        # Сбрасываем состояние ожидания и включаем счётчик статуса CORRECTED
        self._optical_pending = False
        self._dr_x_snap = None
        self._dr_y_snap = None
        self._corrected_countdown = CORRECTED_STEPS

        # Проверяем, закончилась ли атака: если ГНСС теперь близко к скорректированному DR
        post_div = math.hypot(gnss_x - self._x, gnss_y - self._y)
        if post_div < DIVERGENCE_THRESHOLD_M:
            self._confidence = max(0.0, self._confidence - 0.60)
            logger.info(
                "[step %3d] ГНСС согласуется с оптикой (%.1f м < %.1f м) — "
                "используется только для уточнения позиции, confidence -> %.2f",
                step, post_div, DIVERGENCE_THRESHOLD_M, self._confidence,
            )
        else:
            self._confidence = max(0.0, self._confidence - 0.30)
            logger.info(
                "[step %3d] ГНСС не согласуется с оптикой (%.1f м) — "
                "спуфинг продолжается, confidence -> %.2f",
                step, post_div, self._confidence,
            )

    def _compute_status(self) -> str:
        """Определяет текущий статус системы и уменьшает счётчик CORRECTED."""
        if self._corrected_countdown > 0:
            self._corrected_countdown -= 1
            return "CORRECTED"
        if self._spoof_active:
            return "CONFIRMED"
        if self._confidence >= SPOOF_CLEAR_THRESHOLD:
            return "SUSPECTED"
        return "NORMAL"
