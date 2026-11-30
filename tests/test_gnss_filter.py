"""
Тесты для системы GNSS Anti-Spoofing.

Покрывают:
  - модели данных (models.py)
  - вспомогательные функции координатных преобразований (filter.py)
  - логику SpoofingFilter: нормальный режим, детекция спуфинга, оптическая коррекция
  - симулятор: шаги, энкодеры, очередь оптики, фазы атаки
  - сквозной тест полного сценария симуляции

Запуск:
  pip install pytest
  pytest tests/ -v
"""

import math
import sys
import os

import pytest

# Позволяем импортировать src как пакет без установки
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import EncoderData, GNSSData, OpticalData, SystemOutput
from src.filter import (
    SpoofingFilter,
    _latlon_from_xy,
    _xy_from_latlon,
    CONFIDENCE_LOWER,
    CONFIDENCE_RAISE,
    CORRECTED_STEPS,
    DIVERGENCE_THRESHOLD_M,
    SPOOF_CLEAR_THRESHOLD,
    SPOOF_CONFIRM_THRESHOLD,
    WHEEL_BASE,
)
from src.simulator import (
    OPTICAL_DELAY_STEPS,
    ORIGIN_LAT,
    ORIGIN_LON,
    PHASE_NORMAL_END,
    PHASE_SPOOF_END,
    VEHICLE_SPEED,
    Simulator,
    _xy_to_latlon,
)


# ---------------------------------------------------------------------------
# Вспомогательные фабрики
# ---------------------------------------------------------------------------

LAT0, LON0 = 55.7558, 37.6173  # Москва (совпадает с симулятором)


def make_gnss(lat=LAT0, lon=LON0, speed=0.8, ts=0.0) -> GNSSData:
    return GNSSData(timestamp=ts, lat=lat, lon=lon, speed=speed)


def make_encoder(dist=0.8, ts=0.0) -> EncoderData:
    return EncoderData(timestamp=ts, left_wheel_dist=dist, right_wheel_dist=dist)


def make_optical(lat=LAT0, lon=LON0, ts=0.0, accuracy=2.0) -> OpticalData:
    return OpticalData(timestamp=ts, lat=lat, lon=lon, accuracy=accuracy)


def fresh_filter() -> SpoofingFilter:
    return SpoofingFilter(origin_lat=LAT0, origin_lon=LON0)


# ===========================================================================
# 1. Модели данных
# ===========================================================================

class TestModels:
    def test_confidence_exactly_zero_is_valid(self):
        out = SystemOutput(
            timestamp=0.0, corrected_lat=55.7, corrected_lon=37.6,
            spoofing_confidence=0.0, status="NORMAL",
        )
        assert out.spoofing_confidence == 0.0

    def test_confidence_exactly_one_is_valid(self):
        out = SystemOutput(
            timestamp=0.0, corrected_lat=55.7, corrected_lon=37.6,
            spoofing_confidence=1.0, status="CONFIRMED",
        )
        assert out.spoofing_confidence == 1.0

    def test_encoder_zero_distances_allowed(self):
        e = EncoderData(timestamp=0.0, left_wheel_dist=0.0, right_wheel_dist=0.0)
        assert e.left_wheel_dist == 0.0
        assert e.right_wheel_dist == 0.0

    def test_gnss_data_fields(self):
        g = GNSSData(timestamp=1.0, lat=55.7, lon=37.6, speed=1.5)
        assert g.timestamp == 1.0
        assert g.lat == 55.7
        assert g.lon == 37.6
        assert g.speed == 1.5

    def test_encoder_data_fields(self):
        e = EncoderData(timestamp=2.0, left_wheel_dist=0.8, right_wheel_dist=0.81)
        assert e.left_wheel_dist == pytest.approx(0.8)
        assert e.right_wheel_dist == pytest.approx(0.81)

    def test_optical_data_fields(self):
        o = OpticalData(timestamp=60.0, lat=55.76, lon=37.62, accuracy=2.0)
        assert o.accuracy == 2.0

    def test_system_output_confidence_bounds(self):
        # confidence должна быть в [0, 1]
        out = SystemOutput(
            timestamp=0.0,
            corrected_lat=55.7,
            corrected_lon=37.6,
            spoofing_confidence=0.5,
            status="NORMAL",
        )
        assert 0.0 <= out.spoofing_confidence <= 1.0

    def test_system_output_confidence_too_high(self):
        with pytest.raises(Exception):
            SystemOutput(
                timestamp=0.0,
                corrected_lat=55.7,
                corrected_lon=37.6,
                spoofing_confidence=1.5,  # нарушает ge=0, le=1
                status="NORMAL",
            )

    def test_system_output_confidence_negative(self):
        with pytest.raises(Exception):
            SystemOutput(
                timestamp=0.0,
                corrected_lat=55.7,
                corrected_lon=37.6,
                spoofing_confidence=-0.1,
                status="NORMAL",
            )

    def test_spoofing_status_values(self):
        for status in ("NORMAL", "SUSPECTED", "CONFIRMED", "CORRECTED"):
            out = SystemOutput(
                timestamp=0.0,
                corrected_lat=55.7,
                corrected_lon=37.6,
                spoofing_confidence=0.0,
                status=status,
            )
            assert out.status == status


# ===========================================================================
# 2. Координатные преобразования
# ===========================================================================

class TestCoordinateConversions:
    def test_round_trip_origin(self):
        """Начало координат должно давать lat0, lon0."""
        lat, lon = _latlon_from_xy(0.0, 0.0, LAT0, LON0)
        assert lat == pytest.approx(LAT0, abs=1e-8)
        assert lon == pytest.approx(LON0, abs=1e-8)

    def test_round_trip_nonzero(self):
        """Прямое и обратное преобразование должны совпадать."""
        x0, y0 = 100.0, -50.0
        lat, lon = _latlon_from_xy(x0, y0, LAT0, LON0)
        x1, y1 = _xy_from_latlon(lat, lon, LAT0, LON0)
        assert x1 == pytest.approx(x0, abs=1e-3)
        assert y1 == pytest.approx(y0, abs=1e-3)

    def test_north_shift(self):
        """Сдвиг на север (y > 0) увеличивает широту."""
        lat, lon = _latlon_from_xy(0.0, 111_320.0, LAT0, LON0)
        assert lat > LAT0
        assert lon == pytest.approx(LON0, abs=1e-5)

    def test_east_shift(self):
        """Сдвиг на восток (x > 0) увеличивает долготу."""
        lat, lon = _latlon_from_xy(1000.0, 0.0, LAT0, LON0)
        assert lon > LON0
        assert lat == pytest.approx(LAT0, abs=1e-5)

    def test_xy_from_latlon_origin(self):
        x, y = _xy_from_latlon(LAT0, LON0, LAT0, LON0)
        assert x == pytest.approx(0.0, abs=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)

    def test_distance_preserved(self):
        """100 м на север → dy ≈ 100 м."""
        delta_lat = 100.0 / 111_320.0
        x, y = _xy_from_latlon(LAT0 + delta_lat, LON0, LAT0, LON0)
        assert y == pytest.approx(100.0, abs=0.5)
        assert x == pytest.approx(0.0, abs=0.5)

    def test_west_shift_decreases_longitude(self):
        """Сдвиг на запад (x < 0) уменьшает долготу."""
        lat, lon = _latlon_from_xy(-500.0, 0.0, LAT0, LON0)
        assert lon < LON0
        assert lat == pytest.approx(LAT0, abs=1e-5)

    def test_south_shift_decreases_latitude(self):
        """Сдвиг на юг (y < 0) уменьшает широту."""
        lat, lon = _latlon_from_xy(0.0, -500.0, LAT0, LON0)
        assert lat < LAT0
        assert lon == pytest.approx(LON0, abs=1e-5)

    def test_large_distance_round_trip(self):
        """Круговой обход на 1 км сохраняет координаты."""
        x0, y0 = 1000.0, 800.0
        lat, lon = _latlon_from_xy(x0, y0, LAT0, LON0)
        x1, y1 = _xy_from_latlon(lat, lon, LAT0, LON0)
        assert x1 == pytest.approx(x0, abs=0.1)
        assert y1 == pytest.approx(y0, abs=0.1)

    def test_simulator_xy_to_latlon_origin(self):
        """_xy_to_latlon(0, 0) == ORIGIN."""
        lat, lon = _xy_to_latlon(0.0, 0.0)
        assert lat == pytest.approx(ORIGIN_LAT, abs=1e-8)
        assert lon == pytest.approx(ORIGIN_LON, abs=1e-8)


# ===========================================================================
# 3. SpoofingFilter — нормальный режим
# ===========================================================================

class TestFilterNormalMode:
    def test_initial_status_is_normal(self):
        flt = fresh_filter()
        gnss = make_gnss()
        enc = make_encoder(dist=0.0)
        out, req = flt.process(0, gnss, enc)
        assert out.status == "NORMAL"
        assert out.spoofing_confidence == 0.0
        assert req is False

    def test_no_optical_request_in_normal_mode(self):
        flt = fresh_filter()
        gnss = make_gnss()
        enc = make_encoder(dist=0.8)
        for step in range(10):
            out, req = flt.process(step, gnss, enc)
            assert req is False, f"Неожиданный запрос оптики на шаге {step}"

    def test_confidence_stays_zero_when_gnss_matches_dr(self):
        """Если ГНСС совпадает с DR, уверенность не растёт."""
        flt = fresh_filter()
        # Прямое движение, ГНСС совпадает с DR (dist=0 → нет движения)
        gnss = make_gnss()
        enc = make_encoder(dist=0.0)
        for step in range(20):
            out, _ = flt.process(step, gnss, enc)
        assert out.spoofing_confidence == 0.0

    def test_corrected_lat_lon_close_to_gnss_in_normal_mode(self):
        flt = fresh_filter()
        target_lat = LAT0 + 0.0001
        target_lon = LON0 + 0.0001
        gnss = make_gnss(lat=target_lat, lon=target_lon)
        enc = make_encoder(dist=0.0)
        out, _ = flt.process(0, gnss, enc)
        assert out.corrected_lat == pytest.approx(target_lat, abs=1e-4)
        assert out.corrected_lon == pytest.approx(target_lon, abs=1e-4)

    def test_output_timestamp_matches_step(self):
        flt = fresh_filter()
        gnss = make_gnss()
        enc = make_encoder()
        out, _ = flt.process(7, gnss, enc)
        assert out.timestamp == 7.0

    def test_confidence_rounded_to_three_decimals(self):
        """Filter округляет уверенность до 3 знаков после запятой."""
        flt = fresh_filter()
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss = make_gnss(lat=spoof_lat)
        enc = make_encoder(dist=0.0)
        out, _ = flt.process(0, gnss, enc)
        # Проверяем, что значение совпадает со своим округлённым аналогом
        assert out.spoofing_confidence == round(out.spoofing_confidence, 3)

    def test_dr_aligns_with_gnss_when_confidence_zero(self):
        """В нормальном режиме (confidence=0, малое расхождение) DR выравнивается по ГНСС."""
        flt = fresh_filter()
        # ГНСС в пределах порога от origin (0,0)
        small_offset_lat = LAT0 + 3.0 / 111_320.0  # 3 м — меньше порога 5 м
        gnss = make_gnss(lat=small_offset_lat)
        enc = make_encoder(dist=0.0)
        out, _ = flt.process(0, gnss, enc)
        # Если DR выровнялся по ГНСС, выходные координаты совпадают с ГНСС
        assert out.corrected_lat == pytest.approx(small_offset_lat, abs=1e-5)

    def test_filter_custom_heading_does_not_crash(self):
        """Фильтр инициализируется с произвольным heading0."""
        flt = SpoofingFilter(origin_lat=LAT0, origin_lon=LON0, heading0=math.pi / 4)
        gnss = make_gnss()
        enc = make_encoder(dist=0.5)
        out, _ = flt.process(0, gnss, enc)
        assert out.status == "NORMAL"


# ===========================================================================
# 4. SpoofingFilter — детекция спуфинга
# ===========================================================================

class TestFilterSpoofDetection:
    def _build_spoofed_gnss(self, offset_m=70.0) -> GNSSData:
        """ГНСС со смещением на offset_m метров на север."""
        spoof_lat = LAT0 + offset_m / 111_320.0
        return make_gnss(lat=spoof_lat, lon=LON0)

    def test_confidence_rises_on_divergence(self):
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        gnss_spoof = self._build_spoofed_gnss(70.0)

        prev_conf = 0.0
        for step in range(6):
            out, _ = flt.process(step, gnss_spoof, enc)
            assert out.spoofing_confidence >= prev_conf
            prev_conf = out.spoofing_confidence

        assert prev_conf > 0.0

    def test_status_becomes_suspected(self):
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        gnss_spoof = self._build_spoofed_gnss(70.0)

        for step in range(3):
            out, _ = flt.process(step, gnss_spoof, enc)

        assert out.status in ("SUSPECTED", "CONFIRMED")

    def test_status_becomes_confirmed_after_enough_steps(self):
        """После достаточного числа шагов расхождения уверенность > порога."""
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        gnss_spoof = self._build_spoofed_gnss(70.0)

        steps_needed = math.ceil(SPOOF_CONFIRM_THRESHOLD / CONFIDENCE_RAISE) + 1
        out = None
        for step in range(steps_needed):
            out, _ = flt.process(step, gnss_spoof, enc)

        assert out.status == "CONFIRMED"

    def test_optical_requested_when_spoof_confirmed(self):
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        gnss_spoof = self._build_spoofed_gnss(70.0)

        steps_needed = math.ceil(SPOOF_CONFIRM_THRESHOLD / CONFIDENCE_RAISE) + 2
        optical_requested = False
        for step in range(steps_needed):
            out, req = flt.process(step, gnss_spoof, enc)
            if req:
                optical_requested = True

        assert optical_requested, "Оптика должна быть запрошена при подтверждённом спуфинге"

    def test_optical_requested_only_once_per_event(self):
        """Пока ожидаем ответ оптики, повторный запрос не должен отправляться."""
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        gnss_spoof = self._build_spoofed_gnss(70.0)

        steps_needed = math.ceil(SPOOF_CONFIRM_THRESHOLD / CONFIDENCE_RAISE) + 20
        request_count = 0
        for step in range(steps_needed):
            _, req = flt.process(step, gnss_spoof, enc)
            if req:
                request_count += 1

        assert request_count == 1

    def test_small_divergence_below_threshold_no_confidence_rise(self):
        """Расхождение меньше порога не поднимает уверенность."""
        flt = fresh_filter()
        # 3 м — меньше DIVERGENCE_THRESHOLD_M (5 м)
        small_offset_lat = LAT0 + 3.0 / 111_320.0
        gnss = make_gnss(lat=small_offset_lat)
        enc = make_encoder(dist=0.0)
        for step in range(10):
            out, _ = flt.process(step, gnss, enc)
        assert out.spoofing_confidence == 0.0

    def test_confidence_capped_at_one(self):
        """Уверенность не превышает 1.0 даже при долгом расхождении."""
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss_spoof = make_gnss(lat=spoof_lat)
        for step in range(50):
            out, _ = flt.process(step, gnss_spoof, enc)
        assert out.spoofing_confidence <= 1.0

    def test_confidence_falls_when_gnss_matches_dr_again(self):
        """Если расхождение пропадает, уверенность должна падать."""
        flt = fresh_filter()
        enc = make_encoder(dist=0.0)
        gnss_spoof = self._build_spoofed_gnss(70.0)

        # Сначала доводим уверенность до высокого значения
        for step in range(6):
            flt.process(step, gnss_spoof, enc)

        # Теперь ГНСС возвращается к реальным координатам (совпадает с origin)
        gnss_normal = make_gnss()
        high_conf = None
        for step in range(6, 9):
            out, _ = flt.process(step, gnss_normal, enc)
            if high_conf is None:
                high_conf = out.spoofing_confidence

        assert out.spoofing_confidence < high_conf, (
            "Уверенность должна снижаться при нормальном ГНСС"
        )


# ===========================================================================
# 5. SpoofingFilter — оптическая коррекция
# ===========================================================================

class TestFilterOpticalCorrection:
    def _run_to_confirmed(self, flt: SpoofingFilter, gnss_spoof: GNSSData):
        """Прогоняем фильтр до состояния CONFIRMED и возвращаем последний шаг."""
        enc = make_encoder(dist=0.0)
        steps_needed = math.ceil(SPOOF_CONFIRM_THRESHOLD / CONFIDENCE_RAISE) + 2
        step = 0
        for step in range(steps_needed):
            flt.process(step, gnss_spoof, enc)
        return step

    def test_optical_fix_applied_sets_corrected_status(self):
        flt = fresh_filter()
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss_spoof = make_gnss(lat=spoof_lat)
        enc = make_encoder(dist=0.0)

        last_step = self._run_to_confirmed(flt, gnss_spoof)
        step = last_step + 1

        # Передаём оптический ответ с истинными координатами
        optical = make_optical(lat=LAT0, lon=LON0, ts=float(step))
        out, _ = flt.process(step, gnss_spoof, enc, optical)

        assert out.status == "CORRECTED"

    def test_corrected_status_lasts_corrected_steps(self):
        """Статус CORRECTED держится ровно CORRECTED_STEPS шагов."""
        flt = fresh_filter()
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss_spoof = make_gnss(lat=spoof_lat)
        enc = make_encoder(dist=0.0)

        last_step = self._run_to_confirmed(flt, gnss_spoof)
        step = last_step + 1

        optical = make_optical(lat=LAT0, lon=LON0, ts=float(step))
        flt.process(step, gnss_spoof, enc, optical)  # шаг с оптикой (CORRECTED_STEPS - 1 после)

        corrected_count = 0
        for s in range(step + 1, step + 1 + CORRECTED_STEPS + 5):
            out, _ = flt.process(s, gnss_spoof, enc)
            if out.status == "CORRECTED":
                corrected_count += 1

        assert corrected_count == CORRECTED_STEPS - 1  # первый уже использован

    def test_optical_corrects_position_toward_true(self):
        """После оптической коррекции DR должен сместиться в сторону истинных координат."""
        flt = fresh_filter()
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss_spoof = make_gnss(lat=spoof_lat)
        enc = make_encoder(dist=0.0)

        last_step = self._run_to_confirmed(flt, gnss_spoof)
        step = last_step + 1

        # Оптика говорит: настоящее положение — origin
        optical = make_optical(lat=LAT0, lon=LON0, ts=float(step))
        out, _ = flt.process(step, gnss_spoof, enc, optical)

        # Скорректированные координаты должны быть ближе к LAT0, LON0, чем к spoof_lat
        dist_to_true = math.hypot(
            (out.corrected_lat - LAT0) * 111_320.0,
            (out.corrected_lon - LON0) * 111_320.0,
        )
        dist_to_spoof = math.hypot(
            (out.corrected_lat - spoof_lat) * 111_320.0,
            (out.corrected_lon - LON0) * 111_320.0,
        )
        assert dist_to_true < dist_to_spoof

    def test_confidence_drops_after_optical_when_gnss_agrees(self):
        """Если после оптики ГНСС близок к DR, уверенность падает сильнее."""
        flt = fresh_filter()
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss_spoof = make_gnss(lat=spoof_lat)
        enc = make_encoder(dist=0.0)

        last_step = math.ceil(SPOOF_CONFIRM_THRESHOLD / CONFIDENCE_RAISE) + 2
        for step in range(last_step):
            flt.process(step, gnss_spoof, enc)

        conf_before, _ = flt.process(last_step, gnss_spoof, enc)
        conf_before_val = conf_before.spoofing_confidence

        # Оптика с координатами близкими к ГНСС (как будто ГНСС уже не врёт)
        optical = make_optical(lat=spoof_lat, lon=LON0, ts=float(last_step + 1))
        out, _ = flt.process(last_step + 1, gnss_spoof, enc, optical)
        assert out.spoofing_confidence < conf_before_val

    def test_second_optical_not_sent_while_pending(self):
        """Пока ожидается ответ оптики, второй запрос не отправляется."""
        flt = fresh_filter()
        spoof_lat = LAT0 + 70.0 / 111_320.0
        gnss_spoof = make_gnss(lat=spoof_lat)
        enc = make_encoder(dist=0.0)

        steps_needed = math.ceil(SPOOF_CONFIRM_THRESHOLD / CONFIDENCE_RAISE) + 30
        requests = []
        for step in range(steps_needed):
            _, req = flt.process(step, gnss_spoof, enc)
            if req:
                requests.append(step)

        assert len(requests) == 1, f"Ожидался 1 запрос, получено {len(requests)}: {requests}"


# ===========================================================================
# 6. Симулятор
# ===========================================================================

class TestSimulator:
    def test_step_returns_gnss_and_encoder(self):
        sim = Simulator(seed=0)
        gnss, enc = sim.step(0)
        assert isinstance(gnss, GNSSData)
        assert isinstance(enc, EncoderData)

    def test_encoder_distances_positive(self):
        sim = Simulator(seed=0)
        for step in range(30):
            _, enc = sim.step(step)
            assert enc.left_wheel_dist >= 0.0
            assert enc.right_wheel_dist >= 0.0

    def test_gnss_normal_phase_close_to_true_position(self):
        """В нормальной фазе ГНСС должен быть рядом с истинным положением."""
        sim = Simulator(seed=42)
        for step in range(PHASE_NORMAL_END):
            gnss, _ = sim.step(step)
            true_x, true_y = sim.true_xy
            gx = (gnss.lon - ORIGIN_LON) * 111_320.0 * math.cos(math.radians(ORIGIN_LAT))
            gy = (gnss.lat - ORIGIN_LAT) * 111_320.0
            dist = math.hypot(gx - true_x, gy - true_y)
            # Шум ГНСС = 1.5 м (1σ), максимальное ожидаемое отклонение < 10 м
            assert dist < 15.0, f"шаг {step}: ГНСС далеко от истины ({dist:.1f} м)"

    def test_gnss_spoof_phase_far_from_true_position(self):
        """В фазе атаки ГНСС далёк от истинного положения."""
        sim = Simulator(seed=42)
        for step in range(PHASE_SPOOF_END):
            gnss, _ = sim.step(step)

        # На последнем шаге атаки
        true_x, true_y = sim.true_xy
        gx = (gnss.lon - ORIGIN_LON) * 111_320.0 * math.cos(math.radians(ORIGIN_LAT))
        gy = (gnss.lat - ORIGIN_LAT) * 111_320.0
        dist = math.hypot(gx - true_x, gy - true_y)
        assert dist > 20.0, f"ГНСС в фазе атаки должен быть далеко от истины, но dist={dist:.1f} м"

    def test_optical_delay(self):
        """Ответ оптики должен прийти ровно через OPTICAL_DELAY_STEPS шагов."""
        sim = Simulator(seed=0)
        sim.step(0)  # двигаем симулятор
        sim.request_optical(0)

        for step in range(1, OPTICAL_DELAY_STEPS):
            assert sim.get_optical_response(step) is None, (
                f"Оптика пришла слишком рано на шаге {step}"
            )

        result = sim.get_optical_response(OPTICAL_DELAY_STEPS)
        assert result is not None
        assert isinstance(result, OpticalData)

    def test_optical_queue_multiple_requests(self):
        """Симулятор корректно обрабатывает несколько запросов оптики."""
        sim = Simulator(seed=0)
        sim.step(0)
        sim.request_optical(0)
        sim.step(10)
        sim.request_optical(10)

        # Первый ответ на шаге OPTICAL_DELAY_STEPS
        r1 = sim.get_optical_response(OPTICAL_DELAY_STEPS)
        assert r1 is not None

        # Второй ответ на шаге 10 + OPTICAL_DELAY_STEPS
        r2 = sim.get_optical_response(10 + OPTICAL_DELAY_STEPS)
        assert r2 is not None

    def test_true_xy_starts_at_zero(self):
        sim = Simulator(seed=0)
        x, y = sim.true_xy
        assert x == pytest.approx(0.0)
        assert y == pytest.approx(0.0)

    def test_robot_moves_over_time(self):
        sim = Simulator(seed=42)
        sim.step(0)
        x1, y1 = sim.true_xy
        total_dist = math.hypot(x1, y1)
        assert total_dist > 0.0

    def test_gnss_timestamp_matches_step(self):
        sim = Simulator(seed=0)
        for step in range(5):
            gnss, _ = sim.step(step)
            assert gnss.timestamp == float(step)

    def test_encoder_timestamp_matches_step(self):
        sim = Simulator(seed=0)
        for step in range(5):
            _, enc = sim.step(step)
            assert enc.timestamp == float(step)

    def test_gnss_returns_close_to_true_after_attack_ends(self):
        """После окончания фазы атаки ГНСС снова рядом с истиной."""
        sim = Simulator(seed=42)
        for step in range(PHASE_SPOOF_END + 10):
            gnss, _ = sim.step(step)
        true_x, true_y = sim.true_xy
        gx = (gnss.lon - ORIGIN_LON) * 111_320.0 * math.cos(math.radians(ORIGIN_LAT))
        gy = (gnss.lat - ORIGIN_LAT) * 111_320.0
        dist = math.hypot(gx - true_x, gy - true_y)
        assert dist < 15.0, f"После атаки ГНСС должен снова быть рядом с истиной ({dist:.1f} м)"

    def test_optical_accuracy_field_matches_constant(self):
        """Поле accuracy в оптическом ответе совпадает с константой симулятора."""
        from src.simulator import OPTICAL_ACCURACY_M
        sim = Simulator(seed=0)
        sim.step(0)
        sim.request_optical(0)
        result = sim.get_optical_response(OPTICAL_DELAY_STEPS)
        assert result is not None
        assert result.accuracy == pytest.approx(OPTICAL_ACCURACY_M)

    def test_no_optical_before_request(self):
        """Без явного запроса оптики симулятор никогда не возвращает ответ."""
        sim = Simulator(seed=0)
        for step in range(200):
            sim.step(step)
            assert sim.get_optical_response(step) is None

    def test_different_seeds_produce_different_results(self):
        """Разные seed → разные траектории."""
        sim1 = Simulator(seed=1)
        sim2 = Simulator(seed=2)
        lats1 = [sim1.step(s)[0].lat for s in range(10)]
        lats2 = [sim2.step(s)[0].lat for s in range(10)]
        assert lats1 != lats2

    def test_deterministic_with_same_seed(self):
        """Один и тот же seed → идентичные результаты (запуск последовательный,
        т.к. Simulator использует глобальный random)."""
        sim1 = Simulator(seed=7)
        results1 = [sim1.step(step) for step in range(20)]

        sim2 = Simulator(seed=7)
        results2 = [sim2.step(step) for step in range(20)]

        for step, ((g1, e1), (g2, e2)) in enumerate(zip(results1, results2)):
            assert g1.lat == g2.lat, f"шаг {step}: lat расходится"
            assert g1.lon == g2.lon, f"шаг {step}: lon расходится"
            assert e1.left_wheel_dist == e2.left_wheel_dist, f"шаг {step}: encoder расходится"


# ===========================================================================
# 7. Сквозной интеграционный тест
# ===========================================================================

class TestEndToEnd:
    def test_full_simulation_detects_and_recovers(self):
        """
        Полный прогон 250 шагов.
        Ожидания:
          - До шага PHASE_NORMAL_END статус NORMAL
          - В середине атаки статус CONFIRMED
          - После коррекции оптикой — CORRECTED или снижение уверенности
        """
        from src.simulator import Simulator, ORIGIN_LAT, ORIGIN_LON, OPTICAL_DELAY_STEPS
        from src.filter import SpoofingFilter

        sim = Simulator(seed=42)
        flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)

        statuses = []
        STEPS = 250

        for step in range(STEPS + 1):
            optical = sim.get_optical_response(step)
            gnss, encoder = sim.step(step)
            output, request_optical = flt.process(step, gnss, encoder, optical)
            if request_optical:
                sim.request_optical(step)
            statuses.append((step, output.status, output.spoofing_confidence))

        # В начале — NORMAL
        early_statuses = [s for step, s, _ in statuses if step < 5]
        assert all(s == "NORMAL" for s in early_statuses), (
            f"Начальные шаги не NORMAL: {early_statuses}"
        )

        # В середине атаки — CONFIRMED или SUSPECTED
        mid_statuses = {s for step, s, _ in statuses if 60 < step < 120}
        assert "CONFIRMED" in mid_statuses or "SUSPECTED" in mid_statuses, (
            f"В середине атаки нет детекции: {mid_statuses}"
        )

        # После конца атаки уверенность должна снизиться
        post_attack = [(step, conf) for step, _, conf in statuses if step > PHASE_SPOOF_END + 50]
        if post_attack:
            final_conf = post_attack[-1][1]
            assert final_conf < SPOOF_CONFIRM_THRESHOLD, (
                f"Уверенность после атаки должна снизиться: {final_conf:.2f}"
            )

    def test_no_optical_requests_in_normal_simulation(self):
        """Если атаки нет — оптика не запрашивается."""
        from src.simulator import Simulator, ORIGIN_LAT, ORIGIN_LON, PHASE_NORMAL_END
        from src.filter import SpoofingFilter

        sim = Simulator(seed=42)
        flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)

        optical_requests = 0
        for step in range(PHASE_NORMAL_END - 1):
            optical = sim.get_optical_response(step)
            gnss, encoder = sim.step(step)
            _, req = flt.process(step, gnss, encoder, optical)
            if req:
                optical_requests += 1

        assert optical_requests == 0, (
            f"В нормальной фазе не должно быть запросов оптики, но их {optical_requests}"
        )

    def test_confidence_always_in_zero_one_bounds(self):
        """На протяжении всей симуляции confidence ∈ [0.0, 1.0]."""
        sim = Simulator(seed=42)
        flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)
        for step in range(250):
            optical = sim.get_optical_response(step)
            gnss, encoder = sim.step(step)
            output, req = flt.process(step, gnss, encoder, optical)
            if req:
                sim.request_optical(step)
            assert 0.0 <= output.spoofing_confidence <= 1.0, (
                f"Шаг {step}: confidence={output.spoofing_confidence} за пределами [0,1]"
            )

    def test_corrected_status_appears_after_optical_delay(self):
        """Статус CORRECTED появляется не раньше шага PHASE_NORMAL_END + OPTICAL_DELAY_STEPS."""
        sim = Simulator(seed=42)
        flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)
        earliest_corrected = None
        for step in range(250):
            optical = sim.get_optical_response(step)
            gnss, encoder = sim.step(step)
            output, req = flt.process(step, gnss, encoder, optical)
            if req:
                sim.request_optical(step)
            if output.status == "CORRECTED" and earliest_corrected is None:
                earliest_corrected = step
        expected_earliest = PHASE_NORMAL_END + OPTICAL_DELAY_STEPS
        assert earliest_corrected is not None, "Статус CORRECTED ни разу не появился"
        assert earliest_corrected >= expected_earliest, (
            f"CORRECTED появился слишком рано: шаг {earliest_corrected}, "
            f"ожидался >= {expected_earliest}"
        )

    def test_status_is_not_corrected_before_spoof_phase(self):
        """В нормальной фазе статус CORRECTED не появляется."""
        sim = Simulator(seed=42)
        flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)
        for step in range(PHASE_NORMAL_END):
            optical = sim.get_optical_response(step)
            gnss, encoder = sim.step(step)
            output, req = flt.process(step, gnss, encoder, optical)
            if req:
                sim.request_optical(step)
            assert output.status != "CORRECTED", (
                f"Шаг {step}: неожиданный статус CORRECTED до начала атаки"
            )

    def test_output_coordinates_are_finite(self):
        """На каждом шаге координаты должны быть конечными числами."""
        from src.simulator import Simulator, ORIGIN_LAT, ORIGIN_LON
        from src.filter import SpoofingFilter

        sim = Simulator(seed=42)
        flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)

        for step in range(250):
            optical = sim.get_optical_response(step)
            gnss, encoder = sim.step(step)
            output, req = flt.process(step, gnss, encoder, optical)
            if req:
                sim.request_optical(step)

            assert math.isfinite(output.corrected_lat), f"Шаг {step}: lat не конечен"
            assert math.isfinite(output.corrected_lon), f"Шаг {step}: lon не конечен"
            assert math.isfinite(output.spoofing_confidence), f"Шаг {step}: conf не конечен"
