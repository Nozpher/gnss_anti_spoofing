"""
Тесты модели поля, карты поля, навигатора и сценария «обучение → навигация по памяти».

Запуск:
  pytest tests/test_field_navigation.py -v
"""

import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.field_map import (
    FieldMap,
    measurement_features,
    measurement_to_world,
)
from src.field_model import (
    EARTH_FIELD_TOTAL_UT,
    FieldEnvironment,
    MagneticDipole,
    PowerCable,
    RadioBeacon,
    default_environment,
    earth_field_vector,
)
from src.filter import SPOOF_CLEAR_THRESHOLD, SpoofingFilter
from src.models import EncoderData, FieldMeasurement, GNSSData
from src.navigator import LEARNING, NAVIGATING, FieldNavigator
from src.simulator import ORIGIN_LAT, ORIGIN_LON, Simulator, _xy_to_latlon


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def meas_at(env: FieldEnvironment, x: float, y: float, heading: float = 0.0,
            rng=None) -> FieldMeasurement:
    bx, by, bz, em, rssi = env.sense(x, y, heading, rng)
    return FieldMeasurement(timestamp=0.0, mag_x=bx, mag_y=by, mag_z=bz,
                            em_50hz=em, rf_rssi=rssi)


def surveyed_map(env: FieldEnvironment, x_max=48.0, y_max=32.0, spacing=4.0,
                 step=0.8, noise_seed=None) -> FieldMap:
    """Карта, снятая «змейкой» по точным координатам (без ошибок навигации)."""
    rng = random.Random(noise_seed) if noise_seed is not None else None
    fmap = FieldMap(env.n_beacons)
    y = 0.0
    while y <= y_max + 1e-9:
        x = 0.0
        while x <= x_max + 1e-9:
            heading = 0.3 * math.sin(x)  # курс не важен: карта хранит мировые оси
            m = meas_at(env, x, y, heading, rng)
            fmap.add_sample(x, y, measurement_to_world(m, heading))
            x += step
        y += spacing
    return fmap


def track_along(env, points, rng=None, offset=(0.0, 0.0)):
    """Окно привязки: истинные точки, сдвинутые на ошибку одометрии offset."""
    return [
        (x + offset[0], y + offset[1], measurement_features(meas_at(env, x, y, 0.0, rng)))
        for x, y in points
    ]


@pytest.fixture(scope="module")
def env():
    return default_environment(7)


@pytest.fixture(scope="module")
def fmap(env):
    return surveyed_map(env)


# ===========================================================================
# 1. Физическая модель поля
# ===========================================================================

class TestFieldModel:
    def test_earth_field_magnitude(self):
        be, bn, bz = earth_field_vector()
        assert math.sqrt(be * be + bn * bn + bz * bz) == pytest.approx(EARTH_FIELD_TOTAL_UT)

    def test_earth_field_points_north_and_down(self):
        be, bn, bz = earth_field_vector()
        assert bn > 0 and bz > 0 and bz > bn
        assert be > 0  # склонение восточное

    def test_dipole_decays_as_inverse_cube(self):
        d = MagneticDipole(x=0, y=0, depth=0.01, moment=(0.0, 0.0, 1000.0))
        b1 = math.hypot(*d.field_at(2.0, 0.0))
        b2 = math.hypot(*d.field_at(4.0, 0.0))
        assert b1 / b2 == pytest.approx(8.0, rel=0.01)

    def test_vertical_dipole_on_axis(self):
        # Над вертикальным диполем поле направлено вдоль момента и равно 2·k·m/r³
        d = MagneticDipole(x=0, y=0, depth=2.0, moment=(0.0, 0.0, 800.0))
        be, bn, bz = d.field_at(0.0, 0.0)
        assert be == pytest.approx(0.0, abs=1e-12)
        assert bn == pytest.approx(0.0, abs=1e-12)
        assert bz == pytest.approx(2 * 0.1 * 800.0 / 8.0)

    def test_cable_field_inverse_distance(self):
        c = PowerCable(x1=0, y1=0, x2=10, y2=0, current_a=100.0, depth=0.0001)
        assert c.amplitude_at(5, 1.0) / c.amplitude_at(5, 2.0) == pytest.approx(2.0, rel=1e-3)
        # μ0·I/(2π·r) при r = 1 м, I = 100 А → 20 мкТл
        assert c.amplitude_at(5, 1.0) == pytest.approx(20.0, rel=1e-3)

    def test_rssi_decreases_with_distance(self):
        b = RadioBeacon(x=0, y=0, tx_power_dbm=-40.0, path_loss_exp=2.0)
        assert b.rssi_at(1, 0) == pytest.approx(-40.0)
        assert b.rssi_at(10, 0) == pytest.approx(-60.0)

    def test_default_environment_deterministic(self):
        a = default_environment(3).magnetic_at(10, 10)
        b = default_environment(3).magnetic_at(10, 10)
        c = default_environment(4).magnetic_at(10, 10)
        assert a == b and a != c

    def test_default_environment_does_not_touch_global_random(self):
        random.seed(123)
        expected = random.random()
        random.seed(123)
        default_environment(9)
        assert random.random() == expected

    def test_field_varies_across_site(self, env):
        values = [math.hypot(*env.magnetic_at(x, y)) for x in range(0, 50, 5) for y in range(0, 33, 4)]
        assert max(values) - min(values) > 5.0

    def test_body_frame_rotation_preserves_invariants(self, env):
        a = env.sense(12, 7, 0.0)
        b = env.sense(12, 7, 1.3)
        assert math.hypot(a[0], a[1]) == pytest.approx(math.hypot(b[0], b[1]))
        assert a[2] == pytest.approx(b[2])

    def test_body_frame_north_heading(self, env):
        # Курс на север: ось «вперёд» смотрит на север, ось «влево» — на запад
        be, bn, _ = env.magnetic_at(5, 5)
        bx, by, *_ = env.sense(5, 5, math.pi / 2)
        assert bx == pytest.approx(bn)
        assert by == pytest.approx(-be)

    def test_measurement_to_world_inverts_sensor_rotation(self, env):
        be, bn, bz = env.magnetic_at(20, 3)
        m = meas_at(env, 20, 3, heading=2.1)
        w = measurement_to_world(m, 2.1)
        assert w[0] == pytest.approx(be) and w[1] == pytest.approx(bn) and w[2] == pytest.approx(bz)


# ===========================================================================
# 2. Карта поля
# ===========================================================================

class TestFieldMap:
    def test_empty_map_unknown(self, env):
        m = FieldMap(env.n_beacons)
        assert m.features_at(0, 0) is None
        assert m.plan_route((0, 0), (1, 1)) is None

    def test_wrong_channel_count_rejected(self):
        with pytest.raises(ValueError):
            FieldMap(3).add_sample(0, 0, [1.0, 2.0])

    def test_map_reproduces_field_on_survey_lines(self, env, fmap):
        expected = measurement_features(meas_at(env, 20.0, 8.0))
        got = fmap.features_at(20.0, 8.0)
        assert got is not None
        assert got[0] == pytest.approx(expected[0], abs=1.5)
        assert got[1] == pytest.approx(expected[1], abs=1.5)
        assert got[3] == pytest.approx(expected[3], abs=2.0)

    def test_map_interpolates_between_lines(self, fmap):
        assert fmap.is_known(20.0, 10.0)  # посередине между полосами y=8 и y=12

    def test_far_point_unknown(self, fmap):
        assert not fmap.is_known(100.0, 100.0)
        assert not fmap.is_known(24.0, 45.0)

    def test_raster_rebuilt_after_new_samples(self, env):
        m = FieldMap(env.n_beacons)
        m.add_sample(0, 0, measurement_to_world(meas_at(env, 0, 0), 0.0))
        assert not m.is_known(30, 30)
        for x in range(28, 33):
            m.add_sample(x, 30, measurement_to_world(meas_at(env, x, 30), 0.0))
        assert m.is_known(30, 30)

    def test_remember_place(self, env):
        m = FieldMap(env.n_beacons)
        m.remember_place("БАЗА", 1.0, 2.0, [1, 2, 3])
        assert m.places["БАЗА"] == (1.0, 2.0, [1, 2, 3])

    def test_compass_heading_matches_truth(self, env, fmap):
        for true_heading in (-2.5, -0.4, 0.0, 1.2, 3.0):
            m = meas_at(env, 30.0, 12.0, true_heading)
            est = fmap.compass_heading(30.0, 12.0, m.mag_x, m.mag_y)
            err = math.atan2(math.sin(est - true_heading), math.cos(est - true_heading))
            assert abs(err) < math.radians(3)

    def test_compass_unknown_outside_map(self, env, fmap):
        m = meas_at(env, 0, 0)
        assert fmap.compass_heading(200, 200, m.mag_x, m.mag_y) is None

    def test_ascii_render_has_unknown_and_places(self, env, fmap):
        fmap.remember_place("СКЛАД", 44.0, 12.0, [])
        text = fmap.render_ascii(robot=(10, 4))
        assert "?" in text and "С" in text and "R" in text


# ===========================================================================
# 3. Привязка к карте
# ===========================================================================

class TestLocalization:
    # Отрезок пути по диагонали — поле вдоль него заметно меняется
    PATH = [(10 + 0.8 * i, 6 + 0.4 * i) for i in range(25)]

    def test_recovers_odometry_offset(self, env, fmap):
        rng = random.Random(1)
        track = track_along(env, self.PATH, rng, offset=(4.0, -3.0))
        fix = fmap.localize(track, search_radius=10.0)
        assert fix is not None
        tx, ty = self.PATH[-1]
        assert math.hypot(fix.x - tx, fix.y - ty) < 1.0
        assert fix.coverage >= 0.8

    def test_zero_offset_stays_put(self, env, fmap):
        track = track_along(env, self.PATH, random.Random(2))
        fix = fmap.localize(track, search_radius=6.0)
        assert fix is not None
        assert math.hypot(fix.x - self.PATH[-1][0], fix.y - self.PATH[-1][1]) < 1.0

    def test_global_localization_without_prior(self, env, fmap):
        track = track_along(env, self.PATH, random.Random(3), offset=(-25.0, 17.0))
        fix = fmap.localize(track, search_radius=None)
        assert fix is not None
        assert math.hypot(fix.x - self.PATH[-1][0], fix.y - self.PATH[-1][1]) < 1.5

    def test_track_outside_map_rejected(self, env, fmap):
        far = [(200 + x, 200 + y) for x, y in self.PATH]
        track = [(x, y, measurement_features(meas_at(env, x, y))) for x, y in far]
        assert fmap.localize(track, search_radius=5.0) is None

    def test_wrong_field_rejected(self, env, fmap):
        # Показания из совсем другой среды не должны «привязаться» куда попало
        other = default_environment(999)
        track = [(x, y, measurement_features(meas_at(other, x, y))) for x, y in self.PATH]
        assert fmap.localize(track, search_radius=10.0) is None

    def test_empty_track(self, fmap):
        assert fmap.localize([], search_radius=5.0) is None


# ===========================================================================
# 4. Планирование маршрута
# ===========================================================================

class TestRoutePlanning:
    @pytest.fixture(scope="class")
    @staticmethod
    def l_map(env):
        """Г-образная изведанная территория: низ 48×12, верх-лево 20×(16..32)."""
        m = FieldMap(env.n_beacons)
        for y in (0, 4, 8, 12):
            for i in range(61):
                x = i * 0.8
                m.add_sample(x, y, measurement_to_world(meas_at(env, x, y), 0.0))
        for y in (16, 20, 24, 28, 32):
            for i in range(26):
                x = i * 0.8
                m.add_sample(x, y, measurement_to_world(meas_at(env, x, y), 0.0))
        return m

    def test_route_ends_at_goal(self, l_map):
        route = l_map.plan_route((16, 30), (44, 6))
        assert route is not None
        assert route[-1] == (44, 6)

    def test_route_stays_on_known_territory(self, l_map):
        route = l_map.plan_route((16, 30), (44, 6))
        pts = [(16, 30)] + route
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            for k in range(21):
                x, y = ax + (bx - ax) * k / 20, ay + (by - ay) * k / 20
                assert l_map.is_known(x, y), f"точка ({x:.1f}, {y:.1f}) вне изведанной территории"

    def test_route_goes_around_unknown_corner(self, l_map):
        # Прямая (16,30)→(44,6) проходит через неизведанный угол — путь должен быть длиннее
        route = l_map.plan_route((16, 30), (44, 6))
        pts = [(16, 30)] + route
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
        assert length > math.hypot(28, 24) + 3.0

    def test_no_route_to_unknown_area(self, l_map):
        assert l_map.plan_route((5, 5), (150, 150)) is None

    def test_straight_route_simplified(self, l_map):
        route = l_map.plan_route((5, 6), (40, 6))
        assert route is not None and len(route) <= 3


# ===========================================================================
# 5. Симулятор: новые возможности и совместимость
# ===========================================================================

class TestSimulatorFieldExtensions:
    def test_read_field_requires_environment(self):
        with pytest.raises(RuntimeError):
            Simulator(seed=1).read_field(0)

    def test_read_field_returns_all_beacons(self, env):
        sim = Simulator(seed=1, field_env=env)
        m = sim.read_field(0)
        assert len(m.rf_rssi) == env.n_beacons
        assert m.em_50hz >= 0

    def test_drive_straight(self):
        sim = Simulator(seed=1)
        sim.drive(0, 1.0, 1.0)
        assert sim.true_xy == pytest.approx((1.0, 0.0))

    def test_drive_turn_left(self):
        sim = Simulator(seed=1)
        sim.drive(0, 0.7, 0.9)
        assert sim.true_heading == pytest.approx((0.9 - 0.7) / 0.5)
        assert sim.true_xy[1] > 0

    def test_custom_spoof_window(self):
        sim = Simulator(seed=1, spoof_start=2, spoof_end=4)
        gnss = [sim.drive(i, 0.8, 0.8)[0] for i in range(6)]
        dist = []
        for i, g in enumerate(gnss):
            tx, ty = 0.8 * (i + 1), 0.0
            lat, lon = _xy_to_latlon(tx, ty)
            dist.append(math.hypot((g.lat - lat) * 111_320, (g.lon - lon) * 62_700))
        assert dist[2] > 30 and dist[3] > 30
        assert dist[0] < 10 and dist[5] < 10

    def test_default_spoof_window_unchanged(self):
        from src.simulator import PHASE_NORMAL_END, PHASE_SPOOF_END
        sim = Simulator(seed=1)
        assert (sim.spoof_start, sim.spoof_end) == (PHASE_NORMAL_END, PHASE_SPOOF_END)


# ===========================================================================
# 6. Фильтр: опция realign_below
# ===========================================================================

class TestFilterRealign:
    def _gnss(self, x, y, ts=0.0):
        lat, lon = _xy_to_latlon(x, y)
        return GNSSData(timestamp=ts, lat=lat, lon=lon, speed=0.8)

    def _enc(self):
        return EncoderData(timestamp=0, left_wheel_dist=0.8, right_wheel_dist=0.8)

    def test_default_behaviour_preserved(self):
        flt = SpoofingFilter(ORIGIN_LAT, ORIGIN_LON)
        flt.process(0, self._gnss(10.0, 0.0), self._enc())     # выброс → confidence 0.15
        assert flt._confidence > 0
        flt.process(1, self._gnss(3.0, 0.0), self._enc())
        assert flt._x == pytest.approx(1.6)  # при confidence > 0 DR не выравнивается

    def test_realign_below_threshold(self):
        flt = SpoofingFilter(ORIGIN_LAT, ORIGIN_LON, realign_below=SPOOF_CLEAR_THRESHOLD)
        flt.process(0, self._gnss(10.0, 0.0), self._enc())
        flt.process(1, self._gnss(3.0, 0.0), self._enc())
        assert flt._x == pytest.approx(3.0, abs=1e-6)


# ===========================================================================
# 7. Навигатор
# ===========================================================================

class TestNavigator:
    def test_initial_mode_is_learning(self, env):
        nav = FieldNavigator(FieldMap(env.n_beacons), ORIGIN_LAT, ORIGIN_LON)
        assert nav.mode == LEARNING
        nav.start_navigation()
        assert nav.mode == NAVIGATING

    def test_learning_writes_map_only_with_trusted_gnss(self, env):
        fmap = FieldMap(env.n_beacons)
        nav = FieldNavigator(fmap, ORIGIN_LAT, ORIGIN_LON)
        sim = Simulator(seed=5, field_env=env, spoof_start=10**9, spoof_end=10**9)
        for i in range(10):
            gnss, enc = sim.drive(i, 0.8, 0.8)
            nav.update(enc, gnss, gnss_trusted=False, meas=sim.read_field(i))
        assert fmap.n_samples == 0
        for i in range(10, 20):
            gnss, enc = sim.drive(i, 0.8, 0.8)
            nav.update(enc, gnss, gnss_trusted=True, meas=sim.read_field(i))
        assert fmap.n_samples > 0

    def test_gnss_jump_is_gated(self, env):
        nav = FieldNavigator(FieldMap(env.n_beacons), ORIGIN_LAT, ORIGIN_LON)
        enc = EncoderData(timestamp=0, left_wheel_dist=0.8, right_wheel_dist=0.8)
        lat, lon = _xy_to_latlon(70.0, 60.0)
        nav.update(enc, GNSSData(timestamp=0, lat=lat, lon=lon, speed=0), True, None)
        assert not nav.gnss_used
        assert nav.position == pytest.approx((0.8, 0.0))

    def test_gate_lockout_reinitializes(self, env):
        nav = FieldNavigator(FieldMap(env.n_beacons), ORIGIN_LAT, ORIGIN_LON)
        enc = EncoderData(timestamp=0, left_wheel_dist=0.0, right_wheel_dist=0.0)
        lat, lon = _xy_to_latlon(20.0, 0.0)
        for _ in range(10):
            nav.update(enc, GNSSData(timestamp=0, lat=lat, lon=lon, speed=0), True, None)
        assert nav.position == pytest.approx((20.0, 0.0), abs=1e-6)

    def test_control_reaches_waypoint(self):
        nav = FieldNavigator(FieldMap(0), ORIGIN_LAT, ORIGIN_LON)
        sim = Simulator(seed=2)
        nav.set_route([(5.0, 5.0)])
        for i in range(60):
            if nav.arrived:
                break
            gnss, enc = sim.drive(i, *nav.control())
            nav.update(enc, None, False, None)
        assert nav.arrived
        assert math.hypot(sim.true_xy[0] - 5, sim.true_xy[1] - 5) < 1.0

    def test_control_stops_when_arrived(self):
        nav = FieldNavigator(FieldMap(0), ORIGIN_LAT, ORIGIN_LON)
        nav.set_route([])
        assert nav.control() == (0.0, 0.0)

    def test_go_to_unknown_place_raises(self, env):
        nav = FieldNavigator(FieldMap(env.n_beacons), ORIGIN_LAT, ORIGIN_LON)
        with pytest.raises(KeyError):
            nav.go_to("НЕТ ТАКОЙ")


# ===========================================================================
# 8. Сквозной сценарий
# ===========================================================================

class TestScenario:
    @pytest.fixture(scope="class")
    @staticmethod
    def results():
        from src.field_demo import run_scenario
        return run_scenario(seed=7, use_field=True), run_scenario(seed=7, use_field=False)

    def test_all_places_remembered(self, results):
        field, _ = results
        assert set(field["places"]) == {"БАЗА", "СКЛАД", "ЗАРЯДКА"}

    def test_spoofing_detected_during_navigation(self, results):
        field, _ = results
        assert field["spoof_steps"] > 50

    def test_all_missions_completed(self, results):
        field, _ = results
        assert all(leg["arrived"] for leg in field["legs"])

    def test_field_navigation_is_accurate(self, results):
        field, _ = results
        assert max(leg["error_m"] for leg in field["legs"]) < 3.0
        assert field["n_fixes"] > 5

    def test_field_beats_odometry(self, results):
        field, dr = results
        mean_field = sum(l["error_m"] for l in field["legs"]) / len(field["legs"])
        mean_dr = sum(l["error_m"] for l in dr["legs"]) / len(dr["legs"])
        assert mean_field < mean_dr

    def test_route_to_warehouse_avoids_unexplored_corner(self, results):
        field, _ = results
        route = field["routes"]["СКЛАД"]
        fmap = field["map"]
        for (ax, ay), (bx, by) in zip(route, route[1:]):
            for k in range(11):
                assert fmap.is_known(ax + (bx - ax) * k / 10, ay + (by - ay) * k / 10)
