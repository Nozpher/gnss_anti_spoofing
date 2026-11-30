"""
Что это: сценарий «робот изучает поле территории, а потом ездит по памяти».
Зачем: показывает, как карта магнитного и электромагнитного полей
       заменяет ГНСС, когда тот подменён.

Сценарий:
  1. ОБУЧЕНИЕ. ГНСС честный. Робот объезжает Г-образную площадку «змейкой»
     (полосы через 4 м), пишет поле в карту и запоминает три точки:
     БАЗА, СКЛАД, ЗАРЯДКА.
  2. АТАКА. Начинается спуфинг ГНСС. SpoofingFilter его обнаруживает,
     навигатор перестаёт верить ГНСС.
  3. НАВИГАЦИЯ ПО ПАМЯТИ. Робот получает задания «езжай на СКЛАД», «на БАЗУ»,
     «на ЗАРЯДКУ». Путь строится только по изведанной территории
     (в правый верхний угол площадки робот не заезжал — туда путь не ведёт),
     положение держится по одометрии и привязке к карте поля.

Для сравнения тот же маршрут проезжается без карты поля (только одометрия).

Запуск:  python -m src.field_demo
"""

import logging
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

from .field_map import FieldMap, measurement_features
from .field_model import default_environment
from .filter import SPOOF_CLEAR_THRESHOLD, SpoofingFilter
from .navigator import LEARNING, FieldNavigator
from .simulator import ORIGIN_LAT, ORIGIN_LON, Simulator

logger = logging.getLogger(__name__)

# Г-образная площадка: нижняя часть 48×12 м, верхняя левая 20×16 м.
# Метки — точки, которые робот запоминает, проезжая через них.
SURVEY_ROUTE: List[Tuple[float, float]] = [
    (48, 0), (48, 4), (8, 4), (0, 4), (0, 8), (48, 8), (48, 12), (44, 12), (0, 12),
    (0, 16), (20, 16), (20, 20), (0, 20), (0, 24), (20, 24), (20, 28), (0, 28),
    (0, 32), (16, 32), (20, 32),
]
SURVEY_MARKS: Dict[Tuple[float, float], str] = {
    (8, 4): "БАЗА",
    (44, 12): "СКЛАД",
    (16, 32): "ЗАРЯДКА",
}
MISSIONS: List[str] = ["СКЛАД", "БАЗА", "ЗАРЯДКА", "СКЛАД", "БАЗА"]

MAX_STEPS_PER_LEG: int = 400
SPOOF_DELAY_STEPS: int = 5   # через сколько шагов после обучения начинается атака


def run_scenario(
    seed: int = 42,
    env_seed: int = 7,
    use_field: bool = True,
    verbose: bool = False,
) -> dict:
    """
    Прогоняет весь сценарий и возвращает сводку:
      places      — {имя: (истинные x, y в момент запоминания)}
      legs        — [{name, steps, arrived, error_m, est_error_m}] по заданиям
      map         — FieldMap (для вывода)
      routes      — {имя: путевые точки}
      n_fixes     — сколько раз удалось привязаться к карте
      spoof_steps — сколько шагов фильтр сообщал не-NORMAL статус
    """
    env = default_environment(env_seed)
    never = 10 ** 9
    sim = Simulator(seed=seed, field_env=env, spoof_start=never, spoof_end=never)
    flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON,
                         realign_below=SPOOF_CLEAR_THRESHOLD)
    fmap = FieldMap(n_beacons=env.n_beacons)
    nav = FieldNavigator(fmap, ORIGIN_LAT, ORIGIN_LON, use_field=use_field)

    step = 0
    spoof_steps = 0

    def tick() -> None:
        """Один шаг замкнутого контура: управление → датчики → фильтр → навигатор."""
        nonlocal step, spoof_steps
        cmd_l, cmd_r = nav.control()
        optical = sim.get_optical_response(step)
        gnss, encoder = sim.drive(step, cmd_l, cmd_r)
        meas = sim.read_field(step)
        out, request_optical = flt.process(step, gnss, encoder, optical)
        if request_optical:
            sim.request_optical(step)
        if out.status != "NORMAL":
            spoof_steps += 1
        # Обучение проводится в контролируемых условиях (атаки заведомо нет):
        # ГНСС проверяет только gate навигатора. Исходный SpoofingFilter не уточняет
        # курс своего счисления и на «змейке» с разворотами даёт ложные тревоги.
        trusted = out.status == "NORMAL" or nav.mode == LEARNING
        nav.update(encoder, gnss, trusted, meas)
        step += 1

    # ---------------------------------------------------------------- обучение
    true_places: Dict[str, Tuple[float, float]] = {}
    nav.set_route(SURVEY_ROUTE)
    while not nav.arrived and step < 3000:
        tick()
        wp = nav.passed_waypoint
        if wp is not None and SURVEY_ROUTE[wp] in SURVEY_MARKS:
            name = SURVEY_MARKS[SURVEY_ROUTE[wp]]
            meas = sim.read_field(step)
            fmap.remember_place(name, nav.x, nav.y, measurement_features(meas))
            true_places[name] = sim.true_xy
            if verbose:
                logger.info("[step %4d] Запомнена точка %-8s  оценка (%.1f, %.1f)  "
                            "истина (%.1f, %.1f)", step, name, nav.x, nav.y, *sim.true_xy)
    learn_steps = step
    if verbose:
        logger.info("[step %4d] Обучение завершено: %d измерений, %d ячеек карты",
                    step, fmap.n_samples, fmap.n_cells)

    # ---------------------------------------------------------------- атака
    sim.spoof_start = step + SPOOF_DELAY_STEPS
    nav.start_navigation()
    if verbose:
        logger.info("[step %4d] Спуфинг ГНСС начнётся на шаге %d", step, sim.spoof_start)

    # ---------------------------------------------------------------- задания
    legs = []
    routes: Dict[str, List[Tuple[float, float]]] = {}
    for name in MISSIONS:
        route = nav.go_to(name)
        if route is None:
            legs.append({"name": name, "steps": 0, "arrived": False,
                         "error_m": math.inf, "est_error_m": math.inf})
            continue
        routes[name] = [nav.position] + route
        if verbose:
            logger.info("[step %4d] Задание: %s — путь из %d точек: %s", step, name, len(route),
                        " → ".join(f"({x:.0f},{y:.0f})" for x, y in route))
        start = step
        while not nav.arrived and step - start < MAX_STEPS_PER_LEG:
            tick()
        tx, ty = true_places[name]
        rx, ry = sim.true_xy
        gx, gy, _ = fmap.places[name]
        leg = {
            "name": name,
            "steps": step - start,
            "arrived": nav.arrived,
            "error_m": math.hypot(rx - tx, ry - ty),
            "est_error_m": math.hypot(nav.x - rx, nav.y - ry),
        }
        legs.append(leg)
        if verbose:
            logger.info("[step %4d] %s: прибыл=%s за %d шагов, промах %.2f м "
                        "(ошибка оценки положения %.2f м, привязок к полю: %d)",
                        step, name, "да" if leg["arrived"] else "нет", leg["steps"],
                        leg["error_m"], leg["est_error_m"], nav.n_fixes)

    return {
        "places": true_places,
        "legs": legs,
        "map": fmap,
        "routes": routes,
        "n_fixes": nav.n_fixes,
        "spoof_steps": spoof_steps,
        "learn_steps": learn_steps,
        "total_steps": step,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    # Пошаговый лог SpoofingFilter здесь слишком подробный — оставляем только события сценария
    logging.getLogger("src.filter").setLevel(logging.WARNING)
    seed = int(os.environ.get("SEED", "42"))

    print("=" * 72)
    print("Навигация по карте магнитного и электромагнитного полей")
    print("=" * 72)
    res = run_scenario(seed=seed, use_field=True, verbose=True)

    print()
    print("Карта полной индукции |B| (север сверху, 1 символ = 2 м).")
    print("'?' — неизвестная территория, Б/С/З — запомненные точки, o — маршрут на СКЛАД:")
    print(res["map"].render_ascii(path=res["routes"].get("СКЛАД")))

    print()
    print("Для сравнения — тот же сценарий без карты поля (только одометрия)...")
    base = run_scenario(seed=seed, use_field=False, verbose=False)

    print()
    print(f"{'Задание':<10}{'с картой поля, м':>20}{'только одометрия, м':>24}")
    for a, b in zip(res["legs"], base["legs"]):
        print(f"{a['name']:<10}{a['error_m']:>20.2f}{b['error_m']:>24.2f}")
    print(f"\nПривязок к карте поля: {res['n_fixes']},  шагов под атакой: {res['spoof_steps']}")


if __name__ == "__main__":
    main()
