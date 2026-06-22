"""
Что это: точка входа — запускает симуляцию и печатает результаты.
Зачем: связывает симулятор и фильтр в единый цикл,
       выводит в консоль статус на каждом шаге и лог всех событий.

Переменные окружения:
  STEPS — общее количество шагов симуляции (по умолчанию 210)
"""

import logging
import os
import sys
from typing import Optional

from .filter import SpoofingFilter
from .models import SystemOutput
from .simulator import (
    OPTICAL_DELAY_STEPS,
    ORIGIN_LAT,
    ORIGIN_LON,
    PHASE_NORMAL_END,
    PHASE_SPOOF_END,
    Simulator,
)

# Корректная печать русских символов в терминале Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Количество шагов симуляции (можно переопределить через STEPS=300 docker run ...)
SIMULATION_STEPS: int = int(os.environ.get("STEPS", "210"))

# Статусная строка печатается каждые N шагов (и всегда при смене статуса)
PRINT_EVERY: int = 5

# Отображаемые метки статусов
STATUS_TAG: dict = {
    "NORMAL":    "[НОРМА    ]",
    "SUSPECTED": "[ПОДОЗРЕНИЕ]",
    "CONFIRMED": "[СПУФИНГ  ]",
    "CORRECTED": "[КОРРЕКЦИЯ]",
}


def _phase_label(step: int) -> str:
    """Текстовая метка текущей фазы симуляции для строки вывода."""
    if step < PHASE_NORMAL_END:
        return "норм."
    if step < PHASE_SPOOF_END:
        return "атака"
    return "пост."


def _status_line(step: int, out: SystemOutput) -> str:
    """Форматирует одну строку вывода с положением и состоянием фильтра."""
    tag = STATUS_TAG.get(out.status, out.status)
    return (
        f"  шаг={step:4d}  t={step:4d}с  фаза={_phase_label(step)}  "
        f"{tag}  conf={out.spoofing_confidence:.2f}  "
        f"lat={out.corrected_lat:.7f}  lon={out.corrected_lon:.7f}"
    )


def main() -> None:
    """
    Главный цикл симуляции.

    На каждом шаге:
      1. Забираем оптический ответ, если он готов.
      2. Двигаем симулятор — получаем ГНСС и энкодеры.
      3. Прогоняем через фильтр — получаем скорректированное положение.
      4. Если фильтр запросил оптику — регистрируем запрос в симуляторе.
      5. Печатаем строку статуса при смене состояния или раз в PRINT_EVERY шагов.
    """
    logger.info("=" * 70)
    logger.info("GNSS Anti-Spoofing Simulation  (дискретное время, мгновенный прогон)")
    logger.info("  Начало        : lat=%.4f  lon=%.4f", ORIGIN_LAT, ORIGIN_LON)
    logger.info("  Шагов         : %d  (1 шаг = 1 с)", SIMULATION_STEPS)
    logger.info(
        "  Спуфинг       : шаги %d-%d  (%d с)",
        PHASE_NORMAL_END, PHASE_SPOOF_END - 1,
        PHASE_SPOOF_END - PHASE_NORMAL_END,
    )
    logger.info("  Задержка опт. : %d шагов", OPTICAL_DELAY_STEPS)
    logger.info("=" * 70)

    sim = Simulator(seed=42)
    flt = SpoofingFilter(origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)

    prev_status: Optional[str] = None

    for step in range(SIMULATION_STEPS + 1):

        # 1. Сначала забираем оптику — до step(), чтобы временны́е метки не съехали
        optical = sim.get_optical_response(step)

        # 2. Получаем показания датчиков за этот шаг
        gnss, encoder = sim.step(step)

        # 3. Фильтр обрабатывает шаг и возвращает скорректированное положение
        output, request_optical = flt.process(step, gnss, encoder, optical)

        # 4. Регистрируем запрос оптики в симуляторе (фильтр уже залогировал его)
        if request_optical:
            sim.request_optical(step)

        # 5. Печатаем строку при смене статуса или по расписанию
        status_changed = output.status != prev_status
        if status_changed or step % PRINT_EVERY == 0:
            print(_status_line(step, output))
            prev_status = output.status

    logger.info("=" * 70)
    logger.info("Симуляция завершена  (итого %d шагов)", SIMULATION_STEPS)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
