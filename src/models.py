"""
Что это: структуры данных для всей системы.
Зачем: все компоненты (симулятор, фильтр, вывод) общаются через эти модели,
       чтобы не передавать голые числа и не путаться в порядке аргументов.
"""

from typing import List, Literal

from pydantic import BaseModel, Field


class GNSSData(BaseModel):
    """Одно измерение от ГНСС-приёмника."""

    timestamp: float  # номер шага симуляции
    lat: float        # широта, градусы WGS-84
    lon: float        # долгота, градусы WGS-84
    speed: float      # скорость м/с, как её сообщает приёмник


class EncoderData(BaseModel):
    """Данные энкодеров за один шаг (dt = 1 с)."""

    timestamp: float
    left_wheel_dist: float   # путь левого колеса за шаг, метры
    right_wheel_dist: float  # путь правого колеса за шаг, метры


class OpticalData(BaseModel):
    """
    Ответ оптической системы позиционирования.

    Система фотографирует истинное положение в момент запроса
    и возвращает результат через OPTICAL_DELAY_STEPS шагов.
    """

    timestamp: float   # шаг, на котором пришёл ответ
    lat: float         # истинная широта в момент запроса, градусы WGS-84
    lon: float         # истинная долгота в момент запроса, градусы WGS-84
    accuracy: float    # точность системы (1-сигма), метры


# Возможные состояния фильтра
SpoofingStatus = Literal["NORMAL", "SUSPECTED", "CONFIRMED", "CORRECTED"]


class SystemOutput(BaseModel):
    """То, что фильтр выдаёт наружу на каждом шаге."""

    timestamp: float
    corrected_lat: float          # скорректированная широта
    corrected_lon: float          # скорректированная долгота
    spoofing_confidence: float = Field(ge=0.0, le=1.0)  # 0 — всё чисто, 1 — точно атака
    status: SpoofingStatus


class FieldMeasurement(BaseModel):
    """
    Показания датчиков поля за один шаг.

    Магнитометр жёстко закреплён на корпусе, поэтому вектор дан
    в связанной системе координат робота: X — вперёд, Y — влево, Z — вниз.
    """

    timestamp: float
    mag_x: float            # магнитная индукция вдоль оси «вперёд», мкТл
    mag_y: float            # магнитная индукция вдоль оси «влево», мкТл
    mag_z: float            # вертикальная составляющая (вниз), мкТл
    em_50hz: float          # амплитуда переменного поля 50 Гц от кабелей, мкТл
    rf_rssi: List[float]    # уровни сигналов радиомаяков, дБм (по одному на маяк)


class FieldFix(BaseModel):
    """Результат привязки к карте поля (map matching)."""

    x: float                # восток, м от origin
    y: float                # север, м от origin
    score: float            # средняя нормированная невязка (≈1 — идеальное совпадение)
    coverage: float = Field(ge=0.0, le=1.0)  # доля точек окна, попавших в известную область карты
