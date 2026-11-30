"""
Что это: модель магнитного и электромагнитного полей в зоне работы робота.
Зачем: заменяет реальную среду в симуляции. Симулятор спрашивает у модели
       «какое поле в точке (x, y)», добавляет шум датчика и отдаёт показания роботу.
       Сам робот модель не видит — он строит по показаниям собственную карту.

Из чего складывается поле:
  1. Геомагнитное поле Земли — почти однородный вектор (для Москвы ≈ 52 мкТл,
     наклонение ≈ 72°, склонение ≈ 11° на восток).
  2. Магнитные аномалии — подземные трубы, арматура, люки, машины.
     Каждая моделируется точечным магнитным диполем:
         B = μ0/4π · (3(m·r̂)r̂ − m) / r³
  3. Переменное поле 50 Гц от силового кабеля (закон Био–Савара для прямого провода):
         |B| = μ0·I / (2π·r)
  4. Радиомаяки (Wi-Fi/LoRa и т.п.) — уровень сигнала по логарифмической модели
     затухания плюс пространственно-коррелированное «затенение» от зданий:
         RSSI = P0 − 10·n·lg(d/1 м) + shadow(x, y)

Системы координат: X — восток, Y — север (как в simulator.py), Z — вниз.
Все индукции — в микротеслах (мкТл), уровни радиосигналов — в дБм.
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# μ0 / 4π в единицах «мкТл·м³ / (А·м²)»: 1e-7 Тл·м/А = 0.1 мкТл·м/А
_MU0_4PI_UT: float = 0.1

# Геомагнитное поле в районе Москвы (модель IGRF, округлённо)
EARTH_FIELD_TOTAL_UT: float    = 52.0
EARTH_INCLINATION_DEG: float   = 72.0   # наклонение (угол вниз от горизонта)
EARTH_DECLINATION_DEG: float   = 11.0   # склонение (к востоку от истинного севера)

# Шумы датчиков
MAG_NOISE_UT: float  = 0.3   # шум магнитометра, мкТл (1-сигма)
EM_NOISE_UT: float   = 0.05  # шум датчика поля 50 Гц, мкТл
RSSI_NOISE_DB: float = 2.0   # быстрые замирания радиосигнала, дБ


def earth_field_vector() -> Tuple[float, float, float]:
    """Геомагнитное поле (восток, север, вниз) в мкТл."""
    inc = math.radians(EARTH_INCLINATION_DEG)
    dec = math.radians(EARTH_DECLINATION_DEG)
    horizontal = EARTH_FIELD_TOTAL_UT * math.cos(inc)
    return (
        horizontal * math.sin(dec),            # восточная составляющая
        horizontal * math.cos(dec),            # северная составляющая
        EARTH_FIELD_TOTAL_UT * math.sin(inc),  # вертикальная (вниз)
    )


@dataclass
class MagneticDipole:
    """Точечный магнитный диполь, закопанный на глубине depth."""

    x: float
    y: float
    depth: float                          # глубина под поверхностью, м (> 0)
    moment: Tuple[float, float, float]    # магнитный момент (восток, север, вниз), А·м²

    def field_at(self, x: float, y: float) -> Tuple[float, float, float]:
        # Вектор от диполя к датчику; датчик на поверхности, диполь ниже → rz < 0 (вверх)
        rx, ry, rz = x - self.x, y - self.y, -self.depth
        r2 = rx * rx + ry * ry + rz * rz
        r = math.sqrt(r2)
        ux, uy, uz = rx / r, ry / r, rz / r
        mx, my, mz = self.moment
        m_dot_u = mx * ux + my * uy + mz * uz
        k = _MU0_4PI_UT / (r2 * r)
        return (
            k * (3.0 * m_dot_u * ux - mx),
            k * (3.0 * m_dot_u * uy - my),
            k * (3.0 * m_dot_u * uz - mz),
        )


@dataclass
class PowerCable:
    """Прямой подземный кабель переменного тока 50 Гц между двумя точками."""

    x1: float
    y1: float
    x2: float
    y2: float
    current_a: float      # действующий ток, А
    depth: float = 0.8    # глубина прокладки, м

    def amplitude_at(self, x: float, y: float) -> float:
        """Амплитуда переменной индукции, мкТл (провод считаем бесконечным)."""
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        length = math.hypot(dx, dy)
        # Расстояние по горизонтали от точки до прямой кабеля
        d_h = abs(dy * (x - self.x1) - dx * (y - self.y1)) / length
        r = math.hypot(d_h, self.depth)
        # μ0·I/(2π·r) = 2·(μ0/4π)·I/r
        return 2.0 * _MU0_4PI_UT * self.current_a / r


@dataclass
class RadioBeacon:
    """Радиомаяк с логарифмической моделью затухания и детерминированным затенением."""

    x: float
    y: float
    tx_power_dbm: float = -40.0   # уровень на расстоянии 1 м
    path_loss_exp: float = 2.5    # показатель затухания (2 — свободное пространство)
    # Затенение: сумма синусоид (амплитуда дБ, kx, ky, фаза) — гладкое по пространству
    shadow_terms: List[Tuple[float, float, float, float]] = field(default_factory=list)

    def rssi_at(self, x: float, y: float) -> float:
        d = max(1.0, math.hypot(x - self.x, y - self.y))
        level = self.tx_power_dbm - 10.0 * self.path_loss_exp * math.log10(d)
        for amp, kx, ky, phase in self.shadow_terms:
            level += amp * math.sin(kx * x + ky * y + phase)
        return level


class FieldEnvironment:
    """
    Полная модель полей на территории.

    Используется только симулятором (это «истина»), робот работает с картой FieldMap.
    """

    def __init__(
        self,
        dipoles: List[MagneticDipole],
        cables: List[PowerCable],
        beacons: List[RadioBeacon],
    ) -> None:
        self.dipoles = dipoles
        self.cables = cables
        self.beacons = beacons
        self._earth = earth_field_vector()

    @property
    def n_beacons(self) -> int:
        return len(self.beacons)

    def magnetic_at(self, x: float, y: float) -> Tuple[float, float, float]:
        """Суммарный постоянный магнитный вектор (восток, север, вниз), мкТл."""
        be, bn, bz = self._earth
        for d in self.dipoles:
            de, dn, dz = d.field_at(x, y)
            be += de
            bn += dn
            bz += dz
        return be, bn, bz

    def em_50hz_at(self, x: float, y: float) -> float:
        """Амплитуда поля 50 Гц от всех кабелей, мкТл (фазы считаем одинаковыми)."""
        return sum(c.amplitude_at(x, y) for c in self.cables)

    def rssi_at(self, x: float, y: float) -> List[float]:
        """Уровни всех радиомаяков в точке, дБм."""
        return [b.rssi_at(x, y) for b in self.beacons]

    def sense(
        self,
        x: float,
        y: float,
        heading: float,
        rng: Optional[random.Random] = None,
    ) -> Tuple[float, float, float, float, List[float]]:
        """
        Показания датчиков робота в точке (x, y) при курсе heading (рад, 0 = восток).

        Магнитный вектор поворачивается в связанную систему (вперёд, влево, вниз).
        Если передан rng — добавляется шум датчиков.
        """
        be, bn, bz = self.magnetic_at(x, y)
        c, s = math.cos(heading), math.sin(heading)
        bx_body = be * c + bn * s      # проекция на ось «вперёд»
        by_body = -be * s + bn * c     # проекция на ось «влево»
        em = self.em_50hz_at(x, y)
        rssi = self.rssi_at(x, y)

        if rng is not None:
            bx_body += rng.gauss(0.0, MAG_NOISE_UT)
            by_body += rng.gauss(0.0, MAG_NOISE_UT)
            bz += rng.gauss(0.0, MAG_NOISE_UT)
            em = max(0.0, em + rng.gauss(0.0, EM_NOISE_UT))
            rssi = [r + rng.gauss(0.0, RSSI_NOISE_DB) for r in rssi]

        return bx_body, by_body, bz, em, rssi


def default_environment(seed: int = 7) -> FieldEnvironment:
    """
    Типовая площадка ~50×35 м: несколько подземных коммуникаций и металлоконструкций,
    силовой кабель вдоль южной границы и три радиомаяка по углам.
    Генерация детерминирована по seed и не трогает глобальный random.
    """
    rng = random.Random(seed)

    dipoles: List[MagneticDipole] = []
    for _ in range(14):
        # Моменты 1500–8000 А·м² на глубине 3–6 м дают аномалии в единицы–десяток мкТл
        # шириной 3–6 м. Важно: шаг полос съёмки (4 м) не должен превышать глубину
        # источников, иначе узкие аномалии проваливаются между полосами.
        strength = rng.uniform(1500.0, 8000.0)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        tilt = rng.uniform(-1.2, 1.2)
        dipoles.append(MagneticDipole(
            x=rng.uniform(-4.0, 52.0),
            y=rng.uniform(-4.0, 36.0),
            depth=rng.uniform(3.0, 6.0),
            moment=(
                strength * math.cos(tilt) * math.cos(theta),
                strength * math.cos(tilt) * math.sin(theta),
                strength * math.sin(tilt),
            ),
        ))

    cables = [PowerCable(x1=-20.0, y1=-3.0, x2=80.0, y2=6.0, current_a=60.0)]

    def shadow() -> List[Tuple[float, float, float, float]]:
        terms = []
        for _ in range(3):
            wavelength = rng.uniform(12.0, 30.0)
            direction = rng.uniform(0.0, 2.0 * math.pi)
            k = 2.0 * math.pi / wavelength
            terms.append((rng.uniform(1.5, 3.5), k * math.cos(direction),
                          k * math.sin(direction), rng.uniform(0.0, 2.0 * math.pi)))
        return terms

    beacons = [
        RadioBeacon(x=-6.0, y=-6.0, shadow_terms=shadow()),
        RadioBeacon(x=55.0, y=2.0, shadow_terms=shadow()),
        RadioBeacon(x=10.0, y=40.0, shadow_terms=shadow()),
    ]

    return FieldEnvironment(dipoles=dipoles, cables=cables, beacons=beacons)
