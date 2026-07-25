"""Synthetic-but-realistic boundary conditions for the building simulation.

Provides three deterministic time-series generators used by both the baseline
and AI-driven runs (so the comparison is apples-to-apples):

* :class:`Weather`      - outdoor dry-bulb temperature + solar gains
* :class:`Occupancy`    - office occupancy schedule (people count)
* :class:`GridSignals`  - time-of-use tariff + marginal carbon intensity

Everything is a pure function of simulated time, so runs are reproducible.
"""

from __future__ import annotations

import math
from typing import Any, Dict

from ..schema import GridContext


class Weather:
    """Diurnal outdoor temperature and solar irradiance."""

    def __init__(self, cfg: Dict[str, Any]):
        loc = cfg["simulation"]["location"]
        self.summer = bool(loc.get("summer", False))
        # Daily mean and swing depend on the season selected in config.
        if self.summer:
            self.daily_mean_c = 26.0
            self.daily_swing_c = 7.0
            self.peak_solar_w_per_m2 = 780.0
        else:
            self.daily_mean_c = 8.0
            self.daily_swing_c = 6.5
            self.peak_solar_w_per_m2 = 430.0

    def outdoor_temp_c(self, hour_of_day: float, day: int) -> float:
        """Coldest ~5am, warmest ~3pm, plus a slow multi-day drift."""
        phase = (hour_of_day - 15.0) / 24.0 * 2.0 * math.pi
        drift = 1.5 * math.sin(day / 3.0)
        return self.daily_mean_c + self.daily_swing_c * math.cos(phase) + drift

    def solar_gain_w_per_m2(self, hour_of_day: float) -> float:
        """Bell-shaped daytime solar gain through glazing (0 at night)."""
        if hour_of_day < 6.0 or hour_of_day > 20.0:
            return 0.0
        x = (hour_of_day - 13.0) / 4.5
        return self.peak_solar_w_per_m2 * math.exp(-x * x)


class Occupancy:
    """Typical single-tenant office occupancy profile."""

    def __init__(self, cfg: Dict[str, Any]):
        area = cfg["building"]["floor_area_m2"]
        # ~1 person per 12 m2 at full occupancy.
        self.peak_people = max(1, int(area / 12.0))

    def people(self, hour_of_day: float, weekday: int) -> int:
        if weekday >= 5:                      # weekend: skeleton crew
            return 1 if 9.0 <= hour_of_day <= 13.0 else 0
        if hour_of_day < 7.0 or hour_of_day >= 19.0:
            return 0
        # Ramp up 7-9, plateau, lunch dip, ramp down 17-19.
        if hour_of_day < 9.0:
            frac = (hour_of_day - 7.0) / 2.0
        elif hour_of_day < 12.0:
            frac = 1.0
        elif hour_of_day < 13.0:
            frac = 0.55                       # lunch
        elif hour_of_day < 17.0:
            frac = 1.0
        else:
            frac = (19.0 - hour_of_day) / 2.0
        return max(0, int(round(self.peak_people * frac)))

    def next_arrival_in_minutes(self, hour_of_day: float, weekday: int) -> float:
        """Minutes until the next occupied period begins (for pre-conditioning)."""
        # Look ahead up to 12h in 15-min steps.
        for m in range(0, 12 * 60, 15):
            h = (hour_of_day + m / 60.0) % 24.0
            wd = weekday + int((hour_of_day + m / 60.0) // 24.0)
            if self.people(h, wd % 7) > 0:
                return float(m)
        return float("inf")


class GridSignals:
    """Time-of-use price + synthetic marginal carbon intensity."""

    def __init__(self, cfg: Dict[str, Any]):
        self.t = cfg["tariff"]
        self.c = cfg["carbon"]
        self.on_peak = set(self.t["on_peak_hours"])
        self.mid_peak = set(self.t["mid_peak_hours"])

    def context(self, hour_of_day: float) -> GridContext:
        hour = int(hour_of_day) % 24
        if hour in self.on_peak:
            price = self.t["on_peak_usd_per_kwh"]
            tier, is_peak = "on_peak", True
        elif hour in self.mid_peak:
            price = self.t["mid_peak_usd_per_kwh"]
            tier, is_peak = "mid_peak", False
        else:
            price = self.t["off_peak_usd_per_kwh"]
            tier, is_peak = "off_peak", False

        carbon = self._carbon(hour_of_day)
        return GridContext(
            carbon_intensity_gco2_per_kwh=round(carbon, 1),
            electricity_price_usd_per_kwh=price,
            tariff_tier=tier,
            is_peak_period=is_peak,
        )

    def _carbon(self, hour_of_day: float) -> float:
        """Low at midday (solar), high in the evening (fossil peakers)."""
        base = self.c["base_gco2_per_kwh"]
        evening = self.c["evening_peak_gco2_per_kwh"]
        trough = self.c["midday_solar_trough_gco2_per_kwh"]
        # Midday solar dip.
        solar_dip = (base - trough) * math.exp(-((hour_of_day - 13.0) / 3.0) ** 2)
        # Evening ramp (peaks ~7pm).
        evening_ramp = (evening - base) * math.exp(-((hour_of_day - 19.0) / 2.2) ** 2)
        return base - solar_dip + evening_ramp
