"""Physics-based building thermal engine (2R2C lumped network).

This is the always-available fallback for EnergyPlus. It reproduces the
observable behaviour a real EnergyPlus ``IdealLoadsAirSystem`` run would
stream - zone air temperature, thermal-mass temperature, HVAC electrical
draw, CO2 and Fanger PMV - so the closed-loop pipeline can be demonstrated on
any machine without an EnergyPlus install.

Thermal network::

        T_out ──[R_env]── T_air ──[R_mass]── T_mass
                            │
                    Q_hvac + Q_int + Q_solar

Integrated with a small explicit Euler sub-step for numerical stability.
"""

from __future__ import annotations

from typing import Any, Dict

from ..schema import ControlAction, GridContext, SensorSnapshot
from .environment import GridSignals, Occupancy, Weather
from .pmv import pmv_ppd


class PhysicsBuildingEngine:
    """A single-zone building modelled as a 2-capacitance RC network."""

    name = "physics"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        b = cfg["building"]
        s = cfg["simulation"]

        self.area = float(b["floor_area_m2"])
        self.c_air = float(b["c_air_j_per_k"])
        self.c_mass = float(b["c_mass_j_per_k"])
        self.r_env = float(b["r_envelope_k_per_w"])
        self.r_mass = float(b["r_mass_k_per_w"])
        self.hvac_cap_w = float(b["hvac_capacity_kw"]) * 1000.0
        self.cop_h = float(b["cop_heating"])
        self.cop_c = float(b["cop_cooling"])
        self.gain_per_person = float(b["internal_gain_per_person_w"])
        # Split installed lighting+plug density into controllable (lighting)
        # and fixed (plug/equipment) halves.
        self.lighting_w = 0.5 * float(b["lighting_equipment_w_per_m2"]) * self.area
        self.plug_w = 0.5 * float(b["lighting_equipment_w_per_m2"]) * self.area

        self.dt_s = s["timestep_minutes"] * 60.0
        self.control_interval_min = s["control_interval_minutes"]
        self.substeps = max(1, int(s["control_interval_minutes"] / s["timestep_minutes"]))
        self.total_control_steps = int(s["days"] * 24 * 60 / s["control_interval_minutes"])
        self.start_weekday = s["start_weekday"]

        self.weather = Weather(cfg)
        self.occupancy = Occupancy(cfg)
        self.grid = GridSignals(cfg)

        c = cfg["comfort"]
        self.met = c["met_rate"]
        self.clo = c["clo_occupied"]
        self.vel = c["air_velocity_m_s"]
        self.rh = c["relative_humidity_pct"]

        self.reset()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def reset(self) -> SensorSnapshot:
        self.step_idx = 0
        self.sim_minutes = 0.0
        self.t_air = 20.0
        self.t_mass = 20.0
        self.energy_cumulative_kwh = 0.0
        self.co2_ppm = 450.0
        self._last_setpoints = (21.0, 24.0)
        return self.peek()

    # ------------------------------------------------------------------ #
    # Time helpers
    # ------------------------------------------------------------------ #
    def _hour_of_day(self) -> float:
        return (self.sim_minutes / 60.0) % 24.0

    def _day(self) -> int:
        return int(self.sim_minutes // (24 * 60))

    def _weekday(self) -> int:
        return (self.start_weekday + self._day()) % 7

    def context(self) -> GridContext:
        return self.grid.context(self._hour_of_day())

    # ------------------------------------------------------------------ #
    # Sensing (no state change)
    # ------------------------------------------------------------------ #
    def peek(self) -> SensorSnapshot:
        h = self._hour_of_day()
        occ = self.occupancy.people(h, self._weekday())
        pmv, ppd = pmv_ppd(
            ta=self.t_air,
            tr=0.5 * self.t_air + 0.5 * self.t_mass,   # operative-ish MRT
            vel=self.vel,
            rh=self.rh,
            met=self.met,
            clo=self.clo,
        )
        return SensorSnapshot(
            step=self.step_idx,
            sim_minutes=self.sim_minutes,
            hour_of_day=round(h, 3),
            day=self._day(),
            weekday=self._weekday(),
            zone_temp_c=round(self.t_air, 3),
            mass_temp_c=round(self.t_mass, 3),
            outdoor_temp_c=round(self.weather.outdoor_temp_c(h, self._day()), 3),
            relative_humidity_pct=self.rh,
            co2_ppm=round(self.co2_ppm, 1),
            occupancy=occ,
            hvac_power_kw=0.0,
            energy_step_kwh=0.0,
            energy_cumulative_kwh=round(self.energy_cumulative_kwh, 4),
            pmv=round(pmv, 3),
            ppd=round(ppd, 2),
            heating_setpoint_c=self._last_setpoints[0],
            cooling_setpoint_c=self._last_setpoints[1],
        )

    # ------------------------------------------------------------------ #
    # Actuation + advance
    # ------------------------------------------------------------------ #
    def step(self, action: ControlAction) -> SensorSnapshot:
        """Apply an action for one control interval and return the new state."""
        heat_sp = action.heating_setpoint_c
        cool_sp = max(action.cooling_setpoint_c, heat_sp + 0.5)
        self._last_setpoints = (heat_sp, cool_sp)

        interval_kwh = 0.0
        interval_hvac_kwh = 0.0
        last_p_kw = 0.0
        for _ in range(self.substeps):
            h = self._hour_of_day()
            occ = self.occupancy.people(h, self._weekday())

            # Lighting ECM: fraction chosen by the agent, else full-when-open.
            if action.lighting_fraction is not None:
                light_frac = max(0.0, min(1.0, action.lighting_fraction))
            else:
                light_frac = 1.0 if (7.0 <= h < 19.0 and self._weekday() < 5) else 0.05
            q_light = self.lighting_w * light_frac
            q_plug = self.plug_w * (1.0 if (7.0 <= h < 19.0) else 0.15)

            q_solar = self.weather.solar_gain_w_per_m2(h) * self.area * 0.12  # SHGC*win frac
            q_int = occ * self.gain_per_person + q_light + q_plug
            t_out = self.weather.outdoor_temp_c(h, self._day())

            q_env = (t_out - self.t_air) / self.r_env
            q_am = (self.t_mass - self.t_air) / self.r_mass

            # Solar split: 60% convective to air, 40% radiative to mass.
            q_air_passive = q_env + q_am + q_int + 0.6 * q_solar

            # Ideal-loads controller: only act if the free-float temperature
            # would leave the deadband.
            t_pred = self.t_air + q_air_passive / self.c_air * self.dt_s
            q_hvac = 0.0
            if t_pred < heat_sp:
                q_hvac = self.c_air * (heat_sp - self.t_air) / self.dt_s - q_air_passive
                q_hvac = min(max(q_hvac, 0.0), self.hvac_cap_w)
            elif t_pred > cool_sp:
                q_hvac = self.c_air * (cool_sp - self.t_air) / self.dt_s - q_air_passive
                q_hvac = max(min(q_hvac, 0.0), -self.hvac_cap_w)

            # Advance temperatures.
            self.t_air += (q_air_passive + q_hvac) / self.c_air * self.dt_s
            self.t_mass += (-q_am + 0.4 * q_solar) / self.c_mass * self.dt_s

            # Electrical energy for this sub-step.
            cop = self.cop_h if q_hvac > 0 else self.cop_c
            p_hvac_w = abs(q_hvac) / cop
            p_fan_w = 300.0 if abs(q_hvac) > 1.0 else 0.0
            p_hvac_total_w = p_hvac_w + p_fan_w
            p_elec_w = p_hvac_total_w + q_light + q_plug
            interval_kwh += p_elec_w / 1000.0 * (self.dt_s / 3600.0)
            interval_hvac_kwh += p_hvac_total_w / 1000.0 * (self.dt_s / 3600.0)
            last_p_kw = p_elec_w / 1000.0

            # CO2 mass balance (simple): people emit, ventilation dilutes.
            vent_rate = 0.35 if occ > 0 else 0.08     # air changes per hour
            gen = occ * 0.0052                         # m3/s CO2 per person -> ppm-ish
            self.co2_ppm += (gen * 1e6 / (self.area * 3.0) - vent_rate *
                             (self.co2_ppm - 420.0)) * (self.dt_s / 3600.0)
            self.co2_ppm = max(420.0, self.co2_ppm)

            self.sim_minutes += self.dt_s / 60.0

        self.energy_cumulative_kwh += interval_kwh
        self.step_idx += 1

        snap = self.peek()
        # peek() reports zero instantaneous power/step-energy; patch in the
        # values accumulated across this control interval.
        return SensorSnapshot(
            **{**snap.as_dict(),
               "hvac_power_kw": round(last_p_kw, 4),
               "energy_step_kwh": round(interval_kwh, 5),
               "hvac_energy_step_kwh": round(interval_hvac_kwh, 5),
               "energy_cumulative_kwh": round(self.energy_cumulative_kwh, 4),
               "heating_setpoint_c": heat_sp,
               "cooling_setpoint_c": cool_sp}
        )
