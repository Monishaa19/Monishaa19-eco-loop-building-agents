"""EnergyPlus co-simulation engine + engine factory.

Two responsibilities:

1. :class:`EnergyPlusEngine` - a real closed-loop bridge to EnergyPlus via its
   Python runtime API (``pyenergyplus``). EnergyPlus is callback-driven, so we
   run it on a background thread and hand control back and forth with the main
   optimisation loop through queues, exchanging sensors/actuators once per
   control interval. This is the same co-simulation pattern used for BCVTB/FMU
   style coupling.

2. :func:`create_engine` - picks the best available engine given the config,
   transparently falling back to the physics sandbox so the PoC always runs.

If EnergyPlus (or a weather file) is not present, everything degrades to
:class:`~src.simulation.building_physics.PhysicsBuildingEngine` without error.
"""

from __future__ import annotations

import glob
import os
import queue
import threading
from typing import Any, Dict, Optional

from ..schema import ControlAction, GridContext, SensorSnapshot
from .building_physics import PhysicsBuildingEngine
from .environment import GridSignals, Occupancy
from .pmv import pmv_ppd


def energyplus_available(cfg: Dict[str, Any]) -> bool:
    """True only if the runtime API, a baseline IDF and an .epw all exist."""
    try:
        import pyenergyplus.api  # noqa: F401
    except Exception:
        return False
    if not os.path.exists(cfg["output"]["baseline_idf"]):
        return False
    return _find_epw(cfg) is not None


def _find_epw(cfg: Dict[str, Any]) -> Optional[str]:
    models_dir = os.path.dirname(cfg["output"]["baseline_idf"])
    hits = glob.glob(os.path.join(models_dir, "*.epw"))
    return hits[0] if hits else None


def create_engine(cfg: Dict[str, Any]):
    """Factory that honours ``simulation.engine`` (auto|energyplus|physics)."""
    mode = cfg["simulation"]["engine"].lower()

    if mode == "physics":
        return PhysicsBuildingEngine(cfg)

    if mode in ("energyplus", "auto"):
        if energyplus_available(cfg):
            try:
                return EnergyPlusEngine(cfg)
            except Exception as exc:  # pragma: no cover - needs EnergyPlus
                if mode == "energyplus":
                    raise
                print(f"[engine] EnergyPlus init failed ({exc}); using physics.")
        elif mode == "energyplus":
            raise RuntimeError(
                "engine=energyplus but pyenergyplus/IDF/.epw not found. "
                "Install EnergyPlus and drop a weather .epw next to baseline.idf."
            )
    return PhysicsBuildingEngine(cfg)


class EnergyPlusEngine:  # pragma: no cover - exercised only with EnergyPlus
    """Live EnergyPlus instance driven step-by-step from Python.

    Implements the same ``reset/peek/step/context`` contract as the physics
    engine so the closed-loop controller is engine-agnostic.
    """

    name = "energyplus"

    def __init__(self, cfg: Dict[str, Any]):
        from pyenergyplus.api import EnergyPlusAPI

        self.cfg = cfg
        self.api = EnergyPlusAPI()
        self.idf = cfg["output"]["baseline_idf"]
        self.epw = _find_epw(cfg)
        self.run_dir = os.path.join(cfg["output"]["results_dir"], "eplus_run")
        os.makedirs(self.run_dir, exist_ok=True)

        s = cfg["simulation"]
        self.control_interval_min = s["control_interval_minutes"]
        self.total_control_steps = int(
            s["days"] * 24 * 60 / s["control_interval_minutes"]
        )

        self.grid = GridSignals(cfg)
        self.occupancy = Occupancy(cfg)
        c = cfg["comfort"]
        self.met, self.clo, self.vel, self.rh = (
            c["met_rate"], c["clo_occupied"],
            c["air_velocity_m_s"], c["relative_humidity_pct"],
        )

        # Cross-thread rendezvous: sim -> loop (obs) and loop -> sim (act).
        self._obs_q: "queue.Queue[Optional[SensorSnapshot]]" = queue.Queue(maxsize=1)
        self._act_q: "queue.Queue[ControlAction]" = queue.Queue(maxsize=1)
        self._handles_ready = False
        self._h: Dict[str, int] = {}
        self._last_setpoints = (21.0, 24.0)
        self._minutes = 0.0
        self._step = 0
        self._energy_cum = 0.0
        self._thread: Optional[threading.Thread] = None

    # -- handle/callback wiring -------------------------------------- #
    def _cache_handles(self, state) -> None:
        dx = self.api.exchange
        self._h = {
            "tair": dx.get_variable_handle(state, "Zone Mean Air Temperature", "ZONE ONE"),
            "tout": dx.get_variable_handle(state, "Site Outdoor Air Drybulb Temperature", "ENVIRONMENT"),
            "elec": dx.get_meter_handle(state, "Electricity:Facility"),
            "heat_sp": dx.get_actuator_handle(state, "Zone Temperature Control", "Heating Setpoint", "ZONE ONE"),
            "cool_sp": dx.get_actuator_handle(state, "Zone Temperature Control", "Cooling Setpoint", "ZONE ONE"),
        }
        self._handles_ready = all(v >= 0 for v in self._h.values())

    def _on_timestep(self, state) -> None:
        dx = self.api.exchange
        if not dx.api_data_fully_ready(state):
            return
        if not self._handles_ready:
            self._cache_handles(state)
            if not self._handles_ready:
                return

        # Read sensors, publish an observation, wait for the next action.
        t_air = dx.get_variable_value(state, self._h["tair"])
        t_out = dx.get_variable_value(state, self._h["tout"])
        elec_j = dx.get_meter_value(state, self._h["elec"])
        self._energy_cum = elec_j / 3.6e6  # J -> kWh (facility cumulative)

        snap = self._snapshot(t_air, t_out)
        self._obs_q.put(snap)
        action = self._act_q.get()   # blocks until the loop decides
        self._last_setpoints = (action.heating_setpoint_c, action.cooling_setpoint_c)
        dx.set_actuator_value(state, self._h["heat_sp"], action.heating_setpoint_c)
        dx.set_actuator_value(state, self._h["cool_sp"], action.cooling_setpoint_c)

    def _snapshot(self, t_air: float, t_out: float) -> SensorSnapshot:
        h = (self._minutes / 60.0) % 24.0
        day = int(self._minutes // (24 * 60))
        weekday = (self.cfg["simulation"]["start_weekday"] + day) % 7
        occ = self.occupancy.people(h, weekday)
        pmv, ppd = pmv_ppd(t_air, t_air, self.vel, self.rh, self.met, self.clo)
        return SensorSnapshot(
            step=self._step, sim_minutes=self._minutes, hour_of_day=round(h, 3),
            day=day, weekday=weekday, zone_temp_c=round(t_air, 3),
            mass_temp_c=round(t_air, 3), outdoor_temp_c=round(t_out, 3),
            relative_humidity_pct=self.rh, co2_ppm=450.0, occupancy=occ,
            hvac_power_kw=0.0, energy_step_kwh=0.0,
            energy_cumulative_kwh=round(self._energy_cum, 4),
            pmv=round(pmv, 3), ppd=round(ppd, 2),
            heating_setpoint_c=self._last_setpoints[0],
            cooling_setpoint_c=self._last_setpoints[1],
        )

    # -- engine contract --------------------------------------------- #
    def reset(self) -> SensorSnapshot:
        state = self.api.state_manager.new_state()
        self.api.runtime.callback_end_zone_timestep_after_zone_reporting(
            state, self._on_timestep
        )

        def _run():
            self.api.runtime.run_energyplus(
                state, ["-d", self.run_dir, "-w", self.epw, self.idf]
            )
            self._obs_q.put(None)  # sentinel: simulation finished

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        first = self._obs_q.get()
        return first if first is not None else self._snapshot(20.0, 10.0)

    def peek(self) -> SensorSnapshot:
        return self._snapshot(self._last_setpoints[0], 0.0)

    def context(self) -> GridContext:
        return self.grid.context((self._minutes / 60.0) % 24.0)

    def step(self, action: ControlAction) -> SensorSnapshot:
        self._act_q.put(action)
        self._minutes += self.control_interval_min
        self._step += 1
        obs = self._obs_q.get()
        return obs if obs is not None else self.peek()
