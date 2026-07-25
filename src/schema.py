"""Shared, immutable data structures passed across the closed-loop bus.

These dataclasses are the *contract* between the three subsystems:

    simulation  --(SensorSnapshot + GridContext)-->  agent
    agent       --(ControlAction)------------------>  simulation

Keeping them in one place means the EnergyPlus engine, the physics fallback,
the MCP tools and the LLM orchestrator all speak the same language.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional


@dataclass(frozen=True)
class SensorSnapshot:
    """A single instant of building state streamed from the simulation."""

    step: int
    sim_minutes: float          # minutes since simulation start
    hour_of_day: float          # 0.0 - 24.0
    day: int                    # 0-indexed day of the run
    weekday: int                # 0 = Monday .. 6 = Sunday

    zone_temp_c: float
    mass_temp_c: float
    outdoor_temp_c: float
    relative_humidity_pct: float
    co2_ppm: float

    occupancy: int              # number of people currently in the zone
    hvac_power_kw: float        # instantaneous electrical draw
    energy_step_kwh: float      # electrical energy used this control interval
    energy_cumulative_kwh: float

    pmv: float                  # Fanger Predicted Mean Vote
    ppd: float                  # Predicted Percentage Dissatisfied (%)

    heating_setpoint_c: float
    cooling_setpoint_c: float

    # HVAC-only electricity for the interval (subset of energy_step_kwh, which
    # also includes lighting + plug baseload). Kept last with a default so it is
    # optional for engines that only report total facility energy.
    hvac_energy_step_kwh: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GridContext:
    """External grid/market signals the agent reasons against."""

    carbon_intensity_gco2_per_kwh: float
    electricity_price_usd_per_kwh: float
    tariff_tier: str            # "off_peak" | "mid_peak" | "on_peak"
    is_peak_period: bool

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ControlAction:
    """The agent's decision, injected forward into the simulation."""

    heating_setpoint_c: float
    cooling_setpoint_c: float
    source: str                 # "llm" | "heuristic" | "baseline"
    lighting_fraction: Optional[float] = None  # 0-1 lighting/plug ECM; None=schedule
    rationale: str = ""
    ecms: tuple = field(default_factory=tuple)   # named measures applied
    latency_ms: float = 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["ecms"] = list(self.ecms)
        return d


@dataclass
class StepRecord:
    """One flattened row of the run log (snapshot + context + action)."""

    snapshot: SensorSnapshot
    context: GridContext
    action: ControlAction
    step_cost_usd: float
    step_carbon_kg: float

    def flatten(self) -> dict:
        row = self.snapshot.as_dict()
        row.update({f"grid_{k}": v for k, v in self.context.as_dict().items()})
        row.update({f"action_{k}": v for k, v in self.action.as_dict().items()})
        row["step_cost_usd"] = self.step_cost_usd
        row["step_carbon_kg"] = self.step_carbon_kg
        return row
