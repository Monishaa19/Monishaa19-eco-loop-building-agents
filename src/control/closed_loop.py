"""Closed-loop execution framework.

Drives the full Feedback -> Reasoning -> Control -> Forward-Injection cycle:

    snap = engine.peek()          # FEEDBACK  (EnergyPlus/physics -> AI)
    ctx  = engine.context()
    action = decide(snap, ctx)    # REASONING (agent tools + LLM)
    engine.step(action)           # FORWARD INJECTION (AI -> EnergyPlus)

Provides two "brains":

* :class:`BaselineController` - a rigid, always-on 21/24 C schedule (the legacy
  BMS we are trying to beat).
* the :class:`~src.agent.orchestrator.AgentOrchestrator` - the autonomous agent.

For the AI run it also snapshots an AI-modified ``.idf`` per simulated day
(Deliverable #2).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from ..schema import ControlAction, GridContext, SensorSnapshot, StepRecord
from ..simulation.idf_manager import summarize_day_profiles, write_runtime_idf

Decider = Callable[[SensorSnapshot, GridContext], ControlAction]


class BaselineController:
    """Rigid legacy schedule: fixed 21/24 C, lights on the default schedule."""

    def __init__(self, cfg: Dict[str, Any]):
        lo, hi = cfg["targets"]["occupied_temp_band_c"]
        self.heat, self.cool = lo, hi

    def decide(self, snap: SensorSnapshot, ctx: GridContext) -> ControlAction:
        return ControlAction(
            heating_setpoint_c=self.heat,
            cooling_setpoint_c=self.cool,
            lighting_fraction=None,          # engine default full-when-open
            source="baseline",
            rationale="fixed schedule",
            ecms=("fixed_schedule",),
        )


def run_closed_loop(
    engine,
    decider: Decider,
    cfg: Dict[str, Any],
    label: str,
    write_runtime_idf_snapshots: bool = False,
    progress: bool = True,
) -> List[StepRecord]:
    """Execute the full closed loop and return the per-interval run log."""
    snap = engine.reset()
    ctx = engine.context()
    records: List[StepRecord] = []
    interval_hours = cfg["simulation"]["control_interval_minutes"] / 60.0

    current_day = 0
    day_actions: List[tuple] = []
    total = engine.total_control_steps

    for step in range(total):
        # FEEDBACK -> REASONING -> FORWARD INJECTION
        action = decider(snap, ctx)
        new_snap = engine.step(action)
        new_ctx = engine.context()

        step_cost = new_snap.energy_step_kwh * ctx.electricity_price_usd_per_kwh
        step_carbon = new_snap.energy_step_kwh * ctx.carbon_intensity_gco2_per_kwh / 1000.0
        records.append(StepRecord(new_snap, ctx, action, step_cost, step_carbon))

        # Accumulate AI-modified IDF snapshots per day.
        if write_runtime_idf_snapshots:
            day_actions.append((action.heating_setpoint_c, action.cooling_setpoint_c))
            if new_snap.day != current_day:
                hourly_h, hourly_c = summarize_day_profiles(day_actions)
                write_runtime_idf(cfg, current_day, hourly_h, hourly_c)
                current_day = new_snap.day
                day_actions = []

        if progress and total >= 10 and step % max(1, total // 10) == 0:
            pct = int(100 * step / total)
            print(
                f"  [{label}] {pct:3d}%  t={new_snap.day}d "
                f"{int(new_snap.hour_of_day):02d}:00  "
                f"Tz={new_snap.zone_temp_c:4.1f}C  PMV={new_snap.pmv:+.2f}  "
                f"kWh={new_snap.energy_cumulative_kwh:7.1f}  via {action.source}"
            )

        snap, ctx = new_snap, new_ctx

    # Flush the final day's IDF snapshot.
    if write_runtime_idf_snapshots and day_actions:
        hourly_h, hourly_c = summarize_day_profiles(day_actions)
        write_runtime_idf(cfg, current_day, hourly_h, hourly_c)

    _ = interval_hours  # (documented interval; kept for clarity)
    return records
