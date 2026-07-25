"""Agent orchestration - the cognitive core of the closed loop.

Each control interval the orchestrator:
  1. Digests the raw snapshot + grid context into a compact ``state`` dict
     (this is where lengthy telemetry is summarised, not dumped to the LLM).
  2. Calls the agentic tools (comfort evaluation + expert ECM recommendation).
  3. Asks the OSS LLM to produce the final action, reasoning over the tool
     results; validates/clamps it via the ``validate_action`` tool.
  4. Falls back to the deterministic expert policy if the LLM is unavailable,
     slow, or returns an unsafe/malformed action - guaranteeing the loop never
     stalls (self-correction).
"""

from __future__ import annotations

import time
from typing import Any, Dict

from ..mcp.tools import ToolRegistry
from ..schema import ControlAction, GridContext, SensorSnapshot
from ..simulation.environment import Occupancy
from .llm_client import LLMClient


class AgentOrchestrator:
    """Turns telemetry into a validated :class:`ControlAction` every interval."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.tools = ToolRegistry(cfg)
        self.occupancy = Occupancy(cfg)
        self.llm = LLMClient(cfg) if cfg["llm"].get("enabled", True) else None
        self.llm_calls = 0
        self.llm_successes = 0

    # ------------------------------------------------------------------ #
    def brain(self) -> str:
        """Human-readable description of the active cognitive backend."""
        if self.llm and self.llm.is_available():
            return f"OSS LLM ({self.cfg['llm']['model']} via {self.cfg['llm']['provider']})"
        return "expert heuristic policy (LLM offline)"

    # ------------------------------------------------------------------ #
    def decide(self, snap: SensorSnapshot, ctx: GridContext) -> ControlAction:
        state = self._build_state(snap, ctx)

        # --- run agentic tools -------------------------------------- #
        tool_results = {
            "targets": self.tools.get_targets(),
            "comfort": self.tools.evaluate_comfort(snap.zone_temp_c),
            "recommended": self.tools.recommend_ecm(state),
        }
        rec = tool_results["recommended"]

        # --- try the LLM, then validate ----------------------------- #
        t0 = time.perf_counter()
        source, chosen = "heuristic", rec
        if self.llm is not None:
            self.llm_calls += 1
            proposal = self.llm.decide(state, tool_results)
            if proposal is not None:
                valid = self.tools.validate_action(
                    heating_setpoint_c=proposal.get("heating_setpoint_c", rec["heating_setpoint_c"]),
                    cooling_setpoint_c=proposal.get("cooling_setpoint_c", rec["cooling_setpoint_c"]),
                    lighting_fraction=proposal.get("lighting_fraction", rec["lighting_fraction"]),
                    occupancy=snap.occupancy,
                )
                # Accept the LLM action; if it triggered a comfort guard while
                # occupied, defer to the expert recommendation (self-correction).
                if not ("occupied_comfort_guard" in valid["warnings"]):
                    self.llm_successes += 1
                    source = "llm"
                    chosen = {
                        "heating_setpoint_c": valid["heating_setpoint_c"],
                        "cooling_setpoint_c": valid["cooling_setpoint_c"],
                        "lighting_fraction": valid["lighting_fraction"],
                        "ecms": proposal.get("ecms", rec["ecms"]),
                        "rationale": proposal.get("rationale", rec["rationale"]),
                    }
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ControlAction(
            heating_setpoint_c=chosen["heating_setpoint_c"],
            cooling_setpoint_c=chosen["cooling_setpoint_c"],
            lighting_fraction=chosen.get("lighting_fraction"),
            source=source,
            rationale=chosen.get("rationale", ""),
            ecms=tuple(chosen.get("ecms", ())),
            latency_ms=round(latency_ms, 1),
        )

    # ------------------------------------------------------------------ #
    def _build_state(self, snap: SensorSnapshot, ctx: GridContext) -> Dict[str, Any]:
        return {
            "hour_of_day": snap.hour_of_day,
            "weekday": snap.weekday,
            "occupancy": snap.occupancy,
            "zone_temp_c": snap.zone_temp_c,
            "outdoor_temp_c": snap.outdoor_temp_c,
            "co2_ppm": snap.co2_ppm,
            "minutes_to_arrival": self.occupancy.next_arrival_in_minutes(
                snap.hour_of_day, snap.weekday
            ),
            "carbon_intensity": ctx.carbon_intensity_gco2_per_kwh,
            "price": ctx.electricity_price_usd_per_kwh,
            "tariff_tier": ctx.tariff_tier,
            "is_peak_period": ctx.is_peak_period,
        }
