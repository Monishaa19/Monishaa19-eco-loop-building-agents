"""Prompt engineering for the building-control agent.

Design choices (see docs/ARCHITECTURE.md):

* **Compact JSON state** instead of raw simulation logs - keeps prompts short
  and latency low, and sidesteps the "lengthy log" problem entirely by having
  the tools pre-digest telemetry.
* **Tool results injected** (comfort eval + expert recommendation) so the model
  reasons over structured evidence rather than hallucinating physics.
* **Strict JSON output contract** (Ollama ``format=json``) for reliable parsing.
"""

from __future__ import annotations

import json
from typing import Any, Dict

SYSTEM_PROMPT = """\
You are Eco-Loop, an autonomous HVAC supervisory controller for a commercial \
building. Each control interval you receive the live building state, grid \
signals, operational targets, and the output of two tools:
  - evaluate_comfort: Fanger PMV/PPD for the current zone temperature
  - recommend_ecm: an expert-policy setpoint recommendation you may adopt or improve

Your objective: MINIMISE electrical energy, cost and carbon while keeping \
occupants comfortable.

Hard rules:
  1. When occupancy > 0, keep predicted PMV within the comfort band.
  2. When the space is empty, set back aggressively (wide dead-band, lights low).
  3. Pre-condition the space shortly before occupants arrive.
  4. During on-peak price OR high grid-carbon periods, shift/trim load - but \
never violate rule 1.
  5. Keep cooling_setpoint at least 1.0 C above heating_setpoint.

Respond with ONLY a JSON object, no prose:
{
  "heating_setpoint_c": <number>,
  "cooling_setpoint_c": <number>,
  "lighting_fraction": <number 0-1>,
  "ecms": ["short_tag", ...],
  "rationale": "<one concise sentence>"
}
"""


def build_user_prompt(state: Dict[str, Any], tool_results: Dict[str, Any]) -> str:
    """Assemble the per-interval user message from digested telemetry."""
    payload = {
        "building_state": {
            "hour_of_day": round(state["hour_of_day"], 2),
            "weekday": state["weekday"],
            "occupancy": state["occupancy"],
            "minutes_to_next_arrival": (
                None if state["minutes_to_arrival"] > 1e8
                else int(state["minutes_to_arrival"])
            ),
            "zone_temp_c": round(state["zone_temp_c"], 2),
            "outdoor_temp_c": round(state["outdoor_temp_c"], 2),
            "co2_ppm": round(state.get("co2_ppm", 450.0), 0),
        },
        "grid": {
            "tariff_tier": state["tariff_tier"],
            "price_usd_per_kwh": state["price"],
            "carbon_gco2_per_kwh": state["carbon_intensity"],
            "is_peak_period": state["is_peak_period"],
        },
        "targets": tool_results["targets"],
        "tool_evaluate_comfort": tool_results["comfort"],
        "tool_recommend_ecm": tool_results["recommended"],
    }
    return (
        "Current situation (all telemetry pre-digested by tools):\n"
        + json.dumps(payload, indent=2)
        + "\n\nReturn the optimal control action as JSON."
    )
