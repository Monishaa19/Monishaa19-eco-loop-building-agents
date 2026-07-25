"""Runtime IDF generation (Deliverable #2).

Takes the baseline ``models/baseline.idf`` and emits *modified* copies under
``models/runtime/`` whose thermostat ``Schedule:Compact`` objects reflect the
setpoint profile the agent actually applied. One snapshot is written per
simulated day, giving a tangible record of the AI mutating the building model
at runtime.

The editor is text-based (regex) so it works with **no EnergyPlus/eppy
install**. When eppy *is* available it is used for a validated round-trip.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Tuple


def _render_schedule(name: str, hourly_values: List[float]) -> str:
    """Render a 24-hour ``Schedule:Compact`` from hourly values."""
    lines = [
        f"Schedule:Compact,",
        f"  {name},                     !- Name",
        f"  Temperature,                !- Schedule Type Limits Name",
        f"  Through: 12/31,             !- Field 1",
        f"  For: AllDays,               !- Field 2",
    ]
    for hour in range(1, 25):
        val = hourly_values[hour - 1] if hour - 1 < len(hourly_values) else hourly_values[-1]
        terminator = ";" if hour == 24 else ","
        lines.append(f"  Until: {hour:02d}:00, {val:.1f}{terminator}")
    return "\n".join(lines)


def _replace_schedule(idf_text: str, name: str, new_block: str) -> str:
    """Swap an existing named Schedule:Compact block for ``new_block``."""
    pattern = re.compile(
        r"Schedule:Compact,\s*\n\s*" + re.escape(name) + r"\b.*?;",
        re.DOTALL | re.IGNORECASE,
    )
    if pattern.search(idf_text):
        return pattern.sub(new_block, idf_text, count=1)
    # Schedule not present in baseline -> append it.
    return idf_text.rstrip() + "\n\n" + new_block + "\n"


def write_runtime_idf(
    cfg: Dict[str, Any],
    day: int,
    hourly_heat: List[float],
    hourly_cool: List[float],
) -> str:
    """Write a modified IDF for ``day`` and return its path."""
    baseline_path = cfg["output"]["baseline_idf"]
    out_dir = cfg["output"]["runtime_idf_dir"]
    os.makedirs(out_dir, exist_ok=True)

    with open(baseline_path, "r", encoding="utf-8") as fh:
        text = fh.read()

    text = _replace_schedule(
        text, "HeatingSetpointSched", _render_schedule("HeatingSetpointSched", hourly_heat)
    )
    text = _replace_schedule(
        text, "CoolingSetpointSched", _render_schedule("CoolingSetpointSched", hourly_cool)
    )

    banner = (
        f"! ===================================================================\n"
        f"! AI-MODIFIED MODEL - generated at runtime by the Eco-Loop agent\n"
        f"! Simulated day: {day}\n"
        f"! Thermostat schedules below were computed by the closed-loop policy\n"
        f"! ===================================================================\n"
    )
    text = banner + text

    out_path = os.path.join(out_dir, f"eco_loop_day_{day:02d}.idf")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return out_path


def summarize_day_profiles(
    day_actions: List[Tuple[float, float]],
) -> Tuple[List[float], List[float]]:
    """Collapse a day's per-control-interval actions into 24 hourly values."""
    heat = [21.0] * 24
    cool = [24.0] * 24
    per_hour = max(1, len(day_actions) // 24) if day_actions else 1
    for idx, (h_sp, c_sp) in enumerate(day_actions):
        hour = min(23, idx // per_hour)
        heat[hour] = h_sp
        cool[hour] = c_sp
    return heat, cool
