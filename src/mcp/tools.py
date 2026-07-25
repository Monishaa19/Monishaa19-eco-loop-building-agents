"""Agentic tools - the action surface the LLM reasons through.

These are the "custom agentic tools" required by the brief. They are exposed
two ways:

* In-process via :class:`ToolRegistry` (always available).
* Over the Model Context Protocol via ``src/mcp/server.py`` (optional).

Every tool is a pure function of its arguments returning JSON-serialisable
data, so the same implementation backs both transports and is trivially
testable. The ``recommend_ecm`` tool encodes an expert control policy the LLM
can consult and self-correct against.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..simulation.pmv import pmv_ppd


class ToolRegistry:
    """Registry of agentic tools operating over plain dict/JSON payloads."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.targets = cfg["targets"]
        self.comfort = cfg["comfort"]
        area = cfg["building"]["floor_area_m2"]
        self.peak_people = max(1, int(area / 12.0))
        self.summer = bool(cfg["simulation"]["location"].get("summer", False))
        # Carbon reference used to classify "high carbon" periods.
        self._carbon_mid = 0.5 * (
            cfg["carbon"]["base_gco2_per_kwh"] + cfg["carbon"]["evening_peak_gco2_per_kwh"]
        )

    # ------------------------------------------------------------------ #
    # Tool: targets
    # ------------------------------------------------------------------ #
    def get_targets(self) -> Dict[str, Any]:
        """Return the operational targets the agent must satisfy."""
        return {
            "pmv_comfort_band": self.targets["pmv_comfort_band"],
            "occupied_temp_band_c": self.targets["occupied_temp_band_c"],
            "unoccupied_temp_band_c": self.targets["unoccupied_temp_band_c"],
            "peak_demand_kw": self.targets["peak_demand_kw"],
            "co2_ceiling_ppm": self.targets["co2_ceiling_ppm"],
        }

    # ------------------------------------------------------------------ #
    # Tool: comfort evaluation (Fanger PMV/PPD)
    # ------------------------------------------------------------------ #
    def evaluate_comfort(
        self,
        zone_temp_c: float,
        relative_humidity_pct: float | None = None,
        met: float | None = None,
        clo: float | None = None,
    ) -> Dict[str, Any]:
        """Predict PMV/PPD for a zone temperature and flag comfort compliance."""
        rh = relative_humidity_pct or self.comfort["relative_humidity_pct"]
        pmv, ppd = pmv_ppd(
            ta=zone_temp_c,
            tr=zone_temp_c,
            vel=self.comfort["air_velocity_m_s"],
            rh=rh,
            met=met or self.comfort["met_rate"],
            clo=clo or self.comfort["clo_occupied"],
        )
        lo, hi = self.targets["pmv_comfort_band"]
        return {
            "pmv": round(pmv, 3),
            "ppd": round(ppd, 2),
            "comfortable": bool(lo <= pmv <= hi),
            "band": [lo, hi],
        }

    # ------------------------------------------------------------------ #
    # Tool: expert ECM recommendation (the policy the LLM leverages)
    # ------------------------------------------------------------------ #
    def recommend_ecm(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Compute recommended setpoints + Energy Conservation Measures.

        ``state`` must contain: occupancy, hour_of_day, weekday, zone_temp_c,
        outdoor_temp_c, carbon_intensity, tariff_tier, is_peak_period,
        minutes_to_arrival.
        """
        occ = int(state.get("occupancy", 0))
        hour = float(state.get("hour_of_day", 12.0))
        weekday = int(state.get("weekday", 0))
        weekend = weekday >= 5
        min_to_arrival = float(state.get("minutes_to_arrival", 1e9))
        carbon = float(state.get("carbon_intensity", self._carbon_mid))
        is_peak = bool(state.get("is_peak_period", False))
        high_carbon = carbon >= self._carbon_mid

        occ_lo, occ_hi = self.targets["occupied_temp_band_c"]
        un_lo, un_hi = self.targets["unoccupied_temp_band_c"]
        ecms: List[str] = []

        if occ > 0:
            # Match the baseline comfort band while occupied (no comfort penalty);
            # all savings come from setback, lighting and load-shifting elsewhere.
            heat, cool = occ_lo, occ_hi
            lighting = min(1.0, 0.20 + 0.80 * occ / self.peak_people)
            ecms += ["occupied_comfort", "occupancy_linked_lighting"]
            # Single-sided, season-aware relaxation within the comfort band.
            if is_peak or high_carbon:
                if self.summer:
                    cool = occ_hi + 0.5                 # ease cooling
                    ecms.append("peak_cooling_relaxation")
                else:
                    heat = occ_lo - 0.5                 # ease heating slightly
                    ecms.append("peak_heating_relaxation")
            # Thermal-mass pre-cooling ahead of the evening peak (cooling season).
            # Gated to genuinely low-carbon hours and kept gentle so it shifts
            # load earlier without creating a large new demand spike.
            if self.summer and (not is_peak) and (not high_carbon) and 14.0 <= hour < 16.0:
                cool = occ_lo + 2.5                     # gentle slab pre-charge (23.5)
                ecms.append("thermal_mass_precooling")
        elif min_to_arrival <= 90.0:
            # Optimum start: briefly pre-condition so occupants arrive comfortable
            # (pre-charging the thermal mass), not to a barely-conditioned space.
            if self.summer:
                heat, cool = un_lo, occ_hi - 0.5        # gentle pre-cool (23.5)
            else:
                heat, cool = occ_lo + 1.5, occ_hi + 1.0  # pre-heat overshoot (22.5)
            lighting = 0.15
            ecms.append("pre_occupancy_conditioning")
        else:
            # Empty for a while: setback the setpoints and drop the lights.
            # Weekends allow a deeper setback (long recovery runway on Monday).
            if self.summer:
                heat, cool = un_lo, 26.0                 # 15 / 26 (moderate)
            elif weekend:
                heat, cool = 16.0, un_hi - 1.0          # 16 / 28 (deep)
            else:
                heat, cool = 18.0, un_hi - 2.0          # 18 / 27 (weeknight)
            lighting = 0.05
            ecms += ["unoccupied_setback", "lighting_off"]

        rationale = self._explain(occ, is_peak, high_carbon, min_to_arrival, ecms)
        return {
            "heating_setpoint_c": round(heat, 1),
            "cooling_setpoint_c": round(cool, 1),
            "lighting_fraction": round(lighting, 2),
            "ecms": ecms,
            "rationale": rationale,
        }

    # ------------------------------------------------------------------ #
    # Tool: validate/clamp a proposed action
    # ------------------------------------------------------------------ #
    def validate_action(
        self,
        heating_setpoint_c: float,
        cooling_setpoint_c: float,
        lighting_fraction: float | None,
        occupancy: int = 0,
    ) -> Dict[str, Any]:
        """Clamp a proposed action to safe limits and report any corrections."""
        warnings: List[str] = []
        un_lo, un_hi = self.targets["unoccupied_temp_band_c"]

        heat = float(heating_setpoint_c)
        cool = float(cooling_setpoint_c)

        # Hard safety envelope.
        if heat < un_lo - 3 or heat > un_hi:
            warnings.append("heating_setpoint_out_of_range")
        if cool > un_hi + 3 or cool < un_lo:
            warnings.append("cooling_setpoint_out_of_range")
        heat = max(un_lo - 3, min(un_hi, heat))
        cool = max(un_lo, min(un_hi + 3, cool))

        # Enforce a minimum dead-band to prevent simultaneous heat/cool.
        if cool < heat + 1.0:
            cool = heat + 1.0
            warnings.append("deadband_enforced")

        if lighting_fraction is None:
            light = None
        else:
            light = max(0.0, min(1.0, float(lighting_fraction)))

        # Occupied-comfort guard: never let occupied setpoints drift outside band.
        if occupancy > 0:
            occ_lo, occ_hi = self.targets["occupied_temp_band_c"]
            if heat < occ_lo - 0.6 or cool > occ_hi + 0.6:
                warnings.append("occupied_comfort_guard")

        return {
            "heating_setpoint_c": round(heat, 1),
            "cooling_setpoint_c": round(cool, 1),
            "lighting_fraction": None if light is None else round(light, 2),
            "warnings": warnings,
            "valid": len(warnings) == 0,
        }

    def _explain(self, occ, is_peak, high_carbon, min_to_arrival, ecms) -> str:
        if occ > 0:
            base = f"{occ} occupant(s) present - hold comfort band"
            if is_peak or high_carbon:
                base += "; relax one side within band to trim peak/carbon load"
            return base
        if min_to_arrival <= 90:
            return f"pre-conditioning ({int(min_to_arrival)} min to arrival)"
        return "space empty - deep setback and lights off"

    # ------------------------------------------------------------------ #
    # MCP/tool-calling schema + dispatch
    # ------------------------------------------------------------------ #
    def list_tools(self) -> List[Dict[str, Any]]:
        """JSON-schema tool specs (for MCP and native LLM tool-calling)."""
        return [
            {
                "name": "get_targets",
                "description": "Return comfort/energy targets the agent must respect.",
                "input_schema": {"type": "object", "properties": {}},
            },
            {
                "name": "evaluate_comfort",
                "description": "Predict Fanger PMV/PPD for a zone air temperature.",
                "input_schema": {
                    "type": "object",
                    "properties": {"zone_temp_c": {"type": "number"}},
                    "required": ["zone_temp_c"],
                },
            },
            {
                "name": "recommend_ecm",
                "description": "Expert-policy setpoint + ECM recommendation for the current state.",
                "input_schema": {"type": "object", "properties": {"state": {"type": "object"}}},
            },
            {
                "name": "validate_action",
                "description": "Clamp a proposed action to safe limits; report corrections.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "heating_setpoint_c": {"type": "number"},
                        "cooling_setpoint_c": {"type": "number"},
                        "lighting_fraction": {"type": "number"},
                        "occupancy": {"type": "integer"},
                    },
                    "required": ["heating_setpoint_c", "cooling_setpoint_c"],
                },
            },
        ]

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a tool call by name (used by MCP + the orchestrator)."""
        if name == "get_targets":
            return self.get_targets()
        if name == "evaluate_comfort":
            return self.evaluate_comfort(**arguments)
        if name == "recommend_ecm":
            return self.recommend_ecm(arguments.get("state", arguments))
        if name == "validate_action":
            return self.validate_action(**arguments)
        raise ValueError(f"unknown tool: {name}")
