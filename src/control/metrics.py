"""KPI computation + baseline-vs-AI comparison.

Turns a run log into the quantitative evidence the brief demands: total kWh,
cost, carbon, peak demand, and - critically - thermal-comfort compliance, so we
can prove savings were *not* bought at the expense of occupants.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..schema import StepRecord


def compute_kpis(records: List[StepRecord], cfg: Dict[str, Any]) -> Dict[str, Any]:
    interval_hours = cfg["simulation"]["control_interval_minutes"] / 60.0
    pmv_lo, pmv_hi = cfg["targets"]["pmv_comfort_band"]

    total_kwh = sum(r.snapshot.energy_step_kwh for r in records)
    hvac_kwh = sum(r.snapshot.hvac_energy_step_kwh for r in records)
    total_cost = sum(r.step_cost_usd for r in records)
    total_carbon = sum(r.step_carbon_kg for r in records)
    peak_kw = max((r.snapshot.energy_step_kwh / interval_hours for r in records), default=0.0)

    occ = [r for r in records if r.snapshot.occupancy > 0]
    occ_intervals = len(occ)
    comfortable = sum(1 for r in occ if pmv_lo <= r.snapshot.pmv <= pmv_hi)
    mean_occ_ppd = (sum(r.snapshot.ppd for r in occ) / occ_intervals) if occ_intervals else 0.0
    mean_occ_pmv = (sum(r.snapshot.pmv for r in occ) / occ_intervals) if occ_intervals else 0.0
    occ_temps = [r.snapshot.zone_temp_c for r in occ]

    llm_actions = sum(1 for r in records if r.action.source == "llm")
    latencies = [r.action.latency_ms for r in records if r.action.latency_ms > 0]

    return {
        "total_kwh": round(total_kwh, 1),
        "hvac_kwh": round(hvac_kwh, 1),
        "total_cost_usd": round(total_cost, 2),
        "total_carbon_kg": round(total_carbon, 1),
        "peak_demand_kw": round(peak_kw, 2),
        "occupied_intervals": occ_intervals,
        "comfort_compliance_pct": round(100.0 * comfortable / occ_intervals, 1) if occ_intervals else 100.0,
        "mean_occupied_pmv": round(mean_occ_pmv, 3),
        "mean_occupied_ppd": round(mean_occ_ppd, 2),
        "min_occupied_temp_c": round(min(occ_temps), 2) if occ_temps else None,
        "max_occupied_temp_c": round(max(occ_temps), 2) if occ_temps else None,
        "llm_action_share_pct": round(100.0 * llm_actions / len(records), 1) if records else 0.0,
        "mean_decision_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
    }


def compare(baseline: Dict[str, Any], ai: Dict[str, Any]) -> Dict[str, Any]:
    """Percentage savings of the AI run relative to the baseline run."""
    def pct(b: float, a: float) -> float:
        return round(100.0 * (b - a) / b, 1) if b else 0.0

    return {
        "energy_savings_pct": pct(baseline["total_kwh"], ai["total_kwh"]),
        "hvac_savings_pct": pct(baseline["hvac_kwh"], ai["hvac_kwh"]),
        "cost_savings_pct": pct(baseline["total_cost_usd"], ai["total_cost_usd"]),
        "carbon_savings_pct": pct(baseline["total_carbon_kg"], ai["total_carbon_kg"]),
        "peak_demand_reduction_pct": pct(baseline["peak_demand_kw"], ai["peak_demand_kw"]),
        "kwh_saved": round(baseline["total_kwh"] - ai["total_kwh"], 1),
        "hvac_kwh_saved": round(baseline["hvac_kwh"] - ai["hvac_kwh"], 1),
        "cost_saved_usd": round(baseline["total_cost_usd"] - ai["total_cost_usd"], 2),
        "carbon_saved_kg": round(baseline["total_carbon_kg"] - ai["total_carbon_kg"], 1),
        "comfort_delta_pct_points": round(
            ai["comfort_compliance_pct"] - baseline["comfort_compliance_pct"], 1
        ),
    }
