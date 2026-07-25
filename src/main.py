"""Eco-Loop Building Agents - PoC entry point.

Runs the complete proof-of-concept:

  1. Baseline run   - rigid fixed-schedule BMS.
  2. AI run         - autonomous closed-loop agent (OSS LLM + MCP tools),
                      writing AI-modified .idf snapshots per simulated day.
  3. Analysis       - KPIs, savings comparison, and the visual dashboard.

Usage::

    python -m src.main                 # defaults from config/settings.yaml
    python -m src.main --days 3 --summer
    python -m src.main --engine physics --no-llm
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from .agent.orchestrator import AgentOrchestrator
from .config import load_config
from .control.closed_loop import BaselineController, run_closed_loop
from .control.metrics import compare, compute_kpis
from .dashboard.dashboard import generate_dashboard
from .simulation.energyplus_engine import create_engine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eco-Loop Building Agents PoC")
    p.add_argument("--days", type=int, help="simulation horizon (days)")
    p.add_argument("--engine", choices=["auto", "energyplus", "physics"],
                   help="simulation engine selection")
    p.add_argument("--summer", action="store_true", help="use a cooling-season week")
    p.add_argument("--no-llm", action="store_true", help="force heuristic policy")
    p.add_argument("--model", type=str, help="override OSS LLM model name")
    p.add_argument("--config", type=str, default=None, help="path to settings.yaml")
    return p.parse_args()


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    if args.days:
        cfg["simulation"]["days"] = args.days
    if args.engine:
        cfg["simulation"]["engine"] = args.engine
    if args.summer:
        cfg["simulation"]["location"]["summer"] = True
    if args.no_llm:
        cfg["llm"]["enabled"] = False
    if args.model:
        cfg["llm"]["model"] = args.model


def _banner(text: str) -> None:
    print("\n" + "=" * 68)
    print(f"  {text}")
    print("=" * 68)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    apply_overrides(cfg, args)

    _banner("ECO-LOOP BUILDING AGENTS - Autonomous Closed-Loop Control PoC")

    # ---- 1. Baseline -------------------------------------------------- #
    baseline_engine = create_engine(cfg)
    baseline_ctrl = BaselineController(cfg)
    print(f"\nEngine        : {baseline_engine.name}")
    print(f"Horizon       : {cfg['simulation']['days']} days "
          f"@ {cfg['simulation']['control_interval_minutes']} min control interval")
    _banner("PHASE 1/3  Baseline run (rigid fixed 21/24 C schedule)")
    baseline_records = run_closed_loop(
        baseline_engine, baseline_ctrl.decide, cfg, label="baseline"
    )

    # ---- 2. AI closed loop ------------------------------------------- #
    ai_engine = create_engine(cfg)
    agent = AgentOrchestrator(cfg)
    print(f"\nCognitive brain: {agent.brain()}")
    _banner("PHASE 2/3  AI closed-loop run (sensors -> LLM/tools -> setpoints)")
    ai_records = run_closed_loop(
        ai_engine, agent.decide, cfg, label="ai-loop",
        write_runtime_idf_snapshots=True,
    )

    # ---- 3. Analysis + dashboard ------------------------------------- #
    _banner("PHASE 3/3  Analysis + dashboard")
    baseline_kpis = compute_kpis(baseline_records, cfg)
    ai_kpis = compute_kpis(ai_records, cfg)
    comparison = compare(baseline_kpis, ai_kpis)

    meta = {
        "engine": baseline_engine.name,
        "brain": agent.brain(),
        "days": cfg["simulation"]["days"],
        "control_interval_min": cfg["simulation"]["control_interval_minutes"],
        "llm_calls": agent.llm_calls,
        "llm_successes": agent.llm_successes,
    }
    outputs = generate_dashboard(
        baseline_records, ai_records, baseline_kpis, ai_kpis, comparison, cfg, meta
    )

    _print_summary(baseline_kpis, ai_kpis, comparison, outputs)


def _print_summary(baseline_kpis, ai_kpis, comparison, outputs) -> None:
    _banner("RESULTS")
    print(f"{'Metric':<26}{'Baseline':>14}{'AI loop':>14}{'Saved':>12}")
    print("-" * 66)
    rows = [
        ("HVAC energy (kWh)", baseline_kpis["hvac_kwh"], ai_kpis["hvac_kwh"], f"{comparison['hvac_savings_pct']}%"),
        ("Total energy (kWh)", baseline_kpis["total_kwh"], ai_kpis["total_kwh"], f"{comparison['energy_savings_pct']}%"),
        ("Cost (USD)", baseline_kpis["total_cost_usd"], ai_kpis["total_cost_usd"], f"{comparison['cost_savings_pct']}%"),
        ("Carbon (kg)", baseline_kpis["total_carbon_kg"], ai_kpis["total_carbon_kg"], f"{comparison['carbon_savings_pct']}%"),
        ("Peak demand (kW)", baseline_kpis["peak_demand_kw"], ai_kpis["peak_demand_kw"], f"{comparison['peak_demand_reduction_pct']}%"),
    ]
    for name, b, a, s in rows:
        print(f"{name:<26}{b:>14}{a:>14}{s:>12}")
    print("-" * 66)
    print(f"{'Comfort compliance (occ)':<26}{baseline_kpis['comfort_compliance_pct']:>13}%"
          f"{ai_kpis['comfort_compliance_pct']:>13}%"
          f"{comparison['comfort_delta_pct_points']:>+11} pts")
    print(f"{'Mean occupied PMV':<26}{baseline_kpis['mean_occupied_pmv']:>14}"
          f"{ai_kpis['mean_occupied_pmv']:>14}")

    print("\nHeadline:")
    print(f"  * HVAC electricity cut {comparison['hvac_savings_pct']}% "
          f"({comparison['hvac_kwh_saved']} kWh); total site energy down "
          f"{comparison['energy_savings_pct']}% ({comparison['kwh_saved']} kWh)")
    print(f"  * {comparison['cost_savings_pct']}% lower cost, "
          f"{comparison['carbon_savings_pct']}% less carbon")
    print(f"  * Thermal comfort maintained at {ai_kpis['comfort_compliance_pct']}% "
          f"of occupied intervals "
          f"({comparison['comfort_delta_pct_points']:+} pts vs baseline)")

    _banner("DELIVERABLES WRITTEN")
    print(f"  Dashboard (open in browser): {outputs['html']}")
    print(f"  Summary JSON              : {outputs['summary_json']}")
    print(f"  Baseline run log (CSV)    : {outputs['baseline_csv']}")
    print(f"  AI run log (CSV)          : {outputs['ai_csv']}")
    print(f"  AI-modified IDFs          : models/runtime/*.idf")
    print()


if __name__ == "__main__":
    main()
