"""Quantitative Savings Dashboard (Deliverable #3).

Renders the baseline-vs-AI comparison as:

* PNG charts (energy, temperature/comfort, PMV, AI control strategy, savings)
* a self-contained ``dashboard.html`` (charts embedded as base64 + KPI tables)
* CSV exports of both run logs and a ``summary.json``

Uses matplotlib with the non-interactive ``Agg`` backend so it renders in any
headless environment.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..schema import StepRecord  # noqa: E402

_BASE = "#7f8c8d"
_AI = "#27ae60"
_ACCENT = "#2980b9"
_WARN = "#e67e22"


def _df(records: List[StepRecord]) -> pd.DataFrame:
    df = pd.DataFrame([r.flatten() for r in records])
    df["hours"] = df["sim_minutes"] / 60.0
    return df


def generate_dashboard(
    baseline_records: List[StepRecord],
    ai_records: List[StepRecord],
    baseline_kpis: Dict[str, Any],
    ai_kpis: Dict[str, Any],
    comparison: Dict[str, Any],
    cfg: Dict[str, Any],
    meta: Dict[str, Any],
) -> Dict[str, str]:
    out_dir = cfg["output"]["results_dir"]
    os.makedirs(out_dir, exist_ok=True)

    base_df = _df(baseline_records)
    ai_df = _df(ai_records)

    # CSV + JSON exports.
    base_df.to_csv(os.path.join(out_dir, "baseline_run.csv"), index=False)
    ai_df.to_csv(os.path.join(out_dir, "ai_run.csv"), index=False)
    summary = {
        "meta": meta,
        "baseline_kpis": baseline_kpis,
        "ai_kpis": ai_kpis,
        "comparison": comparison,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    charts = [
        ("Cumulative Energy", _chart_energy(base_df, ai_df, out_dir)),
        ("Zone Temperature & Comfort", _chart_temperature(base_df, ai_df, cfg, out_dir)),
        ("Thermal Comfort (PMV)", _chart_pmv(base_df, ai_df, cfg, out_dir)),
        ("AI Control Strategy", _chart_strategy(ai_df, out_dir)),
        ("Savings Summary", _chart_savings(comparison, out_dir)),
    ]

    html_path = _write_html(
        charts, baseline_kpis, ai_kpis, comparison, meta, out_dir
    )
    return {
        "html": html_path,
        "summary_json": os.path.join(out_dir, "summary.json"),
        "baseline_csv": os.path.join(out_dir, "baseline_run.csv"),
        "ai_csv": os.path.join(out_dir, "ai_run.csv"),
    }


# --------------------------------------------------------------------- #
# Individual charts
# --------------------------------------------------------------------- #
def _chart_energy(base_df, ai_df, out_dir) -> str:
    base_cum = base_df["energy_step_kwh"].cumsum()
    ai_cum = ai_df["energy_step_kwh"].cumsum()
    base_hvac = base_df["hvac_energy_step_kwh"].cumsum()
    ai_hvac = ai_df["hvac_energy_step_kwh"].cumsum()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(base_df["hours"], base_cum, color=_BASE, lw=2.2, label="Total - baseline")
    ax.plot(ai_df["hours"], ai_cum, color=_AI, lw=2.2, label="Total - AI")
    ax.fill_between(ai_df["hours"], ai_cum, base_cum, color=_AI, alpha=0.10)
    ax.plot(base_df["hours"], base_hvac, color=_BASE, lw=1.5, ls="--", label="HVAC - baseline")
    ax.plot(ai_df["hours"], ai_hvac, color="#16a085", lw=1.5, ls="--", label="HVAC - AI")
    ax.set_xlabel("Simulated time (hours)")
    ax.set_ylabel("Cumulative electricity (kWh)")
    ax.set_title("Cumulative Energy: Baseline vs AI (total + HVAC-only)")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    if len(base_cum) and base_cum.iloc[-1]:
        saved_pct = 100 * (base_cum.iloc[-1] - ai_cum.iloc[-1]) / base_cum.iloc[-1]
        ax.annotate(
            f"{saved_pct:.1f}% total saved",
            xy=(ai_df["hours"].iloc[-1], ai_cum.iloc[-1]),
            xytext=(-110, 18), textcoords="offset points",
            color=_AI, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=_AI),
        )
    return _save(fig, out_dir, "energy_comparison.png")


def _chart_temperature(base_df, ai_df, cfg, out_dir) -> str:
    lo, hi = cfg["targets"]["occupied_temp_band_c"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhspan(lo, hi, color=_AI, alpha=0.10, label=f"Comfort band {lo}-{hi} C")
    ax.plot(base_df["hours"], base_df["outdoor_temp_c"], color=_ACCENT, lw=1.0,
            ls=":", label="Outdoor")
    ax.plot(base_df["hours"], base_df["zone_temp_c"], color=_BASE, lw=1.6, label="Zone (baseline)")
    ax.plot(ai_df["hours"], ai_df["zone_temp_c"], color=_AI, lw=1.6, label="Zone (AI)")
    # Shade occupied periods.
    _shade_occupancy(ax, ai_df)
    ax.set_xlabel("Simulated time (hours)")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Zone Temperature vs Comfort Band (occupied periods shaded)")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, out_dir, "temperature_comfort.png")


def _chart_pmv(base_df, ai_df, cfg, out_dir) -> str:
    lo, hi = cfg["targets"]["pmv_comfort_band"]
    bo = base_df[base_df["occupancy"] > 0]
    ao = ai_df[ai_df["occupancy"] > 0]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhspan(lo, hi, color=_AI, alpha=0.12, label=f"Comfort band [{lo}, {hi}]")
    ax.scatter(bo["hours"], bo["pmv"], s=10, color=_BASE, alpha=0.6, label="Baseline (occupied)")
    ax.scatter(ao["hours"], ao["pmv"], s=10, color=_AI, alpha=0.7, label="AI (occupied)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Simulated time (hours)")
    ax.set_ylabel("Predicted Mean Vote (PMV)")
    ax.set_title("Thermal Comfort During Occupancy (closer to 0 = better)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, out_dir, "pmv_comfort.png")


def _chart_strategy(ai_df, out_dir) -> str:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(ai_df["hours"], ai_df["action_heating_setpoint_c"], color=_WARN, lw=1.6, label="Heating SP")
    ax1.plot(ai_df["hours"], ai_df["action_cooling_setpoint_c"], color=_ACCENT, lw=1.6, label="Cooling SP")
    ax1.plot(ai_df["hours"], ai_df["zone_temp_c"], color=_AI, lw=1.2, alpha=0.8, label="Zone temp")
    _shade_occupancy(ax1, ai_df)
    ax1.set_ylabel("Temperature (C)")
    ax1.set_title("AI Control Strategy: Dynamic Setpoints vs Occupancy & Grid")
    ax1.legend(loc="upper right", ncol=3, fontsize=8)
    ax1.grid(alpha=0.3)

    ax2b = ax2.twinx()
    ax2.plot(ai_df["hours"], ai_df["grid_carbon_intensity_gco2_per_kwh"], color="#8e44ad",
             lw=1.3, label="Grid carbon")
    ax2b.step(ai_df["hours"], ai_df["grid_electricity_price_usd_per_kwh"], color=_WARN,
              lw=1.2, where="post", label="Price")
    ax2.set_ylabel("Carbon (gCO2/kWh)", color="#8e44ad")
    ax2b.set_ylabel("Price ($/kWh)", color=_WARN)
    ax2.set_xlabel("Simulated time (hours)")
    ax2.grid(alpha=0.3)
    return _save(fig, out_dir, "ai_control_strategy.png")


def _chart_savings(comparison, out_dir) -> str:
    labels = ["HVAC\nenergy", "Total\nenergy", "Cost", "Carbon", "Peak\ndemand"]
    values = [
        comparison["hvac_savings_pct"],
        comparison["energy_savings_pct"],
        comparison["cost_savings_pct"],
        comparison["carbon_savings_pct"],
        comparison["peak_demand_reduction_pct"],
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, values, color=[_AI, "#16a085", _ACCENT, "#8e44ad", _WARN])
    ax.set_ylabel("Reduction vs baseline (%)")
    ax.set_title("Quantified Savings from AI Closed-Loop Control")
    ax.axhline(0, color="k", lw=0.8)
    for b, v in zip(bars, values):
        ax.annotate(f"{v:.1f}%", xy=(b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 4 if v >= 0 else -14), textcoords="offset points",
                    ha="center", fontweight="bold")
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, out_dir, "savings_summary.png")


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
def _shade_occupancy(ax, df) -> None:
    occ = df["occupancy"].values
    hrs = df["hours"].values
    start = None
    for i, o in enumerate(occ):
        if o > 0 and start is None:
            start = hrs[i]
        elif o == 0 and start is not None:
            ax.axvspan(start, hrs[i], color="#f1c40f", alpha=0.08)
            start = None
    if start is not None:
        ax.axvspan(start, hrs[-1], color="#f1c40f", alpha=0.08)


def _save(fig, out_dir, name) -> str:
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _img_b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def _write_html(charts, base_kpis, ai_kpis, comparison, meta, out_dir) -> str:
    rows = [
        ("HVAC energy (kWh)", base_kpis["hvac_kwh"], ai_kpis["hvac_kwh"], f"{comparison['hvac_savings_pct']}%"),
        ("Total energy (kWh)", base_kpis["total_kwh"], ai_kpis["total_kwh"], f"{comparison['energy_savings_pct']}%"),
        ("Total cost (USD)", base_kpis["total_cost_usd"], ai_kpis["total_cost_usd"], f"{comparison['cost_savings_pct']}%"),
        ("Total carbon (kg)", base_kpis["total_carbon_kg"], ai_kpis["total_carbon_kg"], f"{comparison['carbon_savings_pct']}%"),
        ("Peak demand (kW)", base_kpis["peak_demand_kw"], ai_kpis["peak_demand_kw"], f"{comparison['peak_demand_reduction_pct']}%"),
        ("Comfort compliance (%)", base_kpis["comfort_compliance_pct"], ai_kpis["comfort_compliance_pct"], f"{comparison['comfort_delta_pct_points']:+} pts"),
        ("Mean occupied PMV", base_kpis["mean_occupied_pmv"], ai_kpis["mean_occupied_pmv"], "-"),
        ("Mean occupied PPD (%)", base_kpis["mean_occupied_ppd"], ai_kpis["mean_occupied_ppd"], "-"),
    ]
    kpi_rows = "\n".join(
        f"<tr><td>{k}</td><td>{b}</td><td>{a}</td><td class='sav'>{s}</td></tr>"
        for k, b, a, s in rows
    )

    hero = (
        f"<div class='cards'>"
        f"<div class='card'><div class='big'>{comparison['hvac_savings_pct']}%</div>"
        f"<div class='lbl'>HVAC energy saved</div></div>"
        f"<div class='card'><div class='big'>{comparison['cost_savings_pct']}%</div>"
        f"<div class='lbl'>Cost saved</div></div>"
        f"<div class='card'><div class='big'>{comparison['carbon_savings_pct']}%</div>"
        f"<div class='lbl'>Carbon saved</div></div>"
        f"<div class='card'><div class='big'>{ai_kpis['comfort_compliance_pct']}%</div>"
        f"<div class='lbl'>Comfort kept</div></div>"
        f"</div>"
    )

    imgs = "\n".join(
        f"<section><h2>{title}</h2>"
        f"<img src='data:image/png;base64,{_img_b64(path)}'/></section>"
        for title, path in charts
    )

    meta_line = (
        f"Engine: <b>{meta.get('engine')}</b> &nbsp;|&nbsp; "
        f"Brain: <b>{meta.get('brain')}</b> &nbsp;|&nbsp; "
        f"Horizon: <b>{meta.get('days')} days</b> &nbsp;|&nbsp; "
        f"LLM action share: <b>{ai_kpis.get('llm_action_share_pct')}%</b> &nbsp;|&nbsp; "
        f"Mean decision latency: <b>{ai_kpis.get('mean_decision_latency_ms')} ms</b>"
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Eco-Loop Building Agents - Savings Dashboard</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0;background:#f5f7fa;color:#222}}
 header{{background:#0e2233;color:#fff;padding:26px 34px}}
 header h1{{margin:0 0 6px;font-size:24px}}
 header .meta{{color:#9fb3c8;font-size:13px}}
 .wrap{{max-width:1000px;margin:0 auto;padding:24px 20px 60px}}
 .cards{{display:flex;gap:14px;flex-wrap:wrap;margin:22px 0}}
 .card{{flex:1;min-width:150px;background:#fff;border-radius:12px;padding:18px;
        box-shadow:0 2px 8px rgba(0,0,0,.06);text-align:center}}
 .card .big{{font-size:34px;font-weight:800;color:#27ae60}}
 .card .lbl{{color:#667;font-size:13px;margin-top:4px}}
 table{{width:100%;border-collapse:collapse;background:#fff;border-radius:12px;
        overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
 th,td{{padding:11px 14px;text-align:left;border-bottom:1px solid #eef1f4;font-size:14px}}
 th{{background:#eef3f8;font-weight:700}}
 td.sav{{font-weight:700;color:#27ae60}}
 section{{background:#fff;border-radius:12px;padding:18px;margin:20px 0;
          box-shadow:0 2px 8px rgba(0,0,0,.06)}}
 section h2{{margin:0 0 12px;font-size:17px;color:#0e2233}}
 img{{width:100%;height:auto;border-radius:8px}}
 h2.sec{{margin-top:34px;color:#0e2233}}
</style></head>
<body>
<header>
  <h1>Eco-Loop Building Agents - Quantitative Savings Dashboard</h1>
  <div class="meta">{meta_line}</div>
</header>
<div class="wrap">
  {hero}
  <h2 class="sec">Key Performance Indicators</h2>
  <table>
    <tr><th>Metric</th><th>Baseline</th><th>AI closed-loop</th><th>Improvement</th></tr>
    {kpi_rows}
  </table>
  <h2 class="sec">Visual Analysis</h2>
  {imgs}
</div>
</body></html>
"""
    path = os.path.join(out_dir, "dashboard.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path
