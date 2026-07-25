# Eco-Loop Building Agents 🏢🤖

**An autonomous, closed-loop "Physical AI" controller for smart buildings.**
It pairs a high-fidelity building energy simulation (**EnergyPlus**, with a
self-contained physics fallback) with an **open-source LLM** agent that reads
live sensor data, reasons through **MCP / agentic tools**, and injects optimal
setpoints back into the running simulation — proving quantifiable energy, cost
and carbon savings while protecting occupant comfort.

> Built for the *Eco-Loop Building Agents* hackathon challenge.

---

## ✨ What it does

```
 EnergyPlus / Physics ──▶ sensors (temp, PMV, CO₂, kWh, grid) ──▶ LLM + tools
        ▲                                                              │
        └──────────────  dynamic setpoints & ECMs  ◀───────────────────┘
```

- **Closed-loop control** — Feedback → Reasoning → Control → Forward-injection,
  every 30 min of simulated time, over a multi-day horizon.
- **Open-source LLM brain** — Llama 3 / Mistral / Qwen via a local **Ollama**
  server, using strict-JSON tool-augmented prompting.
- **MCP tool layer** — comfort evaluation, expert ECM recommendation, and a
  safety validator, exposed both in-process and over the **Model Context
  Protocol**.
- **Runs anywhere** — if EnergyPlus, Ollama, or the `mcp` package are missing,
  the system degrades gracefully (physics engine + heuristic policy) and still
  produces the full dashboard.
- **Quantitative dashboard** — a self-contained HTML report with charts, a KPI
  table, and CSV/JSON exports proving % savings vs. baseline.

---

## 🚀 Quick start

```bash
cd eco-loop-building-agents

# 1. Install (only lightweight deps are required)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full PoC (baseline + AI + dashboard)
python -m src.main

# 3. Open the dashboard
open results/dashboard.html      # macOS  (use xdg-open on Linux)
```

That's it — the run works out of the box with **no EnergyPlus and no LLM**
(physics engine + expert policy). To unlock the full experience, add either or
both below.

### Optional: real open-source LLM (Ollama)

```bash
# install Ollama from https://ollama.com, then:
ollama pull llama3.1        # or: mistral, qwen2.5
ollama serve                # serves http://localhost:11434
python -m src.main          # the agent now reasons with the LLM
```

### Optional: real EnergyPlus

```bash
# install EnergyPlus (https://energyplus.net), ensure `pyenergyplus` is importable,
# drop a weather file next to the model:
cp /path/to/weather.epw models/
python -m src.main --engine energyplus
```

### Optional: expose tools over MCP

```bash
pip install mcp
python -m src.mcp.server     # serves the agent tools over MCP (stdio)
```

---

## 🎛️ CLI options

```bash
python -m src.main --days 3            # shorter horizon
python -m src.main --summer            # cooling-season week
python -m src.main --no-llm            # force the deterministic expert policy
python -m src.main --engine physics    # skip EnergyPlus auto-detection
python -m src.main --model mistral     # pick a different Ollama model
```

All defaults live in [`config/settings.yaml`](config/settings.yaml) — targets,
tariff, carbon curve, building parameters, and LLM settings.

---

## 📦 Outputs (written to `results/`)

| File | Description |
|------|-------------|
| `dashboard.html` | **Quantitative Savings Dashboard** (open in a browser) |
| `summary.json` | KPIs + baseline-vs-AI comparison |
| `baseline_run.csv`, `ai_run.csv` | Full per-interval run logs |
| `energy_comparison.png`, `temperature_comfort.png`, `pmv_comfort.png`, `ai_control_strategy.png`, `savings_summary.png` | Individual charts |
| `models/runtime/eco_loop_day_XX.idf` | **AI-modified building models** generated at runtime |

---

## 🗂️ Project structure

```
eco-loop-building-agents/
├── config/settings.yaml          # single source of truth for all parameters
├── models/
│   ├── baseline.idf              # base EnergyPlus model (Deliverable #2)
│   └── runtime/                  # AI-modified .idf snapshots (runtime)
├── src/
│   ├── main.py                   # entry point: baseline → AI → dashboard
│   ├── schema.py                 # typed communication bus (dataclasses)
│   ├── config.py                 # YAML config loader
│   ├── simulation/               # EnergyPlus wrapper + physics engine + PMV + IDF I/O
│   ├── agent/                    # OSS LLM client, prompts, orchestrator
│   ├── mcp/                      # agentic tools + MCP server
│   ├── control/                  # closed-loop runner + KPI metrics
│   └── dashboard/                # charts + HTML/CSV/JSON reporting
├── docs/ARCHITECTURE.md          # System Architecture Document (Deliverable #4)
├── requirements.txt
└── run.sh                        # one-shot convenience script
```

---

## ✅ Deliverables mapping

| Hackathon deliverable | Where |
|-----------------------|-------|
| 1. Fully functional source code | `src/` (EnergyPlus wrapper, LLM orchestration, comms bus) |
| 2. Building models (.idf) | `models/baseline.idf` + `models/runtime/*.idf` |
| 3. Quantitative savings dashboard | `results/dashboard.html` (+ CSV/JSON) |
| 4. System architecture document | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| 5. PoC demonstration video | record `python -m src.main` + the dashboard |

---

## 🧠 How the AI saves energy (without hurting comfort)

The baseline is a rigid BMS: a fixed 21/24 °C setpoint 24/7 with lights on all
business hours. The agent instead applies **Energy Conservation Measures**:
deep unoccupied setback, occupancy-linked lighting, pre-occupancy conditioning
using thermal mass, and single-sided setpoint relaxation during on-peak /
high-carbon periods — always keeping predicted PMV inside the comfort band while
occupied. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full policy,
tool-calling design, and prompt/latency strategy.
