# System Architecture — Eco-Loop Building Agents

> A live, autonomous closed-loop control pipeline that pairs a physics-based
> building energy simulation with an open-source LLM agent to cut energy, cost
> and carbon while preserving thermal comfort.

---

## 1. High-level architecture

```mermaid
flowchart LR
    subgraph SIM["Simulation Engine"]
        EP[EnergyPlus<br/>runtime API]:::opt
        PHY[Physics 2R2C<br/>fallback engine]
    end
    subgraph BUS["Communication Bus (typed dataclasses)"]
        S[SensorSnapshot]
        G[GridContext]
        A[ControlAction]
    end
    subgraph AGENT["Cognitive Engine"]
        ORCH[Agent Orchestrator]
        TOOLS[Agentic Tools /<br/>MCP Server]
        LLM[OSS LLM<br/>Llama3 / Mistral / Qwen]:::opt
    end

    SIM -- FEEDBACK --> S --> ORCH
    SIM -- context --> G --> ORCH
    ORCH -- calls --> TOOLS
    ORCH -- reasons via --> LLM
    ORCH -- REASONING --> A
    A -- FORWARD INJECTION --> SIM

    classDef opt stroke-dasharray: 5 5;
```

The loop runs every **control interval** (default 30 min of simulated time):

1. **Feedback** — the engine streams a `SensorSnapshot` (zone temp, PMV/PPD,
   CO₂, HVAC power, cumulative kWh) plus a `GridContext` (tariff tier, price,
   marginal carbon intensity).
2. **Reasoning** — the orchestrator digests telemetry, calls the agentic tools,
   and asks the LLM for the optimal action.
3. **Control** — the LLM returns dynamic setpoints + ECMs as a `ControlAction`.
4. **Forward injection** — the action is written straight back into the live
   engine (EnergyPlus actuators, or the physics integrator), closing the loop.

---

## 2. Tool-calling architecture

The agent never manipulates the simulation directly — it acts **only** through a
small, well-typed tool surface (`src/mcp/tools.py`). The *same* `ToolRegistry`
backs two transports:


| Transport           | When used          | Entry point                |
| --------------------- | -------------------- | ---------------------------- |
| In-process registry | Default (zero-dep) | `ToolRegistry.call()`      |
| **MCP server**      | `pip install mcp`  | `python -m src.mcp.server` |

Tools exposed:


| Tool               | Purpose                                                                     |
| -------------------- | ----------------------------------------------------------------------------- |
| `get_targets`      | Comfort band, temp bands, peak-demand ceiling, CO₂ ceiling                 |
| `evaluate_comfort` | Fanger PMV/PPD for a candidate zone temperature                             |
| `recommend_ecm`    | Expert-policy setpoints + named ECMs (the LLM leverages/improves this)      |
| `validate_action`  | Clamps a proposed action to safe limits, enforces dead-band & comfort guard |

Because comfort physics (`evaluate_comfort`) and the expert policy
(`recommend_ecm`) are *tools*, the LLM reasons over **grounded evidence**
instead of hallucinating thermodynamics. `validate_action` is the safety net:
every LLM proposal is clamped before injection.

---

## 3. Prompt engineering strategy

- **Role + hard constraints** in the system prompt (`src/agent/prompts.py`):
  comfort-first when occupied, deep setback when empty, pre-condition before
  arrival, shift load off peak/high-carbon periods — *never* at the expense of
  occupied comfort.
- **Structured, pre-digested state**, not raw logs. The user prompt is a compact
  JSON object (building state + grid + targets + tool results). This is the key
  decision that keeps prompts short and reasoning reliable.
- **Tool results embedded** — the model sees the comfort evaluation and the
  expert recommendation, so its job is to *ratify or refine*, a much easier and
  more reliable task than open-ended control.
- **Strict JSON output contract** via Ollama `format=json`, parsed and validated;
  malformed replies are rejected and the loop self-corrects.

---

## 4. Prompt-latency management

Long horizons mean thousands of decisions, so latency is a first-class concern:

1. **Low temperature (0.1)** + tiny prompts ⇒ short, fast generations.
2. **Per-call timeout** (`llm.timeout_seconds`) — a slow generation is abandoned
   and the deterministic expert policy takes over for that interval. The loop
   never blocks.
3. **Health-probe caching** — the LLM endpoint is probed once; if it is down the
   agent runs pure-heuristic with **zero** network latency.
4. **Bounded retries** (`llm.max_retries`) prevent latency blow-ups on flaky
   responses.
5. Decision latency is measured per interval and reported in the dashboard
   (`mean_decision_latency_ms`).

---

## 5. Handling lengthy simulation logs

EnergyPlus emits verbose, high-frequency output that would overflow any context
window. Our approach:

- **Tools digest, the LLM decides.** Raw timestep telemetry is reduced by the
  engine/tools to a handful of scalars before it ever reaches the model.
- **Control interval decimation** — the agent decides on a coarser cadence
  (30 min) than the physics sub-step (15 min), so it sees aggregated state.
- **Metric extraction over log scraping** — sensors are read through typed API
  handles / dataclasses, never by parsing `.err`/`.eso` text.
- On the real EnergyPlus path, only the specific `Output:Variable` /
  `Output:Meter` handles the agent needs are read via the data-exchange API.

---

## 6. Self-correction & robustness (System Integration)

- Every LLM action passes through `validate_action` (safety clamp + dead-band +
  occupied-comfort guard). Unsafe proposals are corrected or discarded.
- Any failure — LLM offline, timeout, malformed JSON, comfort-guard trip —
  **degrades gracefully** to the expert heuristic. The pipeline cannot crash
  from the cognitive layer.
- The engine layer degrades the same way: EnergyPlus → physics fallback if the
  runtime API, IDF, or weather file are unavailable.

This layered fallback is what lets the loop run for an extended horizon without
crashing (Evaluation Criterion #1).

---

## 7. EnergyPlus integration

`src/simulation/energyplus_engine.py` bridges the callback-driven EnergyPlus
runtime API to our synchronous step loop using a background thread + two
queues (a standard co-simulation pattern):

- On `end_zone_timestep`, the callback reads sensors via `data_exchange`
  handles, publishes a `SensorSnapshot`, and blocks for the next `ControlAction`.
- The main loop consumes the snapshot, decides, and pushes the action back; the
  callback writes it to the heating/cooling **actuators** and resumes.
- IDF setpoint schedules are rewritten at runtime (`idf_manager.py`) producing
  `models/runtime/eco_loop_day_XX.idf` — the AI-modified models.

When EnergyPlus is not installed, the **2R2C physics engine** reproduces the
same observable interface (temperatures, PMV, kWh), so the closed loop is fully
demonstrable on any machine.

### Physics model

A two-capacitance / two-resistance lumped network:

$$
C_{air}\frac{dT_{air}}{dt} = \frac{T_{out}-T_{air}}{R_{env}} + \frac{T_{mass}-T_{air}}{R_{mass}} + Q_{int} + Q_{solar} + Q_{hvac}

$$

$$
C_{mass}\frac{dT_{mass}}{dt} = \frac{T_{air}-T_{mass}}{R_{mass}} + Q_{solar,rad}

$$

HVAC uses an ideal-loads controller (like EnergyPlus `IdealLoadsAirSystem`) that
only actuates when the free-float temperature would leave the dead-band;
electrical energy is `|Q_hvac| / COP`. Comfort is the full Fanger PMV/PPD model
(ISO 7730), identical to EnergyPlus's Fanger comfort output.

---

## 8. Energy Conservation Measures (ECMs)


| ECM                                 | Trigger                     | Effect                                                   |
| ------------------------------------- | ----------------------------- | ---------------------------------------------------------- |
| `unoccupied_setback`                | Space empty                 | Wide dead-band (15.5/28.5 °C), lights off               |
| `pre_occupancy_conditioning`        | ≤90 min to arrival         | Gentle pre-heat/pre-cool using thermal mass              |
| `pre_occupancy_final_ramp`          | ≤30 min to arrival         | Restore full comfort band before arrival                 |
| `occupancy_linked_lighting`         | Occupied                    | Lighting scales with headcount                           |
| `peak_{heating,cooling}_relaxation` | On-peak price / high carbon | Single-sided setpoint easing within comfort band         |
| `thermal_mass_precooling`           | Pre-evening, cooling season | Pre-cool the slab to coast through the carbon/price peak |

The **baseline** applies none of these: a rigid 21/24 °C schedule with lights on
all business hours — the legacy BMS behaviour the agent beats.
