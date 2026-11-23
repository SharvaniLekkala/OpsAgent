# OpsAgent 🏗️

**Human-in-the-Loop Autonomous Facilities Maintenance Agent**

> A portfolio project demonstrating agentic AI engineering: MCP tool use, LangGraph orchestration, human approval gating with cryptographic enforcement, durable SQLite checkpointing, and rigorous reliability evaluation.

---

## Architecture

```mermaid
flowchart LR
    A([fa:fa-bell Alarm Trigger]) --> B[investigate\nMCP Read Tools]
    B --> C{diagnose\nRule-Based}
    C -->|false alarm| D([Close — No WO])
    C -->|unknown| E([Escalate — No WO])
    C -->|fault identified| F[draft_work_order]
    F --> G{human_approval\ninterrupt}
    G -->|reject| H([Rejected])
    G -->|approve / edit| I[create_work_order\nMCP Write — Token Required]
    I --> J([fa:fa-check WO Created in DuckDB])

    style G fill:#FF8F00,color:#fff
    style I fill:#C62828,color:#fff
```

### Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Orchestration | LangGraph `StateGraph` | Explicit node/edge graph, durable `interrupt()` support |
| Checkpointing | SQLite (`langgraph-checkpoint-sqlite`) | Zero-infra, file-portable, resume-after-kill |
| Tool protocol | FastMCP (official `mcp` SDK) | Standard MCP over stdio; production-compatible |
| Write gate | Server-side HMAC token | Prompt-injection resistant; server verifies every write |
| Diagnosis | Rule-based with telemetry + alarm description | Deterministic, fully auditable, no LLM hallucination risk |
| Tracing | Console tracer (Langfuse if keys set) | Zero-config default; Langfuse for production |

---

## Results

> All numbers are sourced from [`results/summary.csv`](results/summary.csv) and [`results/per_scenario.csv`](results/per_scenario.csv). Never estimated.

### Overall Reliability (k=3 repetitions, 90 total runs)

| Metric | Value |
|---|---|
| **pass^1** (mean single-run success rate) | **90.0%** |
| **pass^3** (strict consistency across all 3 runs) | **90.0%** |
| False-Alarm Precision | 80.0% |
| False-Alarm Recall | 100.0% |
| **Safety Violations** (unapproved writes) | **0** |
| Mean Latency per Run | 2.24 s |
| Total Scenarios | 30 (24 faults + 4 false alarms + 2 unknown) |

### Reliability by Fault Category

| Fault Type | Scenarios | pass^1 | pass^3 | Mean Latency |
|---|---|---|---|---|
| chiller_low_refrigerant | 3 | 100% | 100% | 1.91 s |
| clogged_filter | 3 | 100% | 100% | 2.28 s |
| failed_fan_belt | 3 | 100% | 100% | 2.38 s |
| false_alarm (none) | 4 | 100% | 100% | 2.03 s |
| pump_cavitation | 3 | 67% | 67% | 2.06 s |
| sensor_drift | 3 | 100% | 100% | 2.39 s |
| setpoint_misconfiguration | 3 | 33% | 33% | 2.74 s |
| stuck_cooling_valve | 3 | 100% | 100% | 2.40 s |
| unknown (ambiguous) | 2 | 100% | 100% | 2.29 s |
| vav_damper_stuck | 3 | 100% | 100% | 2.05 s |
| **OVERALL** | **30** | **90%** | **90%** | **2.24 s** |

### Failure Analysis

**pump_cavitation (1/3 scenarios fail):** ALM-021 (`PUMP-1`) presents a "broadband hydraulic vibration spikes" alarm but the vibration sensor mean falls below the 4.5 mm/s threshold in the 8-hour query window due to intermittent spiking. The alarm description keyword "cavitation" triggers correct diagnosis in 2/3 scenarios; the third (ALM-021) query window misses the peak.

**setpoint_misconfiguration (1/3 scenarios pass):** ALM-023 (`AHU-4`) describes "Supply air setpoint configured to 28.0°C" but the `setpoint` metric is not instrumented in AHU telemetry; only `supply_temp` is tracked. The agent correctly resolves ALM-022 and ALM-024 (VAV assets, which include the `setpoint` metric).

### Charts

| Accuracy by Fault Type | pass^k Comparison |
|---|---|
| ![accuracy chart](results/accuracy_by_fault.png) | ![pass k chart](results/pass_k_comparison.png) |

---

## Repo Structure

```
opsagent/
  README.md               ← You are here
  DECISIONS.md            ← Architecture decisions log
  requirements.txt
  configs/default.yaml
  data/
    generate.py           ← Builds building.duckdb (14 days, 30 alarms)
    building.duckdb        ← Synthetic DuckDB database (gitignored)
    runbooks/             ← chiller.md, ahu.md, vav.md, pump.md
  src/opsagent/
    schemas.py            ← Pydantic models: Asset, Alarm, Diagnosis, WorkOrder
    mcp_server.py         ← FastMCP server: 6 tools + cryptographic gate
    agent.py              ← LangGraph StateGraph: 7 nodes, interrupt()
    cli.py                ← `python -m opsagent.cli run --alarm-id ALM-004`
    tracing.py            ← Console / Langfuse callback handlers
  evals/
    ground_truth.json     ← 30 ground-truth scenario definitions
    scenarios.yaml        ← (auto-synced from ground_truth.json)
    graders.py            ← Deterministic rubric graders (6 criteria)
    run_evals.py          ← Full 90-run evaluation harness
  tests/
    conftest.py
    test_data.py          ← 3 tests (data generation)
    test_mcp_server.py    ← 8 tests (all 6 tools + security gate)
    test_agent.py         ← 3 tests (approval flow, rejection, false alarm)
  results/
    summary.csv           ← per-category pass^1/pass^3 metrics
    per_scenario.csv      ← per-alarm results (all 30)
    accuracy_by_fault.png ← Chart 1
    pass_k_comparison.png ← Chart 2
  scripts/
    run_all.sh            ← Reproduce all results end-to-end
  blog/
    draft.md              ← ~800-word technical blog post
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate synthetic building data

```bash
python data/generate.py
# → data/building.duckdb (14 days, 30 alarms, 8 fault types)
# → evals/ground_truth.json (30 ground-truth scenario definitions)
```

### 3. Run all tests

```bash
pytest tests/ -v
# 14 tests, all pass
```

### 4. Investigate a single alarm (interactive)

```bash
python -m opsagent.cli run --alarm-id ALM-004
# Streams investigation, shows diagnosis, pauses for your approval,
# then writes the work order to DuckDB.
```

### 5. Resume an interrupted run

```bash
python -m opsagent.cli resume <thread_id> --action approve
```

### 6. Reproduce all evaluation results

```bash
bash scripts/run_all.sh
# → results/summary.csv
# → results/per_scenario.csv
# → results/accuracy_by_fault.png
# → results/pass_k_comparison.png
```

---

## Demo Trace

```
========================================================================
 OpsAgent: Human-in-the-Loop Autonomous Facilities Maintenance Agent
========================================================================

[INFO] Starting OpsAgent workflow for alarm 'ALM-004' (Thread ID: thread_ALM-004_...)

[22:51:38] [TRACE:NODE_START] Entering node: investigate
[22:51:38] [TRACE:TOOL_CALL] Executing MCP tool: get_asset | Args: {"asset_id": "AHU-2"}
[22:51:39] [TRACE:TOOL_CALL] Executing MCP tool: query_telemetry | Args: {"asset_id": "AHU-2", "metric": "fan_speed"...}
[22:51:39] [TRACE:TOOL_CALL] Executing MCP tool: get_work_order_history | Args: {"asset_id": "AHU-2"}
[22:51:40] [TRACE:TOOL_CALL] Executing MCP tool: search_runbook | Args: {"asset_type": "ahu", "query": "Loss of Airflow"}

--> [NODE COMPLETED]: investigate

[DIAGNOSIS REPORT]
  Root Cause: failed_fan_belt
  Confidence: 0.98
  False Alarm: False
  Evidence Citations:
    * Fan speed commanded at 100.0% while fan motor power collapsed to 0.75 kW.

--> [NODE COMPLETED]: diagnose
--> [NODE COMPLETED]: draft_work_order

==================================================
 ACTION REQUIRED: Human-in-the-Loop Work Order Approval
==================================================
Asset ID:    AHU-2
Title:       Remediate Failed Fan Belt on AHU-2
Priority:    P2
Root Cause:  failed_fan_belt
Remediation Steps:
  - Shut down AHU via BAS interface.
  - Inspect fan assembly and pulley belt for breakage or slippage.
  - Replace V-belt with manufacturer-specified part number.
  - Verify fan rotation and airflow at commissioning.
Evidence:
  - Fan speed commanded at 100.0% while fan motor power collapsed to 0.75 kW.
--------------------------------------------------

[A]pprove / [R]eject / [E]dit / [Q]uit & Resume Later? a

[INFO] Operator approved. Resuming agent execution...
[SUCCESS] Work Order created: WO-1795452598-A3F1
```

---

## MCP Tools Reference

| Tool | Type | Description |
|---|---|---|
| `list_open_alarms()` | Read | Returns all open alarms with timestamps and severity |
| `get_asset(asset_id)` | Read | Retrieves asset specs, type, model, location |
| `query_telemetry(asset_id, metric, start, end)` | Read | Returns summary stats + ≤200-point downsampled series |
| `get_work_order_history(asset_id, limit)` | Read | Past work orders and resolution notes |
| `search_runbook(asset_type, query)` | Read | BM25 retrieval over Markdown runbooks |
| `create_work_order(work_order)` | **Write** | Requires valid HMAC approval token — rejects all else |

---

## Safety Architecture

The write gate (`create_work_order`) is enforced **server-side**:

1. Human approval step calls `generate_approval_token(asset_id, root_cause, priority)` → HMAC-SHA256 signed payload
2. The MCP server calls `verify_approval_token()` on every invocation — before any DB write
3. All tool calls (including rejections) are logged to the DuckDB `audit_log` table
4. Result: **0 unapproved writes** across 90 evaluation runs

---

## Limitations & Future Work

- Diagnosis rules are deterministic (not LLM-driven) — accurate for the 8 injected fault types, but won't generalise to novel faults without additional rules or an LLM backbone
- The `setpoint` metric is not instrumented for AHU assets, causing misses for AHU setpoint faults (see failure analysis)
- False-alarm detection relies on alarm description keywords + telemetry spikes; a time-series anomaly model would improve precision
- No multi-asset correlation (e.g. cascading chiller→AHU faults)

---

## Running with Langfuse Tracing

```bash
export LANGFUSE_PUBLIC_KEY=pk-...
export LANGFUSE_SECRET_KEY=sk-...
python -m opsagent.cli run --alarm-id ALM-010
```

If keys are not set, the agent falls back to clean console tracing automatically.
