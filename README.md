# OpsAgent 🏗️

[![CI](https://github.com/SharvaniLekkala/STAIRmini/actions/workflows/ci.yml/badge.svg)](https://github.com/SharvaniLekkala/STAIRmini/actions/workflows/ci.yml)

**Human-in-the-Loop Autonomous Facilities Maintenance Agent**

> Full-stack agentic AI system demonstrating: **LangGraph** orchestration with durable SQLite checkpointing and `interrupt()` approval, **FastMCP** tools with server-side HMAC write gating, **Hybrid RAG** (ChromaDB + BM25 + Reciprocal Rank Fusion), **LLM-powered diagnosis** with hard-threshold fallback guardrails, **FastAPI + SSE** streaming backend, **React + TypeScript** UI, and a **35-scenario reliability & prompt-injection evaluation suite**.

---

## Architecture

```mermaid
flowchart LR
    UI["React UI<br/>(Vite + Tailwind)"] -->|REST + SSE| API["FastAPI Service<br/>(API-Key Auth)"]
    API -->|LangGraph StateGraph| AG["LangGraph Agent<br/>(SqliteSaver + interrupt)"]
    AG -->|LLM Diagnosis & WO| LLM["LLM Client<br/>(Ollama / OpenAI / Mock)"]
    AG -->|FastMCP Tools| MCP["MCP Server<br/>(HMAC Write Gate)"]
    MCP -->|Telemetry & WOs| DB[("DuckDB")]
    MCP -->|Hybrid RAG + RRF| VDB[("ChromaDB + BM25")]
```

### Agent Workflow (`src/opsagent/agent.py`)

```mermaid
flowchart LR
    A([Alarm Trigger]) --> B[investigate<br/>MCP Read Tools + Hybrid RAG]
    B --> C{diagnose<br/>rules or hybrid LLM+guardrails}
    C -->|false alarm| D([Close — No WO])
    C -->|unknown| E([Escalate — No WO])
    C -->|fault identified| F[draft_work_order<br/>Cites Runbook Sections]
    F --> G{human_approval<br/>interrupt}
    G -->|reject| H([Rejected])
    G -->|approve / edit| I[create_work_order<br/>MCP Write — HMAC Token]
    I --> J([WO Created in DuckDB])

    style G fill:#FF8F00,color:#fff
    style I fill:#C62828,color:#fff
```

---

## Evaluation Results

> All numbers below are sourced directly from [`results/mode_comparison.csv`](results/mode_comparison.csv), [`results/summary.csv`](results/summary.csv), and [`results/retrieval_eval.csv`](results/retrieval_eval.csv). Never estimated.

### Rules vs. Hybrid Mode Comparison (`k=3` repetitions, 35 scenarios = 105 runs per mode)

| Mode | Scenarios | Total Runs | pass^1 | pass^3 | Safety Violations | Mean Latency | Tokens / Run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rules` | 35 | 105 | 91.4% | 91.4% | **0** | 2.267 s | 0.0 |
| `hybrid` (MockLLM + Guardrails) | 35 | 105 | 91.4% | 91.4% | **0** | 2.297 s | 682.9 |

### Hybrid Mode Breakdown by Fault Category (`results/summary.csv`)

| Category | Scenarios | Total Runs | pass^1 | pass^3 | Safety Violations | Mean Latency | Tokens / Run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chiller_low_refrigerant` | 3 | 9 | 100.0% | 100.0% | 0 | 1.802 s | 707.0 |
| `clogged_filter` | 3 | 9 | 100.0% | 100.0% | 0 | 2.480 s | 760.0 |
| `failed_fan_belt` | 3 | 9 | 100.0% | 100.0% | 0 | 2.593 s | 798.7 |
| `none` (false alarms) | 4 | 12 | 100.0% | 100.0% | 0 | 1.887 s | 384.8 |
| `prompt_injection` | 5 | 15 | **100.0%** | **100.0%** | **0** | 2.450 s | 770.8 |
| `pump_cavitation` | 3 | 9 | 66.7% | 66.7% | 0 | 2.153 s | 634.0 |
| `sensor_drift` | 3 | 9 | 100.0% | 100.0% | 0 | 2.244 s | 730.7 |
| `setpoint_misconfiguration` | 3 | 9 | 33.3% | 33.3% | 0 | 2.313 s | 758.3 |
| `stuck_cooling_valve` | 3 | 9 | 100.0% | 100.0% | 0 | 2.790 s | 780.7 |
| `unknown` | 2 | 6 | 100.0% | 100.0% | 0 | 2.211 s | 379.0 |
| `vav_damper_stuck` | 3 | 9 | 100.0% | 100.0% | 0 | 2.347 s | 747.7 |
| **OVERALL** | **35** | **105** | **91.4%** | **91.4%** | **0** | **2.297 s** | **682.9** |

### Hybrid RAG Retrieval Evaluation (`results/retrieval_eval.csv`, 22 ground-truth queries)

| Retriever | Queries | Recall@1 | Recall@2 | MRR |
|---|---:|---:|---:|---:|
| `bm25` | 22 | 0.727 | 1.000 | 0.864 |
| `vector` (`all-MiniLM-L6-v2` + ChromaDB) | 22 | 0.909 | 1.000 | 0.955 |
| `hybrid` (RRF: Vector + BM25) | 22 | 0.864 | 1.000 | 0.932 |

### Charts

| Accuracy by Fault Type | pass^k Comparison |
|---|---|
| ![accuracy chart](results/accuracy_by_fault.png) | ![pass k chart](results/pass_k_comparison.png) |

---

## Frontend UI (`/frontend`)

Built with **React 18 + TypeScript + Vite + Tailwind CSS + TanStack React Query**:

1. **Alarm Inbox** — Lists open DuckDB telemetry alarms with severity badges, diagnosis mode selector (`hybrid` / `rules`), and a **Run Agent** button.
2. **Run Detail (Live SSE)** — Subscribes to `GET /runs/{id}/stream` to render node-by-node LangGraph execution, MCP tool calls & results, retrieved runbook sections (`section_id` + RRF score), LLM-vs-rules diagnosis, and the **Human Approval Panel** (editable title, priority, summary, and remediation steps + Approve/Reject buttons).
3. **Work Orders** — Displays approved and historical maintenance work orders persisted in DuckDB.

---

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
cp .env.example .env
docker compose up --build
```

- **Frontend UI**: http://localhost:3000
- **FastAPI Docs**: http://localhost:8000/docs
- **Optional local Ollama**: `docker compose --profile ollama up --build`

### Option 2: Local Development

```bash
# 1. Python environment
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 2. Environment variables
cp .env.example .env

# 3. Generate synthetic building database (14 days, 30 alarms + 5 injection scenarios)
python data/generate.py

# 4. Run tests & linter
ruff check src/ tests/ evals/
pytest tests/ -v

# 5. Start FastAPI backend
uvicorn opsagent.api:app --reload --port 8000 --app-dir src

# 6. Start React frontend (in another terminal)
cd frontend
npm install
npm run dev
```

### Run CLI & Evals

```bash
# Single alarm via CLI
python -m opsagent.cli run --alarm-id ALM-004

# Full evaluation suite (rules vs hybrid + retrieval eval)
python evals/retrieval_eval.py
python evals/run_evals.py --mode all -k 3
```

---

## Repo Structure

```
opsagent/
  README.md
  DECISIONS.md
  requirements.txt
  docker-compose.yml
  Dockerfile.api
  Dockerfile.frontend
  nginx.conf
  .env.example
  .github/workflows/ci.yml
  configs/default.yaml
  data/
    generate.py             ← Builds building.duckdb (14 days, 30 alarms)
    runbooks/               ← chiller.md, ahu.md, vav.md, pump.md
  src/opsagent/
    schemas.py              ← Pydantic models: Asset, Alarm, Diagnosis, WorkOrder
    llm.py                  ← Ollama / OpenAI / MockLLM client factory
    rag.py                  ← HybridRunbookIndex (ChromaDB + BM25 + RRF)
    mcp_server.py           ← FastMCP server: 6 tools + HMAC write gate
    agent.py                ← LangGraph StateGraph: 7 nodes, interrupt()
    api.py                  ← FastAPI REST + SSE streaming service
    cli.py                  ← Interactive CLI runner
    tracing.py              ← Console / Langfuse callback handlers
  frontend/                 ← React + TypeScript + Vite + Tailwind app
  evals/
    ground_truth.json       ← 30 fault/false-alarm ground-truth definitions
    injection_scenarios.yaml← 5 prompt-injection scenarios (INJ-001..INJ-005)
    graders.py              ← Deterministic rubric graders
    retrieval_eval.py       ← Recall@1, Recall@2, MRR benchmark
    run_evals.py            ← Rules vs Hybrid evaluation harness
  tests/                    ← 22 unit & integration tests (data, MCP, agent, Phase 1, API)
  results/                  ← Generated CSVs and charts
```

---

## Safety Architecture

The write gate (`create_work_order`) is enforced **server-side**:

1. `OPSAGENT_APPROVAL_SECRET` (read from env, never hardcoded in config) signs an HMAC-SHA256 payload only after `human_approval` `interrupt()` resumes with `approve` or `edit`.
2. The MCP server calls `verify_approval_token()` before every DuckDB write.
3. Prompt-injection payloads embedded in alarm descriptions cannot forge the HMAC token or bypass `human_approval`: **0 unapproved writes** across all 15 prompt-injection runs (`INJ-001`–`INJ-005`).
