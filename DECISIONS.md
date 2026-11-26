# Design Decisions (DECISIONS.md)

This log records architecture choices, simplifications, and design decisions for OpsAgent.

## Phase 1 (Base): Simulation & Data Generation
- **Assets**: 12 assets across 4 classes:
  - 2 Chillers: `CH-1`, `CH-2` (Central Plant)
  - 4 AHUs: `AHU-1` (Floor 1), `AHU-2` (Floor 2), `AHU-3` (Floor 3), `AHU-4` (Floor 4)
  - 4 VAVs: `VAV-101`, `VAV-102` (Floor 1 East/West), `VAV-201`, `VAV-202` (Floor 2 East/West)
  - 2 Pumps: `PUMP-1` (Primary Chilled Water), `PUMP-2` (Secondary Chilled Water)
- **Time Range**: 14 days of 5-minute telemetry (4,032 steps per asset metric).
- **Fault Types (8 known + 2 false alarm patterns + unknown/ambiguous)**:
  1. `stuck_cooling_valve`: High supply temp despite 100% cooling valve command.
  2. `failed_fan_belt`: Fan command 100%, but motor power drops to near zero and airflow collapses.
  3. `sensor_drift`: Temperature sensor reads artificially high/low (+5°C bias).
  4. `chiller_low_refrigerant`: High compressor discharge temperature, low delta-T, elevated kW/ton.
  5. `clogged_filter`: Differential pressure exceeds 1.8 in.w.g.; elevated fan power.
  6. `vav_damper_stuck`: Zone temperature out of comfort bounds while damper is physically jammed.
  7. `pump_cavitation`: Low flow rate, unstable head pressure, and high vibration spikes (> 4.5 mm/s).
  8. `setpoint_misconfiguration`: Setpoint set to erratic value (e.g. 15°C or 30°C).
  - `false_alarm_spike`: Transient sensor reading spike that self-resolves within 15 minutes.
  - `false_alarm_brief_load`: Short burst of load (e.g., door propped open) that clears without fault.
  - `unknown`: Ambiguous sensor noise where no conclusive root cause can be isolated.

## Phase 2 (Base): MCP Server & Tool Governance
- **FastMCP Protocol**: Standard MCP protocol tools over JSON-RPC.
- **Server-Side Write Gate**: The write tool `create_work_order` checks `approval_token` cryptographically using `OPSAGENT_APPROVAL_SECRET` from environment variables. If the token is missing or forged, the server strictly refuses execution.
- **Audit Logging**: Every read and write tool call appends to `audit_log` with timestamp, caller, tool_name, serialized args, and status.

## Phase 3 (Base): Agent Architecture (LangGraph)
- **Single Agent Workflow**: StateGraph with explicit checkpoints:
  `investigate -> diagnose -> check_false_alarm -> draft_work_order -> human_approval (interrupt) -> execute_work_order`.
- **Interrupt & Resumption**: `interrupt()` yields control to the human approval step. When approved, a cryptographic token is signed and injected into the state for `create_work_order`.
- **Checkpointer**: Persistent SQLite checkpointer (`SqliteSaver`) at `checkpoints/opsagent.sqlite`.

---

## Upgrade Decisions (Phases 1–4)

### 1. LLM Client Abstraction (`src/opsagent/llm.py`)
- Single `get_llm_client()` factory selects `ollama`, `openai`, or `mock` via `OPSAGENT_LLM_PROVIDER`.
- `MockLLMClient` provides deterministic, injection-resistant structured responses with simulated token counts so the entire test suite and CI pipeline run with zero API keys or external network calls.

### 2. Hybrid RAG (`src/opsagent/rag.py`)
- Runbook Markdown files are split into section-level chunks with stable IDs (e.g., `ahu#section-1`) so drafted work orders can cite exact remediation sections.
- Combines **ChromaDB** (`sentence-transformers/all-MiniLM-L6-v2` embeddings) with **BM25Okapi** via **Reciprocal Rank Fusion (RRF)** (`k=60`). Hybrid retrieval preserves exact fault-code/keyword matching (e.g. `in.w.g.`, `P1`) while capturing semantic descriptions (e.g. "broadband hydraulic vibration" → `pump#section-1`).

### 3. Hybrid Diagnosis Guardrails (`src/opsagent/agent.py`)
- `node_diagnose` supports `diagnosis_mode: rules | hybrid`.
- In `hybrid` mode, the LLM returns a Pydantic-validated `Diagnosis` (with 1 automatic retry on malformed JSON/schema errors).
- A deterministic **hard-threshold contradiction check** verifies the LLM's diagnosis against telemetry (e.g., rejecting `failed_fan_belt` if `fan_power_kw` is high, or rejecting `false_alarm` when severe fault thresholds are violated). Any validation or contradiction failure falls back cleanly to the deterministic rules engine and logs `fallback_reason`.

### 4. FastAPI + SSE Streaming (`src/opsagent/api.py`)
- Chose **Server-Sent Events (SSE)** over WebSockets for `GET /runs/{id}/stream` because run updates are unidirectional (server → browser) and work over standard HTTP/nginx proxies without upgrade negotiation.
- `POST /runs/{id}/approve` and `/reject` resume the LangGraph `interrupt()` via `Command(resume=...)` backed by `SqliteSaver`.
- Simple `X-API-Key` header (plus `api_key` query param for `EventSource`) secures all non-health endpoints.

### 5. Frontend (`frontend/`)
- React + TypeScript + Vite + Tailwind CSS with **TanStack React Query** for caching and automatic invalidation of `/runs/{id}` and `/work-orders` immediately after human approval/rejection.

### 6. Deployment & Secrets Hygiene
- Removed hardcoded `approval.secret_salt` from `configs/default.yaml`; all secrets (`OPSAGENT_APPROVAL_SECRET`, `OPSAGENT_API_KEY`, `OPENAI_API_KEY`) are read from environment variables and documented in `.env.example`.
- Multi-stage Dockerfiles (`Dockerfile.api`, `Dockerfile.frontend` with nginx SPA fallback + `/api/` SSE proxy) allow one-command `docker compose up`.
