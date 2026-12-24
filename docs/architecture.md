# OpsAgent 2.0 Architecture

## System Overview

```mermaid
flowchart LR
    UI["React 18 UI\n(Alarm Inbox, Run Detail, Work Orders, Monitoring)"] -->|REST + SSE /v1/*| API["FastAPI 2.0\n(RBAC + Metrics + Error Envelopes)"]
    API -->|StateGraph| AG["LangGraph Agent\n(7 Nodes + SqliteSaver + interrupt)"]
    AG -->|Multi-Provider Adapter| LLM["LLM Layer\n(Ollama default | OpenAI | Gemini | Mock)"]
    AG -->|PII & Injection Guards| SEC["Privacy & Security\n(Presidio/Regex PII + Injection Screen)"]
    AG -->|FastMCP Tools| MCP["MCP Server\n(6 Tools + HMAC Write Gate)"]
    MCP -->|Telemetry & WOs| DB[("DuckDB")]
    MCP -->|Hybrid RAG + RRF| VDB[("ChromaDB + BM25")]
    API -->|/metrics| PROM["Prometheus (optional)"]
```

## Seven-Node LangGraph Workflow (`src/opsagent/agent.py`)

```mermaid
flowchart LR
    A([Alarm Trigger]) --> B[investigate\nMCP Read Tools + Hybrid RAG]
    B --> C{diagnose\nrules or hybrid LLM+guardrails}
    C -->|false alarm| D([close_false_alarm])
    C -->|unknown| E([handle_unknown])
    C -->|fault identified| F[draft_work_order\nCites Runbook Sections]
    F --> G{human_approval\ninterrupt}
    G -->|reject| H([rejected_by_human])
    G -->|approve / edit| I[create_work_order\nHMAC-SHA256 Verified]
    I --> J([work_order_created])
```

## Key Architectural Upgrades in 2.0

1. **Multi-Provider LLM Layer (`src/opsagent/llm.py`)**: Common `BaseLLMClient` interface supporting `ollama` (default local), `openai`, `gemini`, and `mock` with timeouts, exponential backoff retries, rate-limit vs quota classification, secret redaction, latency recording, and cost estimation when pricing is known.
2. **Lazy Hybrid RAG Loading (`src/opsagent/rag.py`)**: `sentence_transformers` imports lazily on first embedding call so FastAPI startup and pytest collection stay fast. Supports configurable `embed_model`, `chunk_size`, `chunk_overlap`, `top_k`, `rrf_k`, `vector_weight`, and `bm25_weight`.
3. **Responsible AI & RBAC (`src/opsagent/privacy.py`, `src/opsagent/security.py`)**: Optional Microsoft Presidio PII detection/masking (with conservative regex fallback that preserves HVAC IDs like `AHU-1`, `CH-1`, `MERV-13`), direct/indirect prompt-injection screening, strict field allowlisting during approval edits, constant-time API-key RBAC (`employee`, `manager`, `admin`), and dynamic HMAC secret lookup.
4. **Observability (`src/opsagent/metrics.py`, `src/opsagent/tracing.py`)**: Thread-safe metrics registry exported at `GET /metrics` (Prometheus text format) and `GET /v1/monitoring` (JSON for React UI), plus structured JSON logging with automatic PII/secret redaction.
5. **Versioned Production API (`src/opsagent/api.py`)**: All endpoints mounted at both root (backward compatibility) and `/v1/*`, with `/v1/health/ready`, bounded SSE event caches, and structured error envelopes preserving legacy `detail`.

## Six MCP Tools (`src/opsagent/mcp_server.py`)

| Tool | Type | Purpose |
|---|---|---|
| `list_open_alarms` | Read | Lists active alarms from DuckDB |
| `get_asset` | Read | Fetches asset metadata and location |
| `query_telemetry` | Read | Summarizes & downsamples time-series metrics (<=200 pts) |
| `get_work_order_history` | Read | Fetches prior maintenance records |
| `search_runbook` | Read | Hybrid RAG (ChromaDB + BM25 + RRF) runbook retrieval |
| `create_work_order` | Gated Write | Requires valid, unexpired, payload-bound HMAC-SHA256 `approval_token` |
