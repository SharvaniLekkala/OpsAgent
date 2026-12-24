# Observability & Monitoring (`docs/monitoring.md`)

## Metrics Tracked (`src/opsagent/metrics.py`)

All metrics are stored in a thread-safe bounded registry with **no sensitive prompts, API keys, or PII**.

### Application Metrics
- `opsagent_requests_total`, `opsagent_requests_success_total`, `opsagent_requests_failed_total`
- `opsagent_api_latency_ms_avg`, `opsagent_api_latency_ms_p95` (plus `p50`, `p99` in `/v1/monitoring`)
- `opsagent_sse_failures_total`
- `opsagent_tool_calls_total{tool, status}`

### AI Metrics
- `opsagent_llm_latency_ms_avg` (plus `p50`, `p95`, `p99` in JSON)
- `opsagent_llm_calls_total{provider, model}`
- `opsagent_llm_tokens_total{provider, model}`
- `opsagent_llm_errors_total{provider, model}`
- `opsagent_retrieval_latency_ms_avg`
- `opsagent_retrieved_documents_total`
- `opsagent_fallback_activations_total`
- Latest benchmark results read directly from `results/benchmarks/`

### Security Metrics
- `opsagent_security_events_total{type="prompt_injection|pii_detected|unauthorized_tool|invalid_approval|approved|rejected"}`

## Endpoints

- `GET /metrics` — Prometheus text exposition format.
- `GET /v1/monitoring` — JSON snapshot (requires `manager` or `admin` role).
- `GET /v1/audit-logs` — Sanitized DuckDB tool audit records (requires `manager` or `admin` role).
- `GET /v1/health/ready` — Readiness probe for DuckDB, runbooks, checkpoints, provider, and PII backend.

## Optional Prometheus Container

Start Prometheus alongside OpsAgent:
```bash
docker compose --profile monitoring up --build
```
Prometheus UI runs at `http://localhost:9090` using `configs/prometheus.yml`.

## Structured JSON Logging (`src/opsagent/tracing.py`)

All logs under the `opsagent` logger emit JSON objects with `timestamp`, `level`, `logger`, and PII-sanitized `message`. Optional Langfuse tracing activates automatically when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured.

## React Monitoring Dashboard

Open the **Monitoring** tab in the React UI to view live KPI cards, LLM provider availability (and switching for Administrators), service health, security event totals, MCP tool execution counts, latest retrieval benchmark metrics, and recent sanitized audit history.
