# OpsAgent 2.0

**Enterprise Human-in-the-Loop Facilities Maintenance Agentic AI Platform**

OpsAgent 2.0 upgrades the original LangGraph + MCP + Hybrid RAG facilities assistant into a production-oriented platform with:
- **Multi-provider LLM architecture** (`ollama` local default, optional `openai`, optional `gemini`, offline `mock`) with retries, timeouts, rate-limit/quota classification, latency tracking, and cost estimation.
- **120-question evaluation benchmark** (`evals/dataset_v2.json`) + non-overwriting RAG/LLM benchmark harness with optional Ragas & DeepEval integration hooks.
- **Responsible AI & Privacy**: Microsoft Presidio PII detection/masking (with HVAC-ID-preserving regex fallback), server-side RBAC (`employee` / `manager` / `admin`), direct/indirect prompt-injection screening, dynamic HMAC-SHA256 write gating, and edit allowlisting.
- **Observability & Monitoring**: Thread-safe metrics registry exported at `GET /metrics` (Prometheus text) and `GET /v1/monitoring`, structured JSON logging with secret/PII redaction, and a React **Monitoring** dashboard tab.
- **Embedding & RAG Experiments**: Reproducible comparison of `all-MiniLM-L6-v2` vs `BAAI/bge-base-en-v1.5`, chunk sizes, overlap, `top_k`, and RRF weighting.
- **Versioned API (`/v1/*`) & CI/CD**: Backward-compatible root + `/v1` routes, `/v1/health/ready`, structured error envelopes, Docker Compose profiles (`ollama`, `monitoring`), and offline GitHub Actions CI.

---

## Architecture

```mermaid
flowchart LR
    UI["React 18 UI<br/>(Alarms, Run Detail, WOs, Monitoring)"] -->|REST + SSE /v1/*| API["FastAPI 2.0<br/>(RBAC + Prometheus + Errors)"]
    API -->|LangGraph StateGraph| AG["7-Node Agent<br/>(SqliteSaver + interrupt)"]
    AG -->|Multi-Provider Adapter| LLM["LLM Client<br/>(Ollama | OpenAI | Gemini | Mock)"]
    AG -->|PII + Injection Guards| SEC["Privacy & Security<br/>(Presidio/Regex + Screening)"]
    AG -->|FastMCP Tools| MCP["MCP Server<br/>(6 Tools + HMAC Write Gate)"]
    MCP -->|Telemetry & WOs| DB[("DuckDB")]
    MCP -->|Hybrid RAG + RRF| VDB[("ChromaDB + BM25")]
```

See detailed guides in [`docs/`](docs/):
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/evaluation.md`](docs/evaluation.md)
- [`docs/security.md`](docs/security.md)
- [`docs/monitoring.md`](docs/monitoring.md)
- [`docs/experiments.md`](docs/experiments.md)
- [`docs/deployment.md`](docs/deployment.md)

---

## Measured Results (OpsAgent 2.0)

### 120-Question Benchmark (`results/benchmarks/20261224T101142Z_offline_baseline`)

| Retriever | Queries | Recall@1 | Recall@2 | Recall@3 | MRR | Context Precision | Context Recall | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 86 | 0.884 | 0.942 | **1.000** | **0.932** | **0.887** | **0.945** | 26.65 |
| `vector` | 86 | 0.826 | 0.919 | 0.988 | 0.895 | 0.856 | 0.936 | 25.82 |
| `bm25` | 86 | 0.849 | 0.953 | 0.988 | 0.913 | 0.875 | 0.943 | **25.00** |

### Embedding Model Experiment (`results/experiments/20261224T121353Z_rag_experiments`)

| Model | Mode | R@1 | R@2 | R@3 | MRR | CtxP | Avg ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` | `hybrid` | 0.884 | 0.942 | **1.000** | 0.932 | 0.887 | **52.08** |
| `BAAI/bge-base-en-v1.5` | `hybrid` | 0.895 | 0.953 | **1.000** | 0.940 | 0.892 | 143.38 |
| `BAAI/bge-base-en-v1.5` | `vector` | **0.907** | **0.965** | 0.988 | **0.944** | **0.907** | 135.22 |

> All numbers above were generated locally from reproducible scripts in `evals/`. Legacy v1 numbers (22-query retrieval R@2=`1.0`, MRR=`0.93`, 0 unapproved writes) are preserved in [`DECISIONS.md`](DECISIONS.md) and reproduced separately via `evals/run_evals.py`.

---

## Quickstart

### Local Development (Ollama Default)

```bash
cp .env.example .env
pip install -r requirements.txt
ollama list   # ensure qwen2.5:3b (or set OLLAMA_MODEL)
python data/generate.py --db-path data/building.duckdb --gt-path evals/ground_truth.json --days 14 --seed 42

# Backend
PYTHONPATH=src uvicorn opsagent.api:app --reload --port 8000

# Frontend (separate terminal)
cd frontend && npm ci && npm run dev
```

### Optional Gemini Setup

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.0-flash
```

### Docker Compose

```bash
cp .env.example .env
docker compose up --build
# Optional Ollama container:     docker compose --profile ollama up --build
# Optional Prometheus scraper:   docker compose --profile monitoring up --build
```

### Tests, Evaluations, Security & Experiments

```bash
# Lint & full test suite (offline, mocked external providers)
ruff check src/ tests/ evals/
pytest tests/ -v

# Security & RBAC tests only
pytest tests/test_security.py tests/test_observability_api.py -v

# Rebuild 120-question dataset & run benchmark (non-overwriting)
python evals/build_dataset_v2.py
python evals/eval_framework.py --provider mock --tag my_run

# Run embedding, chunking, top-K, and RRF experiments
python evals/run_experiments.py --models all-MiniLM-L6-v2 BAAI/bge-base-en-v1.5

# Legacy eval suite (rules vs hybrid)
python evals/run_evals.py --mode both -k 3
```

---

## Tech Stack

- **Backend**: Python 3.12, FastAPI, SSE, LangGraph, FastMCP, DuckDB, Pydantic, httpx
- **AI / RAG**: Ollama (`qwen2.5:3b`), optional OpenAI & Gemini REST APIs, ChromaDB, BM25 (`rank-bm25`), Sentence Transformers (`all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5`)
- **Security & Eval**: HMAC-SHA256 write gate, RBAC, optional Microsoft Presidio (+ regex fallback), prompt-injection screening, optional Ragas & DeepEval hooks, pytest, ruff
- **Frontend & Ops**: React 18, TypeScript, Vite, Tailwind CSS, TanStack Query, Prometheus metrics (`/metrics`), Docker Compose, GitHub Actions

---

## Known Limitations & Future Improvements

- `ragas`, `deepeval`, and `presidio-analyzer` are optional integrations not installed in the base lightweight environment; deterministic offline evaluators and regex PII fallback run cleanly out of the box without fabricating scores.
- In-memory metrics reset on restart unless scraped by Prometheus.
- Regex PII fallback detects `PERSON` only with titles/labels (`Contact:`, `Caller:`, `Mr.`, etc.) to protect operational terms.
- Future: persistent Postgres/SQLite metrics store, live Ragas/DeepEval runs using a larger judge model, expanded multi-building runbook corpus enabling meaningful bi-encoder fine-tuning.
