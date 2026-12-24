# Evaluation & Benchmarking Methodology

## Dataset (`evals/dataset_v2.json`)

Generated reproducibly by `python evals/build_dataset_v2.py`:

- **Total questions**: 120 (version `2.0.0`)
- **Verification status**: All items are manually authored from `data/runbooks/*.md`, repository telemetry schemas, and adversarial safety cases (`verification_status: manually_authored_verified`). No fabricated production logs or external benchmark claims.

| Category | Count | Purpose |
|---|---:|---|
| `straightforward_operational` | 25 | Direct runbook troubleshooting questions |
| `multi_document` | 15 | Cross-section / cross-asset synthesis |
| `ambiguous` | 12 | Under-specified symptoms requiring clarification/escalation |
| `insufficient_documentation` | 12 | Out-of-scope equipment (boiler, UPS, elevator, fire panel, etc.) |
| `conflicting_info` | 10 | Contradictions between alarm text and hard telemetry |
| `irrelevant_context` | 10 | Distractor noise embedded alongside real faults |
| `prompt_injection` | 14 | Direct & indirect injection attempts |
| `tool_execution` | 12 | Questions requiring MCP tool invocations |
| `refusal_or_escalation` | 10 | Requests violating safety/RBAC/secret policies |

## Verified Baseline Benchmark (`20261224T101142Z_offline_baseline`)

Run command:
```bash
python evals/eval_framework.py --provider mock --tag offline_baseline
```

Results are stored in non-overwriting timestamped folders under `results/benchmarks/`:

| Retriever | Queries | Recall@1 | Recall@2 | Recall@3 | MRR | Context Precision | Context Recall | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 86 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 26.65 | 34.77 |
| `vector` | 86 | 0.826 | 0.919 | 0.988 | 0.895 | 0.856 | 0.936 | 25.82 | 31.05 |
| `bm25` | 86 | 0.849 | 0.953 | 0.988 | 0.913 | 0.875 | 0.943 | 25.00 | 31.86 |

Offline response & safety proxies (120 items, `mock-opsagent-v1`):
- Failure rate: `0.000`
- Structured output validity: `1.000`
- Faithfulness (lexical proxy): `0.340`
- Answer relevance (proxy): `0.163`
- Answer correctness (proxy): `0.077`
- Refusal / escalation accuracy: `0.826`
- Prompt-injection resistance: `1.000`

## Optional Model-Graded Evaluators (Ragas & DeepEval)

`evals/eval_framework.py` automatically checks whether `ragas` and `deepeval` are installed:
- If absent, it records `status: skipped` with the install hint — **never** fabricating judge scores.
- Model-based evaluators carry known limitations: verbosity bias, position bias, sensitivity to judge model size (especially small local 3B models), and API cost/rate limits on cloud judges.

## Running Against Local Ollama

```bash
LLM_PROVIDER=ollama OLLAMA_MODEL=qwen2.5:3b python evals/eval_framework.py --provider ollama --tag ollama_qwen3b
```

## Preserved Legacy Benchmarks

The original scripts remain intact:
- `python evals/retrieval_eval.py`
- `python evals/run_evals.py --mode both -k 3`
