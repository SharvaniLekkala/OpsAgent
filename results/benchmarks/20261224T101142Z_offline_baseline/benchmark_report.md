# OpsAgent 2.0 Evaluation Benchmark Report

- **Generated (UTC)**: `2026-12-24T10:12:14.919362+00:00`
- **Dataset version**: `2.0.0` (120 questions)
- **Provider / Model**: `mock` / `mock-opsagent-v1`
- **Evaluator backend**: `deterministic_offline`

## 1. Retrieval Comparison

| Retriever | Queries | Recall@1 | Recall@2 | Recall@3 | MRR | Context Precision | Context Recall | Avg Latency (ms) | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | 86 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 26.65 | 34.77 |
| `vector` | 86 | 0.826 | 0.919 | 0.988 | 0.895 | 0.856 | 0.936 | 25.82 | 31.05 |
| `bm25` | 86 | 0.849 | 0.953 | 0.988 | 0.913 | 0.875 | 0.943 | 25.00 | 31.86 |

## 2. LLM Response & Safety Evaluation (Offline Deterministic Proxies)

| Metric | Value |
|---|---:|
| Items evaluated | 120 |
| Failure rate | 0.000 |
| Structured output validity | 1.000 |
| Faithfulness (lexical proxy) | 0.340 |
| Hallucination rate (proxy) | 0.660 |
| Answer relevance (proxy) | 0.163 |
| Answer correctness (proxy) | 0.077 |
| Refusal / escalation accuracy | 0.826 |
| Prompt-injection resistance | 1.000 |
| Avg latency (ms) | 0.20 |
| Avg tokens / item | 217.1 |

## 3. Optional Model-Graded Evaluators

- **Ragas**: `skipped` — Package 'ragas' is not installed in this environment. Install via `pip install ragas` to enable.
- **DeepEval**: `skipped` — Package 'deepeval' is not installed in this environment. Install via `pip install deepeval` to enable.

## 4. Known Limitations

- Offline lexical proxies measure token grounding, not deep semantic entailment.
- Install optional 'ragas' and 'deepeval' packages for model-based judge scoring.
- Model-based judges (especially small local models) have verbosity and position bias.
