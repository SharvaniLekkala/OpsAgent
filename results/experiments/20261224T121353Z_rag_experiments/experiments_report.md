# OpsAgent 2.0 Embedding & RAG Experiment Results

- **Generated (UTC)**: `2026-12-24T12:16:39.845967+00:00`
- **Dataset**: `dataset_v2.json` (120 total, 86 retrieval queries)
- **Models tested**: `all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5`

| Experiment | Retriever | Embed Model | Chunk | Overlap | Top-K | RRF k | Vec/BM25 W | R@1 | R@2 | R@3 | MRR | CtxP | CtxR | Avg ms |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `embedding_model` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 52.08 |
| `embedding_model` | `vector` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.826 | 0.919 | 0.988 | 0.895 | 0.856 | 0.936 | 55.49 |
| `embedding_model` | `bm25` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.849 | 0.953 | 0.988 | 0.913 | 0.875 | 0.943 | 49.43 |
| `embedding_model` | `hybrid` | `BAAI/bge-base-en-v1.5` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.895 | 0.953 | 1.000 | 0.940 | 0.892 | 0.945 | 143.38 |
| `embedding_model` | `vector` | `BAAI/bge-base-en-v1.5` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.907 | 0.965 | 0.988 | 0.944 | 0.907 | 0.940 | 135.22 |
| `embedding_model` | `bm25` | `BAAI/bge-base-en-v1.5` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.849 | 0.953 | 0.988 | 0.913 | 0.875 | 0.943 | 134.03 |
| `chunk_0_ov_0` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 45.37 |
| `chunk_400_ov_80` | `hybrid` | `all-MiniLM-L6-v2` | 400 | 80 | 3 | 60 | 1.0/1.0 | 0.849 | 0.942 | 0.942 | 0.895 | 0.869 | 0.885 | 44.87 |
| `chunk_250_ov_50` | `hybrid` | `all-MiniLM-L6-v2` | 250 | 50 | 3 | 60 | 1.0/1.0 | 0.884 | 0.953 | 0.953 | 0.919 | 0.900 | 0.889 | 43.54 |
| `top_k_1` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 1 | 60 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.884 | 0.750 | 43.72 |
| `top_k_2` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 2 | 60 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.875 | 0.887 | 43.44 |
| `top_k_3` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 42.82 |
| `rrf_60_vw_1.0_bw_1.0` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 43.96 |
| `rrf_60_vw_2.0_bw_1.0` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 2.0/1.0 | 0.837 | 0.919 | 1.000 | 0.905 | 0.862 | 0.943 | 43.90 |
| `rrf_60_vw_1.0_bw_2.0` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 60 | 1.0/2.0 | 0.872 | 0.953 | 0.988 | 0.924 | 0.882 | 0.939 | 43.94 |
| `rrf_20_vw_1.0_bw_1.0` | `hybrid` | `all-MiniLM-L6-v2` | 0 | 0 | 3 | 20 | 1.0/1.0 | 0.884 | 0.942 | 1.000 | 0.932 | 0.887 | 0.945 | 41.28 |

## Key Takeaway

Select the embedding model and hybrid RRF configuration that maximizes Recall@1/MRR/Context Precision while meeting local latency and memory constraints. Optional SBERT fine-tuning is not run by default because the runbook corpus currently has 14 sections across 4 equipment classes (small-corpus overfitting risk).
