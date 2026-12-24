"""Phase 5: Reproducible embedding, chunking, and hybrid RRF experiments.

Evaluates locally cached Sentence Transformers models plus chunking, top-K,
BM25/vector weighting, and RRF k configurations against `evals/dataset_v2.json`.
Never fabricates results or overwrites prior experiment folders.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evals.eval_framework import DEFAULT_DATASET_PATH, evaluate_retrieval, load_dataset

DEFAULT_OUT_DIR = ROOT / "results" / "experiments"

# All default models below are small open-source Sentence Transformers models
# cached locally in HuggingFace Hub so experiments run offline without API costs.
DEFAULT_MODELS = [
    "all-MiniLM-L6-v2",
    "BAAI/bge-base-en-v1.5",
]


def run_experiments(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    out_root: Path = DEFAULT_OUT_DIR,
    models: list[str] | None = None,
) -> Path:
    dataset = load_dataset(dataset_path)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_root / f"{ts}_rag_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_models = models or DEFAULT_MODELS
    rows: list[dict[str, Any]] = []

    # 1. Compare embedding models (section-level chunks, hybrid/vector/bm25)
    print("\n=== Experiment 1: Embedding Model Comparison ===")
    for model_name in selected_models:
        t0 = time.perf_counter()
        try:
            df_m, _ = evaluate_retrieval(
                dataset,
                modes=("hybrid", "vector", "bm25"),
                top_k=3,
                embed_model=model_name,
                chunk_size=0,
                chunk_overlap=0,
                rrf_k=60,
                vector_weight=1.0,
                bm25_weight=1.0,
            )
            init_and_eval_s = round(time.perf_counter() - t0, 2)
            for _, r in df_m.iterrows():
                rec = r.to_dict()
                rec["experiment"] = "embedding_model"
                rec["total_time_s"] = init_and_eval_s
                rows.append(rec)
            print(f"  {model_name} ({init_and_eval_s}s): hybrid MRR={df_m.iloc[0]['mrr']:.3f} R@1={df_m.iloc[0]['recall_at_1']:.3f}")
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIPPED {model_name}: {exc}")

    # 2. Chunk size / overlap sweep (using fast baseline all-MiniLM-L6-v2)
    print("\n=== Experiment 2: Chunk Size & Overlap Sweep ===")
    chunk_configs = [
        (0, 0),      # section-level (baseline)
        (400, 80),
        (250, 50),
    ]
    for csize, coverlap in chunk_configs:
        df_c, _ = evaluate_retrieval(
            dataset,
            modes=("hybrid",),
            top_k=3,
            embed_model=selected_models[0],
            chunk_size=csize,
            chunk_overlap=coverlap,
        )
        rec = df_c.iloc[0].to_dict()
        rec["experiment"] = f"chunk_{csize}_ov_{coverlap}"
        rec["total_time_s"] = None
        rows.append(rec)

    # 3. Top-K sweep
    print("\n=== Experiment 3: Top-K Sweep ===")
    for k in (1, 2, 3):
        df_k, _ = evaluate_retrieval(
            dataset,
            modes=("hybrid",),
            top_k=k,
            embed_model=selected_models[0],
            chunk_size=0,
            chunk_overlap=0,
        )
        rec = df_k.iloc[0].to_dict()
        rec["experiment"] = f"top_k_{k}"
        rec["total_time_s"] = None
        rows.append(rec)

    # 4. BM25/Vector weighting & RRF k sweep
    print("\n=== Experiment 4: Hybrid RRF Weighting Sweep ===")
    rrf_configs = [
        (60, 1.0, 1.0),   # balanced baseline
        (60, 2.0, 1.0),   # vector-heavy
        (60, 1.0, 2.0),   # bm25-heavy
        (20, 1.0, 1.0),   # sharper rank decay
    ]
    for rrf_k, vw, bw in rrf_configs:
        df_w, _ = evaluate_retrieval(
            dataset,
            modes=("hybrid",),
            top_k=3,
            embed_model=selected_models[0],
            rrf_k=rrf_k,
            vector_weight=vw,
            bm25_weight=bw,
        )
        rec = df_w.iloc[0].to_dict()
        rec["experiment"] = f"rrf_{rrf_k}_vw_{vw}_bw_{bw}"
        rec["total_time_s"] = None
        rows.append(rec)

    df_all = pd.DataFrame(rows)
    df_all.to_csv(out_dir / "experiments.csv", index=False)
    (out_dir / "experiments.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Write Markdown summary
    lines = [
        "# OpsAgent 2.0 Embedding & RAG Experiment Results",
        "",
        f"- **Generated (UTC)**: `{datetime.now(UTC).isoformat()}`",
        f"- **Dataset**: `{dataset_path.name}` ({dataset.get('total_questions')} total, 86 retrieval queries)",
        f"- **Models tested**: {', '.join(f'`{m}`' for m in selected_models)}",
        "",
        "| Experiment | Retriever | Embed Model | Chunk | Overlap | Top-K | RRF k | Vec/BM25 W | R@1 | R@2 | R@3 | MRR | CtxP | CtxR | Avg ms |",
        "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['experiment']}` | `{r['retriever']}` | `{r['embed_model']}` | {r['chunk_size']} | "
            f"{r['chunk_overlap']} | {r['top_k']} | {r['rrf_k']} | {r['vector_weight']}/{r['bm25_weight']} | "
            f"{r['recall_at_1']:.3f} | {r['recall_at_2']:.3f} | {r['recall_at_3']:.3f} | {r['mrr']:.3f} | "
            f"{r['context_precision']:.3f} | {r['context_recall']:.3f} | {r['avg_latency_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Key Takeaway",
            "",
            "Select the embedding model and hybrid RRF configuration that maximizes Recall@1/MRR/Context Precision while meeting local latency and memory constraints. Optional SBERT fine-tuning is not run by default because the runbook corpus currently has 14 sections across 4 equipment classes (small-corpus overfitting risk).",
        ]
    )
    report_path = out_dir / "experiments_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved experiment results to: {out_dir}")
    print(f"Report: {report_path}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpsAgent 2.0 embedding & RAG experiments")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()
    run_experiments(Path(args.dataset), Path(args.out_dir), args.models)


if __name__ == "__main__":
    main()
