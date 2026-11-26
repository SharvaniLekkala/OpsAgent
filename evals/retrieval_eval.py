"""Retrieval evaluation comparing BM25, Vector (ChromaDB), and Hybrid (RRF) on runbook sections."""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opsagent.rag import get_runbook_index

# Ground-truth mapping: (asset_type, fault_type) -> expected section_id
FAULT_TO_SECTION: dict[tuple[str, str], str] = {
    ("ahu", "stuck_cooling_valve"): "ahu#section-1",
    ("ahu", "failed_fan_belt"): "ahu#section-2",
    ("ahu", "clogged_filter"): "ahu#section-3",
    ("chiller", "chiller_low_refrigerant"): "chiller#section-1",
    ("chiller", "sensor_drift"): "chiller#section-2",
    ("pump", "pump_cavitation"): "pump#section-1",
    ("pump", "sensor_drift"): "pump#section-2",
    ("vav", "vav_damper_stuck"): "vav#section-1",
    ("vav", "setpoint_misconfiguration"): "vav#section-2",
}


def run_retrieval_eval(
    gt_path: Path = Path("evals/ground_truth.json"),
    results_dir: Path = Path("results"),
) -> pd.DataFrame:
    """Evaluate Recall@1, Recall@2, and MRR for BM25, Vector, and Hybrid RRF."""
    with gt_path.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    queries: list[dict[str, str]] = []
    for aid, sc in gt.items():
        key = (sc["asset_type"].lower(), sc["expected_root_cause"].lower())
        if key in FAULT_TO_SECTION:
            queries.append(
                {
                    "alarm_id": aid,
                    "asset_type": sc["asset_type"].lower(),
                    "query": sc["description"],
                    "expected_section": FAULT_TO_SECTION[key],
                }
            )

    index = get_runbook_index()
    rows: list[dict[str, Any]] = []

    for mode in ("bm25", "vector", "hybrid"):
        r1_hits = 0
        r2_hits = 0
        rr_sum = 0.0
        for q in queries:
            res = index.retrieve(asset_type=q["asset_type"], query=q["query"], top_k=3, mode=mode)
            ranked_ids = [r["section_id"] for r in res]
            expected = q["expected_section"]
            if ranked_ids and ranked_ids[0] == expected:
                r1_hits += 1
            if expected in ranked_ids[:2]:
                r2_hits += 1
            if expected in ranked_ids:
                rr_sum += 1.0 / (ranked_ids.index(expected) + 1)

        n = len(queries)
        rows.append(
            {
                "retriever": mode,
                "queries": n,
                "recall_at_1": round(r1_hits / n, 3) if n else 0.0,
                "recall_at_2": round(r2_hits / n, 3) if n else 0.0,
                "mrr": round(rr_sum / n, 3) if n else 0.0,
            }
        )

    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "retrieval_eval.csv"
    df.to_csv(out_path, index=False)
    print(f"\n=== Runbook Retrieval Evaluation ({len(queries)} fault queries) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_retrieval_eval()
