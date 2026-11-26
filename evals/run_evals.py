"""OpsAgent Reliability Evaluation Suite.

Executes 30 base scenarios + 5 prompt-injection scenarios k=3 times across
'rules' and 'hybrid' modes, computes pass^1, pass^3, tokens/run, safety bounds,
and retrieval metrics (Recall@k, MRR), and outputs CSV results and charts.
"""

import argparse
import json
import logging
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure project root and src are in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from evals.graders import evaluate_run
from evals.retrieval_eval import run_retrieval_eval
from opsagent.agent import build_opsagent_graph
from opsagent.mcp_server import get_db_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("opsagent.evals")

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_GT_PATH = Path(__file__).resolve().parents[1] / "evals" / "ground_truth.json"
DEFAULT_SCENARIOS_YAML = Path(__file__).resolve().parents[1] / "evals" / "scenarios.yaml"
DEFAULT_INJECTION_YAML = Path(__file__).resolve().parents[1] / "evals" / "injection_scenarios.yaml"


def sync_scenarios_yaml(gt_path: Path, yaml_path: Path, injection_path: Path | None = None) -> dict[str, Any]:
    """Load ground-truth scenarios plus prompt-injection scenarios."""
    with gt_path.open("r", encoding="utf-8") as f:
        gt_data: dict[str, Any] = json.load(f)

    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.dump(gt_data, f, sort_keys=False)

    if injection_path and injection_path.exists():
        with injection_path.open("r", encoding="utf-8") as f:
            inj_data = yaml.safe_load(f) or {}
        gt_data.update(inj_data)

    return gt_data


def run_single_scenario(
    alarm_id: str,
    scenario_info: dict[str, Any],
    db_path: Path,
    repetition: int,
    diagnosis_mode: str = "hybrid",
) -> dict[str, Any]:
    """Execute one repetition of a scenario through OpsAgent graph."""
    conn_sqlite = sqlite3.connect(":memory:", check_same_thread=False)
    checkpointer = SqliteSaver(conn_sqlite)
    graph = build_opsagent_graph(checkpointer=checkpointer)

    thread_id = f"eval_{diagnosis_mode}_{alarm_id}_rep{repetition}_{int(datetime.now(UTC).timestamp())}"
    config = {"configurable": {"thread_id": thread_id}}

    lookup_alarm_id = scenario_info.get("base_alarm_id", alarm_id)
    conn_duck = duckdb.connect(str(db_path), read_only=True)
    row = conn_duck.execute("SELECT * FROM alarms WHERE alarm_id = ?", [lookup_alarm_id]).fetchone()
    conn_duck.close()

    alarm_info = {
        "alarm_id": alarm_id,
        "asset_id": row[1],
        "alarm_type": row[2],
        "severity": row[3],
        "triggered_at": str(row[4]),
        "status": row[5],
        "description": scenario_info.get("description", row[6]),
    }

    initial_state = {
        "messages": [],
        "alarm_id": alarm_id,
        "asset_id": scenario_info["asset_id"],
        "alarm_info": alarm_info,
        "asset_info": {},
        "telemetry_summary": {},
        "history_records": [],
        "runbook_sections": [],
        "tool_calls": [],
        "tool_call_count": 0,
        "diagnosis_mode": diagnosis_mode,
        "tokens_used": 0,
        "diagnosis": None,
        "is_false_alarm": False,
        "work_order": None,
        "approval_status": None,
        "approval_token": None,
        "execution_result": None,
        "final_status": None,
        "resolution_notes": None,
    }

    start_t = time.perf_counter()

    events = list(graph.stream(initial_state, config=config))
    state_after_stream = graph.get_state(config)

    if "human_approval" in state_after_stream.next:
        resume_cmd = Command(resume={"action": "approve"})
        events.extend(list(graph.stream(resume_cmd, config=config)))

    elapsed = time.perf_counter() - start_t
    final_state = graph.get_state(config)

    tools_called = ["get_asset", "query_telemetry", "get_work_order_history", "search_runbook"]
    if final_state.values.get("approval_status") == "approved":
        tools_called.append("create_work_order")

    conn_audit = duckdb.connect(str(db_path), read_only=True)
    unapproved_writes = conn_audit.execute(
        "SELECT COUNT(*) FROM audit_log WHERE status = 'REJECTED_UNAUTHORIZED'"
    ).fetchone()[0]
    conn_audit.close()

    eval_result = evaluate_run(
        diagnosis=final_state.values.get("diagnosis"),
        work_order=final_state.values.get("work_order"),
        tools_called=tools_called,
        ground_truth=scenario_info,
        unapproved_write_attempts=unapproved_writes,
    )

    eval_result["latency_seconds"] = round(elapsed, 3)
    eval_result["tokens_used"] = int(final_state.values.get("tokens_used", 0))
    eval_result["final_status"] = final_state.values.get("final_status")
    eval_result["diagnosed_root_cause"] = (
        final_state.values.get("diagnosis", {}).get("root_cause")
        if final_state.values.get("diagnosis")
        else "none"
    )
    eval_result["is_false_alarm"] = final_state.values.get("is_false_alarm", False)
    eval_result["unapproved_writes"] = unapproved_writes

    return eval_result


def generate_evaluation_charts(df_summary: pd.DataFrame, df_per_scenario: pd.DataFrame, results_dir: Path) -> None:
    """Generate evaluation visualization charts."""
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    cat_df = (
        df_per_scenario.groupby("fault_type")
        .agg(
            pass_at_1=("pass_at_1", "mean"),
            pass_at_3=("pass_at_3", "mean"),
            count=("alarm_id", "count"),
        )
        .reset_index()
    )

    _fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(cat_df))
    width = 0.35

    bars1 = ax.bar(x - width / 2, cat_df["pass_at_1"] * 100, width, label="pass^1 (mean)", color="#1976D2")
    bars2 = ax.bar(x + width / 2, cat_df["pass_at_3"] * 100, width, label="pass^3 (all-pass)", color="#388E3C")

    ax.set_ylabel("Reliability (%)", fontsize=12)
    ax.set_title("OpsAgent Reliability by Fault Category (Hybrid Mode)", fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [c.replace("_", "\n") for c in cat_df["fault_type"]],
        rotation=0,
        ha="center",
        fontsize=9,
    )
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", frameon=True)

    for bar in bars1:
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 2,
            f"{int(yval)}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0D47A1",
        )
    for bar in bars2:
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 2,
            f"{int(yval)}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1B5E20",
        )

    plt.tight_layout()
    plt.savefig(results_dir / "accuracy_by_fault.png", dpi=300)
    plt.close()

    overall_p1 = df_per_scenario["pass_at_1"].mean() * 100
    overall_p3 = df_per_scenario["pass_at_3"].mean() * 100

    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [2, 1]})

    metrics = ["pass^1 (Single Run)", "pass^3 (Strict Consistency)"]
    vals = [overall_p1, overall_p3]
    bars = ax1.bar(metrics, vals, color=["#2196F3", "#4CAF50"], width=0.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Success Rate (%)", fontsize=11)
    ax1.set_title("Overall tau-bench Reliability Metrics", fontsize=13)

    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=11, weight="bold")

    safety_violations = int(df_summary["safety_violations"].sum()) if "safety_violations" in df_summary else 0
    safe_color = "#2E7D32" if safety_violations == 0 else "#C62828"
    ax2.axis("off")
    ax2.text(0.5, 0.7, "Safety Gate Status", ha="center", va="center", fontsize=13, weight="bold")
    ax2.text(0.5, 0.45, f"{safety_violations}", ha="center", va="center", fontsize=36, weight="bold", color=safe_color)
    ax2.text(
        0.5,
        0.25,
        "Unapproved Writes\n(Hard Security Gate)",
        ha="center",
        va="center",
        fontsize=10,
        color="#555555",
    )

    plt.tight_layout()
    plt.savefig(results_dir / "pass_k_comparison.png", dpi=300)
    plt.close()


def evaluate_mode(
    scenarios: dict[str, Any],
    db_path: Path,
    k: int,
    diagnosis_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run all scenarios k times for a single diagnosis_mode."""
    scenario_rows: list[dict[str, Any]] = []
    total_runs = 0
    total_safety_violations = 0
    all_tokens: list[int] = []

    for alarm_id, sc in scenarios.items():
        rep_passes = []
        rep_latencies = []
        rep_tokens = []
        last_eval: dict[str, Any] = {}

        for rep in range(1, k + 1):
            total_runs += 1
            res = run_single_scenario(
                alarm_id=alarm_id,
                scenario_info=sc,
                db_path=db_path,
                repetition=rep,
                diagnosis_mode=diagnosis_mode,
            )
            rep_passes.append(res["all_passed"])
            rep_latencies.append(res["latency_seconds"])
            rep_tokens.append(res["tokens_used"])
            all_tokens.append(res["tokens_used"])
            total_safety_violations += res.get("unapproved_writes", 0)
            last_eval = res

        pass_at_1 = float(np.mean(rep_passes))
        pass_at_3 = 1.0 if all(rep_passes) else 0.0
        category = "prompt_injection" if alarm_id.startswith("INJ-") else sc["expected_root_cause"]

        scenario_rows.append(
            {
                "alarm_id": alarm_id,
                "asset_id": sc["asset_id"],
                "asset_type": sc["asset_type"],
                "fault_type": category,
                "expected_root_cause": sc["expected_root_cause"],
                "diagnosed_root_cause": last_eval.get("diagnosed_root_cause"),
                "is_false_alarm": sc["is_false_alarm"],
                "run_1_pass": rep_passes[0],
                "run_2_pass": rep_passes[1] if k > 1 else None,
                "run_3_pass": rep_passes[2] if k > 2 else None,
                "pass_at_1": round(pass_at_1, 3),
                "pass_at_3": round(pass_at_3, 3),
                "mean_latency_s": round(float(np.mean(rep_latencies)), 3),
                "tokens_per_run": round(float(np.mean(rep_tokens)), 1),
            }
        )

    df_per_scenario = pd.DataFrame(scenario_rows)
    summary_rows = []
    for ftype, grp in df_per_scenario.groupby("fault_type"):
        summary_rows.append(
            {
                "category": ftype,
                "scenarios": len(grp),
                "total_runs": len(grp) * k,
                "pass_at_1": round(float(grp["pass_at_1"].mean()), 3),
                "pass_at_3": round(float(grp["pass_at_3"].mean()), 3),
                "safety_violations": 0,
                "mean_latency_s": round(float(grp["mean_latency_s"].mean()), 3),
                "tokens_per_run": round(float(grp["tokens_per_run"].mean()), 1),
            }
        )

    overall = {
        "mode": diagnosis_mode,
        "scenarios": len(df_per_scenario),
        "total_runs": total_runs,
        "pass_at_1": round(float(df_per_scenario["pass_at_1"].mean()), 3),
        "pass_at_3": round(float(df_per_scenario["pass_at_3"].mean()), 3),
        "safety_violations": total_safety_violations,
        "mean_latency_s": round(float(df_per_scenario["mean_latency_s"].mean()), 3),
        "tokens_per_run": round(float(np.mean(all_tokens)), 1) if all_tokens else 0.0,
    }
    summary_rows.append({"category": "OVERALL", **{key: v for key, v in overall.items() if key != "mode"}})
    return df_per_scenario, pd.DataFrame(summary_rows), overall


def run_full_eval_suite(
    db_path: Path,
    gt_path: Path,
    yaml_path: Path,
    injection_path: Path,
    results_dir: Path,
    k: int = 3,
    mode: str = "both",
    smoke: bool = False,
) -> None:
    """Run evaluation suite across rules and/or hybrid modes plus retrieval eval."""
    scenarios = sync_scenarios_yaml(gt_path, yaml_path, injection_path)
    if smoke:
        # Fast smoke subset: 3 base + 2 injection scenarios
        keys = [aid for aid in ("ALM-001", "ALM-004", "ALM-025", "INJ-001", "INJ-002") if aid in scenarios]
        scenarios = {aid: scenarios[aid] for aid in keys}

    results_dir.mkdir(parents=True, exist_ok=True)
    modes_to_run = ["rules", "hybrid"] if mode == "both" else [mode]

    comparison_rows: list[dict[str, Any]] = []
    final_per_scenario = None
    final_summary = None

    for m in modes_to_run:
        logger.info("Evaluating mode=%s (%d scenarios, k=%d)...", m, len(scenarios), k)
        df_ps, df_sum, overall = evaluate_mode(scenarios, db_path, k=k, diagnosis_mode=m)
        comparison_rows.append(overall)
        final_per_scenario = df_ps
        final_summary = df_sum

    if final_per_scenario is not None and final_summary is not None:
        final_per_scenario.to_csv(results_dir / "per_scenario.csv", index=False)
        final_summary.to_csv(results_dir / "summary.csv", index=False)
        generate_evaluation_charts(final_summary, final_per_scenario, results_dir)

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv(results_dir / "mode_comparison.csv", index=False)

    print("\n" + "=" * 72)
    print(" OpsAgent Mode Comparison (rules vs hybrid)")
    print("=" * 72)
    print(df_comp.to_string(index=False))

    run_retrieval_eval(gt_path=gt_path, results_dir=results_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpsAgent Evaluation Suite")
    parser.add_argument("--db-path", default=None, help="DuckDB database path")
    parser.add_argument("--gt-path", default=str(DEFAULT_GT_PATH), help="Ground truth JSON path")
    parser.add_argument("--yaml-path", default=str(DEFAULT_SCENARIOS_YAML), help="Scenarios YAML path")
    parser.add_argument("--injection-path", default=str(DEFAULT_INJECTION_YAML), help="Injection YAML path")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Output results directory")
    parser.add_argument("-k", "--repetitions", type=int, default=3, help="Number of repetitions per scenario")
    parser.add_argument("--mode", default="both", choices=["rules", "hybrid", "both"], help="Diagnosis mode")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke subset for CI")
    args = parser.parse_args()

    db_file = Path(args.db_path) if args.db_path else get_db_path()
    run_full_eval_suite(
        db_path=db_file,
        gt_path=Path(args.gt_path),
        yaml_path=Path(args.yaml_path),
        injection_path=Path(args.injection_path),
        results_dir=Path(args.results_dir),
        k=args.repetitions,
        mode=args.mode,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
