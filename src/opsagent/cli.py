"""Command Line Interface for OpsAgent.

Supports starting investigations, human-in-the-loop approval, and resuming
interrupted checkpoints from durable SQLite storage.
"""

import argparse
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import duckdb
from langgraph.types import Command

from opsagent.agent import build_opsagent_graph, get_sqlite_checkpointer
from opsagent.mcp_server import get_db_path
from opsagent.tracing import get_tracer_callbacks


def print_banner() -> None:
    print("=" * 72)
    print(" OpsAgent: Human-in-the-Loop Autonomous Facilities Maintenance Agent")
    print("=" * 72)


def cmd_list_alarms(args: argparse.Namespace) -> None:
    """List open alarms from DuckDB."""
    db_file = Path(args.db_path) if args.db_path else get_db_path()
    conn = duckdb.connect(str(db_file), read_only=True)
    alarms = conn.execute(
        "SELECT alarm_id, asset_id, alarm_type, severity, triggered_at, description FROM alarms"
    ).fetchall()
    conn.close()

    print(f"\nFound {len(alarms)} alarms in {db_file}:")
    print(f"{'Alarm ID':<12} | {'Asset ID':<8} | {'Severity':<8} | {'Triggered At':<20} | {'Description'}")
    print("-" * 72)
    for al in alarms:
        print(f"{al[0]:<12} | {al[1]:<8} | {al[3]:<8} | {str(al[4])[:19]:<20} | {al[5]}")


def cmd_run(args: argparse.Namespace) -> None:
    """Run investigation and diagnosis for a target alarm."""
    print_banner()
    db_file = Path(args.db_path) if args.db_path else get_db_path()
    conn = duckdb.connect(str(db_file), read_only=True)
    row = conn.execute(
        "SELECT alarm_id, asset_id, alarm_type, severity, triggered_at, status, description FROM alarms WHERE alarm_id = ?",
        [args.alarm_id],
    ).fetchone()
    conn.close()

    if not row:
        print(f"[ERROR] Alarm '{args.alarm_id}' not found in database {db_file}")
        sys.exit(1)

    alarm_info = {
        "alarm_id": row[0],
        "asset_id": row[1],
        "alarm_type": row[2],
        "severity": row[3],
        "triggered_at": str(row[4]),
        "status": row[5],
        "description": row[6],
    }

    thread_id = args.thread_id or f"thread_{args.alarm_id}_{int(datetime.now(UTC).timestamp())}_{uuid.uuid4().hex[:4]}"
    checkpointer = get_sqlite_checkpointer(args.checkpoint_path)
    graph = build_opsagent_graph(checkpointer=checkpointer)

    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": get_tracer_callbacks(verbose=not args.quiet),
    }

    initial_state = {
        "messages": [],
        "alarm_id": args.alarm_id,
        "asset_id": row[1],
        "alarm_info": alarm_info,
        "asset_info": {},
        "telemetry_summary": {},
        "history_records": [],
        "runbook_sections": [],
        "tool_calls": [],
        "tool_call_count": 0,
        "diagnosis_mode": "hybrid",
        "tokens_used": 0,
        "diagnosis": None,
        "is_false_alarm": False,
        "work_order": None,
        "approval_status": "approved" if args.auto_approve else None,
        "approval_token": None,
        "execution_result": None,
        "final_status": None,
        "resolution_notes": None,
    }

    print(f"\n[INFO] Starting OpsAgent workflow for alarm '{args.alarm_id}' (Thread ID: {thread_id})...\n")

    # Run graph until completion or human approval interrupt
    for event in graph.stream(initial_state, config=config):
        for node_name, output in event.items():
            print(f"--> [NODE COMPLETED]: {node_name}")
            if output.get("diagnosis"):
                d = output["diagnosis"]
                print(f"\n[DIAGNOSIS REPORT]\n  Root Cause: {d.get('root_cause')}")
                print(f"  Confidence: {d.get('confidence'):.2f}")
                print(f"  False Alarm: {d.get('is_false_alarm')}")
                print("  Evidence Citations:")
                for ev in d.get("evidence", []):
                    print(f"    * {ev}")
                print()

    # Check state after stream
    state = graph.get_state(config)
    next_nodes = state.next

    if next_nodes and "human_approval" in next_nodes:
        # We hit the human approval interrupt!
        wo = state.values.get("work_order")
        print("\n" + "=" * 50)
        print(" ACTION REQUIRED: Human-in-the-Loop Work Order Approval")
        print("=" * 50)
        if wo:
            print(f"Asset ID:    {wo.asset_id}")
            print(f"Title:       {wo.title}")
            print(f"Priority:    {wo.priority.value if hasattr(wo.priority, 'value') else wo.priority}")
            print(f"Root Cause:  {wo.root_cause}")
            print("Remediation Steps:")
            for s in wo.steps:
                print(f"  - {s}")
            print("Evidence:")
            for ev in wo.evidence:
                print(f"  - {ev}")
        print("-" * 50)

        if args.auto_approve:
            choice = "a"
        else:
            try:
                choice = input("\n[A]pprove / [R]eject / [E]dit / [Q]uit & Resume Later? ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "q"

        if choice in ("a", "approve", "y"):
            print("[INFO] Operator approved. Resuming agent execution to issue token and create work order...")
            resume_cmd = Command(resume={"action": "approve"})
            for event in graph.stream(resume_cmd, config=config):
                for node_name, output in event.items():
                    print(f"--> [NODE COMPLETED]: {node_name}")
            final_state = graph.get_state(config)
            exec_res = final_state.values.get("execution_result")
            if exec_res:
                print(f"\n[SUCCESS] Work Order created: {exec_res.get('work_order_id')}")
            else:
                print("\n[COMPLETE] Workflow finished.")

        elif choice in ("r", "reject", "n"):
            print("[INFO] Operator rejected work order. Resuming agent...")
            resume_cmd = Command(resume={"action": "reject"})
            graph.invoke(resume_cmd, config=config)
            print("[INFO] Work order rejected. No writes performed.")

        elif choice in ("e", "edit"):
            new_title = input(f"New Title [{wo.title}]: ").strip() or wo.title
            new_priority = input(f"New Priority (P1/P2/P3/P4) [{wo.priority}]: ").strip() or wo.priority
            resume_cmd = Command(resume={"action": "edit", "edited_data": {"title": new_title, "priority": new_priority}})
            for event in graph.stream(resume_cmd, config=config):
                for node_name, output in event.items():
                    print(f"--> [NODE COMPLETED]: {node_name}")
            print("\n[SUCCESS] Work order edited, approved, and created.")

        else:
            print(f"\n[PAUSED] Run checkpoint saved. Resume anytime with:\n  opsagent resume {thread_id}\n")

    else:
        # Finished without interrupt (e.g. false alarm or unknown)
        res_note = state.values.get("resolution_notes")
        print(f"\n[FINAL OUTCOME]: {state.values.get('final_status')}")
        if res_note:
            print(f"Notes: {res_note}\n")


def cmd_resume(args: argparse.Namespace) -> None:
    """Resume an interrupted checkpoint from SQLite."""
    print_banner()
    thread_id = args.thread_id
    checkpointer = get_sqlite_checkpointer(args.checkpoint_path)
    graph = build_opsagent_graph(checkpointer=checkpointer)

    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": get_tracer_callbacks(verbose=not args.quiet),
    }

    state = graph.get_state(config)
    if not state.values:
        print(f"[ERROR] No checkpoint found for thread_id '{thread_id}' in {args.checkpoint_path}")
        sys.exit(1)

    print(f"\n[RESUMING] Loaded checkpoint for thread '{thread_id}' (Next nodes: {state.next})")
    action = args.action.lower()

    if action in ("approve", "a"):
        resume_cmd = Command(resume={"action": "approve"})
    elif action in ("reject", "r"):
        resume_cmd = Command(resume={"action": "reject"})
    elif action in ("edit", "e"):
        edited = json.loads(args.edit_json) if args.edit_json else {}
        resume_cmd = Command(resume={"action": "edit", "edited_data": edited})
    else:
        print(f"[ERROR] Invalid action '{action}'. Choose from: approve, reject, edit.")
        sys.exit(1)

    for event in graph.stream(resume_cmd, config=config):
        for node_name in event:
            print(f"--> [NODE COMPLETED]: {node_name}")

    final_state = graph.get_state(config)
    exec_res = final_state.values.get("execution_result")
    if exec_res:
        print(f"\n[SUCCESS] Work Order created: {exec_res.get('work_order_id')}")
    else:
        print(f"\n[COMPLETE] Workflow finished with status: {final_state.values.get('final_status')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpsAgent Facilities Maintenance Orchestrator")
    parser.add_argument("--db-path", default=None, help="DuckDB database path")
    parser.add_argument("--checkpoint-path", default="checkpoints/opsagent.sqlite", help="SQLite checkpoint database")
    parser.add_argument("--quiet", action="store_true", help="Suppress trace logs")

    subparsers = parser.add_subparsers(dest="command")

    # `run` subcommand
    p_run = subparsers.add_parser("run", help="Investigate and diagnose an alarm")
    p_run.add_argument("--alarm-id", required=True, help="Target alarm identifier (e.g. ALARM-001)")
    p_run.add_argument("--thread-id", default=None, help="Custom execution thread id")
    p_run.add_argument("--auto-approve", action="store_true", help="Auto-approve without interactive prompt")

    # `resume` subcommand
    p_res = subparsers.add_parser("resume", help="Resume interrupted checkpoint")
    p_res.add_argument("thread_id", help="Thread ID to resume")
    p_res.add_argument("--action", default="approve", choices=["approve", "reject", "edit"], help="Approval action")
    p_res.add_argument("--edit-json", default=None, help="JSON string of edited work order fields")

    # `list-alarms` subcommand
    subparsers.add_parser("list-alarms", help="List all open alarms in database")

    args = parser.parse_args()

    if args.command == "run":
        cmd_run(args)
    elif args.command == "resume":
        cmd_resume(args)
    elif args.command == "list-alarms":
        cmd_list_alarms(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
