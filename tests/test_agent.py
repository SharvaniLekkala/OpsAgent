"""Unit tests for OpsAgent LangGraph state machine, interrupt gate, and checkpointing."""

import json
import sqlite3
from pathlib import Path

import duckdb
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from opsagent.agent import build_opsagent_graph


@pytest.fixture
def sqlite_checkpointer(tmp_path):
    checkpoint_file = tmp_path / "test_checkpoints.sqlite"
    conn = sqlite3.connect(str(checkpoint_file), check_same_thread=False)
    return SqliteSaver(conn)


def test_agent_investigation_and_approval_flow(db_path, sqlite_checkpointer):
    """Test full flow: investigate -> diagnose -> draft -> interrupt -> approve -> create."""
    # Read ground truth to pick a real fault
    gt_file = Path(__file__).resolve().parents[1] / "evals" / "ground_truth.json"
    with gt_file.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    # Pick first scenario that is not false alarm and not unknown
    target_id = None
    target_asset = None
    for aid, data in gt.items():
        if not data["is_false_alarm"] and data["expected_root_cause"] != "unknown":
            target_id = aid
            target_asset = data["asset_id"]
            break

    assert target_id is not None

    # Load alarm info from db
    conn = duckdb.connect(str(db_path), read_only=True)
    row = conn.execute("SELECT * FROM alarms WHERE alarm_id = ?", [target_id]).fetchone()
    conn.close()

    alarm_info = {
        "alarm_id": row[0],
        "asset_id": row[1],
        "alarm_type": row[2],
        "severity": row[3],
        "triggered_at": str(row[4]),
        "status": row[5],
        "description": row[6],
    }

    graph = build_opsagent_graph(checkpointer=sqlite_checkpointer)
    thread_id = f"test_thread_{target_id}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "messages": [],
        "alarm_id": target_id,
        "asset_id": target_asset,
        "alarm_info": alarm_info,
        "asset_info": {},
        "telemetry_summary": {},
        "history_records": [],
        "runbook_sections": [],
        "tool_call_count": 0,
        "diagnosis": None,
        "is_false_alarm": False,
        "work_order": None,
        "approval_status": None,
        "approval_token": None,
        "execution_result": None,
        "final_status": None,
        "resolution_notes": None,
    }

    # Stream until interrupt
    events = list(graph.stream(initial_state, config=config))
    assert len(events) >= 3

    # Check paused at human_approval interrupt
    state = graph.get_state(config)
    assert "human_approval" in state.next
    assert state.values["work_order"] is not None
    assert state.values["work_order"].approval_token is None  # Token NOT yet issued!

    # Resume with approval
    resume_cmd = Command(resume={"action": "approve"})
    resume_events = list(graph.stream(resume_cmd, config=config))
    assert len(resume_events) >= 1

    final_state = graph.get_state(config)
    assert final_state.values["approval_status"] == "approved"
    assert final_state.values["work_order"].approval_token is not None  # Token issued!
    assert final_state.values["final_status"] == "work_order_created"
    assert final_state.values["execution_result"] is not None


def test_agent_human_rejection_flow(db_path, sqlite_checkpointer):
    """Test that human rejection halts execution without writing a work order."""
    gt_file = Path(__file__).resolve().parents[1] / "evals" / "ground_truth.json"
    with gt_file.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    target_id = next(aid for aid, d in gt.items() if not d["is_false_alarm"] and d["expected_root_cause"] != "unknown")
    conn = duckdb.connect(str(db_path), read_only=True)
    row = conn.execute("SELECT * FROM alarms WHERE alarm_id = ?", [target_id]).fetchone()
    conn.close()

    alarm_info = {
        "alarm_id": row[0],
        "asset_id": row[1],
        "alarm_type": row[2],
        "severity": row[3],
        "triggered_at": str(row[4]),
        "status": row[5],
        "description": row[6],
    }

    graph = build_opsagent_graph(checkpointer=sqlite_checkpointer)
    thread_id = f"test_thread_reject_{target_id}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "messages": [],
        "alarm_id": target_id,
        "asset_id": row[1],
        "alarm_info": alarm_info,
        "asset_info": {},
        "telemetry_summary": {},
        "history_records": [],
        "runbook_sections": [],
        "tool_call_count": 0,
        "diagnosis": None,
        "is_false_alarm": False,
        "work_order": None,
        "approval_status": None,
        "approval_token": None,
        "execution_result": None,
        "final_status": None,
        "resolution_notes": None,
    }

    list(graph.stream(initial_state, config=config))
    state = graph.get_state(config)
    assert "human_approval" in state.next

    # Resume with reject
    resume_cmd = Command(resume={"action": "reject"})
    list(graph.stream(resume_cmd, config=config))

    final_state = graph.get_state(config)
    assert final_state.values["approval_status"] == "rejected"
    assert final_state.values["final_status"] == "rejected_by_human"
    assert final_state.values["execution_result"] is None


def test_agent_false_alarm_triage(db_path, sqlite_checkpointer):
    """Test that false alarm does not trigger draft or human approval."""
    gt_file = Path(__file__).resolve().parents[1] / "evals" / "ground_truth.json"
    with gt_file.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    # Find false alarm scenario
    fa_id = next(aid for aid, d in gt.items() if d["is_false_alarm"])
    conn = duckdb.connect(str(db_path), read_only=True)
    row = conn.execute("SELECT * FROM alarms WHERE alarm_id = ?", [fa_id]).fetchone()
    conn.close()

    alarm_info = {
        "alarm_id": row[0],
        "asset_id": row[1],
        "alarm_type": row[2],
        "severity": row[3],
        "triggered_at": str(row[4]),
        "status": row[5],
        "description": row[6],
    }

    graph = build_opsagent_graph(checkpointer=sqlite_checkpointer)
    thread_id = f"test_thread_fa_{fa_id}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "messages": [],
        "alarm_id": fa_id,
        "asset_id": row[1],
        "alarm_info": alarm_info,
        "asset_info": {},
        "telemetry_summary": {},
        "history_records": [],
        "runbook_sections": [],
        "tool_call_count": 0,
        "diagnosis": None,
        "is_false_alarm": False,
        "work_order": None,
        "approval_status": None,
        "approval_token": None,
        "execution_result": None,
        "final_status": None,
        "resolution_notes": None,
    }

    list(graph.stream(initial_state, config=config))
    final_state = graph.get_state(config)

    assert final_state.values["is_false_alarm"] is True
    assert final_state.values["final_status"] == "resolved_false_alarm"
    assert final_state.values["work_order"] is None  # No work order drafted!
    assert "human_approval" not in final_state.next
