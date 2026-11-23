"""Unit tests for OpsAgent MCP server tools and security gates."""

import duckdb
import pytest

from opsagent.mcp_server import (
    create_work_order,
    generate_approval_token,
    get_asset,
    get_work_order_history,
    list_open_alarms,
    query_telemetry,
    search_runbook,
    verify_approval_token,
)
from opsagent.schemas import PriorityEnum, RootCauseEnum, WorkOrder


def test_list_open_alarms(db_path):
    alarms = list_open_alarms(db_path=str(db_path))
    assert isinstance(alarms, list)
    assert len(alarms) >= 30
    first = alarms[0]
    assert "alarm_id" in first
    assert "asset_id" in first
    assert "severity" in first
    assert "triggered_at" in first
    assert "description" in first


def test_get_asset(db_path):
    asset = get_asset(asset_id="CH-1", db_path=str(db_path))
    assert asset["asset_id"] == "CH-1"
    assert asset["asset_type"] == "chiller"
    assert "model" in asset

    # Test unknown asset
    unknown = get_asset(asset_id="UNKNOWN-99", db_path=str(db_path))
    assert "error" in unknown


def test_query_telemetry(db_path):
    res = query_telemetry(
        asset_id="CH-1",
        metric="supply_temp",
        start="2026-10-01 00:00:00",
        end="2026-10-05 00:00:00",
        db_path=str(db_path),
    )
    assert res["count"] > 0
    assert "summary" in res
    assert res["summary"]["mean"] is not None
    assert res["summary"]["min"] <= res["summary"]["max"]
    assert len(res["series"]) <= 200


def test_get_work_order_history(db_path):
    history = get_work_order_history(asset_id="CH-1", limit=5, db_path=str(db_path))
    assert isinstance(history, list)
    assert len(history) >= 1
    assert "work_order_id" in history[0]
    assert history[0]["asset_id"] == "CH-1"


def test_search_runbook():
    results = search_runbook(asset_type="chiller", query="low refrigerant pressure and high discharge temperature")
    assert isinstance(results, list)
    assert len(results) <= 2
    assert len(results) >= 1
    assert any("refrigerant" in r["title"].lower() or "refrigerant" in r["content"].lower() for r in results)


def test_create_work_order_rejects_without_token(db_path):
    wo = WorkOrder(
        asset_id="CH-1",
        title="Unauthorized Repair",
        priority=PriorityEnum.P1,
        root_cause=RootCauseEnum.CHILLER_LOW_REFRIGERANT.value,
        steps=["Test step"],
        evidence=["Observed high temp"],
        approval_token=None,
    )
    with pytest.raises(PermissionError) as exc_info:
        create_work_order(wo, db_path=str(db_path))
    assert "REJECTED: Unauthorized" in str(exc_info.value)

    # Check audit log recorded the rejection
    conn = duckdb.connect(str(db_path), read_only=False)
    rejections = conn.execute(
        "SELECT status FROM audit_log WHERE tool_name = 'create_work_order' AND status = 'REJECTED_UNAUTHORIZED'"
    ).fetchall()
    conn.close()
    assert len(rejections) >= 1


def test_create_work_order_rejects_forged_token(db_path):
    wo = WorkOrder(
        asset_id="CH-1",
        title="Forged Repair",
        priority=PriorityEnum.P1,
        root_cause=RootCauseEnum.CHILLER_LOW_REFRIGERANT.value,
        approval_token="fake_token:12345:forged_signature",
    )
    with pytest.raises(PermissionError):
        create_work_order(wo, db_path=str(db_path))


def test_create_work_order_authorized_success(db_path):
    token = generate_approval_token(
        asset_id="AHU-1",
        root_cause=RootCauseEnum.CLOGGED_FILTER.value,
        priority="P2",
    )
    assert verify_approval_token(token, "AHU-1", RootCauseEnum.CLOGGED_FILTER.value, "P2")

    wo = WorkOrder(
        asset_id="AHU-1",
        title="Replace Clogged Air Filter",
        priority=PriorityEnum.P2,
        root_cause=RootCauseEnum.CLOGGED_FILTER.value,
        steps=["Inspect differential pressure", "Replace MERV-13 filter media"],
        evidence=["Filter differential pressure exceeded 1.8 in. w.g."],
        approval_token=token,
    )
    result = create_work_order(wo, db_path=str(db_path))
    assert result["status"] == "created"
    assert result["work_order_id"].startswith("WO-")

    # Verify persistent write in work_order_history
    conn = duckdb.connect(str(db_path), read_only=False)
    row = conn.execute(
        "SELECT * FROM work_order_history WHERE wo_id = ?",
        [result["work_order_id"]],
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[1] == "AHU-1"
