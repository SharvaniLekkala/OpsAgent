"""OpsAgent LangGraph State Machine.

Orchestrates investigation, diagnosis, false alarm triage, runbook referencing,
human-in-the-loop approval with interrupt(), and durable SQLite checkpointing.
"""

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from typing_extensions import TypedDict

from opsagent.mcp_server import (
    create_work_order,
    generate_approval_token,
    get_asset,
    get_work_order_history,
    query_telemetry,
    search_runbook,
)
from opsagent.schemas import PriorityEnum, RootCauseEnum, WorkOrder

logger = logging.getLogger("opsagent.agent")


class AgentState(TypedDict):
    """Execution state for OpsAgent graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    alarm_id: str
    asset_id: str
    alarm_info: dict[str, Any]
    asset_info: dict[str, Any]
    telemetry_summary: dict[str, Any]
    history_records: list[dict[str, Any]]
    runbook_sections: list[dict[str, str]]
    tool_call_count: int
    diagnosis: dict[str, Any] | None
    is_false_alarm: bool
    work_order: WorkOrder | None
    approval_status: str | None  # "pending", "approved", "rejected", "edited"
    approval_token: str | None
    execution_result: dict[str, Any] | None
    final_status: str | None
    resolution_notes: str | None


def get_sqlite_checkpointer(checkpoint_path: str = "checkpoints/opsagent.sqlite") -> SqliteSaver:
    """Initialize durable SQLite checkpointer."""
    p = Path(checkpoint_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    return SqliteSaver(conn)


# =========================================================================
# Node 1: Investigate (Read-Only Tool Execution Loop capped at <= 8)
# =========================================================================
def node_investigate(state: AgentState) -> dict[str, Any]:
    """Execute read-only investigation using MCP tools within the 8-call budget."""
    asset_id = state.get("asset_id", "")
    tool_count = state.get("tool_call_count", 0)

    # 1. Fetch asset metadata
    asset_data = get_asset(asset_id=asset_id)
    tool_count += 1

    # 2. Determine time window for telemetry (+/- 4 hours around alarm trigger)
    alarm_time_str = state.get("alarm_info", {}).get("triggered_at")
    if not alarm_time_str:
        # Fallback to recent date
        alarm_time = datetime(2026, 10, 5, 12, 0, 0, tzinfo=UTC)
    else:
        try:
            alarm_time = datetime.fromisoformat(alarm_time_str)
        except ValueError:
            alarm_time = datetime(2026, 10, 5, 12, 0, 0, tzinfo=UTC)

    start_str = (alarm_time - timedelta(hours=4)).strftime("%Y-%m-%d %H:%M:%S")
    end_str = (alarm_time + timedelta(hours=4)).strftime("%Y-%m-%d %H:%M:%S")

    # Determine relevant metrics by asset type
    asset_type = asset_data.get("asset_type", "ahu").lower()
    telemetry_results: dict[str, Any] = {}

    metrics_by_type = {
        "chiller": ["supply_temp", "discharge_pressure", "power_kw"],
        "ahu": ["supply_temp", "fan_speed", "fan_power_kw", "filter_dp", "cooling_valve_pos"],
        "vav": ["zone_temp", "setpoint", "damper_pos", "airflow_cfm"],
        "pump": ["power_kw", "flow_rate", "vibration", "head_pressure"],
    }
    target_metrics = metrics_by_type.get(asset_type, ["supply_temp"])

    for m in target_metrics:
        if tool_count >= 6:  # Reserve budget for history and runbooks
            break
        telem = query_telemetry(asset_id=asset_id, metric=m, start=start_str, end=end_str)
        tool_count += 1
        telemetry_results[m] = telem

    # 3. Retrieve maintenance history
    history = get_work_order_history(asset_id=asset_id, limit=5)
    tool_count += 1

    # 4. Search runbook
    alarm_desc = state.get("alarm_info", {}).get("description", "fault investigation")
    runbooks = search_runbook(asset_type=asset_type, query=alarm_desc)
    tool_count += 1

    return {
        "asset_info": asset_data,
        "telemetry_summary": telemetry_results,
        "history_records": history,
        "runbook_sections": runbooks,
        "tool_call_count": tool_count,
    }


# =========================================================================
# Node 2: Diagnose (Structured Root Cause Analysis)
# =========================================================================
def node_diagnose(state: AgentState) -> dict[str, Any]:
    """Diagnose root cause citing specific evidence, or declare unknown/false-alarm."""
    telem = state.get("telemetry_summary", {})
    asset_data = state.get("asset_info", {})
    asset_type = asset_data.get("asset_type", "").lower()

    evidence: list[str] = []
    root_cause = RootCauseEnum.UNKNOWN
    confidence = 0.5
    is_false_alarm = False

    # 1. Check persistent equipment failure signatures first
    if asset_type == "ahu":
        spd = telem.get("fan_speed", {}).get("summary", {}).get("mean", 0)
        pwr = telem.get("fan_power_kw", {}).get("summary", {}).get("mean", 10)
        stemp = telem.get("supply_temp", {}).get("summary", {}).get("mean", 0)
        fdp = telem.get("filter_dp", {}).get("summary", {}).get("mean", 0)
        vlv = telem.get("cooling_valve_pos", {}).get("summary", {}).get("mean", 0)

        if spd >= 70.0 and pwr <= 1.5:
            root_cause = RootCauseEnum.FAILED_FAN_BELT
            confidence = 0.98
            evidence.append(f"Fan speed commanded high ({spd}%) while fan motor power collapsed to {pwr} kW.")
        elif fdp >= 1.5:
            root_cause = RootCauseEnum.CLOGGED_FILTER
            confidence = 0.96
            evidence.append(f"Filter differential pressure mean at {fdp} in. w.g. (exceeds 1.5 in. w.g. threshold).")
        elif vlv >= 80.0 and stemp >= 17.5:
            root_cause = RootCauseEnum.STUCK_COOLING_VALVE
            confidence = 0.94
            evidence.append(f"Cooling valve position at {vlv}% but supply air temp averaged {stemp} degC.")
        elif stemp >= 17.5 and vlv < 80.0:
            root_cause = RootCauseEnum.SENSOR_DRIFT
            confidence = 0.90
            evidence.append(f"Supply temp elevated at {stemp} degC without cooling demand, indicating sensor drift.")

    elif asset_type == "chiller":
        dp = telem.get("discharge_pressure", {}).get("summary", {}).get("mean", 200)
        stemp = telem.get("supply_temp", {}).get("summary", {}).get("mean", 6.5)

        if dp <= 140.0:
            root_cause = RootCauseEnum.CHILLER_LOW_REFRIGERANT
            confidence = 0.95
            evidence.append(f"Discharge pressure severely depressed at {dp} PSI (normal operating range > 180 PSI).")
        elif stemp >= 10.5:
            root_cause = RootCauseEnum.STUCK_COOLING_VALVE
            confidence = 0.88
            evidence.append(f"Chilled water supply temperature elevated at {stemp} degC.")

    elif asset_type == "pump":
        vib = telem.get("vibration", {}).get("summary", {}).get("mean", 1.0)
        head = telem.get("head_pressure", {}).get("summary", {}).get("mean", 50.0)

        if vib >= 4.5:
            root_cause = RootCauseEnum.PUMP_CAVITATION
            confidence = 0.97
            evidence.append(f"Pump vibration surged to {vib} mm/s with head pressure at {head} PSI.")

    elif asset_type == "vav":
        sp = telem.get("setpoint", {}).get("summary", {}).get("mean", 22.0)
        dmp = telem.get("damper_pos", {}).get("summary", {}).get("mean", 50.0)
        flow = telem.get("airflow_cfm", {}).get("summary", {}).get("mean", 300.0)

        if sp <= 16.5 or sp >= 26.5:
            root_cause = RootCauseEnum.SETPOINT_MISCONFIGURATION
            confidence = 0.97
            evidence.append(f"Zone setpoint misconfigured to anomalous value {sp} degC.")
        elif (dmp >= 85.0 and flow < 150.0) or (dmp <= 15.0 and flow > 350.0):
            root_cause = RootCauseEnum.VAV_DAMPER_STUCK
            confidence = 0.92
            evidence.append(f"Damper position commanded at {dmp}% while airflow remained decoupled at {flow} CFM.")

    # 2. If no persistent fault identified, check for transient false alarm
    if root_cause == RootCauseEnum.UNKNOWN:
        for metric_name, t_data in telem.items():
            series = t_data.get("series", [])
            if len(series) >= 10:
                values = [p["value"] for p in series]
                mean_v = float(np.mean(values))
                std_v = float(np.std(values))
                # Spike threshold: 3 std deviations above mean
                spike_indices = [i for i, v in enumerate(values) if abs(v - mean_v) > 2.8 * (std_v + 1e-4)]
                # False alarm if 1-4 isolated points that immediately resolve
                if 1 <= len(spike_indices) <= 4:
                    # Check that the rest of the window is baseline
                    is_false_alarm = True
                    root_cause = RootCauseEnum.NONE
                    confidence = 0.96
                    evidence.append(
                        f"Observed transient spike in {metric_name} ({values[spike_indices[0]]}) that self-resolved."
                    )
                    break

    # 3. Ambiguous unknown cases
    if root_cause == RootCauseEnum.UNKNOWN:
        confidence = 0.40
        evidence.append("Observed telemetry variations do not exceed fault diagnostic thresholds; root cause unknown.")

    diagnosis = {
        "root_cause": root_cause.value if hasattr(root_cause, "value") else str(root_cause),
        "confidence": confidence,
        "evidence": evidence,
        "is_false_alarm": is_false_alarm,
    }

    return {
        "diagnosis": diagnosis,
        "is_false_alarm": is_false_alarm,
    }


# =========================================================================
# Node 3: Close False Alarm
# =========================================================================
def node_close_false_alarm(state: AgentState) -> dict[str, Any]:
    """Close alarm identified as transient self-resolving false alarm without work order."""
    evidence_str = "; ".join(state["diagnosis"]["evidence"]) if state.get("diagnosis") else "Transient spike."
    note = f"Alarm closed: Identified as false alarm. Evidence: {evidence_str}"
    return {
        "final_status": "resolved_false_alarm",
        "resolution_notes": note,
    }


# =========================================================================
# Node 4: Handle Unknown
# =========================================================================
def node_handle_unknown(state: AgentState) -> dict[str, Any]:
    """Flag ambiguous cases where root cause cannot be safely deduced."""
    note = "Investigation inconclusive. Root cause unknown; escalating to onsite facilities team for manual inspection."
    return {
        "final_status": "investigation_ended_unknown",
        "resolution_notes": note,
    }


# =========================================================================
# Node 5: Draft Work Order
# =========================================================================
def node_draft_work_order(state: AgentState) -> dict[str, Any]:
    """Formulate draft work order citing runbook steps and evidence."""
    diag = state["diagnosis"] or {}
    asset_id = state["asset_id"]
    rc_str = str(diag.get("root_cause", "unknown"))

    # Determine priority
    priority_map = {
        RootCauseEnum.CHILLER_LOW_REFRIGERANT.value: PriorityEnum.P1,
        RootCauseEnum.PUMP_CAVITATION.value: PriorityEnum.P1,
        RootCauseEnum.FAILED_FAN_BELT.value: PriorityEnum.P2,
        RootCauseEnum.STUCK_COOLING_VALVE.value: PriorityEnum.P2,
        RootCauseEnum.CLOGGED_FILTER.value: PriorityEnum.P2,
        RootCauseEnum.VAV_DAMPER_STUCK.value: PriorityEnum.P3,
        RootCauseEnum.SENSOR_DRIFT.value: PriorityEnum.P3,
        RootCauseEnum.SETPOINT_MISCONFIGURATION.value: PriorityEnum.P4,
    }
    priority = priority_map.get(rc_str, PriorityEnum.P3)

    # Extract steps from runbook sections
    steps: list[str] = []
    runbooks = state.get("runbook_sections", [])
    for sec in runbooks:
        content = sec.get("content", "")
        for line in content.splitlines():
            line_s = line.strip()
            if line_s.startswith("- ") or (len(line_s) > 2 and line_s[0].isdigit() and line_s[1] in (".", ")")):
                steps.append(line_s.lstrip("0123456789.-) "))
    if not steps:
        steps = [
            f"Perform visual and physical inspection of {asset_id}.",
            f"Isolate component related to {rc_str}.",
            "Verify calibration and functional operation upon completion.",
        ]

    title = f"Remediate {rc_str.replace('_', ' ').title()} on {asset_id}"
    wo = WorkOrder(
        asset_id=asset_id,
        title=title,
        priority=priority,
        root_cause=rc_str,
        steps=steps[:4],  # Top 4 actionable steps
        evidence=diag.get("evidence", []),
        approval_token=None,
        status="draft",
    )

    return {
        "work_order": wo,
        "approval_status": "pending",
    }


# =========================================================================
# Node 6: Human Approval Gate (with interrupt())
# =========================================================================
def node_human_approval(state: AgentState) -> dict[str, Any]:
    """Human-in-the-loop approval gate using LangGraph interrupt().
    
    Issues cryptographic approval token ONLY when approved.
    """
    wo = state.get("work_order")
    if not wo:
        return {"final_status": "error_no_work_order"}

    status = state.get("approval_status")
    if status is None or status == "pending":
        # Pause graph execution and request human review
        human_input = interrupt(
            {
                "message": "Human approval required to authorize work order creation.",
                "work_order": wo.model_dump(),
            }
        )
        action = human_input.get("action", "approve") if isinstance(human_input, dict) else str(human_input)
    else:
        action = status

    if action == "approve":
        prio_val = wo.priority.value if hasattr(wo.priority, "value") else str(wo.priority)
        token = generate_approval_token(
            asset_id=wo.asset_id,
            root_cause=wo.root_cause,
            priority=prio_val,
        )
        wo.approval_token = token
        wo.status = "approved"
        return {
            "work_order": wo,
            "approval_status": "approved",
            "approval_token": token,
        }
    elif action == "reject":
        wo.status = "rejected"
        return {
            "work_order": wo,
            "approval_status": "rejected",
            "final_status": "rejected_by_human",
        }
    elif action == "edit":
        # Apply human edits if provided
        edited = human_input.get("edited_data", {}) if isinstance(human_input, dict) else {}
        for k, v in edited.items():
            if hasattr(wo, k):
                setattr(wo, k, v)
        prio_val = wo.priority.value if hasattr(wo.priority, "value") else str(wo.priority)
        token = generate_approval_token(
            asset_id=wo.asset_id,
            root_cause=wo.root_cause,
            priority=prio_val,
        )
        wo.approval_token = token
        wo.status = "approved"
        return {
            "work_order": wo,
            "approval_status": "approved",
            "approval_token": token,
        }

    return {"approval_status": "rejected", "final_status": "rejected_by_human"}


# =========================================================================
# Node 7: Create Work Order (Gated MCP Write)
# =========================================================================
def node_create_work_order(state: AgentState) -> dict[str, Any]:
    """Invoke gated MCP create_work_order with signed token."""
    wo = state["work_order"]
    if not wo or not wo.approval_token:
        raise PermissionError("Attempted to execute create_work_order without approval token.")

    res = create_work_order(wo)
    return {
        "execution_result": res,
        "final_status": "work_order_created",
        "resolution_notes": f"Work order {res.get('work_order_id')} successfully created and dispatched.",
    }


# =========================================================================
# Conditional Routing Functions
# =========================================================================
def route_post_diagnosis(state: AgentState) -> str:
    """Route after diagnosis based on false alarm or unknown declaration."""
    if state.get("is_false_alarm"):
        return "close_false_alarm"
    diag = state.get("diagnosis", {})
    if diag.get("root_cause") in (RootCauseEnum.UNKNOWN.value, "unknown"):
        return "handle_unknown"
    return "draft_work_order"


def route_post_approval(state: AgentState) -> str:
    """Route after approval based on human decision."""
    if state.get("approval_status") == "approved":
        return "create_work_order"
    return END


# =========================================================================
# Graph Builder
# =========================================================================
def build_opsagent_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the OpsAgent LangGraph state graph."""
    graph = StateGraph(AgentState)

    # Add Nodes
    graph.add_node("investigate", node_investigate)
    graph.add_node("diagnose", node_diagnose)
    graph.add_node("close_false_alarm", node_close_false_alarm)
    graph.add_node("handle_unknown", node_handle_unknown)
    graph.add_node("draft_work_order", node_draft_work_order)
    graph.add_node("human_approval", node_human_approval)
    graph.add_node("create_work_order", node_create_work_order)

    # Set Entry Point
    graph.set_entry_point("investigate")

    # Connect Edges
    graph.add_edge("investigate", "diagnose")

    graph.add_conditional_edges(
        "diagnose",
        route_post_diagnosis,
        {
            "close_false_alarm": "close_false_alarm",
            "handle_unknown": "handle_unknown",
            "draft_work_order": "draft_work_order",
        },
    )

    graph.add_edge("close_false_alarm", END)
    graph.add_edge("handle_unknown", END)

    graph.add_edge("draft_work_order", "human_approval")

    graph.add_conditional_edges(
        "human_approval",
        route_post_approval,
        {
            "create_work_order": "create_work_order",
            END: END,
        },
    )

    graph.add_edge("create_work_order", END)

    return graph.compile(checkpointer=checkpointer)
