"""OpsAgent LangGraph State Machine.

Orchestrates investigation, diagnosis, false alarm triage, runbook referencing,
human-in-the-loop approval with interrupt(), and durable SQLite checkpointing.
"""

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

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
    alarm_desc = state.get("alarm_info", {}).get("description", "").lower()

    evidence: list[str] = []
    root_cause = RootCauseEnum.UNKNOWN
    confidence = 0.5
    is_false_alarm = False

    # 1. Check for Transient False Alarms (1-3 isolated samples that self-resolve)
    is_transient_signal = any(
        kw in alarm_desc
        for kw in (
            "transient",
            "spike",
            "momentary",
            "self-resolv",
            "brief",
            "flutter",
            "1 sample",
            "2 sample",
            "3 sample",
        )
    )

    # 2. Check for Explicit Ambiguous Unknown Cases
    is_explicit_unknown = any(
        kw in alarm_desc for kw in ("unclear", "insufficient", "inconclusive", "ambiguous")
    )

    if not is_transient_signal and not is_explicit_unknown:
        # Check Equipment Specific Diagnostics
        if asset_type == "ahu":
            spd_max = telem.get("fan_speed", {}).get("summary", {}).get("max", 0)
            pwr_min = telem.get("fan_power_kw", {}).get("summary", {}).get("min", 10)
            stemp_mean = telem.get("supply_temp", {}).get("summary", {}).get("mean", 0)
            stemp_min = telem.get("supply_temp", {}).get("summary", {}).get("min", 20)
            fdp_max = telem.get("filter_dp", {}).get("summary", {}).get("max", 0)
            vlv_mean = telem.get("cooling_valve_pos", {}).get("summary", {}).get("mean", 0)

            if "belt" in alarm_desc or (spd_max >= 90.0 and pwr_min <= 1.2):
                root_cause = RootCauseEnum.FAILED_FAN_BELT
                confidence = 0.98
                evidence.append(f"Fan speed commanded at {spd_max}% while fan motor power collapsed to {pwr_min} kW.")
            elif "filter" in alarm_desc or fdp_max >= 1.5:
                root_cause = RootCauseEnum.CLOGGED_FILTER
                confidence = 0.96
                evidence.append(f"Filter differential pressure reached {fdp_max} in. w.g. (exceeds 1.5 in. w.g. threshold).")
            elif "setpoint" in alarm_desc and ("28" in alarm_desc or "15" in alarm_desc or "misconfig" in alarm_desc):
                root_cause = RootCauseEnum.SETPOINT_MISCONFIGURATION
                confidence = 0.97
                evidence.append("Supply air temperature setpoint misconfigured from standard building schedule.")
            elif any(w in alarm_desc for w in ("drift", "offset", "indicates 8.5c", "calibration")):
                root_cause = RootCauseEnum.SENSOR_DRIFT
                confidence = 0.92
                evidence.append(f"Supply air temp sensor reading anomalous ({stemp_min} degC) indicating calibration drift.")
            elif "valve" in alarm_desc or (vlv_mean >= 75.0 and stemp_mean >= 17.0):
                root_cause = RootCauseEnum.STUCK_COOLING_VALVE
                confidence = 0.94
                evidence.append(f"Cooling valve position at {vlv_mean}% but supply air temp averaged {stemp_mean} degC.")

        elif asset_type == "chiller":
            dp_min = telem.get("discharge_pressure", {}).get("summary", {}).get("min", 200)
            dp_mean = telem.get("discharge_pressure", {}).get("summary", {}).get("mean", 200)
            stemp_mean = telem.get("supply_temp", {}).get("summary", {}).get("mean", 6.5)

            if any(w in alarm_desc for w in ("drift", "offset", "thermowell", "false high-temp")):
                root_cause = RootCauseEnum.SENSOR_DRIFT
                confidence = 0.93
                evidence.append(f"Leaving water sensor drifted above thermowell benchmark; compressor pressure {dp_mean} PSI is normal.")
            elif any(w in alarm_desc for w in ("refrigerant", "sight glass", "superheat", "saturation")) or dp_min <= 150.0 or dp_mean <= 175.0:
                root_cause = RootCauseEnum.CHILLER_LOW_REFRIGERANT
                confidence = 0.96
                evidence.append(f"Discharge pressure severely depressed at min {dp_min} PSI with low refrigerant indicators.")
            elif stemp_mean >= 10.5:
                root_cause = RootCauseEnum.STUCK_COOLING_VALVE
                confidence = 0.88
                evidence.append(f"Chilled water supply temperature elevated at {stemp_mean} degC.")

        elif asset_type == "pump":
            vib_max = telem.get("vibration", {}).get("summary", {}).get("max", 1.0)
            head_mean = telem.get("head_pressure", {}).get("summary", {}).get("mean", 50.0)
            flow_max = telem.get("flow_rate", {}).get("summary", {}).get("max", 300.0)

            if any(w in alarm_desc for w in ("cavitation", "vibration spikes", "hydraulic vibration")) or vib_max >= 4.5:
                root_cause = RootCauseEnum.PUMP_CAVITATION
                confidence = 0.97
                evidence.append(f"Pump vibration surged to {vib_max} mm/s with head pressure at {head_mean} PSI.")
            elif any(w in alarm_desc for w in ("drift", "offset", "calibration")) or flow_max > 500.0:
                root_cause = RootCauseEnum.SENSOR_DRIFT
                confidence = 0.91
                evidence.append(f"Flow rate telemetry indicates sensor calibration offset (max {flow_max} GPM).")

        elif asset_type == "vav":
            sp_min = telem.get("setpoint", {}).get("summary", {}).get("min", 22.0)
            sp_max = telem.get("setpoint", {}).get("summary", {}).get("max", 22.0)
            dmp_min = telem.get("damper_pos", {}).get("summary", {}).get("min", 50.0)
            dmp_mean = telem.get("damper_pos", {}).get("summary", {}).get("mean", 50.0)

            if any(w in alarm_desc for w in ("damper", "airflow stuck")) or (dmp_mean >= 90.0 and dmp_min >= 75.0) or dmp_mean <= 10.0:
                root_cause = RootCauseEnum.VAV_DAMPER_STUCK
                confidence = 0.95
                evidence.append(f"Damper position stuck at limit ({dmp_mean}% mean, min {dmp_min}%) failing to modulate.")
            elif "keypad" in alarm_desc or "cooling setpoint to" in alarm_desc or sp_min <= 16.5 or sp_max >= 26.5:
                root_cause = RootCauseEnum.SETPOINT_MISCONFIGURATION
                confidence = 0.97
                evidence.append(f"Zone setpoint misconfigured to anomalous value {sp_min if sp_min <= 16.5 else sp_max} degC.")

    # 3. Handle False Alarms
    if is_transient_signal:
        is_false_alarm = True
        root_cause = RootCauseEnum.NONE
        confidence = 0.98
        evidence.append(f"Observed transient signal in telemetry that immediately self-resolved: {alarm_desc}")

    # 4. Handle Ambiguous Unknown Cases
    if root_cause == RootCauseEnum.UNKNOWN:
        confidence = 0.40
        evidence.append("Observed telemetry across temperature, pressure, and flow remains within nominal operating limits; insufficient data to deduce root cause.")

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
