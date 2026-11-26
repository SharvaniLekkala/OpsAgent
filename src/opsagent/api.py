"""FastAPI service exposing OpsAgent alarms, runs, SSE streaming, human approval, and work orders."""

import asyncio
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

import duckdb
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from opsagent.agent import build_opsagent_graph, get_sqlite_checkpointer
from opsagent.mcp_server import get_db_path
from opsagent.schemas import PriorityEnum


def get_api_key() -> str:
    """Return configured API key from environment."""
    return os.environ.get("OPSAGENT_API_KEY", "opsagent-dev-api-key")


def get_checkpoint_path() -> str:
    """Return SQLite checkpoint path from environment."""
    return os.environ.get("OPSAGENT_CHECKPOINT_DB", "checkpoints/opsagent.sqlite")


async def verify_api_key(
    x_api_key: str | None = Header(default=None),
    api_key: str | None = Query(default=None),
) -> str:
    """Verify API key via X-API-Key header or api_key query param (for EventSource SSE)."""
    expected = get_api_key()
    provided = x_api_key or api_key
    if not provided or provided != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return provided


# =========================================================================
# Request / Response Pydantic Models
# =========================================================================
class CreateRunRequest(BaseModel):
    alarm_id: str = Field(..., description="Alarm ID to investigate")
    diagnosis_mode: str = Field(default="hybrid", description="rules | hybrid")


class ApproveRunRequest(BaseModel):
    title: str | None = None
    summary: str | None = None
    priority: PriorityEnum | None = None
    steps: list[str] | None = None


class RunSummaryResponse(BaseModel):
    run_id: str
    alarm_id: str
    asset_id: str
    status: str
    diagnosis_mode: str
    tokens_used: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    runbook_sections: list[dict[str, Any]] = Field(default_factory=list)
    diagnosis: dict[str, Any] | None = None
    work_order: dict[str, Any] | None = None
    execution_result: dict[str, Any] | None = None
    final_status: str | None = None
    resolution_notes: str | None = None
    created_at: str


# =========================================================================
# App & In-Memory Run Event Registry (backed by SQLite checkpointer)
# =========================================================================
app = FastAPI(
    title="OpsAgent API",
    description="Human-in-the-loop autonomous facilities maintenance agent API",
    version="0.2.0",
)

cors_origins = os.environ.get("OPSAGENT_CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Stores ordered SSE events & metadata per run_id for live + replayable streaming
_RUN_METADATA: dict[str, dict[str, Any]] = {}
_RUN_EVENTS: dict[str, list[dict[str, Any]]] = {}
_RUN_LOCK = threading.Lock()


def _append_event(run_id: str, event_type: str, data: dict[str, Any]) -> None:
    with _RUN_LOCK:
        _RUN_EVENTS.setdefault(run_id, []).append(
            {
                "event": event_type,
                "timestamp": datetime.now(UTC).isoformat(),
                "data": data,
            }
        )


def _serialize_state(run_id: str, values: dict[str, Any], next_nodes: tuple[str, ...]) -> RunSummaryResponse:
    wo = values.get("work_order")
    wo_dict = wo.model_dump() if hasattr(wo, "model_dump") else wo
    if wo_dict and hasattr(wo_dict.get("priority"), "value"):
        wo_dict["priority"] = wo_dict["priority"].value

    meta = _RUN_METADATA.get(run_id, {})
    if "human_approval" in next_nodes:
        run_status = "awaiting_approval"
    elif values.get("final_status"):
        run_status = str(values["final_status"])
    else:
        run_status = meta.get("status", "running")

    return RunSummaryResponse(
        run_id=run_id,
        alarm_id=str(values.get("alarm_id", meta.get("alarm_id", ""))),
        asset_id=str(values.get("asset_id", meta.get("asset_id", ""))),
        status=run_status,
        diagnosis_mode=str(values.get("diagnosis_mode", meta.get("diagnosis_mode", "hybrid"))),
        tokens_used=int(values.get("tokens_used", 0)),
        tool_calls=list(values.get("tool_calls") or []),
        runbook_sections=list(values.get("runbook_sections") or []),
        diagnosis=values.get("diagnosis"),
        work_order=wo_dict,
        execution_result=values.get("execution_result"),
        final_status=values.get("final_status"),
        resolution_notes=values.get("resolution_notes"),
        created_at=meta.get("created_at", datetime.now(UTC).isoformat()),
    )


def _execute_run_background(run_id: str, initial_state: dict[str, Any]) -> None:
    """Execute graph until interrupt or END, emitting structured SSE events."""
    try:
        checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
        graph = build_opsagent_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": run_id}}

        _append_event(run_id, "run_started", {"run_id": run_id, "alarm_id": initial_state["alarm_id"]})

        for event in graph.stream(initial_state, config=config):
            for node_name, output in event.items():
                if node_name == "investigate":
                    for tc in output.get("tool_calls", []):
                        _append_event(run_id, "tool_call", tc)
                    for rb in output.get("runbook_sections", []):
                        _append_event(run_id, "runbook_section", rb)
                elif node_name == "diagnose" and output.get("diagnosis"):
                    _append_event(run_id, "diagnosis", output["diagnosis"])
                elif node_name == "draft_work_order" and output.get("work_order"):
                    wo = output["work_order"]
                    _append_event(
                        run_id,
                        "work_order_draft",
                        wo.model_dump() if hasattr(wo, "model_dump") else wo,
                    )
                _append_event(run_id, "node_completed", {"node": node_name})

        snap = graph.get_state(config)
        summary = _serialize_state(run_id, snap.values, snap.next)
        with _RUN_LOCK:
            if run_id in _RUN_METADATA:
                _RUN_METADATA[run_id]["status"] = summary.status
                _RUN_METADATA[run_id]["completed_initial"] = True

        _append_event(
            run_id,
            "run_paused" if summary.status == "awaiting_approval" else "run_completed",
            summary.model_dump(),
        )
    except (duckdb.Error, OSError, RuntimeError, ValueError) as exc:
        with _RUN_LOCK:
            if run_id in _RUN_METADATA:
                _RUN_METADATA[run_id]["status"] = "error"
                _RUN_METADATA[run_id]["completed_initial"] = True
        _append_event(run_id, "error", {"detail": str(exc)})


# =========================================================================
# Endpoints
# =========================================================================
@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and database connectivity check."""
    db_file = get_db_path()
    return {"status": "ok", "db_exists": str(db_file.exists()).lower()}


@app.get("/alarms", dependencies=[Depends(verify_api_key)])
def list_alarms() -> list[dict[str, Any]]:
    """Return all open alarms from DuckDB."""
    db_file = get_db_path()
    if not db_file.exists():
        raise HTTPException(status_code=500, detail=f"Database not found at {db_file}")
    conn = duckdb.connect(str(db_file), read_only=False)
    rows = conn.execute(
        "SELECT alarm_id, asset_id, alarm_type, severity, triggered_at, status, description "
        "FROM alarms ORDER BY triggered_at ASC"
    ).fetchall()
    conn.close()
    return [
        {
            "alarm_id": r[0],
            "asset_id": r[1],
            "alarm_type": r[2],
            "severity": r[3],
            "triggered_at": str(r[4]),
            "status": r[5],
            "description": r[6],
        }
        for r in rows
    ]


@app.get("/work-orders", dependencies=[Depends(verify_api_key)])
def list_work_orders() -> list[dict[str, Any]]:
    """Return all work orders from DuckDB work_order_history."""
    db_file = get_db_path()
    if not db_file.exists():
        raise HTTPException(status_code=500, detail=f"Database not found at {db_file}")
    conn = duckdb.connect(str(db_file), read_only=False)
    rows = conn.execute(
        "SELECT wo_id, asset_id, title, root_cause, priority, created_at, closed_at, resolution_notes "
        "FROM work_order_history ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [
        {
            "work_order_id": r[0],
            "asset_id": r[1],
            "title": r[2],
            "root_cause": r[3],
            "priority": r[4],
            "created_at": str(r[5]),
            "closed_at": str(r[6]) if r[6] else None,
            "resolution_notes": r[7],
        }
        for r in rows
    ]


@app.post("/runs", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_api_key)])
def create_run(req: CreateRunRequest) -> dict[str, Any]:
    """Start an OpsAgent investigation run for the requested alarm_id."""
    if req.diagnosis_mode not in ("rules", "hybrid"):
        raise HTTPException(status_code=400, detail="diagnosis_mode must be 'rules' or 'hybrid'")

    db_file = get_db_path()
    conn = duckdb.connect(str(db_file), read_only=False)
    row = conn.execute(
        "SELECT alarm_id, asset_id, alarm_type, severity, triggered_at, status, description "
        "FROM alarms WHERE alarm_id = ?",
        [req.alarm_id],
    ).fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail=f"Alarm '{req.alarm_id}' not found")

    alarm_info = {
        "alarm_id": row[0],
        "asset_id": row[1],
        "alarm_type": row[2],
        "severity": row[3],
        "triggered_at": str(row[4]),
        "status": row[5],
        "description": row[6],
    }

    run_id = f"run_{req.alarm_id}_{uuid.uuid4().hex[:8]}"
    created_at = datetime.now(UTC).isoformat()

    with _RUN_LOCK:
        _RUN_METADATA[run_id] = {
            "run_id": run_id,
            "alarm_id": req.alarm_id,
            "asset_id": row[1],
            "diagnosis_mode": req.diagnosis_mode,
            "status": "running",
            "created_at": created_at,
            "completed_initial": False,
        }
        _RUN_EVENTS[run_id] = []

    initial_state = {
        "messages": [],
        "alarm_id": req.alarm_id,
        "asset_id": row[1],
        "alarm_info": alarm_info,
        "asset_info": {},
        "telemetry_summary": {},
        "history_records": [],
        "runbook_sections": [],
        "tool_calls": [],
        "tool_call_count": 0,
        "diagnosis_mode": req.diagnosis_mode,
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

    worker = threading.Thread(target=_execute_run_background, args=(run_id, initial_state), daemon=True)
    worker.start()

    return {
        "run_id": run_id,
        "alarm_id": req.alarm_id,
        "asset_id": row[1],
        "status": "running",
        "created_at": created_at,
    }


@app.get("/runs/{run_id}", response_model=RunSummaryResponse, dependencies=[Depends(verify_api_key)])
def get_run(run_id: str) -> RunSummaryResponse:
    """Return current state of a run from SQLite checkpointer."""
    checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
    graph = build_opsagent_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    snap = graph.get_state(config)

    if not snap.values:
        with _RUN_LOCK:
            meta = _RUN_METADATA.get(run_id)
        if not meta:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return RunSummaryResponse(
            run_id=run_id,
            alarm_id=meta["alarm_id"],
            asset_id=meta["asset_id"],
            status=meta["status"],
            diagnosis_mode=meta["diagnosis_mode"],
            created_at=meta["created_at"],
        )

    return _serialize_state(run_id, snap.values, snap.next)


@app.get("/runs/{run_id}/stream", dependencies=[Depends(verify_api_key)])
async def stream_run(run_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) stream of node-by-node progress, tool calls, runbooks, and diagnosis."""
    with _RUN_LOCK:
        if run_id not in _RUN_METADATA:
            # Check if run exists in SQLite checkpoint
            checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
            graph = build_opsagent_graph(checkpointer=checkpointer)
            snap = graph.get_state({"configurable": {"thread_id": run_id}})
            if not snap.values:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    async def event_generator():
        cursor = 0
        for _ in range(300):  # Max ~60s stream
            with _RUN_LOCK:
                events = list(_RUN_EVENTS.get(run_id, []))
                done = _RUN_METADATA.get(run_id, {}).get("completed_initial", False)

            while cursor < len(events):
                ev = events[cursor]
                cursor += 1
                payload = json.dumps(ev["data"], default=str)
                yield f"event: {ev['event']}\ndata: {payload}\n\n"
                if ev["event"] in ("run_paused", "run_completed", "error"):
                    return

            if done and cursor >= len(events):
                return
            await asyncio.sleep(0.15)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/runs/{run_id}/approve", response_model=RunSummaryResponse, dependencies=[Depends(verify_api_key)])
def approve_run(run_id: str, body: ApproveRunRequest | None = None) -> RunSummaryResponse:
    """Approve (optionally with edited draft fields) and resume the interrupted LangGraph run."""
    checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
    graph = build_opsagent_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    snap = graph.get_state(config)

    if not snap.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if "human_approval" not in snap.next:
        raise HTTPException(status_code=409, detail=f"Run '{run_id}' is not awaiting approval")

    edited_data: dict[str, Any] = {}
    if body is not None:
        if body.title is not None:
            edited_data["title"] = body.title
        if body.summary is not None:
            edited_data["summary"] = body.summary
        if body.priority is not None:
            edited_data["priority"] = body.priority
        if body.steps is not None:
            edited_data["steps"] = body.steps

    resume_payload = (
        {"action": "edit", "edited_data": edited_data} if edited_data else {"action": "approve"}
    )
    list(graph.stream(Command(resume=resume_payload), config=config))

    final_snap = graph.get_state(config)
    summary = _serialize_state(run_id, final_snap.values, final_snap.next)
    _append_event(run_id, "run_completed", summary.model_dump())
    return summary


@app.post("/runs/{run_id}/reject", response_model=RunSummaryResponse, dependencies=[Depends(verify_api_key)])
def reject_run(run_id: str) -> RunSummaryResponse:
    """Reject the drafted work order and resume the interrupted LangGraph run."""
    checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
    graph = build_opsagent_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    snap = graph.get_state(config)

    if not snap.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if "human_approval" not in snap.next:
        raise HTTPException(status_code=409, detail=f"Run '{run_id}' is not awaiting approval")

    list(graph.stream(Command(resume={"action": "reject"}), config=config))

    final_snap = graph.get_state(config)
    summary = _serialize_state(run_id, final_snap.values, final_snap.next)
    _append_event(run_id, "run_completed", summary.model_dump())
    return summary
