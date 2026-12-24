"""FastAPI service exposing OpsAgent 2.0 alarms, runs, SSE, RBAC, monitoring, and v1 routes."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import duckdb
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from opsagent.agent import build_opsagent_graph, get_sqlite_checkpointer
from opsagent.llm import SUPPORTED_PROVIDERS, get_provider_status
from opsagent.mcp_server import get_db_path
from opsagent.metrics import METRICS
from opsagent.privacy import get_privacy_backend_status
from opsagent.rag import DEFAULT_RUNBOOKS_DIR
from opsagent.schemas import PriorityEnum
from opsagent.security import (
    ROLE_PERMISSIONS,
    AuthenticatedPrincipal,
    Permission,
    resolve_principal_from_api_key,
)
from opsagent.tracing import configure_structured_logging

configure_structured_logging()

_MAX_CACHED_RUNS = 500


def get_checkpoint_path() -> str:
    """Return SQLite checkpoint path from environment."""
    return os.environ.get("OPSAGENT_CHECKPOINT_DB", "checkpoints/opsagent.sqlite")


async def get_principal(
    x_api_key: str | None = Header(default=None),
    api_key: str | None = Query(default=None),
) -> AuthenticatedPrincipal:
    """Authenticate caller via X-API-Key header or api_key query param (for EventSource SSE)."""
    principal = resolve_principal_from_api_key(x_api_key or api_key)
    if principal is None:
        METRICS.record_security_event("unauthorized_tool")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return principal


def require_permission(perm: Permission):
    """FastAPI dependency enforcing server-side RBAC permission."""

    async def _checker(
        principal: Annotated[AuthenticatedPrincipal, Depends(get_principal)],
    ) -> AuthenticatedPrincipal:
        if not principal.has_permission(perm):
            METRICS.record_security_event("unauthorized_tool")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{principal.role.value}' lacks required permission '{perm.value}'",
            )
        return principal

    return _checker


# Backward-compatible dependency alias
verify_api_key = get_principal


# =========================================================================
# Request / Response Pydantic Models
# =========================================================================
class CreateRunRequest(BaseModel):
    alarm_id: str = Field(..., min_length=1, max_length=64, description="Alarm ID to investigate")
    diagnosis_mode: str = Field(default="hybrid", description="rules | hybrid")


class ApproveRunRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    summary: str | None = Field(default=None, max_length=2000)
    priority: PriorityEnum | None = None
    steps: list[str] | None = Field(default=None, max_length=20)


class SelectProviderRequest(BaseModel):
    provider: str = Field(..., description="ollama | openai | gemini | mock")


class RunSummaryResponse(BaseModel):
    run_id: str
    alarm_id: str
    asset_id: str
    status: str
    diagnosis_mode: str
    tokens_used: int = 0
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_latency_ms: float = 0.0
    estimated_cost_usd: float | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    runbook_sections: list[dict[str, Any]] = Field(default_factory=list)
    diagnosis: dict[str, Any] | None = None
    work_order: dict[str, Any] | None = None
    execution_result: dict[str, Any] | None = None
    final_status: str | None = None
    resolution_notes: str | None = None
    created_at: str


# =========================================================================
# App, Middleware, & Structured Error Handlers
# =========================================================================
app = FastAPI(
    title="OpsAgent 2.0 API",
    description="Enterprise human-in-the-loop facilities maintenance agent platform",
    version="2.0.0",
)

_raw_origins = os.environ.get("OPSAGENT_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
_cors_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _metrics_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        METRICS.record_request(500, elapsed_ms)
        raise
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if request.url.path != "/metrics":
        METRICS.record_request(response.status_code, elapsed_ms)
    return response


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": f"http_{exc.status_code}",
                "message": str(exc.detail),
                "path": request.url.path,
                "timestamp": datetime.now(UTC).isoformat(),
            },
            # Preserve legacy FastAPI `detail` key for backward compatibility
            "detail": exc.detail,
        },
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "validation_error",
                "message": "Invalid request payload",
                "path": request.url.path,
                "timestamp": datetime.now(UTC).isoformat(),
            },
            "detail": exc.errors(),
        },
    )


# Bounded ordered registries for replayable SSE events
_RUN_METADATA: OrderedDict[str, dict[str, Any]] = OrderedDict()
_RUN_EVENTS: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_RUN_LOCK = threading.Lock()
_ACTIVE_PROVIDER_OVERRIDE: str | None = None


def _get_active_provider() -> str:
    if _ACTIVE_PROVIDER_OVERRIDE:
        return _ACTIVE_PROVIDER_OVERRIDE
    return (
        os.environ.get("LLM_PROVIDER")
        or os.environ.get("OPSAGENT_LLM_PROVIDER")
        or "ollama"
    ).lower().strip()


def _register_run(run_id: str, meta: dict[str, Any]) -> None:
    with _RUN_LOCK:
        _RUN_METADATA[run_id] = meta
        _RUN_EVENTS[run_id] = []
        while len(_RUN_METADATA) > _MAX_CACHED_RUNS:
            oldest, _ = _RUN_METADATA.popitem(last=False)
            _RUN_EVENTS.pop(oldest, None)


def _append_event(run_id: str, event_type: str, data: dict[str, Any]) -> None:
    with _RUN_LOCK:
        if run_id not in _RUN_EVENTS and len(_RUN_EVENTS) >= _MAX_CACHED_RUNS:
            oldest, _ = _RUN_EVENTS.popitem(last=False)
            _RUN_METADATA.pop(oldest, None)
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
        llm_provider=values.get("llm_provider"),
        llm_model=values.get("llm_model"),
        llm_latency_ms=float(values.get("llm_latency_ms", 0.0) or 0.0),
        estimated_cost_usd=values.get("estimated_cost_usd"),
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
# Core Endpoints (mounted at root for backward compatibility & /v1)
# =========================================================================
router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness and database connectivity check."""
    db_file = get_db_path()
    return {"status": "ok", "version": "2.0.0", "db_exists": str(db_file.exists()).lower()}


@router.get("/health/ready")
def health_ready() -> dict[str, Any]:
    """Readiness probe verifying DuckDB, runbooks, checkpoints, and LLM provider."""
    db_file = get_db_path()
    ckpt_dir = Path(get_checkpoint_path()).parent
    db_ok = False
    if db_file.exists():
        try:
            conn = duckdb.connect(str(db_file), read_only=True)
            conn.execute("SELECT 1").fetchone()
            conn.close()
            db_ok = True
        except duckdb.Error:
            db_ok = False

    runbooks_ok = DEFAULT_RUNBOOKS_DIR.exists() and any(DEFAULT_RUNBOOKS_DIR.glob("*.md"))
    ckpt_ok = True
    try:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        ckpt_ok = False

    provider_info = get_provider_status(_get_active_provider())
    overall_ok = db_ok and runbooks_ok and ckpt_ok
    return {
        "status": "ready" if overall_ok else "degraded",
        "checks": {
            "duckdb": db_ok,
            "runbooks": runbooks_ok,
            "checkpoints_dir": ckpt_ok,
        },
        "active_provider": provider_info["active_provider"],
        "privacy": get_privacy_backend_status(),
    }


@router.get("/me")
def get_me(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_principal)],
) -> dict[str, Any]:
    """Return authenticated caller role and granted permissions."""
    return {
        "actor": principal.actor,
        "role": principal.role.value,
        "permissions": sorted(p.value for p in ROLE_PERMISSIONS[principal.role]),
    }


@router.get("/providers", dependencies=[Depends(require_permission(Permission.READ_DOCUMENTS))])
def list_providers() -> dict[str, Any]:
    """Return non-secret availability info for all configured LLM providers."""
    data = get_provider_status(_get_active_provider())
    data["privacy"] = get_privacy_backend_status()
    return data


@router.post("/providers/select", dependencies=[Depends(require_permission(Permission.MANAGE_CONFIG))])
def select_provider(req: SelectProviderRequest) -> dict[str, Any]:
    """Switch active runtime LLM provider (Administrator permission required)."""
    global _ACTIVE_PROVIDER_OVERRIDE
    target = req.provider.lower().strip()
    if target not in SUPPORTED_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported provider '{target}'. Must be one of: {', '.join(SUPPORTED_PROVIDERS)}",
        )
    _ACTIVE_PROVIDER_OVERRIDE = target
    return get_provider_status(_get_active_provider())


@router.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    """Prometheus-compatible metrics exposition endpoint (no PII or prompts)."""
    return METRICS.to_prometheus()


@router.get("/monitoring", dependencies=[Depends(require_permission(Permission.VIEW_MONITORING))])
def monitoring_snapshot() -> dict[str, Any]:
    """Structured observability snapshot for the React monitoring dashboard."""
    snap = METRICS.snapshot()
    snap["providers"] = get_provider_status(_get_active_provider())
    snap["privacy"] = get_privacy_backend_status()
    return snap


@router.get("/audit-logs", dependencies=[Depends(require_permission(Permission.VIEW_MONITORING))])
def list_audit_logs(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
    """Return recent PII-sanitized tool audit records from DuckDB."""
    db_file = get_db_path()
    if not db_file.exists():
        return []
    conn = duckdb.connect(str(db_file), read_only=True)
    rows = conn.execute(
        "SELECT log_id, timestamp, caller, tool_name, args_json, status, result_summary "
        "FROM audit_log ORDER BY timestamp DESC LIMIT ?",
        [limit],
    ).fetchall()
    conn.close()
    return [
        {
            "log_id": r[0],
            "timestamp": str(r[1]),
            "caller": r[2],
            "tool_name": r[3],
            "args_json": r[4],
            "status": r[5],
            "result_summary": r[6],
        }
        for r in rows
    ]


@router.get("/alarms", dependencies=[Depends(require_permission(Permission.READ_DOCUMENTS))])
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


@router.get("/work-orders", dependencies=[Depends(require_permission(Permission.READ_DOCUMENTS))])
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


@router.post(
    "/runs",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_permission(Permission.RUN_INVESTIGATION))],
)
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

    _register_run(
        run_id,
        {
            "run_id": run_id,
            "alarm_id": req.alarm_id,
            "asset_id": row[1],
            "diagnosis_mode": req.diagnosis_mode,
            "status": "running",
            "created_at": created_at,
            "completed_initial": False,
        },
    )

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
        "llm_provider": None,
        "llm_model": None,
        "llm_latency_ms": 0.0,
        "estimated_cost_usd": None,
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


@router.get(
    "/runs/{run_id}",
    response_model=RunSummaryResponse,
    dependencies=[Depends(require_permission(Permission.READ_DOCUMENTS))],
)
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


@router.get("/runs/{run_id}/stream", dependencies=[Depends(require_permission(Permission.READ_DOCUMENTS))])
async def stream_run(run_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) stream of node-by-node progress, tool calls, runbooks, and diagnosis."""
    with _RUN_LOCK:
        if run_id not in _RUN_METADATA:
            checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
            graph = build_opsagent_graph(checkpointer=checkpointer)
            snap = graph.get_state({"configurable": {"thread_id": run_id}})
            if not snap.values:
                METRICS.record_sse_failure()
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    async def event_generator():
        cursor = 0
        try:
            for _ in range(600):  # Allow cold-start embedding load (up to ~90s)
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
        except Exception:
            METRICS.record_sse_failure()
            raise

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post(
    "/runs/{run_id}/approve",
    response_model=RunSummaryResponse,
    dependencies=[Depends(require_permission(Permission.APPROVE_WORK_ORDER))],
)
def approve_run(run_id: str, body: ApproveRunRequest | None = None) -> RunSummaryResponse:
    """Approve (optionally with edited draft fields) and resume the interrupted LangGraph run."""
    checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
    graph = build_opsagent_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    snap = graph.get_state(config)

    if not snap.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if "human_approval" not in snap.next:
        METRICS.record_security_event("invalid_approval")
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
    METRICS.record_security_event("approved")
    _append_event(run_id, "run_completed", summary.model_dump())
    return summary


@router.post(
    "/runs/{run_id}/reject",
    response_model=RunSummaryResponse,
    dependencies=[Depends(require_permission(Permission.APPROVE_WORK_ORDER))],
)
def reject_run(run_id: str) -> RunSummaryResponse:
    """Reject the drafted work order and resume the interrupted LangGraph run."""
    checkpointer = get_sqlite_checkpointer(get_checkpoint_path())
    graph = build_opsagent_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}}
    snap = graph.get_state(config)

    if not snap.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if "human_approval" not in snap.next:
        METRICS.record_security_event("invalid_approval")
        raise HTTPException(status_code=409, detail=f"Run '{run_id}' is not awaiting approval")

    list(graph.stream(Command(resume={"action": "reject"}), config=config))

    final_snap = graph.get_state(config)
    summary = _serialize_state(run_id, final_snap.values, final_snap.next)
    METRICS.record_security_event("rejected")
    _append_event(run_id, "run_completed", summary.model_dump())
    return summary


# Mount routes at root (legacy compatibility) and /v1 (versioned API)
app.include_router(router)
app.include_router(router, prefix="/v1")
