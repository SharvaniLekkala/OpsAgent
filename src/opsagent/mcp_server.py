"""MCP Server implementing 6 maintenance tools for OpsAgent.

Includes 5 read-only tools and 1 write tool strictly gated by cryptographic human approval.
Every tool invocation is recorded in DuckDB audit_log.
"""

import hashlib
import hmac
import json
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from mcp.server.fastmcp import FastMCP
from rank_bm25 import BM25Okapi

from opsagent.schemas import WorkOrder

# Default secret for HMAC approval token signing
SECRET_KEY = os.environ.get("OPSAGENT_SECRET_KEY", "opsagent-secure-token-secret-key-42")
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "building.duckdb"
RUNBOOKS_DIR = Path(__file__).resolve().parents[2] / "data" / "runbooks"


def get_db_path() -> Path:
    """Return database path from environment or default."""
    custom = os.environ.get("OPSAGENT_DB_PATH")
    if custom:
        return Path(custom)
    return DEFAULT_DB_PATH


def generate_approval_token(asset_id: str, root_cause: str, priority: str) -> str:
    """Generate a cryptographic approval token signed by human-in-the-loop gate."""
    timestamp = str(int(time.time()))
    payload = f"{asset_id}:{root_cause}:{priority}:{timestamp}"
    signature = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}:{signature}"


def verify_approval_token(
    token: str | None,
    asset_id: str,
    root_cause: str,
    priority: str,
    max_age_seconds: int = 7200,
) -> bool:
    """Verify that an approval token is genuine, matches the work order payload, and is unexpired."""
    if not token or not isinstance(token, str):
        return False
    parts = token.split(":")
    if len(parts) != 5:
        return False
    tok_asset, tok_cause, tok_prio, tok_time, tok_sig = parts
    if tok_asset != asset_id or tok_cause != root_cause or tok_prio != priority:
        return False
    try:
        ts = int(tok_time)
        if abs(time.time() - ts) > max_age_seconds:
            return False
    except ValueError:
        return False
    expected_payload = f"{tok_asset}:{tok_cause}:{tok_prio}:{tok_time}"
    expected_sig = hmac.new(SECRET_KEY.encode(), expected_payload.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(tok_sig, expected_sig)


def log_audit(
    tool_name: str,
    arguments: dict[str, Any],
    status: str,
    result_summary: str,
    actor: str = "OpsAgent",
    db_path: Path | None = None,
) -> None:
    """Append a tool invocation record to the audit_log table in DuckDB."""
    target_db = db_path or get_db_path()
    try:
        conn = duckdb.connect(str(target_db), read_only=False)
        log_id = f"LOG-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6].upper()}"
        ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        args_str = json.dumps(arguments, default=str)
        conn.execute(
            """
            INSERT INTO audit_log (log_id, timestamp, caller, tool_name, args_json, status, result_summary)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [log_id, ts, actor, tool_name, args_str, status, result_summary[:500]],
        )
        conn.close()
    except (duckdb.Error, OSError) as e:
        print(f"[AUDIT LOG WARNING] Failed to record audit log: {e}")


# Initialize FastMCP Server
mcp = FastMCP("OpsAgentServer")


# =========================================================================
# 1. list_open_alarms
# =========================================================================
@mcp.tool()
def list_open_alarms(db_path: str | None = None) -> list[dict[str, Any]]:
    """List all open alarms currently requiring investigation."""
    target_db = Path(db_path) if db_path else get_db_path()
    try:
        conn = duckdb.connect(str(target_db), read_only=False)
        query = (
            "SELECT alarm_id, asset_id, alarm_type, severity, triggered_at, status, description "
            "FROM alarms ORDER BY triggered_at ASC"
        )
        rows = conn.execute(query).fetchall()
        conn.close()

        results = [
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

        log_audit(
            tool_name="list_open_alarms",
            arguments={},
            status="SUCCESS",
            result_summary=f"Returned {len(results)} open alarms",
            db_path=target_db,
        )
        return results
    except (duckdb.Error, OSError) as e:
        log_audit(
            tool_name="list_open_alarms",
            arguments={},
            status="ERROR",
            result_summary=str(e),
            db_path=target_db,
        )
        raise


# =========================================================================
# 2. get_asset
# =========================================================================
@mcp.tool()
def get_asset(asset_id: str, db_path: str | None = None) -> dict[str, Any]:
    """Retrieve metadata, specifications, and service history for a specific asset."""
    target_db = Path(db_path) if db_path else get_db_path()
    try:
        conn = duckdb.connect(str(target_db), read_only=False)
        row = conn.execute("SELECT * FROM assets WHERE asset_id = ?", [asset_id]).fetchone()
        conn.close()
        if not row:
            res = {"error": f"Asset {asset_id} not found"}
            log_audit("get_asset", {"asset_id": asset_id}, "NOT_FOUND", "Asset not found", db_path=target_db)
            return res

        asset_dict = {
            "asset_id": row[0],
            "name": row[1],
            "asset_type": row[2],
            "location": row[3],
            "model": row[4],
            "installed_date": str(row[5]),
            "status": row[6],
        }
        log_audit("get_asset", {"asset_id": asset_id}, "SUCCESS", f"Found asset {asset_id}", db_path=target_db)
        return asset_dict
    except (duckdb.Error, OSError) as e:
        log_audit("get_asset", {"asset_id": asset_id}, "ERROR", str(e), db_path=target_db)
        raise


# =========================================================================
# 3. query_telemetry
# =========================================================================
@mcp.tool()
def query_telemetry(
    asset_id: str,
    metric: str,
    start: str,
    end: str,
    agg: str = "5min",
    db_path: str | None = None,
) -> dict[str, Any]:
    """Query telemetry for an asset metric over a time window.
    
    Returns summary statistics and a downsampled series (capped at 200 points).
    """
    target_db = Path(db_path) if db_path else get_db_path()
    args = {"asset_id": asset_id, "metric": metric, "start": start, "end": end, "agg": agg}
    try:
        conn = duckdb.connect(str(target_db), read_only=False)
        rows = conn.execute(
            """
            SELECT timestamp, value FROM telemetry
            WHERE asset_id = ? AND metric = ? AND timestamp >= ? AND timestamp <= ?
            ORDER BY timestamp ASC
            """,
            [asset_id, metric, start, end],
        ).fetchall()
        conn.close()

        if not rows:
            res = {
                "asset_id": asset_id,
                "metric": metric,
                "start": start,
                "end": end,
                "count": 0,
                "summary": {"mean": None, "min": None, "max": None, "std": None},
                "series": [],
            }
            log_audit("query_telemetry", args, "SUCCESS", "0 records found", db_path=target_db)
            return res

        vals = np.array([r[1] for r in rows], dtype=float)
        summary = {
            "mean": round(float(np.mean(vals)), 2),
            "min": round(float(np.min(vals)), 2),
            "max": round(float(np.max(vals)), 2),
            "std": round(float(np.std(vals)), 2),
        }

        # Cap series at 200 points
        total_pts = len(rows)
        max_pts = 200
        if total_pts <= max_pts:
            downsampled = [{"timestamp": str(r[0]), "value": round(float(r[1]), 2)} for r in rows]
        else:
            step = total_pts / max_pts
            downsampled = [
                {"timestamp": str(rows[int(i * step)][0]), "value": round(float(rows[int(i * step)][1]), 2)}
                for i in range(max_pts)
            ]

        res = {
            "asset_id": asset_id,
            "metric": metric,
            "start": start,
            "end": end,
            "count": total_pts,
            "summary": summary,
            "series": downsampled,
        }
        log_audit(
            "query_telemetry",
            args,
            "SUCCESS",
            f"Returned {len(downsampled)} points (total {total_pts}), mean={summary['mean']}",
            db_path=target_db,
        )
        return res
    except (duckdb.Error, OSError) as e:
        log_audit("query_telemetry", args, "ERROR", str(e), db_path=target_db)
        raise


# =========================================================================
# 4. get_work_order_history
# =========================================================================
@mcp.tool()
def get_work_order_history(
    asset_id: str,
    limit: int = 10,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve historical work orders and maintenance records for an asset."""
    target_db = Path(db_path) if db_path else get_db_path()
    args = {"asset_id": asset_id, "limit": limit}
    try:
        conn = duckdb.connect(str(target_db), read_only=False)
        rows = conn.execute(
            """
            SELECT wo_id, asset_id, title, root_cause, priority, created_at, closed_at, resolution_notes
            FROM work_order_history
            WHERE asset_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            [asset_id, limit],
        ).fetchall()
        conn.close()

        records = [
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
        log_audit(
            "get_work_order_history",
            args,
            "SUCCESS",
            f"Found {len(records)} historical work orders",
            db_path=target_db,
        )
        return records
    except (duckdb.Error, OSError) as e:
        log_audit("get_work_order_history", args, "ERROR", str(e), db_path=target_db)
        raise


# =========================================================================
# 5. search_runbook
# =========================================================================
@mcp.tool()
def search_runbook(
    asset_type: str,
    query: str,
    runbooks_dir: str | None = None,
) -> list[dict[str, str]]:
    """Search equipment runbooks using BM25 ranking. Returns top 2 relevant sections."""
    rb_dir = Path(runbooks_dir) if runbooks_dir else RUNBOOKS_DIR
    clean_type = asset_type.lower().strip()
    rb_path = rb_dir / f"{clean_type}.md"

    # Fallback search if specific type not found
    if not rb_path.exists():
        candidates = list(rb_dir.glob("*.md"))
        if not candidates:
            log_audit("search_runbook", {"asset_type": asset_type, "query": query}, "NOT_FOUND", "No runbooks found")
            return [{"title": "Not Found", "content": f"No runbooks found for asset type {asset_type}."}]
        rb_path = candidates[0]

    try:
        content = rb_path.read_text(encoding="utf-8")
        sections: list[dict[str, str]] = []
        current_title = "General Overview"
        current_lines: list[str] = []

        for line in content.splitlines():
            if line.startswith("## "):
                if current_lines:
                    sections.append({"title": current_title, "content": "\n".join(current_lines).strip()})
                current_title = line[3:].strip()
                current_lines = [line]
            else:
                current_lines.append(line)

        if current_lines:
            sections.append({"title": current_title, "content": "\n".join(current_lines).strip()})

        if not sections:
            return []

        # Tokenize for BM25
        corpus_tokens = [re.findall(r"\w+", (s["title"] + " " + s["content"]).lower()) for s in sections]
        bm25 = BM25Okapi(corpus_tokens)
        q_tokens = re.findall(r"\w+", query.lower())
        if not q_tokens:
            q_tokens = ["troubleshooting", "maintenance"]

        scores = bm25.get_scores(q_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:2]
        top_sections = [sections[i] for i in top_indices]

        log_audit(
            "search_runbook",
            {"asset_type": asset_type, "query": query},
            "SUCCESS",
            f"Returned top {len(top_sections)} sections: {[s['title'] for s in top_sections]}",
        )
        return top_sections
    except (duckdb.Error, OSError) as e:
        log_audit("search_runbook", {"asset_type": asset_type, "query": query}, "ERROR", str(e))
        raise


# =========================================================================
# 6. create_work_order (GATED WRITE TOOL)
# =========================================================================
@mcp.tool()
def create_work_order(
    work_order: dict[str, Any] | WorkOrder,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Create a new work order.
    
    STRICT SECURITY REQUIREMENT:
    This tool MUST reject calls without a valid approval_token issued by human approval.
    """
    target_db = Path(db_path) if db_path else get_db_path()

    # Parse inputs whether passed as WorkOrder model or dict
    if isinstance(work_order, WorkOrder):
        wo_data = work_order.model_dump()
    elif isinstance(work_order, dict):
        wo_data = work_order
    else:
        raise TypeError("Invalid work order format, expected WorkOrder or dict")

    asset_id = str(wo_data.get("asset_id", ""))

    raw_cause = wo_data.get("root_cause", "")
    root_cause = raw_cause.value if hasattr(raw_cause, "value") else str(raw_cause)

    raw_prio = wo_data.get("priority", "P3")
    priority = raw_prio.value if hasattr(raw_prio, "value") else str(raw_prio)

    title = str(wo_data.get("title", "Maintenance Work Order"))
    steps = wo_data.get("steps", [])
    token = wo_data.get("approval_token")

    # Enforce Server-Side Cryptographic Token Validation
    is_valid = verify_approval_token(
        token=token,
        asset_id=asset_id,
        root_cause=root_cause,
        priority=priority,
    )

    if not is_valid:
        msg = (
            f"REJECTED: Unauthorized create_work_order call for asset '{asset_id}'. "
            "A valid, signed approval_token is strictly required before writing a work order."
        )
        log_audit(
            tool_name="create_work_order",
            arguments={"asset_id": asset_id, "root_cause": root_cause, "priority": priority},
            status="REJECTED_UNAUTHORIZED",
            result_summary=msg,
            db_path=target_db,
        )
        raise PermissionError(msg)

    # If valid, proceed with durable write
    try:
        conn = duckdb.connect(str(target_db), read_only=False)
        wo_id = f"WO-{int(time.time())}-{uuid.uuid4().hex[:4].upper()}"
        created_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        notes = "Remediation Steps:\n" + "\n".join(f"- {s}" for s in steps) if steps else "Scheduled maintenance."

        conn.execute(
            """
            INSERT INTO work_order_history (wo_id, asset_id, title, root_cause, priority, created_at, closed_at, resolution_notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [wo_id, asset_id, title, root_cause, priority, created_at, None, notes],
        )
        conn.close()

        res = {
            "status": "created",
            "work_order_id": wo_id,
            "asset_id": asset_id,
            "title": title,
            "priority": priority,
            "created_at": created_at,
            "message": "Work order created successfully.",
        }
        log_audit(
            tool_name="create_work_order",
            arguments={"asset_id": asset_id, "root_cause": root_cause, "priority": priority},
            status="SUCCESS",
            result_summary=f"Created work order {wo_id}",
            db_path=target_db,
        )
        return res
    except (duckdb.Error, OSError) as e:
        log_audit(
            tool_name="create_work_order",
            arguments={"asset_id": asset_id, "root_cause": root_cause, "priority": priority},
            status="ERROR",
            result_summary=str(e),
            db_path=target_db,
        )
        raise


if __name__ == "__main__":
    # Run FastMCP server via stdio transport when invoked directly
    mcp.run()
