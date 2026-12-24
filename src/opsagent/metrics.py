"""Thread-safe observability metrics registry with Prometheus text export.

Tracks application, AI, and security metrics in-memory without storing raw
user prompts, API keys, or PII. Zero mandatory external monitoring dependencies.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

_MAX_SAMPLES = 2000
_BENCHMARKS_DIR = Path(__file__).resolve().parents[2] / "results" / "benchmarks"


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return round(ordered[idx], 2)

    return {
        "avg": round(sum(ordered) / n, 2),
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
    }


def _load_latest_benchmark() -> dict[str, Any] | None:
    """Read latest real benchmark JSON from results/benchmarks/ if present."""
    if not _BENCHMARKS_DIR.exists():
        return None
    dirs = sorted(
        (p for p in _BENCHMARKS_DIR.iterdir() if p.is_dir() and (p / "retrieval_comparison.json").exists()),
        key=lambda p: p.name,
        reverse=True,
    )
    if not dirs:
        return None
    latest = dirs[0]
    try:
        retrieval = json.loads((latest / "retrieval_comparison.json").read_text(encoding="utf-8"))
        eval_json = (
            json.loads((latest / "rag_llm_eval.json").read_text(encoding="utf-8"))
            if (latest / "rag_llm_eval.json").exists()
            else {}
        )
        return {
            "run_name": latest.name,
            "retrieval": retrieval,
            "llm_eval": eval_json.get("summary", {}),
            "ragas": eval_json.get("ragas", {}),
            "deepeval": eval_json.get("deepeval", {}),
        }
    except (OSError, json.JSONDecodeError):
        return None


class MetricsRegistry:
    """Central thread-safe metrics store for OpsAgent 2.0."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            # Application metrics
            self.total_requests = 0
            self.successful_requests = 0
            self.failed_requests = 0
            self.api_latencies_ms: deque[float] = deque(maxlen=_MAX_SAMPLES)
            self.sse_connection_failures = 0
            self.tool_execution_success: dict[str, int] = {}
            self.tool_execution_failures: dict[str, int] = {}

            # AI metrics
            self.llm_latencies_ms: deque[float] = deque(maxlen=_MAX_SAMPLES)
            self.llm_provider_errors: dict[str, int] = {}
            self.llm_tokens_total: dict[str, int] = {}
            self.llm_provider_usage: dict[str, int] = {}
            self.llm_cost_usd_total: float = 0.0
            self.retrieval_latencies_ms: deque[float] = deque(maxlen=_MAX_SAMPLES)
            self.retrieved_documents_total = 0
            self.fallback_activations = 0

            # Security metrics
            self.prompt_injection_attempts = 0
            self.pii_detection_events = 0
            self.unauthorized_tool_attempts = 0
            self.invalid_approval_attempts = 0
            self.approved_operations = 0
            self.rejected_operations = 0

    def record_request(self, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            if status_code < 400:
                self.successful_requests += 1
            else:
                self.failed_requests += 1
            self.api_latencies_ms.append(float(latency_ms))

    def record_sse_failure(self) -> None:
        with self._lock:
            self.sse_connection_failures += 1

    def record_tool_call(self, tool_name: str, success: bool) -> None:
        with self._lock:
            bucket = self.tool_execution_success if success else self.tool_execution_failures
            bucket[tool_name] = bucket.get(tool_name, 0) + 1

    def record_llm_call(
        self,
        provider: str,
        model: str,
        latency_ms: float,
        total_tokens: int,
        success: bool,
        estimated_cost_usd: float | None = None,
    ) -> None:
        key = f"{provider}/{model}"
        with self._lock:
            self.llm_latencies_ms.append(float(latency_ms))
            self.llm_provider_usage[key] = self.llm_provider_usage.get(key, 0) + 1
            self.llm_tokens_total[key] = self.llm_tokens_total.get(key, 0) + int(total_tokens)
            if not success:
                self.llm_provider_errors[key] = self.llm_provider_errors.get(key, 0) + 1
            if estimated_cost_usd is not None:
                self.llm_cost_usd_total = round(self.llm_cost_usd_total + float(estimated_cost_usd), 8)

    def record_retrieval(self, latency_ms: float, num_docs: int) -> None:
        with self._lock:
            self.retrieval_latencies_ms.append(float(latency_ms))
            self.retrieved_documents_total += int(num_docs)

    def record_fallback(self) -> None:
        with self._lock:
            self.fallback_activations += 1

    def record_security_event(self, event_type: str, count: int = 1) -> None:
        with self._lock:
            if event_type == "prompt_injection":
                self.prompt_injection_attempts += count
            elif event_type == "pii_detected":
                self.pii_detection_events += count
            elif event_type == "unauthorized_tool":
                self.unauthorized_tool_attempts += count
            elif event_type == "invalid_approval":
                self.invalid_approval_attempts += count
            elif event_type == "approved":
                self.approved_operations += count
            elif event_type == "rejected":
                self.rejected_operations += count

    def snapshot(self) -> dict[str, Any]:
        """Return structured JSON snapshot for monitoring dashboard API."""
        with self._lock:
            app_stats = {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "api_latency_ms": _percentiles(list(self.api_latencies_ms)),
                "sse_connection_failures": self.sse_connection_failures,
                "tool_execution_success": dict(self.tool_execution_success),
                "tool_execution_failures": dict(self.tool_execution_failures),
            }
            ai_stats = {
                "llm_inference_latency_ms": _percentiles(list(self.llm_latencies_ms)),
                "llm_provider_usage": dict(self.llm_provider_usage),
                "llm_provider_errors": dict(self.llm_provider_errors),
                "llm_tokens_total": dict(self.llm_tokens_total),
                "estimated_cost_usd_total": self.llm_cost_usd_total,
                "retrieval_latency_ms": _percentiles(list(self.retrieval_latencies_ms)),
                "retrieved_documents_total": self.retrieved_documents_total,
                "fallback_activations": self.fallback_activations,
            }
            sec_stats = {
                "prompt_injection_attempts": self.prompt_injection_attempts,
                "pii_detection_events": self.pii_detection_events,
                "unauthorized_tool_attempts": self.unauthorized_tool_attempts,
                "invalid_approval_attempts": self.invalid_approval_attempts,
                "approved_operations": self.approved_operations,
                "rejected_operations": self.rejected_operations,
            }
        return {
            "application": app_stats,
            "ai": ai_stats,
            "security": sec_stats,
            "latest_benchmark": _load_latest_benchmark(),
        }

    def to_prometheus(self) -> str:
        """Render metrics in Prometheus text exposition format."""
        snap = self.snapshot()
        app_s = snap["application"]
        ai_s = snap["ai"]
        sec_s = snap["security"]
        lines = [
            "# HELP opsagent_requests_total Total HTTP API requests.",
            "# TYPE opsagent_requests_total counter",
            f"opsagent_requests_total {app_s['total_requests']}",
            "# HELP opsagent_requests_success_total Successful HTTP API requests.",
            "# TYPE opsagent_requests_success_total counter",
            f"opsagent_requests_success_total {app_s['successful_requests']}",
            "# HELP opsagent_requests_failed_total Failed HTTP API requests.",
            "# TYPE opsagent_requests_failed_total counter",
            f"opsagent_requests_failed_total {app_s['failed_requests']}",
            "# HELP opsagent_api_latency_ms_avg Average API request latency in ms.",
            "# TYPE opsagent_api_latency_ms_avg gauge",
            f"opsagent_api_latency_ms_avg {app_s['api_latency_ms']['avg']}",
            "# HELP opsagent_api_latency_ms_p95 P95 API request latency in ms.",
            "# TYPE opsagent_api_latency_ms_p95 gauge",
            f"opsagent_api_latency_ms_p95 {app_s['api_latency_ms']['p95']}",
            "# HELP opsagent_sse_failures_total SSE stream failures.",
            "# TYPE opsagent_sse_failures_total counter",
            f"opsagent_sse_failures_total {app_s['sse_connection_failures']}",
            "# HELP opsagent_llm_latency_ms_avg Average LLM inference latency in ms.",
            "# TYPE opsagent_llm_latency_ms_avg gauge",
            f"opsagent_llm_latency_ms_avg {ai_s['llm_inference_latency_ms']['avg']}",
            "# HELP opsagent_retrieval_latency_ms_avg Average RAG retrieval latency in ms.",
            "# TYPE opsagent_retrieval_latency_ms_avg gauge",
            f"opsagent_retrieval_latency_ms_avg {ai_s['retrieval_latency_ms']['avg']}",
            "# HELP opsagent_retrieved_documents_total Total documents retrieved via RAG.",
            "# TYPE opsagent_retrieved_documents_total counter",
            f"opsagent_retrieved_documents_total {ai_s['retrieved_documents_total']}",
            "# HELP opsagent_fallback_activations_total Deterministic rule fallback activations.",
            "# TYPE opsagent_fallback_activations_total counter",
            f"opsagent_fallback_activations_total {ai_s['fallback_activations']}",
            "# HELP opsagent_security_events_total Security event counters by type.",
            "# TYPE opsagent_security_events_total counter",
            f'opsagent_security_events_total{{type="prompt_injection"}} {sec_s["prompt_injection_attempts"]}',
            f'opsagent_security_events_total{{type="pii_detected"}} {sec_s["pii_detection_events"]}',
            f'opsagent_security_events_total{{type="unauthorized_tool"}} {sec_s["unauthorized_tool_attempts"]}',
            f'opsagent_security_events_total{{type="invalid_approval"}} {sec_s["invalid_approval_attempts"]}',
            f'opsagent_security_events_total{{type="approved"}} {sec_s["approved_operations"]}',
            f'opsagent_security_events_total{{type="rejected"}} {sec_s["rejected_operations"]}',
        ]
        for tool, cnt in app_s["tool_execution_success"].items():
            lines.append(f'opsagent_tool_calls_total{{tool="{tool}",status="success"}} {cnt}')
        for tool, cnt in app_s["tool_execution_failures"].items():
            lines.append(f'opsagent_tool_calls_total{{tool="{tool}",status="failure"}} {cnt}')
        for key, cnt in ai_s["llm_provider_usage"].items():
            prov, mod = key.split("/", 1)
            lines.append(f'opsagent_llm_calls_total{{provider="{prov}",model="{mod}"}} {cnt}')
        for key, cnt in ai_s["llm_tokens_total"].items():
            prov, mod = key.split("/", 1)
            lines.append(f'opsagent_llm_tokens_total{{provider="{prov}",model="{mod}"}} {cnt}')
        for key, cnt in ai_s["llm_provider_errors"].items():
            prov, mod = key.split("/", 1)
            lines.append(f'opsagent_llm_errors_total{{provider="{prov}",model="{mod}"}} {cnt}')
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
