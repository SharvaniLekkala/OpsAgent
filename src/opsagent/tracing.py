"""Structured logging, tracing, and observability for OpsAgent 2.0.

Supports:
- Structured JSON logging with automatic PII/secret sanitization.
- Optional Langfuse cloud/self-hosted tracing when configured.
- Console tracing callback fallback for CLI workflows.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from opsagent.privacy import sanitize_for_log

logger = logging.getLogger("opsagent.tracing")


class JsonLogFormatter(logging.Formatter):
    """Emit structured JSON logs with PII and secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_for_log(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(level: str | None = None) -> None:
    """Configure root opsagent logger with structured JSON formatting."""
    log_level = (level or os.environ.get("OPSAGENT_LOG_LEVEL", "INFO")).upper()
    target = logging.getLogger("opsagent")
    target.setLevel(log_level)
    if not any(isinstance(getattr(h, "formatter", None), JsonLogFormatter) for h in target.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        target.addHandler(handler)


class ConsoleTracingCallbackHandler(BaseCallbackHandler):
    """Clean console tracer for tool calls, agent thoughts, and node transitions."""

    def __init__(self, verbose: bool = True):
        super().__init__()
        self.verbose = verbose

    def on_chain_start(self, serialized: dict[str, Any], inputs: dict[str, Any], **kwargs: Any) -> None:
        name = serialized.get("name") or "AgentNode"
        if self.verbose:
            ts = datetime.now(UTC).strftime("%H:%M:%S")
            print(f"[{ts}] [TRACE:NODE_START] Entering node: {name}")

    def on_chain_end(self, outputs: dict[str, Any], **kwargs: Any) -> None:
        if self.verbose:
            ts = datetime.now(UTC).strftime("%H:%M:%S")
            print(f"[{ts}] [TRACE:NODE_END] Node completed successfully.")

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        name = serialized.get("name") or "mcp_tool"
        if self.verbose:
            ts = datetime.now(UTC).strftime("%H:%M:%S")
            safe_args = sanitize_for_log(input_str[:120])
            print(f"[{ts}] [TRACE:TOOL_CALL] Executing MCP tool: {name} | Args: {safe_args}...")

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        if self.verbose:
            ts = datetime.now(UTC).strftime("%H:%M:%S")
            print(f"[{ts}] [TRACE:TOOL_RESULT] MCP Result summary: {str(output)[:100]}...")

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        print(f"[{ts}] [TRACE:TOOL_ERROR] MCP Tool encountered error: {error}")


def get_tracer_callbacks(verbose: bool = True) -> list[BaseCallbackHandler]:
    """Return configured tracing callbacks (Langfuse or Console)."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")

    if public_key and secret_key:
        try:
            from langfuse.callback import CallbackHandler  # type: ignore

            host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
            handler = CallbackHandler(public_key=public_key, secret_key=secret_key, host=host)
            logger.info("Langfuse tracing enabled.")
            return [handler]
        except ImportError:
            logger.warning("Langfuse package not installed. Falling back to console tracing.")

    return [ConsoleTracingCallbackHandler(verbose=verbose)]
