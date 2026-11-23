"""Tracing and observability for OpsAgent.

Supports Langfuse cloud/self-hosted tracing when configured,
with automatic fallback to clean console observability.
"""

import logging
import os
from datetime import UTC, datetime
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger("opsagent.tracing")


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
            print(f"[{ts}] [TRACE:TOOL_CALL] Executing MCP tool: {name} | Args: {input_str[:120]}...")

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
