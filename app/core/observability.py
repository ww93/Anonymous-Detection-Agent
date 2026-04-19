from __future__ import annotations

import time
from typing import Callable, TypeVar

from app.core.compat import model_to_dict
from app.core.logging import get_logger
from app.schemas import AgentTrace

T = TypeVar("T")


logger = get_logger(__name__)


def run_with_trace(
    *,
    agent_name: str,
    trace_id: str,
    task_id: str,
    fn: Callable[[], T],
) -> tuple[T, AgentTrace]:
    """Run an agent function and build a structured trace record."""

    start = time.perf_counter()
    try:
        output = fn()
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "agent_run_success",
            extra={
                "trace_id": trace_id,
                "task_id": task_id,
                "agent": agent_name,
                "event": "agent_run",
                "latency_ms": latency_ms,
                "success": True,
            },
        )
        return output, AgentTrace(
            agent=agent_name,
            success=True,
            latency_ms=latency_ms,
            input_summary={},
            output_summary=_summarize(output),
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.exception(
            "agent_run_failed",
            extra={
                "trace_id": trace_id,
                "task_id": task_id,
                "agent": agent_name,
                "event": "agent_run",
                "latency_ms": latency_ms,
                "success": False,
                "error": str(exc),
            },
        )
        trace = AgentTrace(
            agent=agent_name,
            success=False,
            latency_ms=latency_ms,
            error=str(exc),
            input_summary={},
            output_summary={},
        )
        raise AgentExecutionError(str(exc), trace) from exc


class AgentExecutionError(RuntimeError):
    def __init__(self, message: str, trace: AgentTrace):
        super().__init__(message)
        self.trace = trace


def _summarize(value: object) -> dict:
    if value is None:
        return {}
    if isinstance(value, list):
        return {"type": "list", "count": len(value)}
    try:
        data = model_to_dict(value)
    except Exception:
        return {"type": type(value).__name__}
    summary = {"type": type(value).__name__}
    for key, item in data.items():
        if isinstance(item, list):
            summary[key] = len(item)
        elif isinstance(item, dict):
            summary[key] = list(item.keys())[:5]
        else:
            summary[key] = item
    return summary
