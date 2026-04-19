from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from app.core.config import settings
from app.core.observability import AgentExecutionError, run_with_trace
from app.schemas import AgentTrace

I = TypeVar("I")
O = TypeVar("O")


class BaseAgent(ABC, Generic[I, O]):
    name: str

    def run(self, payload: I, *, trace_id: str, task_id: str) -> tuple[O, AgentTrace]:
        last_error: AgentExecutionError | None = None
        for _ in range(settings.max_agent_retries + 1):
            try:
                return run_with_trace(
                    agent_name=self.name,
                    trace_id=trace_id,
                    task_id=task_id,
                    fn=lambda: self.execute(payload),
                )
            except AgentExecutionError as exc:
                last_error = exc
        assert last_error is not None
        raise last_error

    @abstractmethod
    def execute(self, payload: I) -> O:
        raise NotImplementedError

