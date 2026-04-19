from __future__ import annotations

import os
import re
from datetime import date, timedelta
from typing import Any

from app.agents.base import BaseAgent
from app.schemas import IntentAgentInput, IntentAgentOutput, TaskIntent, TaskSlots, TimeRange


METRIC_ALIASES = {
    "拉新": "new_users",
    "新增": "new_users",
    "新用户": "new_users",
    "转化率": "conversion_rate",
    "转化": "conversion_rate",
    "回流率": "retention_rate",
    "回流": "retention_rate",
    "留存率": "retention_rate",
    "活跃": "active_users",
    "订单": "orders",
    "GMV": "gmv",
    "成交额": "gmv",
}

DIMENSION_ALIASES = {
    "渠道": "channel",
    "地域": "region",
    "地区": "region",
    "用户类型": "user_type",
    "人群": "user_type",
}


class IntentClarificationAgent(BaseAgent[IntentAgentInput, IntentAgentOutput]):
    """Rule based NLU agent for stable MVP behavior.

    It can be replaced by an LLM/tool-calling implementation later while
    preserving the same input/output schema.
    """

    name = "intent_clarification"

    def execute(self, payload: IntentAgentInput) -> IntentAgentOutput:
        query = payload.user_query.strip()
        slots = TaskSlots()
        memory = payload.memory_context or {}

        slots.metric = self._extract_metric(query) or memory.get("metric")
        slots.time_range = self._extract_time_range(query) or self._memory_time_range(memory)
        slots.dimensions = self._extract_dimensions(query)
        slots.segments = self._extract_segments(query)
        slots.business_object = self._extract_business_object(query) or memory.get("business_object")

        intent = self._classify_intent(query, slots)
        if intent == TaskIntent.COMPARE_SEGMENTS and slots.metric and len(slots.segments) >= 2 and not slots.time_range:
            today = self._today()
            slots.time_range = TimeRange(start_date=today - timedelta(days=7), end_date=today - timedelta(days=1))
        questions = self._clarification_questions(intent, slots)

        normalized = (
            f"intent={intent.value}; metric={slots.metric}; "
            f"time_range={slots.time_range}; dimensions={slots.dimensions}; "
            f"segments={slots.segments}"
        )
        return IntentAgentOutput(
            intent=intent,
            slots=slots,
            needs_clarification=bool(questions),
            clarification_questions=questions,
            normalized_task=normalized,
            confidence=self._confidence(intent, slots, questions),
        )

    @staticmethod
    def _extract_metric(query: str) -> str | None:
        for key, metric in METRIC_ALIASES.items():
            if key in query:
                return metric
        return None

    @staticmethod
    def _extract_dimensions(query: str) -> list[str]:
        dims = []
        for key, dim in DIMENSION_ALIASES.items():
            if key in query and dim not in dims:
                dims.append(dim)
        if not dims:
            dims = ["channel", "region", "user_type"]
        return dims

    @staticmethod
    def _extract_segments(query: str) -> list[str]:
        segments = []
        for match in re.findall(r"渠道\s*([A-Za-z0-9]+)", query):
            segments.append(f"channel_{match.upper()}")
        for match in re.findall(r"\b([AB])\b", query, flags=re.IGNORECASE):
            value = f"channel_{match.upper()}"
            if value not in segments:
                segments.append(value)
        return segments

    @staticmethod
    def _extract_business_object(query: str) -> str | None:
        if "用户" in query or "人群" in query:
            return "user"
        if "渠道" in query:
            return "channel"
        return None

    def _extract_time_range(self, query: str) -> TimeRange | None:
        today = self._today()
        if "昨天" in query:
            target = today - timedelta(days=1)
            return TimeRange(start_date=target, end_date=target)
        if "前天" in query:
            target = today - timedelta(days=2)
            return TimeRange(start_date=target, end_date=target)
        if "最近一周" in query or "近一周" in query:
            return TimeRange(start_date=today - timedelta(days=7), end_date=today - timedelta(days=1))
        if "最近三天" in query or "近三天" in query:
            return TimeRange(start_date=today - timedelta(days=3), end_date=today - timedelta(days=1))
        if "最近两周" in query or "近两周" in query:
            return TimeRange(start_date=today - timedelta(days=14), end_date=today - timedelta(days=1))
        match = re.search(r"(最近|近)\s*(\d+)\s*天", query)
        if match:
            days = int(match.group(2))
            return TimeRange(start_date=today - timedelta(days=days), end_date=today - timedelta(days=1))
        match = re.search(r"(20\d{2}-\d{1,2}-\d{1,2})\s*(?:到|至|-)\s*(20\d{2}-\d{1,2}-\d{1,2})", query)
        if match:
            return TimeRange(
                start_date=date.fromisoformat(match.group(1)),
                end_date=date.fromisoformat(match.group(2)),
            )
        return None

    @staticmethod
    def _classify_intent(query: str, slots: TaskSlots) -> TaskIntent:
        if "异常用户" in query or "可疑用户" in query or "黑灰产" in query:
            return TaskIntent.ANOMALY_USERS
        if "对比" in query and (slots.segments or "渠道" in query):
            return TaskIntent.COMPARE_SEGMENTS
        if "原因" in query or "为什么" in query or "归因" in query:
            return TaskIntent.ROOT_CAUSE
        if "异常" in query or "波动" in query or "下降" in query or "上涨" in query:
            return TaskIntent.METRIC_ANOMALY
        return TaskIntent.UNKNOWN

    @staticmethod
    def _clarification_questions(intent: TaskIntent, slots: TaskSlots) -> list[str]:
        questions: list[str] = []
        if intent == TaskIntent.UNKNOWN:
            questions.append("请说明你想分析的任务类型，例如指标异常、异常用户识别、渠道对比或原因归因。")
        if intent in {TaskIntent.METRIC_ANOMALY, TaskIntent.ROOT_CAUSE, TaskIntent.COMPARE_SEGMENTS} and not slots.metric:
            questions.append("请补充要分析的指标，例如拉新、转化率、回流率或 GMV。")
        if not slots.time_range:
            questions.append("请补充分析时间范围，例如昨天、最近三天或最近一周。")
        if intent == TaskIntent.COMPARE_SEGMENTS and len(slots.segments) < 2:
            questions.append("请补充需要对比的两个或多个分组，例如渠道 A 和渠道 B。")
        return questions

    @staticmethod
    def _confidence(intent: TaskIntent, slots: TaskSlots, questions: list[str]) -> float:
        score = 0.45
        if intent != TaskIntent.UNKNOWN:
            score += 0.2
        if slots.metric:
            score += 0.15
        if slots.time_range:
            score += 0.15
        if not questions:
            score += 0.05
        return min(score, 0.98)

    @staticmethod
    def _memory_time_range(memory: dict[str, Any]) -> TimeRange | None:
        raw = memory.get("time_range")
        if not isinstance(raw, dict):
            return None
        try:
            return TimeRange(start_date=date.fromisoformat(raw["start_date"]), end_date=date.fromisoformat(raw["end_date"]))
        except Exception:
            return None

    @staticmethod
    def _today() -> date:
        override = os.getenv("APP_REFERENCE_DATE")
        if override:
            return date.fromisoformat(override)
        return date.today()
