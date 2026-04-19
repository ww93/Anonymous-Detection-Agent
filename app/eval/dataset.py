from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalSample:
    case_id: str
    category: str
    user_query: str
    gold_intent: str
    gold_slots: dict[str, Any]
    gold_plan: list[str]
    gold_anomaly: dict[str, Any]
    gold_root_cause: list[str]
    gold_report_points: list[str]


STANDARD_TASKS = [
    EvalSample(
        case_id="std_001",
        category="standard",
        user_query="为什么昨天拉新突然下降？",
        gold_intent="root_cause_analysis",
        gold_slots={"metric": "new_users", "has_time_range": True},
        gold_plan=["query_metric_series", "detect_metric_anomaly", "dimension_contribution_analysis", "generate_json_and_markdown_report"],
        gold_anomaly={"is_anomaly": True, "anomaly_type": "drop"},
        gold_root_cause=["channel", "华东", "A"],
        gold_report_points=["结论摘要", "异常说明", "建议动作"],
    ),
    EvalSample(
        case_id="std_002",
        category="standard",
        user_query="分析最近一周转化率异常波动的原因",
        gold_intent="root_cause_analysis",
        gold_slots={"metric": "conversion_rate", "has_time_range": True},
        gold_plan=["query_metric_series", "detect_metric_anomaly", "dimension_contribution_analysis", "generate_json_and_markdown_report"],
        gold_anomaly={"is_anomaly": True, "anomaly_type": "drop"},
        gold_root_cause=["channel", "B"],
        gold_report_points=["关键证据", "可能原因"],
    ),
]

MISSING_INFO_TASKS = [
    EvalSample(
        case_id="miss_001",
        category="missing_info",
        user_query="帮我分析异常原因",
        gold_intent="root_cause_analysis",
        gold_slots={"metric": None, "has_time_range": False},
        gold_plan=[],
        gold_anomaly={"is_anomaly": False},
        gold_root_cause=[],
        gold_report_points=[],
    ),
    EvalSample(
        case_id="miss_002",
        category="missing_info",
        user_query="对比渠道异常情况",
        gold_intent="compare_segments",
        gold_slots={"metric": None, "has_time_range": False},
        gold_plan=[],
        gold_anomaly={"is_anomaly": False},
        gold_root_cause=[],
        gold_report_points=[],
    ),
]

COMPLEX_TASKS = [
    EvalSample(
        case_id="complex_001",
        category="complex",
        user_query="帮我找出最近三天的异常用户",
        gold_intent="anomaly_users",
        gold_slots={"has_time_range": True},
        gold_plan=["query_user_behavior", "detect_anomaly_users", "generate_json_and_markdown_report"],
        gold_anomaly={"is_anomaly": True, "user_anomaly": True},
        gold_root_cause=["多 IP", "多设备", "高频行为"],
        gold_report_points=["可疑用户", "建议动作"],
    ),
    EvalSample(
        case_id="complex_002",
        category="complex",
        user_query="对比渠道 A 和渠道 B 的回流率异常情况",
        gold_intent="compare_segments",
        gold_slots={"metric": "retention_rate", "segments": ["channel_A", "channel_B"]},
        gold_plan=[
            "query_metric_series",
            "detect_metric_anomaly",
            "query_user_behavior",
            "detect_anomaly_users",
            "dimension_contribution_analysis",
            "generate_json_and_markdown_report",
        ],
        gold_anomaly={"is_anomaly": True},
        gold_root_cause=["channel", "B"],
        gold_report_points=["异常说明", "可能原因"],
    ),
]

EVAL_DATASET = STANDARD_TASKS + MISSING_INFO_TASKS + COMPLEX_TASKS
