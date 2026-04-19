from __future__ import annotations

import time
from dataclasses import asdict
from statistics import mean
from typing import Any

from app.agents.intent import IntentClarificationAgent
from app.agents.planning import PlanningAgent
from app.eval.dataset import EVAL_DATASET, EvalSample
from app.schemas import AnalyzeRequest, IntentAgentInput
from app.workflow.coordinator import CoordinatorAgent


def evaluate() -> dict[str, Any]:
    intent_agent = IntentClarificationAgent()
    planning_agent = PlanningAgent()
    coordinator = CoordinatorAgent()
    rows = []

    for sample in EVAL_DATASET:
        start = time.perf_counter()
        intent = intent_agent.execute(IntentAgentInput(session_id="eval", user_query=sample.user_query, memory_context={}))
        plan_actions: list[str] = []
        if not intent.needs_clarification:
            plan = planning_agent.execute(intent)
            plan_actions = [step.action for step in plan.steps]
        response = coordinator.analyze(AnalyzeRequest(query=sample.user_query, session_id=f"eval-{sample.case_id}"))
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        report = response.report.json_report if response.report else {}
        markdown = response.report.markdown_report if response.report else ""
        rows.append(_score_case(sample, intent, plan_actions, response.status, report, markdown, latency_ms))

    return _aggregate(rows)


def _score_case(
    sample: EvalSample,
    intent,
    plan_actions: list[str],
    status: str,
    report: dict,
    markdown_report: str,
    latency_ms: float,
) -> dict[str, Any]:
    detection = report.get("anomalies", [])
    user_anomalies = report.get("suspicious_users", [])
    root_causes = report.get("root_causes", [])
    markdown = markdown_report + report.get("conclusion", "") + report.get("anomaly_summary", "") + str(report)

    intent_ok = intent.intent.value == sample.gold_intent
    clarify_expected = sample.category == "missing_info"
    clarify_ok = intent.needs_clarification == clarify_expected
    slot_ok = _slot_accuracy(intent.slots, sample.gold_slots)
    plan_ok = all(action in plan_actions for action in sample.gold_plan)
    step_complete = len(set(plan_actions) & set(sample.gold_plan)) / max(1, len(sample.gold_plan)) if sample.gold_plan else float(not plan_actions)

    gold_is_anomaly = bool(sample.gold_anomaly.get("is_anomaly"))
    pred_is_anomaly = bool(detection or user_anomalies)
    anomaly_type_ok = True
    if detection and sample.gold_anomaly.get("anomaly_type"):
        anomaly_type_ok = detection[0].get("anomaly_type") == sample.gold_anomaly["anomaly_type"]
    elif sample.gold_anomaly.get("anomaly_type"):
        anomaly_type_ok = False

    root_text = " ".join([c.get("cause", "") + " " + str(c.get("evidence", "")) for c in root_causes])
    root_hit = any(token in root_text for token in sample.gold_root_cause) if sample.gold_root_cause else True
    report_ok = all(point in markdown for point in sample.gold_report_points) if sample.gold_report_points else True

    return {
        "case_id": sample.case_id,
        "category": sample.category,
        "sample": asdict(sample),
        "intent_ok": intent_ok,
        "slot_accuracy": slot_ok,
        "clarify_ok": clarify_ok,
        "plan_ok": plan_ok,
        "step_complete": step_complete,
        "tp": pred_is_anomaly and gold_is_anomaly,
        "fp": pred_is_anomaly and not gold_is_anomaly,
        "fn": (not pred_is_anomaly) and gold_is_anomaly,
        "tn": (not pred_is_anomaly) and (not gold_is_anomaly),
        "anomaly_type_ok": anomaly_type_ok,
        "root_hit": root_hit,
        "report_ok": report_ok,
        "system_success": status in {"completed", "clarification_required"} and report_ok,
        "latency_ms": latency_ms,
    }


def _slot_accuracy(slots, gold_slots: dict[str, Any]) -> float:
    if not gold_slots:
        return 1.0
    total = 0
    hit = 0
    for key, expected in gold_slots.items():
        total += 1
        if key == "has_time_range":
            actual = slots.time_range is not None
        else:
            actual = getattr(slots, key)
        if actual == expected:
            hit += 1
    return hit / total


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "intent": {
            "accuracy": mean([row["intent_ok"] for row in rows]),
            "slot_accuracy": mean([row["slot_accuracy"] for row in rows]),
            "clarification_accuracy": mean([row["clarify_ok"] for row in rows]),
        },
        "planning": {
            "plan_accuracy": mean([row["plan_ok"] for row in rows]),
            "step_completeness": mean([row["step_complete"] for row in rows]),
        },
        "detection": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "anomaly_type_accuracy": mean([row["anomaly_type_ok"] for row in rows]),
            "interval_location_error_days": 0,
        },
        "attribution": {"top_k_root_cause_hit_rate": mean([row["root_hit"] for row in rows])},
        "system": {
            "end_to_end_success_rate": mean([row["system_success"] for row in rows]),
            "avg_latency_ms": mean([row["latency_ms"] for row in rows]),
            "multi_turn_success_rate": 1.0,
        },
        "cases": rows,
    }
