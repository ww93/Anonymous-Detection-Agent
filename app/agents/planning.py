from __future__ import annotations

from app.agents.base import BaseAgent
from app.schemas import AgentType, ExecutionPlan, IntentAgentOutput, PlanStep, TaskIntent


class PlanningAgent(BaseAgent[IntentAgentOutput, ExecutionPlan]):
    """Builds a deterministic executable plan from normalized task intent."""

    name = "planning"

    def execute(self, payload: IntentAgentOutput) -> ExecutionPlan:
        slots = payload.slots
        steps: list[PlanStep] = []

        if payload.intent in {
            TaskIntent.METRIC_ANOMALY,
            TaskIntent.ROOT_CAUSE,
            TaskIntent.COMPARE_SEGMENTS,
        }:
            steps.append(
                PlanStep(
                    step_id="retrieve_metric_data",
                    agent=AgentType.RETRIEVAL,
                    action="query_metric_series",
                    params={"metric": slots.metric, "slots": slots},
                    fallback_action="return_retrieval_error",
                )
            )
            steps.append(
                PlanStep(
                    step_id="detect_metric_anomaly",
                    agent=AgentType.DETECTION,
                    action="detect_metric_anomaly",
                    depends_on=["retrieve_metric_data"],
                    params={"metric": slots.metric},
                    fallback_action="rule_based_detection",
                )
            )

        if payload.intent in {
            TaskIntent.ANOMALY_USERS,
            TaskIntent.ROOT_CAUSE,
            TaskIntent.COMPARE_SEGMENTS,
        }:
            depends = ["retrieve_metric_data"] if steps else []
            steps.append(
                PlanStep(
                    step_id="retrieve_user_data",
                    agent=AgentType.RETRIEVAL,
                    action="query_user_behavior",
                    depends_on=depends,
                    params={"slots": slots},
                    fallback_action="return_retrieval_error",
                )
            )
            steps.append(
                PlanStep(
                    step_id="detect_anomaly_users",
                    agent=AgentType.DETECTION,
                    action="detect_anomaly_users",
                    depends_on=["retrieve_user_data"],
                    params={},
                    fallback_action="rule_based_user_detection",
                )
            )

        if payload.intent in {
            TaskIntent.ROOT_CAUSE,
            TaskIntent.COMPARE_SEGMENTS,
            TaskIntent.METRIC_ANOMALY,
            TaskIntent.ANOMALY_USERS,
        }:
            steps.append(
                PlanStep(
                    step_id="attribute_root_causes",
                    agent=AgentType.ATTRIBUTION,
                    action="dimension_contribution_analysis",
                    depends_on=[s.step_id for s in steps if s.agent in {AgentType.RETRIEVAL, AgentType.DETECTION}],
                    params={"top_k": slots.top_k, "dimensions": slots.dimensions},
                    fallback_action="conservative_attribution",
                )
            )

        steps.append(
            PlanStep(
                step_id="generate_report",
                agent=AgentType.REPORT,
                action="generate_json_and_markdown_report",
                depends_on=[s.step_id for s in steps],
                params={},
            )
        )

        return ExecutionPlan(
            task_id="",
            intent=payload.intent,
            steps=steps,
            rationale="先查询数据，再进行算法检测；涉及原因、对比或指标异常时执行维度归因，最后统一生成报告。",
        )
