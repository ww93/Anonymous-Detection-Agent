from __future__ import annotations

import uuid

from app.agents.attribution import AttributionAgent
from app.agents.detection import AnomalyDetectionAgent
from app.agents.intent import IntentClarificationAgent
from app.agents.planning import PlanningAgent
from app.agents.report import ReportAgent
from app.agents.retrieval import DataRetrievalAgent
from app.core.compat import model_to_dict
from app.core.observability import AgentExecutionError
from app.memory.store import MemoryStore, build_memory_store
from app.schemas import (
    AgentType,
    AnalyzeRequest,
    AnalyzeResponse,
    AttributionAgentInput,
    DetectionAgentInput,
    DetectionResult,
    GlobalState,
    IntentAgentInput,
    ReportAgentInput,
    RetrievalAgentInput,
)


class CoordinatorAgent:
    """Orchestrates intent, planning, retrieval, detection, attribution and report agents."""

    def __init__(self, memory_store: MemoryStore | None = None) -> None:
        self.memory_store = memory_store or build_memory_store()
        self.intent_agent = IntentClarificationAgent()
        self.planning_agent = PlanningAgent()
        self.retrieval_agent = DataRetrievalAgent()
        self.detection_agent = AnomalyDetectionAgent()
        self.attribution_agent = AttributionAgent()
        self.report_agent = ReportAgent()

    def analyze(self, request: AnalyzeRequest) -> AnalyzeResponse:
        trace_id = request.trace_id or str(uuid.uuid4())
        task_id = str(uuid.uuid4())
        state = GlobalState(
            trace_id=trace_id,
            task_id=task_id,
            session_id=request.session_id,
            user_query=request.query,
        )

        memory_context = self.memory_store.get_context(request.session_id)
        try:
            intent, trace = self.intent_agent.run(
                IntentAgentInput(
                    session_id=request.session_id,
                    user_query=request.query,
                    memory_context=memory_context,
                ),
                trace_id=trace_id,
                task_id=task_id,
            )
            state.intent = intent
            state.traces.append(trace)
        except AgentExecutionError as exc:
            state.traces.append(exc.trace)
            state.errors.append(f"Intent Agent failed: {exc}")
            state.status = "failed"
            return self._response(state)

        if state.intent.needs_clarification:
            state.status = "clarification_required"
            return self._response(state)

        plan, trace = self.planning_agent.run(state.intent, trace_id=trace_id, task_id=task_id)
        plan.task_id = task_id
        state.plan = plan
        state.traces.append(trace)

        for step in plan.steps:
            try:
                if step.agent == AgentType.RETRIEVAL:
                    self._run_retrieval_step(state, step.action)
                elif step.agent == AgentType.DETECTION:
                    self._run_detection_step(state, step.action)
                elif step.agent == AgentType.ATTRIBUTION:
                    self._run_attribution_step(state)
                elif step.agent == AgentType.REPORT:
                    self._run_report_step(state)
            except AgentExecutionError as exc:
                state.traces.append(exc.trace)
                state.errors.append(f"{step.step_id} failed: {exc}")
                self._fallback(state, step.agent, step.fallback_action, step.action)
                if step.agent == AgentType.RETRIEVAL and step.required:
                    break
            except Exception as exc:
                state.errors.append(f"{step.step_id} failed: {exc}")
                self._fallback(state, step.agent, step.fallback_action, step.action)
                if step.agent == AgentType.RETRIEVAL and step.required:
                    break

        if state.report is None:
            self._run_report_step(state)
        state.status = "completed" if not state.errors else "failed"
        self._update_memory(state)
        return self._response(state)

    def _run_retrieval_step(self, state: GlobalState, action: str) -> None:
        assert state.intent is not None
        data, trace = self.retrieval_agent.run(
            RetrievalAgentInput(
                action=action,
                slots=state.intent.slots,
                metric=state.intent.slots.metric,
                existing_data=state.retrieved_data,
            ),
            trace_id=state.trace_id,
            task_id=state.task_id,
        )
        state.retrieved_data = data
        state.traces.append(trace)

    def _run_detection_step(self, state: GlobalState, action: str) -> None:
        if state.retrieved_data is None:
            raise ValueError("retrieved_data is required before detection")
        metric = state.intent.slots.metric if state.intent else None
        result, trace = self.detection_agent.run(
            DetectionAgentInput(
                action=action,
                data=state.retrieved_data,
                metric=metric,
                previous_result=state.detection,
            ),
            trace_id=state.trace_id,
            task_id=state.task_id,
        )
        state.detection = result
        state.traces.append(trace)

    def _run_attribution_step(self, state: GlobalState) -> None:
        top_k = state.intent.slots.top_k if state.intent else 5
        dimensions = state.intent.slots.dimensions if state.intent else []
        result, trace = self.attribution_agent.run(
            AttributionAgentInput(
                data=state.retrieved_data,
                detection=state.detection,
                top_k=top_k,
                dimensions=dimensions,
            ),
            trace_id=state.trace_id,
            task_id=state.task_id,
        )
        state.attribution = result
        state.traces.append(trace)

    def _run_report_step(self, state: GlobalState) -> None:
        result, trace = self.report_agent.run(
            ReportAgentInput(
                user_query=state.user_query,
                intent=state.intent,
                plan=state.plan,
                data=state.retrieved_data,
                detection=state.detection,
                attribution=state.attribution,
                errors=state.errors,
            ),
            trace_id=state.trace_id,
            task_id=state.task_id,
        )
        state.report = result
        state.traces.append(trace)

    def _fallback(self, state: GlobalState, agent: AgentType, fallback_action: str | None, original_action: str) -> None:
        if not fallback_action:
            return
        if agent == AgentType.DETECTION and state.retrieved_data is not None:
            payload = DetectionAgentInput(
                action=original_action,
                data=state.retrieved_data,
                metric=state.intent.slots.metric if state.intent else None,
                previous_result=state.detection,
            )
            if fallback_action == "rule_based_detection":
                state.detection = self.detection_agent.rule_based_metric_detection(payload)
            elif fallback_action == "rule_based_user_detection":
                state.detection = self.detection_agent.rule_based_user_detection(payload)
        elif agent == AgentType.ATTRIBUTION:
            state.attribution = self.attribution_agent.conservative_result("Attribution Agent 执行失败。")

    def _update_memory(self, state: GlobalState) -> None:
        if not state.intent or state.intent.needs_clarification:
            return
        slots = state.intent.slots
        patch = {
            "last_query": state.user_query,
            "last_intent": state.intent.intent.value,
            "metric": slots.metric,
            "business_object": slots.business_object,
            "summary": state.report.json_report.get("conclusion") if state.report else "",
        }
        if slots.time_range:
            patch["time_range"] = {
                "start_date": slots.time_range.start_date.isoformat(),
                "end_date": slots.time_range.end_date.isoformat(),
            }
        self.memory_store.update_context(state.session_id, patch)

    @staticmethod
    def _response(state: GlobalState) -> AnalyzeResponse:
        return AnalyzeResponse(
            trace_id=state.trace_id,
            task_id=state.task_id,
            status=state.status,
            needs_clarification=bool(state.intent and state.intent.needs_clarification),
            clarification_questions=state.intent.clarification_questions if state.intent else [],
            report=state.report,
            state=model_to_dict(state),
            errors=state.errors,
        )

