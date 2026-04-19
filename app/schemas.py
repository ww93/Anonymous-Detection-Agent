from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskIntent(str, Enum):
    METRIC_ANOMALY = "metric_anomaly"
    ANOMALY_USERS = "anomaly_users"
    ROOT_CAUSE = "root_cause_analysis"
    COMPARE_SEGMENTS = "compare_segments"
    UNKNOWN = "unknown"


class AgentType(str, Enum):
    INTENT = "intent"
    PLANNING = "planning"
    RETRIEVAL = "retrieval"
    DETECTION = "detection"
    ATTRIBUTION = "attribution"
    REPORT = "report"
    MEMORY = "memory"


class TimeRange(BaseModel):
    start_date: date
    end_date: date


class TaskSlots(BaseModel):
    metric: str | None = None
    time_range: TimeRange | None = None
    business_object: str | None = None
    dimensions: list[str] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    segments: list[str] = Field(default_factory=list)
    top_k: int = 5


class IntentAgentInput(BaseModel):
    session_id: str
    user_query: str
    memory_context: dict[str, Any] = Field(default_factory=dict)


class IntentAgentOutput(BaseModel):
    intent: TaskIntent
    slots: TaskSlots
    needs_clarification: bool
    clarification_questions: list[str] = Field(default_factory=list)
    normalized_task: str
    confidence: float = Field(ge=0, le=1)


class PlanStep(BaseModel):
    step_id: str
    agent: AgentType
    action: str
    depends_on: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    required: bool = True
    fallback_action: str | None = None


class ExecutionPlan(BaseModel):
    task_id: str
    intent: TaskIntent
    steps: list[PlanStep]
    rationale: str


class MetricPoint(BaseModel):
    ds: date
    metric: str
    value: float
    dimensions: dict[str, str] = Field(default_factory=dict)


class UserBehaviorRecord(BaseModel):
    user_id: str
    ds: date
    channel: str
    region: str
    user_type: str
    event_count: int
    login_count: int
    order_count: int
    refund_count: int
    device_count: int
    ip_count: int
    amount: float


class DimensionDistribution(BaseModel):
    dimension: str
    period: Literal["baseline", "anomaly"]
    values: dict[str, float]


class RetrievedData(BaseModel):
    metric_series: list[MetricPoint] = Field(default_factory=list)
    user_events: list[UserBehaviorRecord] = Field(default_factory=list)
    dimension_distributions: list[DimensionDistribution] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalAgentInput(BaseModel):
    action: str
    slots: TaskSlots
    metric: str | None = None
    existing_data: RetrievedData | None = None


class AnomalyEvent(BaseModel):
    metric: str
    anomaly_type: str
    start_date: date
    end_date: date
    confidence: float = Field(ge=0, le=1)
    methods: list[str]
    evidence: dict[str, Any] = Field(default_factory=dict)


class UserAnomaly(BaseModel):
    user_id: str
    score: float
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]
    features: dict[str, Any] = Field(default_factory=dict)


class DetectionResult(BaseModel):
    is_anomaly: bool
    anomalies: list[AnomalyEvent] = Field(default_factory=list)
    user_anomalies: list[UserAnomaly] = Field(default_factory=list)
    summary: str
    fallback_used: bool = False


class DetectionAgentInput(BaseModel):
    action: str
    data: RetrievedData
    metric: str | None = None
    previous_result: DetectionResult | None = None


class RootCauseCandidate(BaseModel):
    cause: str
    dimension: str | None = None
    value: str | None = None
    score: float = Field(ge=0, le=1)
    evidence: dict[str, Any] = Field(default_factory=dict)


class AttributionResult(BaseModel):
    root_causes: list[RootCauseCandidate] = Field(default_factory=list)
    evidence_summary: str
    confidence: float = Field(ge=0, le=1)
    conservative: bool = False


class AttributionAgentInput(BaseModel):
    data: RetrievedData | None = None
    detection: DetectionResult | None = None
    top_k: int = 5
    dimensions: list[str] = Field(default_factory=list)


class ReportResult(BaseModel):
    json_report: dict[str, Any]
    markdown_report: str


class ReportAgentInput(BaseModel):
    user_query: str
    intent: IntentAgentOutput | None = None
    plan: ExecutionPlan | None = None
    data: RetrievedData | None = None
    detection: DetectionResult | None = None
    attribution: AttributionResult | None = None
    errors: list[str] = Field(default_factory=list)


class AgentTrace(BaseModel):
    agent: str
    success: bool
    latency_ms: float
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class GlobalState(BaseModel):
    trace_id: str
    task_id: str
    session_id: str
    user_query: str
    intent: IntentAgentOutput | None = None
    plan: ExecutionPlan | None = None
    retrieved_data: RetrievedData | None = None
    detection: DetectionResult | None = None
    attribution: AttributionResult | None = None
    report: ReportResult | None = None
    traces: list[AgentTrace] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    status: Literal["running", "clarification_required", "completed", "failed"] = "running"


class AnalyzeRequest(BaseModel):
    query: str
    session_id: str = "default"
    trace_id: str | None = None


class AnalyzeResponse(BaseModel):
    trace_id: str
    task_id: str
    status: str
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    report: ReportResult | None = None
    state: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
