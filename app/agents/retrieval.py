from __future__ import annotations

from app.agents.base import BaseAgent
from app.data.mock_service import MockDataService
from app.schemas import RetrievedData, RetrievalAgentInput


class DataRetrievalAgent(BaseAgent[RetrievalAgentInput, RetrievedData]):
    """Queries mock metric and user behavior data and returns unified data."""

    name = "data_retrieval"

    def __init__(self, data_service: MockDataService | None = None) -> None:
        self.data_service = data_service or MockDataService()

    def execute(self, payload: RetrievalAgentInput) -> RetrievedData:
        current = payload.existing_data or RetrievedData()
        metadata = dict(current.metadata)
        metric_series = list(current.metric_series)
        user_events = list(current.user_events)
        distributions = list(current.dimension_distributions)

        if payload.action == "query_metric_series":
            if not payload.metric:
                raise ValueError("metric is required for query_metric_series")
            points, dimension_dist, metric_meta = self.data_service.query_metric_series(payload.metric, payload.slots)
            metric_series = points
            distributions = dimension_dist
            metadata.update(metric_meta)
        elif payload.action == "query_user_behavior":
            user_events = self.data_service.query_user_behavior(payload.slots)
            metadata["user_event_count"] = len(user_events)
        else:
            raise ValueError(f"unsupported retrieval action: {payload.action}")

        return RetrievedData(
            metric_series=metric_series,
            user_events=user_events,
            dimension_distributions=distributions,
            metadata=metadata,
        )

