from __future__ import annotations

from collections import Counter

from app.agents.base import BaseAgent
from app.schemas import AttributionAgentInput, AttributionResult, RootCauseCandidate


class AttributionAgent(BaseAgent[AttributionAgentInput, AttributionResult]):
    """Root cause analysis through dimension contribution and user cohort deltas."""

    name = "attribution"

    def execute(self, payload: AttributionAgentInput) -> AttributionResult:
        if not payload.data:
            return self.conservative_result("缺少可用于归因的数据。")

        candidates: list[RootCauseCandidate] = []
        candidates.extend(self._dimension_candidates(payload))
        candidates.extend(self._user_cohort_candidates(payload))
        candidates = sorted(candidates, key=lambda item: item.score, reverse=True)[: payload.top_k]

        if not candidates:
            return self.conservative_result("未发现维度占比或用户群体行为的显著变化。")

        confidence = min(0.95, sum(c.score for c in candidates[:3]) / max(1, min(3, len(candidates))))
        summary = "；".join([f"{c.dimension or 'user'}={c.value or c.cause} score={c.score:.2f}" for c in candidates[:3]])
        return AttributionResult(root_causes=candidates, evidence_summary=summary, confidence=confidence)

    @staticmethod
    def conservative_result(reason: str) -> AttributionResult:
        return AttributionResult(
            root_causes=[],
            evidence_summary=f"证据不足：{reason}",
            confidence=0.2,
            conservative=True,
        )

    @staticmethod
    def _dimension_candidates(payload: AttributionAgentInput) -> list[RootCauseCandidate]:
        distributions = payload.data.dimension_distributions if payload.data else []
        by_dim: dict[str, dict[str, dict[str, float]]] = {}
        for item in distributions:
            by_dim.setdefault(item.dimension, {})[item.period] = item.values

        candidates = []
        for dimension, periods in by_dim.items():
            baseline = periods.get("baseline", {})
            anomaly = periods.get("anomaly", {})
            for value in sorted(set(baseline) | set(anomaly)):
                b = float(baseline.get(value, 0.0))
                a = float(anomaly.get(value, 0.0))
                diff = a - b
                if abs(diff) < 0.03:
                    continue
                direction = "上升" if diff > 0 else "下降"
                score = min(0.99, abs(diff) * 8.0)
                candidates.append(
                    RootCauseCandidate(
                        cause=f"{dimension}={value} 的指标贡献占比{direction}",
                        dimension=dimension,
                        value=value,
                        score=score,
                        evidence={
                            "baseline_share": round(b, 4),
                            "anomaly_share": round(a, 4),
                            "share_delta": round(diff, 4),
                        },
                    )
                )
        return candidates

    @staticmethod
    def _user_cohort_candidates(payload: AttributionAgentInput) -> list[RootCauseCandidate]:
        detection = payload.detection
        if not detection or not detection.user_anomalies:
            return []

        reason_counts = Counter(reason for user in detection.user_anomalies for reason in user.reasons)
        candidates = []
        total = max(1, len(detection.user_anomalies))
        for reason, count in reason_counts.most_common(5):
            score = min(0.65, 0.3 + count / total * 0.3)
            candidates.append(
                RootCauseCandidate(
                    cause=f"可疑用户群体集中表现为：{reason}",
                    dimension="user_behavior",
                    value=reason,
                    score=score,
                    evidence={"hit_users": count, "total_suspicious_users": total},
                )
            )
        return candidates
