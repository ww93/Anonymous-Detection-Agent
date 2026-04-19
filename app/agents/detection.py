from __future__ import annotations

from collections import defaultdict
from datetime import date
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd

from app.agents.base import BaseAgent
from app.core.config import settings
from app.schemas import AnomalyEvent, DetectionAgentInput, DetectionResult, UserAnomaly


class AnomalyDetectionAgent(BaseAgent[DetectionAgentInput, DetectionResult]):
    """Algorithmic anomaly detection agent with ensemble methods."""

    name = "anomaly_detection"

    def execute(self, payload: DetectionAgentInput) -> DetectionResult:
        previous = payload.previous_result or DetectionResult(is_anomaly=False, summary="未执行检测")
        anomalies = list(previous.anomalies)
        user_anomalies = list(previous.user_anomalies)
        fallback_used = previous.fallback_used

        if payload.action == "detect_metric_anomaly":
            metric_anomalies = self._detect_metric(payload)
            anomalies = metric_anomalies
        elif payload.action == "detect_anomaly_users":
            user_anomalies, fallback = self._detect_users(payload)
            fallback_used = fallback_used or fallback
        else:
            raise ValueError(f"unsupported detection action: {payload.action}")

        is_anomaly = bool(anomalies or user_anomalies)
        summary = self._summary(anomalies, user_anomalies)
        return DetectionResult(
            is_anomaly=is_anomaly,
            anomalies=anomalies,
            user_anomalies=user_anomalies,
            summary=summary,
            fallback_used=fallback_used,
        )

    def rule_based_metric_detection(self, payload: DetectionAgentInput) -> DetectionResult:
        anomalies = self._detect_metric(payload, rule_only=True)
        return DetectionResult(
            is_anomaly=bool(anomalies),
            anomalies=anomalies,
            summary="Detection 降级为规则检测。",
            fallback_used=True,
        )

    def rule_based_user_detection(self, payload: DetectionAgentInput) -> DetectionResult:
        users, _ = self._detect_users(payload, force_rule=True)
        return DetectionResult(
            is_anomaly=bool(users),
            user_anomalies=users,
            summary="用户异常检测降级为规则检测。",
            fallback_used=True,
        )

    def _detect_metric(self, payload: DetectionAgentInput, rule_only: bool = False) -> list[AnomalyEvent]:
        points = payload.data.metric_series
        if not points:
            return []
        metric = payload.metric or points[0].metric
        df = pd.DataFrame([{"ds": p.ds, "value": p.value} for p in points]).sort_values("ds")
        values = df["value"].astype(float)
        flags: dict[date, list[str]] = defaultdict(list)
        evidence: dict[date, dict[str, Any]] = defaultdict(dict)

        if settings.detect_zscore:
            std = float(values.std(ddof=0)) or 1.0
            zscores = (values - float(values.mean())) / std
            for ds, z, value in zip(df["ds"], zscores, values):
                if abs(float(z)) >= settings.zscore_threshold:
                    flags[ds].append("zscore")
                    evidence[ds]["zscore"] = round(float(z), 3)
                    evidence[ds]["value"] = round(float(value), 4)

        if settings.detect_iqr:
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - settings.iqr_multiplier * iqr
            upper = q3 + settings.iqr_multiplier * iqr
            for ds, value in zip(df["ds"], values):
                if float(value) < lower or float(value) > upper:
                    flags[ds].append("iqr")
                    evidence[ds]["iqr_bounds"] = [round(lower, 4), round(upper, 4)]

        if settings.detect_rolling:
            roll_mean = values.shift(1).rolling(settings.rolling_window, min_periods=3).mean()
            roll_std = values.shift(1).rolling(settings.rolling_window, min_periods=3).std(ddof=0).replace(0, np.nan)
            rolling_score = (values - roll_mean) / roll_std
            for ds, score in zip(df["ds"], rolling_score):
                if pd.notna(score) and abs(float(score)) >= settings.rolling_threshold:
                    flags[ds].append("rolling")
                    evidence[ds]["rolling_score"] = round(float(score), 3)

        if settings.detect_stl and settings.enable_stl and not rule_only and len(df) >= 14:
            try:
                from statsmodels.tsa.seasonal import STL

                stl = STL(values.to_numpy(), period=7, robust=True).fit()
                residual = pd.Series(stl.resid)
                threshold = max(1e-6, float(residual.std(ddof=0)) * 2.5)
                for ds, residual_value in zip(df["ds"], residual):
                    if abs(float(residual_value)) >= threshold:
                        flags[ds].append("stl_residual")
                        evidence[ds]["stl_residual"] = round(float(residual_value), 4)
            except Exception:
                pass

        target = payload.data.metadata.get("target_range", {})
        target_start = date.fromisoformat(target["start_date"]) if target.get("start_date") else df["ds"].min()
        target_end = date.fromisoformat(target["end_date"]) if target.get("end_date") else df["ds"].max()
        baseline_values = values[df["ds"] < target_start]
        baseline_median = float(baseline_values.median()) if not baseline_values.empty else float(values.median())

        anomalies = []
        for ds in sorted(flags):
            if ds < target_start or ds > target_end:
                continue
            methods = sorted(set(flags[ds]))
            if len(methods) < 2 and not rule_only:
                continue
            current_value = float(df.loc[df["ds"] == ds, "value"].iloc[0])
            anomaly_type = "drop" if current_value < baseline_median else "spike"
            confidence = min(0.99, 0.45 + 0.16 * len(methods))
            item_evidence = dict(evidence[ds])
            item_evidence.update(
                {
                    "baseline_median": round(baseline_median, 4),
                    "current_value": round(current_value, 4),
                    "relative_change": round((current_value - baseline_median) / (baseline_median or 1.0), 4),
                }
            )
            anomalies.append(
                AnomalyEvent(
                    metric=metric,
                    anomaly_type=anomaly_type,
                    start_date=ds,
                    end_date=ds,
                    confidence=confidence,
                    methods=methods,
                    evidence=item_evidence,
                )
            )
        return anomalies

    def _detect_users(self, payload: DetectionAgentInput, force_rule: bool = False) -> tuple[list[UserAnomaly], bool]:
        records = payload.data.user_events
        if not records:
            return [], False
        df = pd.DataFrame([r.model_dump() if hasattr(r, "model_dump") else r.dict() for r in records])
        feature_cols = ["event_count", "login_count", "order_count", "refund_count", "device_count", "ip_count", "amount"]
        agg = df.groupby("user_id", as_index=False).agg(
            {
                "event_count": "sum",
                "login_count": "sum",
                "order_count": "sum",
                "refund_count": "sum",
                "device_count": "max",
                "ip_count": "max",
                "amount": "sum",
                "channel": "first",
                "region": "first",
                "user_type": "first",
            }
        )
        scores = None
        fallback = False
        if settings.detect_isolation_forest and not force_rule:
            try:
                from sklearn.ensemble import IsolationForest
                from sklearn.preprocessing import StandardScaler

                x = StandardScaler().fit_transform(agg[feature_cols])
                model = IsolationForest(contamination=settings.isolation_contamination, random_state=11)
                labels = model.fit_predict(x)
                scores = -model.decision_function(x)
                agg["is_anomaly"] = labels == -1
                agg["score"] = scores
            except Exception:
                fallback = True
        else:
            fallback = force_rule

        if scores is None:
            numeric = agg[feature_cols].astype(float)
            z = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, 1)
            agg["score"] = z.abs().mean(axis=1)
            agg["is_anomaly"] = (
                (agg["event_count"] > numeric["event_count"].quantile(0.95))
                | (agg["device_count"] >= 6)
                | (agg["ip_count"] >= 8)
                | (agg["refund_count"] >= 3)
            )

        candidates = agg[agg["is_anomaly"]].sort_values("score", ascending=False).head(20)
        max_score = float(max(candidates["score"].max(), 1e-6)) if not candidates.empty else 1.0
        return [
            UserAnomaly(
                user_id=str(row.user_id),
                score=round(float(row.score), 4),
                confidence=min(0.99, 0.55 + 0.4 * float(row.score) / max_score),
                reasons=self._user_reasons(row),
                features={col: float(getattr(row, col)) for col in feature_cols},
            )
            for row in candidates.itertuples(index=False)
        ], fallback

    @staticmethod
    def _user_reasons(row: Any) -> list[str]:
        reasons = []
        if row.event_count >= 100:
            reasons.append("高频行为")
        if row.device_count >= 6:
            reasons.append("多设备")
        if row.ip_count >= 8:
            reasons.append("多 IP")
        if row.refund_count >= 3:
            reasons.append("退款异常")
        if row.user_type == "risk":
            reasons.append("风险用户类型")
        return reasons or ["IsolationForest 综合异常"]

    @staticmethod
    def _summary(anomalies: list[AnomalyEvent], user_anomalies: list[UserAnomaly]) -> str:
        parts = []
        if anomalies:
            methods = sorted({m for item in anomalies for m in item.methods})
            types = sorted({item.anomaly_type for item in anomalies})
            parts.append(f"发现 {len(anomalies)} 个指标异常点，类型={types}，方法={methods}。")
        if user_anomalies:
            avg_conf = mean([u.confidence for u in user_anomalies])
            parts.append(f"发现 {len(user_anomalies)} 个可疑用户，平均置信度 {avg_conf:.2f}。")
        return " ".join(parts) if parts else "未发现显著异常。"

