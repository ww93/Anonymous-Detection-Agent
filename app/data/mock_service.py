from __future__ import annotations

import os
from datetime import date, timedelta
from functools import cached_property
from typing import Iterable

import numpy as np
import pandas as pd

from app.schemas import DimensionDistribution, MetricPoint, TaskSlots, TimeRange, UserBehaviorRecord


class MockDataService:
    """Deterministic in-memory data source for demos and evals."""

    channels = ["A", "B", "C"]
    regions = ["华东", "华北", "华南"]
    user_types = ["new", "old", "risk"]

    def __init__(self, reference_date: date | None = None) -> None:
        self.reference_date = reference_date or self._today()

    @cached_property
    def metric_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        rows: list[dict] = []
        start = self.reference_date - timedelta(days=60)
        dates = [start + timedelta(days=i) for i in range(60)]
        for ds in dates:
            weekly = 1 + 0.08 * np.sin(ds.toordinal() / 7)
            for channel in self.channels:
                for region in self.regions:
                    for user_type in self.user_types:
                        scale = {"A": 1.15, "B": 0.95, "C": 0.75}[channel]
                        region_scale = {"华东": 1.2, "华北": 0.9, "华南": 0.8}[region]
                        type_scale = {"new": 1.0, "old": 0.7, "risk": 0.18}[user_type]
                        base = 120 * scale * region_scale * type_scale * weekly
                        new_users = max(0, rng.normal(base, 7))
                        conversion_rate = float(np.clip(rng.normal(0.12 * scale, 0.01), 0.02, 0.35))
                        retention_rate = float(np.clip(rng.normal(0.34 * scale, 0.015), 0.05, 0.65))
                        active_users = max(0, rng.normal(800 * scale * region_scale, 45))
                        orders = active_users * conversion_rate * rng.normal(1.0, 0.05)
                        gmv = orders * rng.normal(86, 8)

                        if ds == self.reference_date - timedelta(days=1) and channel == "A" and region == "华东":
                            new_users *= 0.35
                        if ds >= self.reference_date - timedelta(days=7) and channel == "B":
                            conversion_rate *= 0.68
                        if ds >= self.reference_date - timedelta(days=5) and channel == "B":
                            retention_rate *= 0.72

                        rows.append(
                            {
                                "ds": ds,
                                "channel": channel,
                                "region": region,
                                "user_type": user_type,
                                "new_users": round(new_users, 2),
                                "conversion_rate": round(conversion_rate, 4),
                                "retention_rate": round(retention_rate, 4),
                                "active_users": round(active_users, 2),
                                "orders": round(orders, 2),
                                "gmv": round(gmv, 2),
                            }
                        )
        return pd.DataFrame(rows)

    @cached_property
    def user_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        rows: list[dict] = []
        start = self.reference_date - timedelta(days=14)
        suspicious_ids = {f"u_risk_{i:03d}" for i in range(1, 26)}
        for day in range(14):
            ds = start + timedelta(days=day)
            for i in range(360):
                is_suspicious = f"u_risk_{i:03d}" in suspicious_ids and ds >= self.reference_date - timedelta(days=3)
                user_id = f"u_risk_{i:03d}" if i < 30 else f"u_{i:05d}"
                channel = "B" if is_suspicious else rng.choice(self.channels, p=[0.42, 0.35, 0.23])
                region = "华东" if is_suspicious else rng.choice(self.regions, p=[0.45, 0.3, 0.25])
                user_type = "risk" if is_suspicious else rng.choice(self.user_types, p=[0.25, 0.68, 0.07])

                event_count = int(rng.poisson(18))
                login_count = int(rng.poisson(3))
                order_count = int(rng.poisson(1))
                refund_count = int(rng.poisson(0.15))
                device_count = max(1, int(rng.poisson(1.1)))
                ip_count = max(1, int(rng.poisson(1.2)))
                amount = float(max(0, rng.normal(120, 55)))

                if is_suspicious:
                    event_count += int(rng.integers(80, 160))
                    login_count += int(rng.integers(15, 40))
                    order_count += int(rng.integers(6, 14))
                    refund_count += int(rng.integers(3, 9))
                    device_count += int(rng.integers(6, 16))
                    ip_count += int(rng.integers(8, 20))
                    amount += float(rng.normal(900, 120))

                rows.append(
                    {
                        "user_id": user_id,
                        "ds": ds,
                        "channel": channel,
                        "region": region,
                        "user_type": user_type,
                        "event_count": event_count,
                        "login_count": login_count,
                        "order_count": order_count,
                        "refund_count": refund_count,
                        "device_count": device_count,
                        "ip_count": ip_count,
                        "amount": round(amount, 2),
                    }
                )
        return pd.DataFrame(rows)

    def query_metric_series(self, metric: str, slots: TaskSlots) -> tuple[list[MetricPoint], list[DimensionDistribution], dict]:
        if not slots.time_range:
            raise ValueError("time_range is required for metric query")
        if metric not in self.metric_df.columns:
            raise ValueError(f"unknown metric: {metric}")
        baseline = self._baseline_range(slots.time_range)
        query_start = baseline.start_date
        query_end = slots.time_range.end_date
        df = self.metric_df[(self.metric_df["ds"] >= query_start) & (self.metric_df["ds"] <= query_end)]
        df = self._apply_segments(df, slots.segments)

        agg = "mean" if metric.endswith("_rate") else "sum"
        series = df.groupby("ds", as_index=False)[metric].agg(agg).sort_values("ds")
        points = [
            MetricPoint(ds=row.ds, metric=metric, value=float(getattr(row, metric)))
            for row in series.itertuples(index=False)
        ]

        distributions = []
        target_df = df[(df["ds"] >= slots.time_range.start_date) & (df["ds"] <= slots.time_range.end_date)]
        baseline_df = df[(df["ds"] >= baseline.start_date) & (df["ds"] <= baseline.end_date)]
        for dimension in slots.dimensions or ["channel", "region", "user_type"]:
            distributions.extend(self._dimension_distribution(metric, dimension, baseline_df, target_df, agg))

        metadata = {
            "baseline_range": {"start_date": baseline.start_date.isoformat(), "end_date": baseline.end_date.isoformat()},
            "target_range": {
                "start_date": slots.time_range.start_date.isoformat(),
                "end_date": slots.time_range.end_date.isoformat(),
            },
            "aggregation": agg,
        }
        return points, distributions, metadata

    def query_user_behavior(self, slots: TaskSlots) -> list[UserBehaviorRecord]:
        if not slots.time_range:
            raise ValueError("time_range is required for user query")
        df = self.user_df[(self.user_df["ds"] >= slots.time_range.start_date) & (self.user_df["ds"] <= slots.time_range.end_date)]
        df = self._apply_segments(df, slots.segments)
        return [
            UserBehaviorRecord(**row._asdict())
            for row in df.itertuples(index=False)
        ]

    @staticmethod
    def _dimension_distribution(
        metric: str,
        dimension: str,
        baseline_df: pd.DataFrame,
        target_df: pd.DataFrame,
        agg: str,
    ) -> Iterable[DimensionDistribution]:
        result = []
        for label, frame in (("baseline", baseline_df), ("anomaly", target_df)):
            if frame.empty:
                values = {}
            else:
                grouped = frame.groupby(dimension)[metric].mean() if agg == "mean" else frame.groupby(dimension)[metric].sum()
                total = float(grouped.sum()) or 1.0
                values = {str(k): float(v / total) for k, v in grouped.items()}
            result.append(DimensionDistribution(dimension=dimension, period=label, values=values))
        return result

    @staticmethod
    def _baseline_range(target: TimeRange) -> TimeRange:
        duration = (target.end_date - target.start_date).days + 1
        end = target.start_date - timedelta(days=1)
        start = end - timedelta(days=max(7, duration) - 1)
        return TimeRange(start_date=start, end_date=end)

    @staticmethod
    def _apply_segments(df: pd.DataFrame, segments: list[str]) -> pd.DataFrame:
        if not segments:
            return df
        channels = [s.removeprefix("channel_") for s in segments if s.startswith("channel_")]
        if channels:
            return df[df["channel"].isin(channels)]
        return df

    @staticmethod
    def _today() -> date:
        override = os.getenv("APP_REFERENCE_DATE")
        if override:
            return date.fromisoformat(override)
        return date.today()
