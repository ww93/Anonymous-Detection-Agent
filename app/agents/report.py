from __future__ import annotations

from app.agents.base import BaseAgent
from app.core.compat import model_to_dict
from app.schemas import ReportAgentInput, ReportResult


class ReportAgent(BaseAgent[ReportAgentInput, ReportResult]):
    """Generates both machine-readable and natural-language reports."""

    name = "report"

    def execute(self, payload: ReportAgentInput) -> ReportResult:
        detection = payload.detection
        attribution = payload.attribution
        intent = payload.intent
        anomalies = detection.anomalies if detection else []
        user_anomalies = detection.user_anomalies if detection else []
        root_causes = attribution.root_causes if attribution else []

        conclusion = self._conclusion(detection, attribution)
        suspicious_users = [
            {"user_id": u.user_id, "confidence": u.confidence, "reasons": u.reasons}
            for u in user_anomalies[:10]
        ]
        json_report = {
            "query": payload.user_query,
            "intent": intent.intent.value if intent else None,
            "conclusion": conclusion,
            "anomaly_summary": detection.summary if detection else "未执行检测",
            "anomalies": [model_to_dict(item) for item in anomalies],
            "key_evidence": self._key_evidence(anomalies, root_causes),
            "suspicious_users": suspicious_users,
            "root_causes": [model_to_dict(item) for item in root_causes],
            "recommendations": self._recommendations(anomalies, user_anomalies, root_causes),
            "errors": payload.errors,
        }

        markdown = self._markdown(json_report)
        return ReportResult(json_report=json_report, markdown_report=markdown)

    @staticmethod
    def _conclusion(detection, attribution) -> str:
        if not detection or not detection.is_anomaly:
            return "未发现显著业务异常。"
        if attribution and attribution.root_causes:
            top = attribution.root_causes[0]
            return f"发现异常，最可能原因是 {top.cause}。"
        return "发现异常，但当前证据不足以给出稳定归因。"

    @staticmethod
    def _key_evidence(anomalies, root_causes) -> list[dict]:
        evidence = []
        for item in anomalies[:5]:
            evidence.append(
                {
                    "type": "metric_anomaly",
                    "metric": item.metric,
                    "date": item.start_date.isoformat(),
                    "methods": item.methods,
                    "evidence": item.evidence,
                }
            )
        for item in root_causes[:5]:
            evidence.append({"type": "root_cause", "cause": item.cause, "evidence": item.evidence})
        return evidence

    @staticmethod
    def _recommendations(anomalies, user_anomalies, root_causes) -> list[str]:
        recs = []
        if anomalies:
            recs.append("对异常日期前后的埋点、投放、活动配置和数据同步链路做变更核查。")
        if user_anomalies:
            recs.append("将高置信可疑用户加入风控复核队列，并检查设备、IP、退款等高风险特征。")
        if root_causes:
            recs.append("优先排查 top 归因维度对应渠道、地域或用户类型的策略变更。")
        if not recs:
            recs.append("保持监控，补充更长历史窗口后复测。")
        return recs

    @staticmethod
    def _markdown(report: dict) -> str:
        lines = [
            "# 异常分析报告",
            "",
            "## 结论摘要",
            report["conclusion"],
            "",
            "## 异常说明",
            report["anomaly_summary"],
            "",
            "## 关键证据",
        ]
        if report["key_evidence"]:
            for idx, item in enumerate(report["key_evidence"], 1):
                lines.append(f"{idx}. {item}")
        else:
            lines.append("暂无显著证据。")

        lines.extend(["", "## 可疑用户或人群"])
        if report["suspicious_users"]:
            for user in report["suspicious_users"][:10]:
                lines.append(f"- {user['user_id']}，置信度 {user['confidence']:.2f}，原因：{', '.join(user['reasons'])}")
        else:
            lines.append("未发现显著可疑用户。")

        lines.extend(["", "## 可能原因"])
        if report["root_causes"]:
            for cause in report["root_causes"]:
                lines.append(f"- {cause['cause']}，score={cause['score']:.2f}")
        else:
            lines.append("证据不足，暂无稳定归因。")

        lines.extend(["", "## 建议动作"])
        for rec in report["recommendations"]:
            lines.append(f"- {rec}")
        return "\n".join(lines)

