from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.eval.metrics import evaluate


def classify_badcases(result: dict[str, Any]) -> list[dict[str, Any]]:
    badcases = []
    for row in result["cases"]:
        reasons = []
        if not row["intent_ok"]:
            reasons.append("意图理解错误")
        if not row["clarify_ok"]:
            reasons.append("澄清缺失")
        if not row["plan_ok"]:
            reasons.append("计划错误")
        if row["fp"] or row["fn"] or not row["anomaly_type_ok"]:
            reasons.append("检测误差")
        if not row["root_hit"]:
            reasons.append("归因错误")
        if not row["report_ok"]:
            reasons.append("报告生成问题")
        if reasons:
            badcases.append({"case_id": row["case_id"], "category": row["category"], "reasons": reasons, "sample": row["sample"]})
    return badcases


def write_badcase_report(path: str = "badcase_report.json") -> list[dict[str, Any]]:
    result = evaluate()
    badcases = classify_badcases(result)
    Path(path).write_text(json.dumps({"badcases": badcases, "metrics": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    return badcases


if __name__ == "__main__":
    cases = write_badcase_report()
    print(json.dumps(cases, ensure_ascii=False, indent=2))

