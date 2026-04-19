from app.schemas import AnalyzeRequest
from app.workflow.coordinator import CoordinatorAgent


def test_coordinator_smoke():
    coordinator = CoordinatorAgent()
    response = coordinator.analyze(AnalyzeRequest(query="为什么昨天拉新突然下降？", session_id="test"))
    assert response.status in {"completed", "failed"}
    assert response.report is not None
    assert "异常分析报告" in response.report.markdown_report


def test_clarification_smoke():
    coordinator = CoordinatorAgent()
    response = coordinator.analyze(AnalyzeRequest(query="帮我分析异常原因", session_id="test-missing"))
    assert response.needs_clarification is True
    assert response.clarification_questions

