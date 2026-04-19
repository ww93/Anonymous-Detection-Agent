from __future__ import annotations

from fastapi import APIRouter

from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.workflow.coordinator import CoordinatorAgent

router = APIRouter(prefix="/api/v1", tags=["analysis"])
coordinator = CoordinatorAgent()


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    return coordinator.analyze(request)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

