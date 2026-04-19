from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import settings
from app.core.logging import configure_logging

configure_logging()

app = FastAPI(
    title="Multi-Agent Anomaly Analysis",
    description="面向业务异常分析与黑灰产识别的 Multi-Agent 智能分析系统",
    version="0.1.0",
)
app.include_router(router)


@app.get("/")
def root() -> dict[str, str]:
    return {"app": settings.app_name, "status": "running"}

