from __future__ import annotations

import os
from dataclasses import dataclass


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime configuration with env based overrides.

    The project intentionally avoids a hard dependency on pydantic-settings so
    that a minimal local environment can run the demo service.
    """

    app_name: str = os.getenv("APP_NAME", "multi-agent-anomaly-analysis")
    env: str = os.getenv("ENV", "local")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    default_timezone: str = os.getenv("DEFAULT_TIMEZONE", "Asia/Shanghai")

    enable_redis: bool = _bool_env("ENABLE_REDIS", False)
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    enable_llm: bool = _bool_env("ENABLE_LLM", False)
    enable_prophet: bool = _bool_env("ENABLE_PROPHET", False)
    enable_stl: bool = _bool_env("ENABLE_STL", True)

    detect_zscore: bool = _bool_env("DETECT_ZSCORE", True)
    detect_iqr: bool = _bool_env("DETECT_IQR", True)
    detect_rolling: bool = _bool_env("DETECT_ROLLING", True)
    detect_stl: bool = _bool_env("DETECT_STL", True)
    detect_isolation_forest: bool = _bool_env("DETECT_ISOLATION_FOREST", True)

    zscore_threshold: float = _float_env("ZSCORE_THRESHOLD", 2.5)
    iqr_multiplier: float = _float_env("IQR_MULTIPLIER", 1.5)
    rolling_window: int = _int_env("ROLLING_WINDOW", 7)
    rolling_threshold: float = _float_env("ROLLING_THRESHOLD", 2.0)
    isolation_contamination: float = _float_env("ISOLATION_CONTAMINATION", 0.08)

    max_agent_retries: int = _int_env("MAX_AGENT_RETRIES", 1)


settings = Settings()

