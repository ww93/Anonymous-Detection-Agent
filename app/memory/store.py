from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from app.core.config import settings


class MemoryStore(ABC):
    @abstractmethod
    def get_context(self, session_id: str) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def update_context(self, session_id: str, patch: dict[str, Any]) -> None:
        raise NotImplementedError


class InMemoryStore(MemoryStore):
    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}

    def get_context(self, session_id: str) -> dict[str, Any]:
        return dict(self._data.get(session_id, {}))

    def update_context(self, session_id: str, patch: dict[str, Any]) -> None:
        current = self._data.setdefault(session_id, {})
        current.update(patch)
        current["updated_at"] = datetime.utcnow().isoformat()


class RedisMemoryStore(MemoryStore):
    def __init__(self, redis_url: str) -> None:
        import redis

        self._redis = redis.Redis.from_url(redis_url, decode_responses=True)

    def get_context(self, session_id: str) -> dict[str, Any]:
        raw = self._redis.get(self._key(session_id))
        if not raw:
            return {}
        return json.loads(raw)

    def update_context(self, session_id: str, patch: dict[str, Any]) -> None:
        current = self.get_context(session_id)
        current.update(patch)
        current["updated_at"] = datetime.utcnow().isoformat()
        self._redis.set(self._key(session_id), json.dumps(current, ensure_ascii=False))

    @staticmethod
    def _key(session_id: str) -> str:
        return f"anomaly:memory:{session_id}"


def build_memory_store() -> MemoryStore:
    if settings.enable_redis:
        try:
            store = RedisMemoryStore(settings.redis_url)
            store.get_context("__healthcheck__")
            return store
        except Exception:
            return InMemoryStore()
    return InMemoryStore()

