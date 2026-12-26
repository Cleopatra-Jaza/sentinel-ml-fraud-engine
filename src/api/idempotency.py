from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import Any

try:
    import redis.asyncio as redis_async
except Exception:  # pragma: no cover - optional runtime dependency
    redis_async = None

import contextlib

from loguru import logger


class IdempotencyGuard:
    """Cache scored predictions keyed by ``(tenant_id, transaction_id)``.

    Redis is preferred; a bounded in-memory LRU (max 10,000 keys) acts as the
    fallback when Redis is unavailable. Entries expire after ``ttl_seconds``
    (default 24 hours) so stale responses are eventually evicted.
    """

    def __init__(
        self,
        *,
        ttl_seconds: int = 86400,
        max_keys: int = 10_000,
        redis_client: Any | None = None,
    ) -> None:
        self.ttl_seconds = int(ttl_seconds)
        self.max_keys = max(int(max_keys), 1)
        self._redis = redis_client
        self._redis_connected = redis_client is not None
        self._memory: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def bind_redis(self, redis_client: Any | None) -> None:
        self._redis = redis_client
        self._redis_connected = redis_client is not None

    def _key(self, tenant_id: str, transaction_id: str) -> str:
        return f"idempotent:{tenant_id}:{transaction_id}"

    def _evict_if_needed(self) -> None:
        while len(self._memory) > self.max_keys:
            self._memory.popitem(last=False)

    async def get(self, tenant_id: str, transaction_id: str) -> str | None:
        key = self._key(tenant_id, transaction_id)
        if self._redis_connected and self._redis is not None:
            try:
                val = await self._redis.get(key)
                if val is not None:
                    return str(val)
            except Exception as exc:
                logger.warning(f"Idempotency guard Redis get failed ({exc}); using memory.")
                self._redis_connected = False
                self._redis = None
        with self._lock:
            val = self._memory.get(key)
            if val is not None:
                self._memory.move_to_end(key)
            return val

    async def set(self, tenant_id: str, transaction_id: str, value: str) -> None:
        key = self._key(tenant_id, transaction_id)
        if self._redis_connected and self._redis is not None:
            try:
                await self._redis.setex(key, self.ttl_seconds, value)
                return
            except Exception as exc:
                logger.warning(f"Idempotency guard Redis set failed ({exc}); using memory.")
                self._redis_connected = False
                self._redis = None
        with self._lock:
            self._memory[key] = value
            self._memory.move_to_end(key)
            self._evict_if_needed()

    async def close(self) -> None:
        if self._redis is not None:
            with contextlib.suppress(Exception):
                await self._redis.aclose()


def _response_to_json(response: Any) -> str:
    return json.dumps(response.model_dump(mode="json"), default=str, separators=(",", ":"))


def _json_to_response(payload: str) -> Any:
    from src.api.schemas import PredictionResponse

    data = json.loads(payload)
    return PredictionResponse(**data)
