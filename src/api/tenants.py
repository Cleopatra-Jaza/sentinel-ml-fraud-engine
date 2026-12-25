from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass(frozen=True)
class TenantConfig:
    tenant_id: str
    plan: str
    rate_limit_per_min: int
    custom_threshold: float | None = None
    hard_block_amount: float = 15000.0
    webhook_url: str | None = None


DEFAULT_TENANTS: dict[str, dict[str, Any]] = {
    "dev-secret-key": {
        "tenant_id": "tenant_default",
        "plan": "enterprise",
        "rate_limit_per_min": 1000,
        "custom_threshold": None,
        "hard_block_amount": 15000.0,
        "webhook_url": None,
    },
    "demo-starter-key": {
        "tenant_id": "tenant_starter",
        "plan": "starter",
        "rate_limit_per_min": 60,
        "custom_threshold": 0.65,
        "hard_block_amount": 5000.0,
        "webhook_url": None,
    },
}


class TenantRegistry:
    """Maps API keys to tenant configs. Loads configs/tenants.json when present."""

    def __init__(self, config_path: str | Path = "configs/tenants.json") -> None:
        self.config_path = Path(config_path)
        self._tenants: dict[str, TenantConfig] = {}
        self.reload()

    def _load_data(self) -> dict[str, dict[str, Any]]:
        data = dict(DEFAULT_TENANTS)
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for key, value in raw.items():
                        if isinstance(key, str) and isinstance(value, dict):
                            data[key] = value
                logger.info(f"Loaded tenant config from {self.config_path}")
            except Exception as exc:
                logger.warning(f"Failed to load tenant config {self.config_path}: {exc}")
        return data

    def reload(self) -> None:
        tenants: dict[str, TenantConfig] = {}
        for api_key, cfg in self._load_data().items():
            try:
                tenants[api_key] = TenantConfig(
                    tenant_id=str(cfg.get("tenant_id", "tenant_unknown")),
                    plan=str(cfg.get("plan", "starter")),
                    rate_limit_per_min=int(cfg.get("rate_limit_per_min", 60)),
                    custom_threshold=(
                        float(cfg["custom_threshold"])
                        if cfg.get("custom_threshold") is not None
                        else None
                    ),
                    hard_block_amount=float(cfg.get("hard_block_amount", 15000.0)),
                    webhook_url=(
                        str(cfg["webhook_url"]) if cfg.get("webhook_url") is not None else None
                    ),
                )
            except Exception as exc:
                logger.warning(f"Skipping invalid tenant config for key prefix: {exc}")
        self._tenants = tenants

    def resolve(self, api_key: str | None) -> TenantConfig | None:
        if not api_key:
            return None
        return self._tenants.get(api_key)


class TenantRateLimiter:
    """Sliding-window per-tenant rate limiter (Redis-backed with in-memory fallback)."""

    def __init__(self) -> None:
        self._memory: dict[str, deque[float]] = defaultdict(deque)

    async def check_and_consume(
        self, tenant: TenantConfig, redis_client: Any | None = None
    ) -> tuple[bool, int]:
        """Return (allowed, remaining)."""
        limit = max(1, int(tenant.rate_limit_per_min))
        now = time.time()
        window_start = now - 60.0
        key = f"tenant:{tenant.tenant_id}:ratelimit"

        if redis_client is not None:
            try:
                member = f"{now}:{time.time_ns()}"
                pipe = redis_client.pipeline(transaction=True)
                pipe.zremrangebyscore(key, 0, window_start)
                pipe.zcard(key)
                results = await pipe.execute()
                count = int(results[1] or 0)
                if count >= limit:
                    return False, 0
                pipe = redis_client.pipeline(transaction=True)
                pipe.zadd(key, {member: now})
                pipe.expire(key, 120)
                await pipe.execute()
                return True, max(0, limit - (count + 1))
            except Exception as exc:
                logger.warning(f"Redis rate-limit check failed ({exc}); using in-memory fallback.")

        bucket = self._memory[tenant.tenant_id]
        while bucket and bucket[0] <= window_start:
            bucket.popleft()
        if len(bucket) >= limit:
            return False, 0
        bucket.append(now)
        return True, max(0, limit - len(bucket))
