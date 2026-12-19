from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from loguru import logger

try:
    import redis.asyncio as redis_async
except Exception:  # pragma: no cover - optional runtime dependency
    redis_async = None

from src.utils.config import RedisConfig


class OnlineFeatureStore:
    """Redis-backed online feature store with in-memory fallback.

    Stores per-user velocity state and computes the same backward-looking
    features used during training (excluding the current transaction).
    """

    def __init__(self, config: RedisConfig) -> None:
        self.config = config
        self.ttl_seconds = int(config.ttl_seconds)
        self._redis: Any = None
        self._redis_connected = False
        self._memory: dict[str, dict[str, Any]] = {}

    async def connect(self) -> None:
        """Connect to Redis; fall back to in-memory storage on failure."""
        if redis_async is None:
            logger.warning("redis.asyncio unavailable; using in-memory feature store fallback.")
            self._redis_connected = False
            return
        try:
            client = redis_async.Redis(
                host=self.config.host,
                port=self.config.port,
                db=self.config.db,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
            await client.ping()
            self._redis = client
            self._redis_connected = True
            logger.info(
                f"Connected to Redis feature store at {self.config.host}:{self.config.port}/{self.config.db}"
            )
        except Exception as exc:
            self._redis = None
            self._redis_connected = False
            logger.warning(f"Redis unavailable ({exc}); using in-memory feature store fallback.")

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.aclose()
            except Exception:
                pass

    @property
    def redis_connected(self) -> bool:
        return self._redis_connected

    @staticmethod
    def _to_epoch_seconds(timestamp: datetime) -> float:
        ts = timestamp
        if ts.tzinfo is None:
            # Treat naive timestamps as UTC for deterministic epoch math.
            ts = ts.replace(tzinfo=UTC)
        return float(ts.timestamp())

    async def get_and_update_user_velocity(
        self, user_id: str, timestamp: datetime, amount: float
    ) -> dict[str, float]:
        """Compute velocity features before recording the current transaction."""
        ts = self._to_epoch_seconds(timestamp)
        if self._redis_connected and self._redis is not None:
            try:
                return await self._get_and_update_redis(
                    user_id=user_id, ts=ts, amount=float(amount)
                )
            except Exception as exc:
                logger.warning(
                    f"Redis feature-store operation failed ({exc}); switching to in-memory fallback."
                )
                self._redis_connected = False
                self._redis = None
        return self._get_and_update_memory(user_id=user_id, ts=ts, amount=float(amount))

    async def _get_and_update_redis(
        self, user_id: str, ts: float, amount: float
    ) -> dict[str, float]:
        assert self._redis is not None
        zset_key = f"user:{user_id}:tx_ts"
        stats_key = f"user:{user_id}:stats"

        pipe = self._redis.pipeline(transaction=True)
        pipe.zcount(zset_key, ts - 3600, f"({ts}")
        pipe.zcount(zset_key, ts - 86400, f"({ts}")
        pipe.hgetall(stats_key)
        results = await pipe.execute()
        tx_count_1h = float(results[0] or 0)
        tx_count_24h = float(results[1] or 0)
        stats = results[2] or {}

        tx_count_total = float(stats.get("tx_count_total", 0.0) or 0.0)
        amount_sum_total = float(stats.get("amount_sum_total", 0.0) or 0.0)
        last_tx_ts_raw = stats.get("last_tx_ts")

        if last_tx_ts_raw is None:
            seconds_since_last_tx = 86400.0
        else:
            seconds_since_last_tx = max(0.0, ts - float(last_tx_ts_raw))

        if tx_count_total > 0:
            avg_amount = amount_sum_total / tx_count_total
            amount_to_user_avg_ratio = float(amount / avg_amount) if avg_amount > 0 else 1.0
        else:
            amount_to_user_avg_ratio = 1.0

        # Record current transaction after computing backward-looking features.
        member = f"{ts:.6f}:{amount:.6f}:{uuid.uuid4().hex}"
        new_total_count = tx_count_total + 1.0
        new_total_sum = amount_sum_total + amount

        pipe = self._redis.pipeline(transaction=True)
        pipe.zadd(zset_key, {member: ts})
        pipe.hset(
            stats_key,
            mapping={
                "tx_count_total": new_total_count,
                "amount_sum_total": new_total_sum,
                "last_tx_ts": ts,
            },
        )
        pipe.expire(zset_key, self.ttl_seconds)
        pipe.expire(stats_key, self.ttl_seconds)
        await pipe.execute()

        return {
            "tx_count_1h": float(tx_count_1h),
            "tx_count_24h": float(tx_count_24h),
            "seconds_since_last_tx": float(seconds_since_last_tx),
            "amount_to_user_avg_ratio": float(amount_to_user_avg_ratio),
        }

    def _get_and_update_memory(self, user_id: str, ts: float, amount: float) -> dict[str, float]:
        state = self._memory.setdefault(
            user_id,
            {"events": [], "tx_count_total": 0.0, "amount_sum_total": 0.0, "last_tx_ts": None},
        )
        events: list[tuple[float, float]] = state["events"]

        tx_count_1h = float(sum(1 for event_ts, _ in events if (ts - 3600) <= event_ts < ts))
        tx_count_24h = float(sum(1 for event_ts, _ in events if (ts - 86400) <= event_ts < ts))

        last_tx_ts = state["last_tx_ts"]
        if last_tx_ts is None:
            seconds_since_last_tx = 86400.0
        else:
            seconds_since_last_tx = max(0.0, ts - float(last_tx_ts))

        tx_count_total = float(state["tx_count_total"])
        amount_sum_total = float(state["amount_sum_total"])
        if tx_count_total > 0:
            avg_amount = amount_sum_total / tx_count_total
            amount_to_user_avg_ratio = float(amount / avg_amount) if avg_amount > 0 else 1.0
        else:
            amount_to_user_avg_ratio = 1.0

        # Record current transaction after computing backward-looking features.
        events.append((ts, amount))
        # Prune events older than 24h to bound memory.
        cutoff = ts - 86400
        state["events"] = [(event_ts, amt) for event_ts, amt in events if event_ts >= cutoff]
        state["tx_count_total"] = tx_count_total + 1.0
        state["amount_sum_total"] = amount_sum_total + amount
        state["last_tx_ts"] = ts

        return {
            "tx_count_1h": float(tx_count_1h),
            "tx_count_24h": float(tx_count_24h),
            "seconds_since_last_tx": float(seconds_since_last_tx),
            "amount_to_user_avg_ratio": float(amount_to_user_avg_ratio),
        }
