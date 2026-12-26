from __future__ import annotations

import contextlib
from typing import Any

from loguru import logger

try:
    import redis.asyncio as redis_async
except Exception:  # pragma: no cover - optional runtime dependency
    redis_async = None

from src.api.security import hash_pii
from src.utils.config import RedisConfig


class EntityGraphEngine:
    """Real-time entity linkage graph for fraud-ring signals.

    Tracks user<->device and user<->ip_hash relationships per tenant.
    Redis Sets are used when available; falls back to in-memory sets.
    """

    def __init__(self, config: RedisConfig) -> None:
        self.config = config
        self.ttl_seconds = int(config.ttl_seconds)
        self._redis: Any = None
        self._redis_connected = False
        self._memory: dict[str, set[str]] = {}

    async def connect(self) -> None:
        if redis_async is None:
            logger.warning("redis.asyncio unavailable; using in-memory entity graph fallback.")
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
                "Connected to Redis entity graph at "
                f"{self.config.host}:{self.config.port}/{self.config.db}"
            )
        except Exception as exc:
            self._redis = None
            self._redis_connected = False
            logger.warning(f"Redis unavailable for entity graph ({exc}); using in-memory fallback.")

    async def close(self) -> None:
        if self._redis is not None:
            with contextlib.suppress(Exception):
                await self._redis.aclose()

    @property
    def redis_connected(self) -> bool:
        return self._redis_connected

    @staticmethod
    def _normalize(value: str | None, default: str) -> str:
        text = (value or "").strip()
        return text or default

    def _keys(self, tenant_id: str, user_id: str, device_id: str, ip_hash: str) -> dict[str, str]:
        prefix = f"tenant:{tenant_id}:graph"
        return {
            "device_users": f"{prefix}:device:{device_id}:users",
            "user_devices": f"{prefix}:user:{user_id}:devices",
            "user_ips": f"{prefix}:user:{user_id}:ips",
            "ip_users": f"{prefix}:ip:{ip_hash}:users",
        }

    async def assess_transaction(
        self,
        *,
        tenant_id: str,
        user_id: str,
        device_id: str = "DEV_UNKNOWN",
        ip_address: str = "0.0.0.0",
    ) -> dict[str, Any]:
        tenant = self._normalize(tenant_id, "tenant_default")
        user = self._normalize(user_id, "USR_UNKNOWN")
        device = self._normalize(device_id, "DEV_UNKNOWN")
        ip_hash = hash_pii(self._normalize(ip_address, "0.0.0.0"))
        keys = self._keys(tenant, user, device, ip_hash)

        if self._redis_connected and self._redis is not None:
            try:
                return await self._assess_redis(
                    keys=keys, tenant=tenant, user=user, device=device, ip_hash=ip_hash
                )
            except Exception as exc:
                logger.warning(
                    f"Redis entity-graph operation failed ({exc}); switching to in-memory fallback."
                )
                self._redis_connected = False
                self._redis = None

        return self._assess_memory(
            keys=keys, tenant=tenant, user=user, device=device, ip_hash=ip_hash
        )

    async def _assess_redis(
        self,
        *,
        keys: dict[str, str],
        tenant: str,
        user: str,
        device: str,
        ip_hash: str,
    ) -> dict[str, Any]:
        assert self._redis is not None
        r = self._redis
        pipe = r.pipeline(transaction=True)
        pipe.sadd(keys["device_users"], user)
        pipe.sadd(keys["user_devices"], device)
        pipe.sadd(keys["user_ips"], ip_hash)
        pipe.sadd(keys["ip_users"], user)
        pipe.scard(keys["device_users"])
        pipe.scard(keys["user_devices"])
        pipe.scard(keys["user_ips"])
        pipe.scard(keys["ip_users"])
        pipe.expire(keys["device_users"], self.ttl_seconds)
        pipe.expire(keys["user_devices"], self.ttl_seconds)
        pipe.expire(keys["user_ips"], self.ttl_seconds)
        pipe.expire(keys["ip_users"], self.ttl_seconds)
        res = await pipe.execute()

        linked_users_on_device = int(res[4] or 0)
        linked_devices_for_user = int(res[5] or 0)
        linked_ips_for_user = int(res[6] or 0)
        linked_users_on_ip = int(res[7] or 0)
        return self._build_context(
            tenant_id=tenant,
            user_id=user,
            device_id=device,
            ip_hash=ip_hash,
            linked_users_on_device=linked_users_on_device,
            linked_devices_for_user=linked_devices_for_user,
            linked_ips_for_user=linked_ips_for_user,
            linked_users_on_ip=linked_users_on_ip,
        )

    def _assess_memory(
        self,
        *,
        keys: dict[str, str],
        tenant: str,
        user: str,
        device: str,
        ip_hash: str,
    ) -> dict[str, Any]:
        def _add(key: str, value: str) -> set[str]:
            bucket = self._memory.setdefault(key, set())
            bucket.add(value)
            return bucket

        device_users = _add(keys["device_users"], user)
        user_devices = _add(keys["user_devices"], device)
        user_ips = _add(keys["user_ips"], ip_hash)
        ip_users = _add(keys["ip_users"], user)

        return self._build_context(
            tenant_id=tenant,
            user_id=user,
            device_id=device,
            ip_hash=ip_hash,
            linked_users_on_device=len(device_users),
            linked_devices_for_user=len(user_devices),
            linked_ips_for_user=len(user_ips),
            linked_users_on_ip=len(ip_users),
        )

    @staticmethod
    def _build_context(
        *,
        tenant_id: str,
        user_id: str,
        device_id: str,
        ip_hash: str,
        linked_users_on_device: int,
        linked_devices_for_user: int,
        linked_ips_for_user: int,
        linked_users_on_ip: int,
    ) -> dict[str, Any]:
        is_fraud_ring_suspect = linked_users_on_device >= 3 or linked_devices_for_user >= 4
        return {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "device_id": device_id,
            "ip_hash": ip_hash,
            "linked_users_on_device": int(linked_users_on_device),
            "linked_devices_for_user": int(linked_devices_for_user),
            "linked_ips_for_user": int(linked_ips_for_user),
            "linked_users_on_ip": int(linked_users_on_ip),
            "is_fraud_ring_suspect": bool(is_fraud_ring_suspect),
        }
