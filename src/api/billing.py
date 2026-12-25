from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
from prometheus_client import Counter

from src.api.database import get_tenant_usage_record, upsert_tenant_usage
from src.api.schemas import PredictionResponse
from src.api.tenants import TenantConfig

TENANT_API_REQUESTS_TOTAL = Counter(
    "tenant_api_requests_total",
    "Total API requests per tenant and plan",
    ["tenant_id", "plan"],
)

PLAN_CONFIG: dict[str, dict[str, float | int]] = {
    "starter": {"included_quota": 10000, "overage_per_request_usd": 0.002},
    "pro": {"included_quota": 250000, "overage_per_request_usd": 0.001},
    "growth": {"included_quota": 100000, "overage_per_request_usd": 0.001},
    "enterprise": {"included_quota": 1000000, "overage_per_request_usd": 0.0005},
}
DEFAULT_PLAN = {"included_quota": 10000, "overage_per_request_usd": 0.002}


class BillingMeter:
    """Tracks monthly API usage per tenant and persists to JSON + SQL DB."""

    def __init__(
        self,
        path: str | Path = "data/processed/tenant_usage.json",
        session_factory: Any | None = None,
    ) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.session_factory = session_factory

    @staticmethod
    def _billing_period(now: datetime | None = None) -> str:
        now = now or datetime.now(UTC)
        return now.strftime("%Y-%m")

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"periods": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("periods"), dict):
                return data
        except Exception as exc:
            logger.warning(f"Failed to read billing usage file ({exc}); resetting.")
        return {"periods": {}}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.path)

    def _empty_usage(self, tenant: TenantConfig, period: str) -> dict[str, Any]:
        plan_cfg = PLAN_CONFIG.get(tenant.plan, DEFAULT_PLAN)
        return {
            "tenant_id": tenant.tenant_id,
            "plan": tenant.plan,
            "billing_period": period,
            "total_requests": 0,
            "rule_fast_passes": 0,
            "ml_inferences": 0,
            "fraud_blocked_count": 0,
            "included_quota": int(plan_cfg["included_quota"]),
            "overage_units": 0,
            "estimated_bill_usd": 0.0,
        }

    def _recompute_bill(self, usage: dict[str, Any]) -> dict[str, Any]:
        plan = str(usage.get("plan", "starter"))
        plan_cfg = PLAN_CONFIG.get(plan, DEFAULT_PLAN)
        included = int(usage.get("included_quota", plan_cfg["included_quota"]))
        total = int(usage.get("total_requests", 0))
        overage = max(0, total - included)
        usage["included_quota"] = included
        usage["overage_units"] = overage
        usage["estimated_bill_usd"] = round(
            overage * float(plan_cfg["overage_per_request_usd"]), 6
        )
        return usage

    def record_prediction(
        self, tenant: TenantConfig, response: PredictionResponse, now: datetime | None = None
    ) -> dict[str, Any]:
        period = self._billing_period(now)
        TENANT_API_REQUESTS_TOTAL.labels(tenant_id=tenant.tenant_id, plan=tenant.plan).inc()
        with self._lock:
            data = self._load()
            periods = data.setdefault("periods", {})
            period_bucket = periods.setdefault(period, {})
            usage = period_bucket.get(tenant.tenant_id) or self._empty_usage(tenant, period)
            # keep plan/quota in sync with current tenant config
            usage["plan"] = tenant.plan
            usage["billing_period"] = period
            plan_cfg = PLAN_CONFIG.get(tenant.plan, DEFAULT_PLAN)
            usage["included_quota"] = int(plan_cfg["included_quota"])

            usage["total_requests"] = int(usage.get("total_requests", 0)) + 1
            decision_source = str(response.decision_source)
            if decision_source.startswith("RULE_"):
                usage["rule_fast_passes"] = int(usage.get("rule_fast_passes", 0)) + 1
            else:
                usage["ml_inferences"] = int(usage.get("ml_inferences", 0)) + 1
            if response.is_fraud:
                usage["fraud_blocked_count"] = int(usage.get("fraud_blocked_count", 0)) + 1

            usage = self._recompute_bill(usage)
            period_bucket[tenant.tenant_id] = usage
            self._save(data)
            if self.session_factory is not None:
                try:
                    upsert_tenant_usage(
                        self.session_factory,
                        tenant_id=tenant.tenant_id,
                        billing_period=period,
                        total_requests=int(usage.get("total_requests", 0)),
                        rule_fast_passes=int(usage.get("rule_fast_passes", 0)),
                        ml_inferences=int(usage.get("ml_inferences", 0)),
                        fraud_blocked_count=int(usage.get("fraud_blocked_count", 0)),
                    )
                except Exception as exc:
                    logger.warning(f"Failed to persist tenant usage to DB: {exc}")
            return dict(usage)

    def get_usage(self, tenant: TenantConfig, now: datetime | None = None) -> dict[str, Any]:
        period = self._billing_period(now)
        with self._lock:
            data = self._load()
            usage = (
                data.get("periods", {}).get(period, {}).get(tenant.tenant_id)
                or self._empty_usage(tenant, period)
            )
            usage = self._recompute_bill(dict(usage))
            # ensure identity fields reflect current tenant
            usage["tenant_id"] = tenant.tenant_id
            usage["plan"] = tenant.plan
            usage["billing_period"] = period
            plan_cfg = PLAN_CONFIG.get(tenant.plan, DEFAULT_PLAN)
            usage["included_quota"] = int(plan_cfg["included_quota"])

            # Prefer DB counters when available (source of truth for metering).
            if self.session_factory is not None:
                try:
                    db_usage = get_tenant_usage_record(
                        self.session_factory, tenant.tenant_id, period
                    )
                    if db_usage is not None:
                        usage["total_requests"] = int(db_usage.get("total_requests", 0))
                        usage["rule_fast_passes"] = int(db_usage.get("rule_fast_passes", 0))
                        usage["ml_inferences"] = int(db_usage.get("ml_inferences", 0))
                        usage["fraud_blocked_count"] = int(
                            db_usage.get("fraud_blocked_count", 0)
                        )
                except Exception as exc:
                    logger.warning(f"Failed to read tenant usage from DB: {exc}")
            usage = self._recompute_bill(usage)
            return usage
