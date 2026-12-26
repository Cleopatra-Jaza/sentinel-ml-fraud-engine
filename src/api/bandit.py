from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any

from prometheus_client import Counter

BANDIT_EXPLORATION_DECISIONS_TOTAL = Counter(
    "bandit_exploration_decisions_total",
    "Total bandit exploration pass-through decisions by tenant",
    ["tenant_id"],
)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class ExplorationConfig:
    rate: float = 0.02
    min_probability: float = 0.35
    max_probability: float = 0.75

    @classmethod
    def from_env(cls) -> ExplorationConfig:
        rate = min(1.0, max(0.0, _env_float("EXPLORATION_RATE", 0.02)))
        min_p = min(1.0, max(0.0, _env_float("EXPLORATION_MIN_PROBABILITY", 0.35)))
        max_p = min(1.0, max(0.0, _env_float("EXPLORATION_MAX_PROBABILITY", 0.75)))
        if min_p > max_p:
            min_p, max_p = max_p, min_p
        return cls(rate=rate, min_probability=min_p, max_probability=max_p)


class ExplorationPolicy:
    """Deterministic traffic-sampling policy for censored-label exploration.

    Only borderline MEDIUM/HIGH traffic is eligible (never CRITICAL hard-blocks).
    When triggered, the request is marked as exploration traffic and allowed to
    pass through so downstream chargeback labels can be observed.
    """

    def __init__(self, config: ExplorationConfig | None = None) -> None:
        self.config = config or ExplorationConfig.from_env()

    @staticmethod
    def _deterministic_bucket(tenant_id: str, transaction_id: str, user_id: str) -> float:
        key = f"{tenant_id}|{transaction_id}|{user_id}".encode()
        digest = hashlib.sha256(key).hexdigest()
        # Use first 8 hex chars for stable [0,1) bucket.
        return int(digest[:8], 16) / 0x100000000

    def is_eligible(
        self,
        *,
        fraud_probability: float,
        risk_level: str,
        decision_source: str,
    ) -> bool:
        if str(decision_source).upper() == "RULE_HARD_BLOCK":
            return False
        if str(risk_level).upper() == "CRITICAL":
            return False
        p = float(fraud_probability)
        return self.config.min_probability <= p < self.config.max_probability

    def should_explore(self, *, tenant_id: str, transaction_id: str, user_id: str) -> bool:
        if self.config.rate <= 0.0:
            return False
        if self.config.rate >= 1.0:
            return True
        bucket = self._deterministic_bucket(tenant_id, transaction_id, user_id)
        return bucket < self.config.rate

    def maybe_apply(
        self,
        *,
        tenant_id: str,
        transaction_id: str,
        user_id: str,
        result: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Return (possibly modified result, explored)."""
        fraud_probability = float(result.get("fraud_probability", 0.0))
        risk_level = str(result.get("risk_level", "LOW"))
        decision_source = str(result.get("decision_source", "ML_ONNX"))

        if not self.is_eligible(
            fraud_probability=fraud_probability,
            risk_level=risk_level,
            decision_source=decision_source,
        ):
            return result, False

        if not self.should_explore(
            tenant_id=tenant_id,
            transaction_id=transaction_id,
            user_id=user_id,
        ):
            return result, False

        updated = dict(result)
        updated["is_fraud"] = False
        updated["is_exploration_traffic"] = True
        updated["exploration_mode"] = "BANDIT_PASS_THROUGH"
        updated["original_decision_source"] = decision_source
        updated["original_is_fraud"] = bool(result.get("is_fraud", False))
        updated["original_risk_level"] = risk_level
        updated["decision_source"] = f"{decision_source}_EXPLORE_PASS_THROUGH"
        BANDIT_EXPLORATION_DECISIONS_TOTAL.labels(tenant_id=tenant_id).inc()
        return updated, True
