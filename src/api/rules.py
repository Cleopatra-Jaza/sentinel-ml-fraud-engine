from __future__ import annotations

from typing import Any

from src.api.schemas import RiskFactor, TransactionRequest


class RuleEngine:
    """Deterministic pre-ML business rules for fast, explainable decisions."""

    @staticmethod
    def evaluate(
        request: TransactionRequest, hard_block_amount: float = 15000.0
    ) -> dict[str, Any] | None:
        """Return a rule decision dict, or None to continue to ML inference."""
        # Hard block: high-value transaction from mismatched country on low-trust device.
        if (
            request.amount > hard_block_amount
            and request.ip_country_match == 0
            and request.device_trust_score < 0.15
        ):
            return {
                "fraud_probability": 0.99,
                "is_fraud": True,
                "risk_level": "CRITICAL",
                "threshold_used": 0.0,
                "decision_source": "RULE_HARD_BLOCK",
                "top_risk_reasons": [
                    RiskFactor(
                        feature="amount",
                        impact_score=1.0,
                        reason=(
                            f"Hard rule: amount ${request.amount:,.2f} exceeds "
                            f"{hard_block_amount:,.2f} with "
                            "country mismatch and low device trust."
                        ),
                    ),
                    RiskFactor(
                        feature="ip_country_match",
                        impact_score=0.9,
                        reason="Hard rule: IP country mismatch on high-risk transaction.",
                    ),
                    RiskFactor(
                        feature="device_trust_score",
                        impact_score=0.9,
                        reason=(
                            f"Hard rule: device trust score {request.device_trust_score:.2f} "
                            "is below 0.15."
                        ),
                    ),
                ],
            }

        # Fast pass: low-value trusted grocery purchase.
        if (
            request.merchant_category == "grocery"
            and request.amount < 25
            and request.device_trust_score > 0.90
            and request.ip_country_match == 1
        ):
            return {
                "fraud_probability": 0.01,
                "is_fraud": False,
                "risk_level": "LOW",
                "threshold_used": 1.0,
                "decision_source": "RULE_FAST_PASS",
                "top_risk_reasons": [
                    RiskFactor(
                        feature="merchant_category",
                        impact_score=-0.5,
                        reason="Fast-pass rule: trusted low-value grocery transaction.",
                    ),
                    RiskFactor(
                        feature="device_trust_score",
                        impact_score=-0.3,
                        reason=(
                            "Fast-pass rule: high device trust score "
                            f"({request.device_trust_score:.2f})."
                        ),
                    ),
                    RiskFactor(
                        feature="ip_country_match",
                        impact_score=-0.2,
                        reason="Fast-pass rule: IP country matched.",
                    ),
                ],
            }

        return None
