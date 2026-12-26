from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

_MAX_FUTURE_SKEW_SECONDS = 300  # 5 minutes


class TransactionRequest(BaseModel):
    transaction_id: str
    user_id: str
    timestamp: datetime
    amount: float = Field(gt=0, le=1_000_000)
    merchant_category: Literal[
        "grocery",
        "electronics",
        "travel",
        "dining",
        "crypto_exchange",
        "luxury",
        "utilities",
    ]
    card_type: Literal["debit", "credit", "virtual"]
    device_trust_score: float = Field(ge=0.0, le=1.0)
    ip_country_match: int = Field(ge=0, le=1)
    distance_from_home_km: float = Field(ge=0.0)
    device_id: str = "DEV_UNKNOWN"
    ip_address: str = "0.0.0.0"

    @field_validator("timestamp")
    @classmethod
    def _reject_future_skew(cls, value: datetime) -> datetime:
        now = datetime.now(UTC)
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        if value > now + timedelta(seconds=_MAX_FUTURE_SKEW_SECONDS):
            raise ValueError(
                "timestamp is more than 5 minutes in the future; clock skew detected"
            )
        return value


class RiskFactor(BaseModel):
    feature: str
    impact_score: float
    reason: str


class PredictionResponse(BaseModel):
    transaction_id: str
    user_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    threshold_used: float
    latency_ms: float
    top_risk_reasons: list[RiskFactor]
    velocity_context: dict[str, float]
    decision_source: str = "ML_ONNX"
    graph_context: dict[str, Any] = Field(default_factory=dict)
    is_exploration_traffic: bool = False


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    redis_connected: bool
    model_name: str


class BatchPredictionRequest(BaseModel):
    transactions: list[TransactionRequest] = Field(min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_processing_time_ms: float
    summary: dict[str, int]


class FeedbackRequest(BaseModel):
    transaction_id: str
    actual_is_fraud: bool
    analyst_id: str
    notes: str | None = None


class FeedbackResponse(BaseModel):
    status: str
    transaction_id: str
    actual_is_fraud: bool
    analyst_id: str
    recorded_at_utc: datetime


class BillingUsageResponse(BaseModel):
    tenant_id: str
    plan: str
    billing_period: str
    total_requests: int
    rule_fast_passes: int
    ml_inferences: int
    fraud_blocked_count: int
    included_quota: int
    overage_units: int
    estimated_bill_usd: float


class GatewayWebhookRequest(BaseModel):
    provider: Literal["stripe", "shopify", "payhere", "generic"]
    event_id: str
    customer_id: str
    amount: float = Field(gt=0, le=1_000_000)
    currency: str = "USD"
    payment_method: str = "card"
    billing_country: str = "US"
    ip_country: str = "US"
    device_score: float = Field(default=0.5, ge=0.0, le=1.0)
    timestamp: datetime | None = None


class GatewayWebhookResponse(BaseModel):
    provider: str
    event_id: str
    customer_id: str
    decision: Literal["APPROVE", "REVIEW", "DECLINE"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    fraud_probability: float
    transaction_id: str
    mapped_transaction: TransactionRequest
    prediction: PredictionResponse


class BillingCheckoutRequest(BaseModel):
    provider: Literal["stripe", "payhere"]
    target_plan: Literal["pro", "enterprise"]


class BillingCheckoutResponse(BaseModel):
    provider: Literal["stripe", "payhere"]
    target_plan: Literal["pro", "enterprise"]
    tenant_id: str
    checkout_url: str
    session_id: str
    amount_usd: float
    currency: str = "USD"
    status: str = "pending"
    signature: str
    payhere_md5_hash: str | None = None
    payhere_sha256_hash: str | None = None
    stripe_session_metadata: dict[str, str] | None = None


class BillingPaymentWebhookRequest(BaseModel):
    provider: Literal["stripe", "payhere"]
    session_id: str
    tenant_id: str
    target_plan: Literal["pro", "enterprise"]
    amount_usd: float
    currency: str = "USD"
    status: Literal["paid", "success", "failed", "canceled", "pending"] = "paid"
    signature: str | None = None
    payhere_md5sig: str | None = None
    stripe_signature: str | None = None


class BillingPaymentWebhookResponse(BaseModel):
    ok: bool
    provider: str
    tenant_id: str
    target_plan: str
    plan_updated: bool
    rate_limit_per_min: int | None = None
    message: str
