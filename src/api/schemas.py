from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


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
