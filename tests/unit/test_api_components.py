from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import numpy as np
from fastapi.testclient import TestClient

from src.api.feature_store import OnlineFeatureStore
from src.api.main import app
from src.api.predictor import FraudPredictor
from src.api.schemas import TransactionRequest
from src.utils.config import RedisConfig


def test_online_feature_store_memory_fallback_and_connect() -> None:
    store = OnlineFeatureStore(RedisConfig(host="127.0.0.1", port=6399, db=0, ttl_seconds=60))
    # connect() should gracefully fall back when Redis is unavailable.
    asyncio.run(store.connect())
    assert store.redis_connected is False

    ts = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    first = asyncio.run(store.get_and_update_user_velocity("USR_MEM_1", ts, 100.0))
    second = asyncio.run(
        store.get_and_update_user_velocity("USR_MEM_1", ts.replace(minute=10), 200.0)
    )

    assert first["tx_count_1h"] == 0.0
    assert first["tx_count_24h"] == 0.0
    assert first["seconds_since_last_tx"] == 86400.0
    assert first["amount_to_user_avg_ratio"] == 1.0

    assert second["tx_count_1h"] == 1.0
    assert second["tx_count_24h"] == 1.0
    assert second["seconds_since_last_tx"] == 600.0
    assert second["amount_to_user_avg_ratio"] == 2.0
    asyncio.run(store.close())


def test_predictor_load_predict_and_helpers() -> None:
    predictor = FraudPredictor("artifacts")
    predictor.load()
    assert predictor.is_loaded is True

    req = TransactionRequest(
        transaction_id="TXN_UNIT",
        user_id="USR_UNIT",
        timestamp=datetime(2025, 1, 1, 2, 0, tzinfo=UTC),
        amount=9500.0,
        merchant_category="crypto_exchange",
        card_type="virtual",
        device_trust_score=0.1,
        ip_country_match=0,
        distance_from_home_km=500.0,
    )
    velocity = {
        "tx_count_1h": 3.0,
        "tx_count_24h": 10.0,
        "seconds_since_last_tx": 30.0,
        "amount_to_user_avg_ratio": 8.5,
    }
    result = predictor.predict(req, velocity)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert isinstance(result["is_fraud"], bool)
    assert isinstance(result["top_risk_reasons"], list)
    assert len(result["top_risk_reasons"]) == 3

    # Static/helper branches
    assert FraudPredictor._risk_level(0.1) == "LOW"
    assert FraudPredictor._risk_level(0.4) == "MEDIUM"
    assert FraudPredictor._risk_level(0.7) == "HIGH"
    assert FraudPredictor._risk_level(0.9) == "CRITICAL"
    assert FraudPredictor._extract_positive_probability(np.array([[0.2, 0.8]])) == 0.8
    assert FraudPredictor._extract_positive_probability(np.array([0.7])) == 0.7
    assert FraudPredictor._extract_positive_probability([{"0": 0.3, "1": 0.6}]) == 0.6


def test_demo_ui_route() -> None:
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Sentinel Fraud Detection Sandbox" in resp.text
