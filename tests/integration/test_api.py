from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import numpy as np
from fastapi.testclient import TestClient

# Ensure local fallback behavior is deterministic in tests.
os.environ.setdefault("REDIS_HOST", "127.0.0.1")
os.environ.setdefault("REDIS_PORT", "6399")  # unlikely to be used; app falls back if unavailable

from src.api.main import app  # noqa: E402


def _payload(*, txn_id: str, user_id: str, amount: float, ts: datetime) -> dict:
    return {
        "transaction_id": txn_id,
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "amount": amount,
        "merchant_category": "crypto_exchange",
        "card_type": "virtual",
        "device_trust_score": 0.12,
        "ip_country_match": 0,
        "distance_from_home_km": 420.0,
    }


def test_health_and_prediction_and_velocity_and_validation() -> None:
    with TestClient(app) as client:
        # Health
        health = client.get("/health")
        assert health.status_code == 200
        health_body = health.json()
        assert health_body["status"] in {"ok", "degraded"}
        assert health_body["model_loaded"] is True
        assert "redis_connected" in health_body
        assert isinstance(health_body["model_name"], str)

        # High-risk prediction
        base_ts = datetime(2025, 1, 15, 2, 30, tzinfo=UTC)
        resp1 = client.post(
            "/api/v1/predict",
            json=_payload(txn_id="TXN_TEST_001", user_id="USR_TEST_001", amount=9500.0, ts=base_ts),
        )
        assert resp1.status_code == 200
        body1 = resp1.json()
        assert 0.0 <= body1["fraud_probability"] <= 1.0
        assert isinstance(body1["is_fraud"], bool)
        assert body1["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert body1["latency_ms"] > 0
        assert len(body1["top_risk_reasons"]) == 3
        for reason in body1["top_risk_reasons"]:
            assert {"feature", "impact_score", "reason"}.issubset(reason.keys())
            assert isinstance(reason["feature"], str)
            assert isinstance(reason["reason"], str)
            assert np.isfinite(float(reason["impact_score"]))

        # Velocity accumulation for same user: second tx is 10 minutes later.
        resp2 = client.post(
            "/api/v1/predict",
            json=_payload(
                txn_id="TXN_TEST_002",
                user_id="USR_TEST_001",
                amount=120.0,
                ts=base_ts + timedelta(minutes=10),
            ),
        )
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body1["velocity_context"]["tx_count_1h"] == 0.0
        assert body2["velocity_context"]["tx_count_1h"] == 1.0
        assert body2["velocity_context"]["tx_count_24h"] >= 1.0
        assert body2["velocity_context"]["seconds_since_last_tx"] == 600.0
        assert body2["velocity_context"]["amount_to_user_avg_ratio"] > 0

        # Pydantic validation rejection (amount <= 0)
        bad = _payload(txn_id="TXN_BAD_001", user_id="USR_TEST_001", amount=0.0, ts=base_ts)
        resp_bad = client.post("/api/v1/predict", json=bad)
        assert resp_bad.status_code == 422
