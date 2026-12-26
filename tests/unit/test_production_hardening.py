from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from src.api.feature_store import OnlineFeatureStore
from src.api.idempotency import IdempotencyGuard
from src.api.schemas import TransactionRequest


def _tx(**overrides):
    base = dict(
        transaction_id="TXN_IDEM_1",
        user_id="USR_1",
        timestamp=datetime(2025, 1, 1, 12, 0, tzinfo=UTC),
        amount=100.0,
        merchant_category="electronics",
        card_type="credit",
        device_trust_score=0.8,
        ip_country_match=1,
        distance_from_home_km=10.0,
    )
    base.update(overrides)
    return TransactionRequest(**base)


# ---------------------------------------------------------------------------
# Idempotency guard
# ---------------------------------------------------------------------------


def test_idempotency_guard_get_set_roundtrip():
    guard = IdempotencyGuard(ttl_seconds=86400, max_keys=100)
    key_payload = '{"transaction_id":"TXN_IDEM_1","fraud_probability":0.1}'

    import asyncio
    async def _run():
        assert await guard.get("tenant_default", "TXN_IDEM_1") is None
        await guard.set("tenant_default", "TXN_IDEM_1", key_payload)
        assert await guard.get("tenant_default", "TXN_IDEM_1") == key_payload
    asyncio.run(_run())


def test_idempotency_guard_tenant_isolation():
    guard = IdempotencyGuard(ttl_seconds=86400, max_keys=100)
    import asyncio
    async def _run():
        await guard.set("tenant_a", "TXN_X", '{"a":1}')
        await guard.set("tenant_b", "TXN_X", '{"b":2}')
        assert await guard.get("tenant_a", "TXN_X") == '{"a":1}'
        assert await guard.get("tenant_b", "TXN_X") == '{"b":2}'
    asyncio.run(_run())


def test_idempotency_guard_lru_eviction():
    guard = IdempotencyGuard(ttl_seconds=86400, max_keys=3)
    import asyncio
    async def _run():
        for i in range(5):
            await guard.set("tenant_default", f"TXN_{i}", f'{{"i":{i}}}')
        assert await guard.get("tenant_default", "TXN_0") is None
        assert await guard.get("tenant_default", "TXN_1") is None
        assert await guard.get("tenant_default", "TXN_2") == '{"i":2}'
        assert await guard.get("tenant_default", "TXN_3") == '{"i":3}'
        assert await guard.get("tenant_default", "TXN_4") == '{"i":4}'
    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Timestamp skew rejection
# ---------------------------------------------------------------------------


def test_timestamp_in_future_rejected():
    future = datetime.now(UTC) + timedelta(minutes=6)
    with pytest.raises(Exception):
        _tx(timestamp=future)


def test_timestamp_within_future_skew_accepted():
    near_now = datetime.now(UTC) + timedelta(minutes=4)
    req = _tx(timestamp=near_now)
    assert req.timestamp == near_now


# ---------------------------------------------------------------------------
# Negative recency clamping in feature store (in-memory path)
# ---------------------------------------------------------------------------


def test_negative_seconds_since_last_tx_clamped_to_zero():
    cfg = type("Cfg", (), {"host": "x", "port": 6379, "db": 0, "ttl_seconds": 86400})()
    store = OnlineFeatureStore(cfg)
    store._redis_connected = False

    ts = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    first = store._get_and_update_memory(
        tenant_id="t", user_id="u", ts=ts.timestamp(), amount=50.0
    )
    # Record a transaction in the past relative to the *next* call so the delta
    # would be positive; then force an out-of-order older timestamp.
    older = ts - timedelta(seconds=10)
    second = store._get_and_update_memory(
        tenant_id="t", user_id="u", ts=older.timestamp(), amount=25.0
    )
    assert second["seconds_since_last_tx"] == 0.0


# ---------------------------------------------------------------------------
# /health/ready endpoint
# ---------------------------------------------------------------------------


def _make_app(monkeypatch, model_loaded: bool):
    from src.api.main import app

    # Force the predictor into a known state without loading real artifacts.
    class FakePredictor:
        is_loaded = model_loaded
        model_name = "test-model"
        metadata = {}

    app.state.predictor = FakePredictor()
    app.state.db_session_factory = None
    return app


def test_health_ready_returns_503_when_model_not_loaded(monkeypatch):
    app = _make_app(monkeypatch, model_loaded=False)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/health/ready")
    assert resp.status_code == 503
    body = resp.json()["detail"]
    assert body["status"] == "not_ready"
    assert body["reason"] == "model artifacts not loaded"


def test_health_ready_returns_200_when_model_loaded(monkeypatch):
    app = _make_app(monkeypatch, model_loaded=True)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True


def test_health_ready_db_connectivity_ok(monkeypatch, tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from src.api.database import Base

    db_path = tmp_path / "ready.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    app = _make_app(monkeypatch, model_loaded=True)
    app.state.db_session_factory = session_factory
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


# ---------------------------------------------------------------------------
# Idempotency guard close
# ---------------------------------------------------------------------------


def test_idempotency_guard_close_without_redis():
    guard = IdempotencyGuard(ttl_seconds=86400, max_keys=100)
    import asyncio
    async def _run():
        await guard.set("tenant_default", "TXN_X", '{"x":1}')
        await guard.close()  # should not raise when Redis is disconnected
    asyncio.run(_run())


# ---------------------------------------------------------------------------
# JSONL rotation helper exercised via main
# ---------------------------------------------------------------------------


def test_append_jsonl_rotates_when_over_limit(tmp_path, monkeypatch):
    import src.api.main as main_mod

    monkeypatch.setattr(main_mod, "_JSONL_MAX_BYTES", 100)
    log_path = tmp_path / "inference.jsonl"
    log_path.write_text("x" * 200 + "\n", encoding="utf-8")

    main_mod._append_jsonl(log_path, {"k": "v"})
    # Original file should have been rotated away; a new small file exists.
    assert log_path.exists()
    assert log_path.stat().st_size < 100


# ---------------------------------------------------------------------------
# End-to-end idempotency via /api/v1/predict
# ---------------------------------------------------------------------------


def test_predict_idempotent_duplicate_transaction(monkeypatch):
    os.environ.setdefault("SENTINEL_API_KEY", "dev-secret-key")
    os.environ.setdefault("REDIS_PORT", "6399")
    from src.api.main import app

    API_KEY = {"X-API-Key": "dev-secret-key"}
    base_ts = datetime(2025, 3, 1, 10, 0, tzinfo=UTC)
    payload = {
        "transaction_id": "TXN_IDEM_E2E",
        "user_id": "USR_IDEM_E2E",
        "timestamp": base_ts.isoformat(),
        "amount": 123.45,
        "merchant_category": "grocery",
        "card_type": "debit",
        "device_trust_score": 0.9,
        "ip_country_match": 1,
        "distance_from_home_km": 5.0,
    }

    with TestClient(app) as client:
        r1 = client.post("/api/v1/predict", json=payload, headers=API_KEY)
        assert r1.status_code == 200, r1.text
        body1 = r1.json()

        r2 = client.post("/api/v1/predict", json=payload, headers=API_KEY)
        assert r2.status_code == 200, r2.text
        body2 = r2.json()

        # Cached response must be identical (no re-scoring, no double side-effects).
        assert body2 == body1
        assert body2["transaction_id"] == "TXN_IDEM_E2E"


def test_predict_rejects_future_timestamp(monkeypatch):
    os.environ.setdefault("SENTINEL_API_KEY", "dev-secret-key")
    os.environ.setdefault("REDIS_PORT", "6399")
    from src.api.main import app

    API_KEY = {"X-API-Key": "dev-secret-key"}
    future = (datetime.now(UTC) + timedelta(minutes=6)).isoformat()
    payload = {
        "transaction_id": "TXN_FUTURE",
        "user_id": "USR_FUTURE",
        "timestamp": future,
        "amount": 10.0,
        "merchant_category": "grocery",
        "card_type": "debit",
        "device_trust_score": 0.9,
        "ip_country_match": 1,
        "distance_from_home_km": 5.0,
    }

    with TestClient(app) as client:
        resp = client.post("/api/v1/predict", json=payload, headers=API_KEY)
        assert resp.status_code == 422, resp.text
