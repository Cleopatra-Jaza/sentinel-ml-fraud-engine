from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("REDIS_HOST", "127.0.0.1")
os.environ.setdefault("REDIS_PORT", "6399")
os.environ.setdefault("SENTINEL_API_KEY", "dev-secret-key")

from src.api.main import app  # noqa: E402
from src.api.tenants import TenantConfig, TenantRegistry  # noqa: E402

DEFAULT_HEADERS = {"X-API-Key": "dev-secret-key"}
STARTER_HEADERS = {"X-API-Key": "demo-starter-key"}


@pytest.fixture(autouse=True)
def _isolate_tenant_registry(monkeypatch, tmp_path) -> None:
    """Prevent plan-upgrade/config-file side effects from leaking across tests."""
    cfg = tmp_path / "tenants.json"
    cfg.write_text(
        json.dumps(
            {
                "dev-secret-key": {
                    "tenant_id": "tenant_default",
                    "plan": "enterprise",
                    "rate_limit_per_min": 1000,
                    "custom_threshold": None,
                    "hard_block_amount": 15000.0,
                    "webhook_url": None,
                },
                "demo-starter-key": {
                    "tenant_id": "tenant_starter",
                    "plan": "starter",
                    "rate_limit_per_min": 60,
                    "custom_threshold": 0.65,
                    "hard_block_amount": 5000.0,
                    "webhook_url": None,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "src.api.main.TenantRegistry",
        lambda config_path="configs/tenants.json": TenantRegistry(cfg),
    )


def _tx_payload(*, txn_id: str, user_id: str, amount: float, ts: datetime) -> dict:
    return {
        "transaction_id": txn_id,
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "amount": amount,
        "merchant_category": "electronics",
        "card_type": "credit",
        "device_trust_score": 0.8,
        "ip_country_match": 1,
        "distance_from_home_km": 10.0,
    }


def test_multi_tenant_isolation_velocity_and_auth() -> None:
    with TestClient(app) as client:
        base = datetime(2025, 3, 1, 12, 0, tzinfo=UTC)
        # Same user_id across two tenants should not share velocity.
        p1 = _tx_payload(txn_id="TXN_TA_1", user_id="USR_SHARED", amount=100.0, ts=base)
        p2 = _tx_payload(
            txn_id="TXN_TA_2", user_id="USR_SHARED", amount=120.0, ts=base + timedelta(minutes=5)
        )
        r1 = client.post("/api/v1/predict", headers=DEFAULT_HEADERS, json=p1)
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["velocity_context"]["tx_count_1h"] == 0.0

        r2 = client.post("/api/v1/predict", headers=STARTER_HEADERS, json=p2)
        assert r2.status_code == 200
        b2 = r2.json()
        # Isolated tenant: should NOT see default tenant's prior transaction.
        assert b2["velocity_context"]["tx_count_1h"] == 0.0
        assert b2["velocity_context"]["seconds_since_last_tx"] == 86400.0

        # Unknown key rejected
        bad = client.post("/api/v1/predict", headers={"X-API-Key": "nope"}, json=p1)
        assert bad.status_code == 401


def test_per_tenant_rate_limiting_429(monkeypatch) -> None:
    with TestClient(app) as client:
        # Force a tiny rate limit for starter tenant.
        original_resolve = client.app.state.tenant_registry.resolve

        def limited_resolve(api_key):
            tenant = original_resolve(api_key)
            if tenant and tenant.tenant_id == "tenant_starter":
                return TenantConfig(
                    tenant_id=tenant.tenant_id,
                    plan=tenant.plan,
                    rate_limit_per_min=2,
                    custom_threshold=tenant.custom_threshold,
                    hard_block_amount=tenant.hard_block_amount,
                    webhook_url=tenant.webhook_url,
                )
            return tenant

        monkeypatch.setattr(client.app.state.tenant_registry, "resolve", limited_resolve)
        base = datetime(2025, 3, 2, 12, 0, tzinfo=UTC)
        for i in range(2):
            resp = client.post(
                "/api/v1/predict",
                headers=STARTER_HEADERS,
                json=_tx_payload(
                    txn_id=f"TXN_RL_{i}", user_id=f"USR_RL_{i}", amount=50.0, ts=base
                ),
            )
            assert resp.status_code == 200

        blocked = client.post(
            "/api/v1/predict",
            headers=STARTER_HEADERS,
            json=_tx_payload(txn_id="TXN_RL_3", user_id="USR_RL_3", amount=50.0, ts=base),
        )
        assert blocked.status_code == 429
        assert "Rate limit exceeded" in blocked.json()["detail"]


def test_billing_usage_metering_endpoint(monkeypatch, tmp_path) -> None:
    from src.api.billing import BillingMeter

    usage_file = tmp_path / "tenant_usage.json"
    with TestClient(app) as client:
        client.app.state.billing_meter = BillingMeter(usage_file)

        # before usage
        r0 = client.get("/api/v1/billing/usage", headers=DEFAULT_HEADERS)
        assert r0.status_code == 200
        b0 = r0.json()
        assert b0["tenant_id"] == "tenant_default"
        assert b0["plan"] == "enterprise"
        assert b0["billing_period"]
        assert b0["total_requests"] == 0
        assert b0["included_quota"] == 1000000

        # make one prediction (should meter usage)
        base = datetime(2025, 3, 3, 10, 0, tzinfo=UTC)
        pred = client.post(
            "/api/v1/predict",
            headers=DEFAULT_HEADERS,
            json=_tx_payload(txn_id="TXN_BILL_1", user_id="USR_BILL", amount=40.0, ts=base),
        )
        assert pred.status_code == 200

        r1 = client.get("/api/v1/billing/usage", headers=DEFAULT_HEADERS)
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["tenant_id"] == "tenant_default"
        assert b1["total_requests"] >= 1
        assert b1["ml_inferences"] + b1["rule_fast_passes"] == b1["total_requests"]
        assert b1["estimated_bill_usd"] >= 0.0
        assert "fraud_blocked_count" in b1

        # auth required
        unauth = client.get("/api/v1/billing/usage")
        assert unauth.status_code == 401

        # file persisted
        assert usage_file.exists()
        data = json.loads(usage_file.read_text(encoding="utf-8"))
        assert "periods" in data


def test_gateway_webhook_scoring_and_metrics() -> None:
    with TestClient(app) as client:
        payload = {
            "provider": "stripe",
            "event_id": "evt_test_123",
            "customer_id": "cus_123",
            "amount": 49.99,
            "currency": "USD",
            "payment_method": "card",
            "billing_country": "US",
            "ip_country": "US",
            "device_score": 0.95,
            "timestamp": "2025-03-03T12:00:00Z",
        }
        resp = client.post("/api/v1/webhooks/gateway", headers=DEFAULT_HEADERS, json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "stripe"
        assert body["event_id"] == "evt_test_123"
        assert body["decision"] in {"APPROVE", "REVIEW", "DECLINE"}
        assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["mapped_transaction"]["user_id"] == "stripe:cus_123"
        assert body["mapped_transaction"]["merchant_category"] == "electronics"
        assert body["prediction"]["transaction_id"].startswith("GW_STRIPE_")
        assert "top_risk_reasons" in body["prediction"]

        # high-risk gateway event
        risky = {
            "provider": "payhere",
            "event_id": "evt_risk_1",
            "customer_id": "cus_risk",
            "amount": 9800.0,
            "currency": "USD",
            "payment_method": "crypto",
            "billing_country": "US",
            "ip_country": "RU",
            "device_score": 0.05,
            "timestamp": "2025-03-03T02:00:00Z",
        }
        r2 = client.post("/api/v1/webhooks/gateway", headers=DEFAULT_HEADERS, json=risky)
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["mapped_transaction"]["merchant_category"] == "crypto_exchange"
        assert b2["mapped_transaction"]["ip_country_match"] == 0
        assert b2["decision"] in {"REVIEW", "DECLINE"}

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "gateway_webhook_events_total" in metrics.text
        assert "tenant_api_requests_total" in metrics.text


def test_signed_critical_webhook_alert(monkeypatch) -> None:
    captured = {}

    class FakeResponse:
        def read(self):
            return b"ok"
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(req, timeout=2):  # noqa: ARG001
        captured["url"] = req.full_url
        captured["body"] = req.data
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        return FakeResponse()

    monkeypatch.setattr("src.api.main.urlrequest.urlopen", fake_urlopen)
    monkeypatch.setenv("SENTINEL_WEBHOOK_SECRET", "test-webhook-secret")

    with TestClient(app) as client:
        original_resolve = client.app.state.tenant_registry.resolve

        def webhook_resolve(api_key):
            tenant = original_resolve(api_key)
            if tenant and tenant.tenant_id == "tenant_default":
                return TenantConfig(
                    tenant_id=tenant.tenant_id,
                    plan=tenant.plan,
                    rate_limit_per_min=tenant.rate_limit_per_min,
                    custom_threshold=tenant.custom_threshold,
                    hard_block_amount=tenant.hard_block_amount,
                    webhook_url="https://example.test/hooks/fraud",
                )
            return tenant

        monkeypatch.setattr(client.app.state.tenant_registry, "resolve", webhook_resolve)

        # Force a deterministic CRITICAL prediction.
        def fake_predict(*args, **kwargs):  # noqa: ARG001
            return {
                "fraud_probability": 0.99,
                "is_fraud": True,
                "risk_level": "CRITICAL",
                "threshold_used": 0.5,
                "top_risk_reasons": [],
                "decision_source": "ML_ONNX",
            }

        monkeypatch.setattr(client.app.state.predictor, "predict", fake_predict)

        base = datetime(2025, 3, 4, 12, 0, tzinfo=UTC)
        payload = _tx_payload(txn_id="TXN_WEBHOOK_1", user_id="USR_WH", amount=999.0, ts=base)
        resp = client.post("/api/v1/predict", headers=DEFAULT_HEADERS, json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["risk_level"] == "CRITICAL"

        # Background executor is non-blocking; wait briefly for dispatch.
        deadline = datetime.now(UTC) + timedelta(seconds=2)
        while "body" not in captured and datetime.now(UTC) < deadline:
            pass

        assert captured["url"] == "https://example.test/hooks/fraud"
        sent_body = captured["body"]
        sig_header = captured["headers"].get("x-sentinel-signature", "")
        assert sig_header.startswith("sha256=")
        expected = hmac.new(
            b"test-webhook-secret", sent_body, hashlib.sha256
        ).hexdigest()
        assert sig_header == f"sha256={expected}"
        alert = json.loads(sent_body.decode("utf-8"))
        assert alert["event"] == "fraud.alert.critical"
        assert alert["tenant_id"] == "tenant_default"
        assert alert["transaction_id"] == "TXN_WEBHOOK_1"
        assert alert["risk_level"] == "CRITICAL"
        assert "user_token" in alert
        assert "user_id" not in alert
