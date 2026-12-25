from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("REDIS_HOST", "127.0.0.1")
os.environ.setdefault("REDIS_PORT", "6399")

from src.api.main import app  # noqa: E402
from src.api.tenants import TenantRegistry  # noqa: E402

DEFAULT_HEADERS = {"X-API-Key": "dev-secret-key"}


@pytest.fixture(autouse=True)
def _isolate_registry(monkeypatch, tmp_path):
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
    return cfg


def test_checkout_creates_signed_stripe_session() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/billing/checkout",
            headers=DEFAULT_HEADERS,
            json={"provider": "stripe", "target_plan": "pro"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "stripe"
        assert body["target_plan"] == "pro"
        assert body["tenant_id"] == "tenant_default"
        assert body["amount_usd"] == 499.0
        assert body["currency"] == "USD"
        assert body["session_id"].startswith("chk_stripe_")
        assert body["checkout_url"].endswith(body["session_id"])
        assert len(body["signature"]) == 64
        assert body["stripe_session_metadata"]["tenant_id"] == "tenant_default"
        assert body["stripe_session_metadata"]["target_plan"] == "pro"
        assert body["payhere_md5_hash"] is None


def test_checkout_creates_signed_payhere_session() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/billing/checkout",
            headers={"X-API-Key": "demo-starter-key"},
            json={"provider": "payhere", "target_plan": "enterprise"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "payhere"
        assert body["target_plan"] == "enterprise"
        assert body["tenant_id"] == "tenant_starter"
        assert body["amount_usd"] == 1999.0
        assert "order_id=" in body["checkout_url"]
        assert body["payhere_md5_hash"]
        assert len(body["payhere_sha256_hash"]) == 64
        assert body["stripe_session_metadata"] is None


def test_checkout_requires_auth() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/billing/checkout",
            json={"provider": "stripe", "target_plan": "pro"},
        )
        assert resp.status_code == 401


def test_payment_webhook_confirms_and_upgrades_plan() -> None:
    with TestClient(app) as client:
        checkout = client.post(
            "/api/v1/billing/checkout",
            headers={"X-API-Key": "demo-starter-key"},
            json={"provider": "stripe", "target_plan": "pro"},
        ).json()

        hook = client.post(
            "/api/v1/billing/payment-webhook",
            json={
                "provider": "stripe",
                "session_id": checkout["session_id"],
                "tenant_id": checkout["tenant_id"],
                "target_plan": checkout["target_plan"],
                "amount_usd": checkout["amount_usd"],
                "currency": "USD",
                "status": "paid",
                "signature": checkout["signature"],
            },
        )
        assert hook.status_code == 200
        body = hook.json()
        assert body["ok"] is True
        assert body["plan_updated"] is True
        assert body["target_plan"] == "pro"
        assert body["rate_limit_per_min"] == 300

        # confirm tenant now resolves as upgraded
        usage = client.get("/api/v1/billing/usage", headers={"X-API-Key": "demo-starter-key"})
        assert usage.status_code == 200
        assert usage.json()["plan"] == "pro"
        assert usage.json()["included_quota"] == 250000


def test_payment_webhook_rejects_bad_signature() -> None:
    with TestClient(app) as client:
        checkout = client.post(
            "/api/v1/billing/checkout",
            headers=DEFAULT_HEADERS,
            json={"provider": "stripe", "target_plan": "pro"},
        ).json()
        bad = client.post(
            "/api/v1/billing/payment-webhook",
            json={
                "provider": "stripe",
                "session_id": checkout["session_id"],
                "tenant_id": checkout["tenant_id"],
                "target_plan": checkout["target_plan"],
                "amount_usd": checkout["amount_usd"],
                "currency": "USD",
                "status": "paid",
                "signature": "deadbeef",
            },
        )
        assert bad.status_code == 401


def test_payment_webhook_ignores_non_paid_status() -> None:
    with TestClient(app) as client:
        checkout = client.post(
            "/api/v1/billing/checkout",
            headers=DEFAULT_HEADERS,
            json={"provider": "stripe", "target_plan": "pro"},
        ).json()
        hook = client.post(
            "/api/v1/billing/payment-webhook",
            json={
                "provider": "stripe",
                "session_id": checkout["session_id"],
                "tenant_id": checkout["tenant_id"],
                "target_plan": checkout["target_plan"],
                "amount_usd": checkout["amount_usd"],
                "currency": "USD",
                "status": "failed",
                "signature": checkout["signature"],
            },
        )
        assert hook.status_code == 200
        body = hook.json()
        assert body["ok"] is True
        assert body["plan_updated"] is False


def test_payhere_webhook_accepts_md5sig() -> None:
    with TestClient(app) as client:
        checkout = client.post(
            "/api/v1/billing/checkout",
            headers={"X-API-Key": "demo-starter-key"},
            json={"provider": "payhere", "target_plan": "pro"},
        ).json()
        hook = client.post(
            "/api/v1/billing/payment-webhook",
            json={
                "provider": "payhere",
                "session_id": checkout["session_id"],
                "tenant_id": checkout["tenant_id"],
                "target_plan": checkout["target_plan"],
                "amount_usd": checkout["amount_usd"],
                "currency": "USD",
                "status": "success",
                "payhere_md5sig": checkout["payhere_md5_hash"],
            },
        )
        assert hook.status_code == 200
        assert hook.json()["plan_updated"] is True
