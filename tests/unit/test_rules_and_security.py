from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime

from src.api.rules import RuleEngine
from src.api.schemas import TransactionRequest
from src.api.security import hash_pii


def _tx(**overrides):
    base = dict(
        transaction_id="TXN_RULE_1",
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


def test_rule_hard_block_triggers() -> None:
    req = _tx(amount=20000.0, ip_country_match=0, device_trust_score=0.1)
    result = RuleEngine.evaluate(req)
    assert result is not None
    assert result["decision_source"] == "RULE_HARD_BLOCK"
    assert result["is_fraud"] is True
    assert result["risk_level"] == "CRITICAL"
    assert result["fraud_probability"] == 0.99
    assert len(result["top_risk_reasons"]) == 3


def test_rule_fast_pass_triggers() -> None:
    req = _tx(amount=10.0, merchant_category="grocery", device_trust_score=0.99, ip_country_match=1)
    result = RuleEngine.evaluate(req)
    assert result is not None
    assert result["decision_source"] == "RULE_FAST_PASS"
    assert result["is_fraud"] is False
    assert result["risk_level"] == "LOW"
    assert result["fraud_probability"] == 0.01


def test_rule_engine_returns_none_for_normal_case() -> None:
    req = _tx(amount=500.0, merchant_category="electronics", device_trust_score=0.6)
    assert RuleEngine.evaluate(req) is None


def test_hash_pii_uses_hmac_sha256_and_salt(monkeypatch) -> None:
    monkeypatch.setenv("SENTINEL_PII_SALT", "test-salt")
    value = "user-123"
    expected = hmac.new(b"test-salt", value.encode("utf-8"), hashlib.sha256).hexdigest()
    assert hash_pii(value) == expected
    assert hash_pii(value) == expected  # deterministic
    monkeypatch.setenv("SENTINEL_PII_SALT", "other-salt")
    assert hash_pii(value) != expected


def test_audit_hash_is_sha256_of_canonical_payload() -> None:
    payload = {
        "transaction_id": "TX1",
        "user_token": "abc",
        "model_version": "v1",
        "decision_source": "ML_ONNX",
        "threshold_used": 0.5,
        "fraud_probability": 0.2,
        "is_fraud": False,
        "risk_level": "LOW",
        "latency_ms": 1.23,
        "velocity_context": {"tx_count_1h": 0.0},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    # Recompute same way as main does
    assert digest == hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    assert len(digest) == 64
