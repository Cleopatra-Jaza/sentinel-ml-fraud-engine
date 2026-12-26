from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import numpy as np

from src.api.bandit import ExplorationConfig, ExplorationPolicy
from src.api.entity_graph import EntityGraphEngine
from src.api.outbox import AsyncAuditOutbox
from src.api.predictor import FraudPredictor
from src.api.schemas import TransactionRequest
from src.utils.config import RedisConfig


def _redis_cfg() -> RedisConfig:
    return RedisConfig(host="127.0.0.1", port=6399, db=0, ttl_seconds=60)


def _req(txn_id: str, user_id: str, device_id: str = "DEV_1") -> TransactionRequest:
    return TransactionRequest(
        transaction_id=txn_id,
        user_id=user_id,
        timestamp=datetime(2025, 1, 1, 12, 0, tzinfo=UTC),
        amount=120.0,
        merchant_category="electronics",
        card_type="credit",
        device_trust_score=0.8,
        ip_country_match=1,
        distance_from_home_km=10.0,
        device_id=device_id,
        ip_address="10.0.0.1",
    )


def test_entity_graph_detects_fraud_ring_shared_device() -> None:
    engine = EntityGraphEngine(_redis_cfg())
    # no connect() -> in-memory fallback
    c1 = asyncio.run(
        engine.assess_transaction(
            tenant_id="tenant_a", user_id="U1", device_id="DEV_SHARED", ip_address="1.2.3.4"
        )
    )
    c2 = asyncio.run(
        engine.assess_transaction(
            tenant_id="tenant_a", user_id="U2", device_id="DEV_SHARED", ip_address="1.2.3.4"
        )
    )
    c3 = asyncio.run(
        engine.assess_transaction(
            tenant_id="tenant_a", user_id="U3", device_id="DEV_SHARED", ip_address="1.2.3.4"
        )
    )

    assert c1["linked_users_on_device"] == 1
    assert c1["is_fraud_ring_suspect"] is False
    assert c2["linked_users_on_device"] == 2
    assert c2["is_fraud_ring_suspect"] is False
    assert c3["linked_users_on_device"] == 3
    assert c3["linked_devices_for_user"] == 1
    assert c3["is_fraud_ring_suspect"] is True
    assert len(c3["ip_hash"]) == 64

    # tenant isolation
    other = asyncio.run(
        engine.assess_transaction(
            tenant_id="tenant_b", user_id="U9", device_id="DEV_SHARED", ip_address="1.2.3.4"
        )
    )
    assert other["linked_users_on_device"] == 1


def test_exploration_policy_borderline_only_and_pass_through() -> None:
    policy = ExplorationPolicy(
        ExplorationConfig(rate=1.0, min_probability=0.35, max_probability=0.75)
    )
    borderline = {
        "fraud_probability": 0.55,
        "is_fraud": True,
        "risk_level": "MEDIUM",
        "decision_source": "ML_ONNX",
    }
    updated, explored = policy.maybe_apply(
        tenant_id="t1", transaction_id="TX1", user_id="U1", result=borderline
    )
    assert explored is True
    assert updated["is_exploration_traffic"] is True
    assert updated["is_fraud"] is False
    assert updated["decision_source"] == "ML_ONNX_EXPLORE_PASS_THROUGH"
    assert updated["original_is_fraud"] is True

    # never explore critical / hard-block
    critical = {
        "fraud_probability": 0.99,
        "is_fraud": True,
        "risk_level": "CRITICAL",
        "decision_source": "RULE_HARD_BLOCK",
    }
    out, explored2 = policy.maybe_apply(
        tenant_id="t1", transaction_id="TX2", user_id="U1", result=critical
    )
    assert explored2 is False
    assert out == critical

    # low probability not eligible
    low = {
        "fraud_probability": 0.1,
        "is_fraud": False,
        "risk_level": "LOW",
        "decision_source": "ML_ONNX",
    }
    out2, explored3 = policy.maybe_apply(
        tenant_id="t1", transaction_id="TX3", user_id="U1", result=low
    )
    assert explored3 is False
    assert out2["is_fraud"] is False


def test_async_audit_outbox_flush_and_background_execution() -> None:
    outbox = AsyncAuditOutbox(maxsize=10, workers=1)
    seen: list[dict] = []

    def write(rec: dict) -> None:
        seen.append(rec)

    # deterministic flush path
    assert outbox.enqueue(write, {"a": 1}, name="t1") is True
    assert outbox.enqueue(write, {"a": 2}, name="t2") is True
    processed = outbox.flush()
    assert processed == 2
    assert seen == [{"a": 1}, {"a": 2}]

    # bounded queue drops when full
    tiny = AsyncAuditOutbox(maxsize=1, workers=0)
    assert tiny.enqueue(write, {"x": 1}, name="ok") is True
    assert tiny.enqueue(write, {"x": 2}, name="drop") is False
    assert tiny.dropped == 1
    tiny.flush()
    outbox.close()


def _make_predictor_for_canary() -> FraudPredictor:
    p = FraudPredictor.__new__(FraudPredictor)
    p.preprocessor = type(
        "P", (), {"transform": lambda self, x: np.array([[0.1, 0.2]], dtype=np.float32)}
    )()
    p.onnx_session = object()
    p.best_model = object()
    p._onnx_input_name = "input"
    p.optimal_threshold = 0.5
    p.model_name = "test_model"
    p.shadow_mode = False
    p.shadow_session = object()  # challenger present
    p._shadow_input_name = "input"
    p.shadow_source = "challenger_onnx"
    p._shadow_executor = type("E", (), {"submit": lambda self, *a, **k: None})()
    p._build_feature_frame = lambda req, vel: __import__("pandas").DataFrame([{"x": 1}])
    p._transformed_feature_names = lambda: ["amount"]
    p._aggregate_shap = lambda t: {"amount": 0.2}
    # canary state
    from collections import deque
    from threading import Lock

    p.canary_traffic_percent = 100
    p.canary_rolled_back = False
    p._canary_lock = Lock()
    p._canary_window = deque(maxlen=40)
    p._canary_min_samples = 5
    p._canary_disagreements = 0
    p._canary_false_positives = 0
    p._canary_total = 0
    return p


def test_canary_routing_and_automated_rollback(monkeypatch) -> None:
    p = _make_predictor_for_canary()
    # champion says legit, challenger says fraud => disagreement + FP
    monkeypatch.setattr(p, "_predict_probability_onnx", lambda transformed: 0.10)
    monkeypatch.setattr(p, "_predict_probability_shadow", lambda transformed: 0.90)

    results = []
    for i in range(6):
        req = _req(f"TXC{i}", f"U{i}", device_id="D1")
        results.append(
            p.predict(
                req,
                {
                    "tx_count_1h": 0.0,
                    "tx_count_24h": 1.0,
                    "seconds_since_last_tx": 100.0,
                    "amount_to_user_avg_ratio": 1.0,
                },
            )
        )

    assert any(r.get("canary_selected") is True for r in results)
    assert any(r.get("decision_source") == "ML_ONNX_CANARY" for r in results)
    assert p.canary_rolled_back is True
    assert p.canary_traffic_percent == 0
    # after rollback, traffic should no longer be canary-routed
    assert results[-1]["canary_rolled_back"] is True
    assert results[-1]["canary_traffic_percent"] == 0
