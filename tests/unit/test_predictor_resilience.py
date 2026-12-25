from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.api.predictor import FraudPredictor
from src.api.schemas import TransactionRequest


def _req() -> TransactionRequest:
    return TransactionRequest(
        transaction_id="TXN_P1",
        user_id="USR_P1",
        timestamp=datetime(2025, 1, 1, 1, 0, tzinfo=UTC),
        amount=9500.0,
        merchant_category="crypto_exchange",
        card_type="virtual",
        device_trust_score=0.1,
        ip_country_match=0,
        distance_from_home_km=500.0,
    )


def _velocity() -> dict[str, float]:
    return {
        "tx_count_1h": 3.0,
        "tx_count_24h": 10.0,
        "seconds_since_last_tx": 30.0,
        "amount_to_user_avg_ratio": 8.0,
    }


def _make_predictor() -> FraudPredictor:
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
    p.shadow_session = None
    p._shadow_input_name = "input"
    p.shadow_source = None
    p._shadow_executor = None
    p._build_feature_frame = lambda req, vel: __import__("pandas").DataFrame([{"x": 1}])
    p._transformed_feature_names = lambda: ["amount"]
    p._aggregate_shap = lambda t: {"amount": 0.5}
    return p


def test_predict_circuit_breaker_fallback_on_onnx_failure() -> None:
    p = _make_predictor()

    def boom(_):
        raise RuntimeError("onnx failed")

    p._predict_probability_onnx = boom
    out = p.predict(_req(), _velocity())
    assert out["decision_source"] == "CIRCUIT_BREAKER_FALLBACK"
    assert 0.0 <= out["fraud_probability"] <= 1.0
    assert isinstance(out["is_fraud"], bool)
    assert out["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert len(out["top_risk_reasons"]) >= 1


def test_shadow_compare_logs_and_counts_disagreement(tmp_path: Path, monkeypatch) -> None:
    p = _make_predictor()
    p.shadow_mode = True
    p.shadow_source = "simulated_best_model_joblib"
    p.shadow_session = None
    p.best_model = type(
        "M", (), {"predict_proba": lambda self, x: np.array([[0.1, 0.9]])}
    )()

    # Redirect shadow log path by monkeypatching method to use tmp_path
    log_path = tmp_path / "shadow_logs.jsonl"

    def _append(record):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    p._append_shadow_log = _append

    class Counter:
        def __init__(self):
            self.count = 0
        def inc(self):
            self.count += 1

    c = Counter()
    p._shadow_compare_and_log(
        transformed=np.array([[1.0]], dtype=np.float32),
        champion_prob=0.1,
        champion_is_fraud=False,
        request=_req(),
        disagreement_counter=c,
    )

    assert c.count == 1
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["champion_prob"] == 0.1
    assert rec["challenger_prob"] == 0.9
    assert rec["prob_diff"] == 0.8
    assert rec["decision_agreement"] is False
    assert rec["transaction_id"] == "TXN_P1"
    assert rec["shadow_source"] == "simulated_best_model_joblib"


def test_schedule_shadow_comparison_noop_when_disabled() -> None:
    p = _make_predictor()
    p.shadow_mode = False
    called = {"v": False}
    p._shadow_executor = type(
        "E", (), {"submit": lambda self, *a, **k: called.__setitem__("v", True)}
    )()
    p._schedule_shadow_comparison(
        transformed=np.array([[1.0]], dtype=np.float32),
        champion_prob=0.2,
        champion_is_fraud=False,
        request=_req(),
    )
    assert called["v"] is False
