from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


import asyncio
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure repository root is importable when launched via `streamlit run src/dashboard/app.py`.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.feature_store import OnlineFeatureStore  # noqa: E402
from src.api.predictor import FraudPredictor  # noqa: E402
from src.api.schemas import TransactionRequest  # noqa: E402
from src.data.ingest import run_ingestion  # noqa: E402
from src.training.train import run_training  # noqa: E402
from src.utils.config import load_config  # noqa: E402

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.onnx"


@st.cache_resource(show_spinner=False)
def bootstrap_services() -> tuple[FraudPredictor, OnlineFeatureStore]:
    """Load model artifacts; self-bootstrap data/training if missing."""
    if not MODEL_PATH.exists():
        with st.spinner("Bootstrapping demo: generating data and training model..."):
            run_ingestion()
            run_training()

    predictor = FraudPredictor(ARTIFACTS_DIR)
    predictor.load()

    settings = load_config(REPO_ROOT / "configs" / "config.yaml")
    feature_store = OnlineFeatureStore(settings.redis)
    asyncio.run(feature_store.connect())
    return predictor, feature_store


def _risk_color(risk_level: str) -> str:
    return {
        "LOW": "#22c55e",
        "MEDIUM": "#f59e0b",
        "HIGH": "#ef4444",
        "CRITICAL": "#fb7185",
    }.get(risk_level, "#94a3b8")


def _preset_values(name: str) -> dict:
    ts = datetime.now(UTC).replace(microsecond=0)
    if name == "legit":
        return {
            "user_id": "USR_100245",
            "amount": 42.50,
            "merchant_category": "grocery",
            "card_type": "debit",
            "device_trust_score": 0.92,
            "ip_country_match": 1,
            "distance_from_home_km": 3.2,
            "timestamp": ts,
        }
    return {
        "user_id": "USR_900777",
        "amount": 9500.00,
        "merchant_category": "crypto_exchange",
        "card_type": "virtual",
        "device_trust_score": 0.12,
        "ip_country_match": 0,
        "distance_from_home_km": 420.0,
        "timestamp": ts,
    }


def _init_state() -> None:
    defaults = _preset_values("legit")
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_error", None)


def _apply_preset(name: str) -> None:
    for key, value in _preset_values(name).items():
        st.session_state[key] = value


def _build_request() -> TransactionRequest:
    return TransactionRequest(
        transaction_id=f"TXN_STREAMLIT_{int(time.time() * 1000)}",
        user_id=str(st.session_state["user_id"]),
        timestamp=st.session_state["timestamp"],
        amount=float(st.session_state["amount"]),
        merchant_category=str(st.session_state["merchant_category"]),
        card_type=str(st.session_state["card_type"]),
        device_trust_score=float(st.session_state["device_trust_score"]),
        ip_country_match=int(st.session_state["ip_country_match"]),
        distance_from_home_km=float(st.session_state["distance_from_home_km"]),
    )


def _render_result(result: dict) -> None:
    risk = result["risk_level"]
    color = _risk_color(risk)
    prob_pct = result["fraud_probability"] * 100

    st.subheader("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fraud Probability", f"{prob_pct:.2f}%")
    m2.metric("ONNX Inference Latency", f"{result['latency_ms']:.2f} ms")
    m3.metric("Decision", "FRAUD" if result["is_fraud"] else "LEGIT")

    badge_style = (
        "display:inline-block;margin-top:0.35rem;padding:0.25rem 0.7rem;"
        "border-radius:999px;font-weight:700;"
        f"color:{color};background:rgba(255,255,255,0.04);border:1px solid {color};"
    )
    card_style = (
        "padding:0.75rem 1rem;border-radius:0.75rem;background:#111827;"
        "border:1px solid #263043;margin-bottom:0.75rem;"
    )
    st.markdown(
        f"""
        <div style="{card_style}">
          <span style="color:#9ca3af;font-size:0.9rem;">Risk Tier</span><br/>
          <span style="{badge_style}">{risk}</span>
          <span style="color:#9ca3af;margin-left:0.75rem;font-size:0.85rem;">
            threshold={result["threshold_used"]:.3f}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(result["fraud_probability"], 0.0), 1.0))

    st.markdown("#### User Velocity Context")
    v = result["velocity_context"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tx Count (1h)", f"{v['tx_count_1h']:.0f}")
    c2.metric("Tx Count (24h)", f"{v['tx_count_24h']:.0f}")
    c3.metric("Seconds Since Last Tx", f"{v['seconds_since_last_tx']:.0f}")
    c4.metric("Amount / User Avg Ratio", f"{v['amount_to_user_avg_ratio']:.2f}x")

    st.markdown("#### Top 3 SHAP Fraud Risk Reasons")
    reasons = result.get("top_risk_reasons", [])
    if reasons:
        rows = []
        for r in reasons:
            if isinstance(r, dict):
                feature = r.get("feature", "")
                impact = float(r.get("impact_score", 0.0))
                reason = r.get("reason", "")
            else:
                feature = getattr(r, "feature", "")
                impact = float(getattr(r, "impact_score", 0.0))
                reason = getattr(r, "reason", "")
            rows.append({"Feature": feature, "Impact Score": impact, "Reason": reason})
        reason_df = pd.DataFrame(rows)
        chart_df = reason_df.set_index("Feature")[["Impact Score"]]
        st.bar_chart(chart_df, horizontal=True)
        for _, row in reason_df.iterrows():
            st.write(f"- **{row['Feature']}** (`+{row['Impact Score']:.4f}`): {row['Reason']}")
    else:
        st.info("No positive risk contributors were returned for this transaction.")


def main() -> None:
    st.set_page_config(page_title="Sentinel Fraud Engine", page_icon="🛡️", layout="wide")
    _init_state()

    st.title("🛡️ Sentinel Fraud Detection Demo")
    st.caption(
        "Real-time fraud scoring with leak-free velocity features, ONNX inference, and SHAP "
        "explanations. Runs fully self-contained (Redis optional; in-memory fallback enabled)."
    )

    predictor, feature_store = bootstrap_services()

    with st.sidebar:
        st.header("Transaction Controls")
        st.button(
            "Legitimate Grocery Transaction",
            use_container_width=True,
            on_click=_apply_preset,
            args=("legit",),
        )
        st.button(
            "High-Risk Crypto Velocity Attack",
            use_container_width=True,
            on_click=_apply_preset,
            args=("fraud",),
        )
        st.divider()

        st.text_input("User ID", key="user_id")
        st.number_input("Amount (USD)", min_value=0.01, max_value=1_000_000.0, key="amount")
        st.selectbox(
            "Merchant Category",
            [
                "grocery",
                "electronics",
                "travel",
                "dining",
                "crypto_exchange",
                "luxury",
                "utilities",
            ],
            key="merchant_category",
        )
        st.selectbox("Card Type", ["debit", "credit", "virtual"], key="card_type")
        st.slider(
            "Device Trust Score",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="device_trust_score",
        )
        st.selectbox("IP Country Match (1=match, 0=mismatch)", [1, 0], key="ip_country_match")
        st.number_input(
            "Distance From Home (km)",
            min_value=0.0,
            max_value=20000.0,
            key="distance_from_home_km",
        )

        score_clicked = st.button("Score Transaction", type="primary", use_container_width=True)

    left, right = st.columns([0.95, 1.05], gap="large")
    with left:
        st.subheader("Input Preview")
        preview = {
            "user_id": st.session_state["user_id"],
            "amount": float(st.session_state["amount"]),
            "merchant_category": st.session_state["merchant_category"],
            "card_type": st.session_state["card_type"],
            "device_trust_score": float(st.session_state["device_trust_score"]),
            "ip_country_match": int(st.session_state["ip_country_match"]),
            "distance_from_home_km": float(st.session_state["distance_from_home_km"]),
        }
        st.json(preview)
        st.caption(
            "Tip: score the same user multiple times to see velocity features (1h/24h/recency) "
            "update."
        )

    if score_clicked:
        try:
            request = _build_request()
            velocity_context = asyncio.run(
                feature_store.get_and_update_user_velocity(
                    user_id=request.user_id,
                    timestamp=request.timestamp,
                    amount=request.amount,
                )
            )
            start = time.perf_counter()
            prediction = predictor.predict(request, velocity_context)
            latency_ms = (time.perf_counter() - start) * 1000.0
            st.session_state["last_result"] = {
                **prediction,
                "latency_ms": latency_ms,
                "velocity_context": velocity_context,
            }
            st.session_state["last_error"] = None
        except Exception as exc:
            st.session_state["last_error"] = str(exc)

    with right:
        if st.session_state["last_error"]:
            st.error(f"Scoring failed: {st.session_state['last_error']}")
        elif st.session_state["last_result"]:
            _render_result(st.session_state["last_result"])
        else:
            st.info("Select a preset or enter values, then click **Score Transaction**.")


if __name__ == "__main__":
    main()
