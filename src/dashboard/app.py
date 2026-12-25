from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure repository root is importable when launched via `streamlit run src/dashboard/app.py`.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.billing import BillingMeter  # noqa: E402
from src.api.feature_store import OnlineFeatureStore  # noqa: E402
from src.api.predictor import FraudPredictor  # noqa: E402
from src.api.rules import RuleEngine  # noqa: E402
from src.api.schemas import GatewayWebhookRequest, TransactionRequest  # noqa: E402
from src.api.tenants import TenantRegistry  # noqa: E402
from src.utils.config import load_config  # noqa: E402

# Optional import: gateway helper functions live in src.api.main (FastAPI app module).
# Keep dashboard resilient if optional API-only deps fail to import on lightweight envs.
try:  # noqa: E402
    from src.api.main import _gateway_decision, _map_gateway_event  # type: ignore
except Exception:  # pragma: no cover - defensive fallback for lightweight/dashboard-only envs
    def _map_gateway_event(payload: GatewayWebhookRequest) -> TransactionRequest:
        provider = payload.provider.lower()
        payment_method = (payload.payment_method or "").lower()
        currency = (payload.currency or "USD").upper()
        billing_country = (payload.billing_country or "US").upper()
        ip_country = (payload.ip_country or "US").upper()
        if provider in {"stripe", "shopify"}:
            merchant_category = "electronics"
        elif provider == "payhere":
            merchant_category = "travel"
        else:
            merchant_category = "electronics"
        if "crypto" in payment_method:
            merchant_category = "crypto_exchange"
            card_type = "virtual"
        elif "bank" in payment_method or "ach" in payment_method or "debit" in payment_method:
            card_type = "debit"
        elif "virtual" in payment_method or "wallet" in payment_method:
            card_type = "virtual"
        else:
            card_type = "credit"
        ip_country_match = 1 if billing_country == ip_country else 0
        distance_from_home_km = 5.0 if ip_country_match else 500.0
        device_trust_score = float(max(0.0, min(1.0, payload.device_score)))
        if currency != "USD":
            device_trust_score = max(0.0, min(1.0, device_trust_score - 0.05))
        return TransactionRequest(
            transaction_id=f"GW_{provider.upper()}_{payload.event_id}",
            user_id=f"{provider}:{payload.customer_id}",
            timestamp=payload.timestamp or datetime.now(UTC),
            amount=float(payload.amount),
            merchant_category=merchant_category,
            card_type=card_type,
            device_trust_score=device_trust_score,
            ip_country_match=ip_country_match,
            distance_from_home_km=distance_from_home_km,
        )

    def _gateway_decision(response: Any) -> str:
        risk_level = getattr(response, "risk_level", "")
        is_fraud = bool(getattr(response, "is_fraud", False))
        if risk_level in {"HIGH", "CRITICAL"} or is_fraud:
            return "DECLINE"
        if risk_level == "MEDIUM":
            return "REVIEW"
        return "APPROVE"


ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.onnx"
INFERENCE_LOG_PATH = REPO_ROOT / "data" / "processed" / "inference_logs.jsonl"
FEEDBACK_LOG_PATH = REPO_ROOT / "data" / "processed" / "ground_truth_feedback.jsonl"
USAGE_PATH = REPO_ROOT / "data" / "processed" / "tenant_usage.json"

TENANT_PRESETS = {
    "tenant_default (Enterprise / dev-secret-key)": "dev-secret-key",
    "tenant_starter (Starter / demo-starter-key)": "demo-starter-key",
    "Custom X-API-Key": "__custom__",
}


@st.cache_resource(show_spinner=False)
def bootstrap_services() -> tuple[FraudPredictor, OnlineFeatureStore, TenantRegistry, BillingMeter]:
    """Load model artifacts; self-bootstrap data/training if missing."""
    if not MODEL_PATH.exists():
        with st.spinner("Bootstrapping demo: generating data and training model..."):
            from src.data.ingest import run_ingestion
            from src.training.train import run_training

            run_ingestion()
            run_training()

    predictor = FraudPredictor(ARTIFACTS_DIR)
    predictor.load()

    settings = load_config(REPO_ROOT / "configs" / "config.yaml")
    feature_store = OnlineFeatureStore(settings.redis)
    asyncio.run(feature_store.connect())
    registry = TenantRegistry(REPO_ROOT / "configs" / "tenants.json")
    billing = BillingMeter(USAGE_PATH)
    return predictor, feature_store, registry, billing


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
    st.session_state.setdefault("gateway_last", None)
    st.session_state.setdefault("api_key_input", "dev-secret-key")


def _apply_preset(name: str) -> None:
    for key, value in _preset_values(name).items():
        st.session_state[key] = value


def _selected_api_key() -> str:
    choice = st.session_state.get("tenant_choice", list(TENANT_PRESETS.keys())[0])
    preset = TENANT_PRESETS.get(choice, "__custom__")
    if preset == "__custom__":
        return str(st.session_state.get("api_key_input", "")).strip()
    return preset


def _resolve_tenant(registry: TenantRegistry):
    key = _selected_api_key()
    tenant = registry.resolve(key)
    return key, tenant


def _build_request(tenant_id: str) -> TransactionRequest:
    return TransactionRequest(
        transaction_id=f"TXN_{tenant_id}_{int(time.time() * 1000)}",
        user_id=str(st.session_state["user_id"]),
        timestamp=st.session_state["timestamp"],
        amount=float(st.session_state["amount"]),
        merchant_category=str(st.session_state["merchant_category"]),
        card_type=str(st.session_state["card_type"]),
        device_trust_score=float(st.session_state["device_trust_score"]),
        ip_country_match=int(st.session_state["ip_country_match"]),
        distance_from_home_km=float(st.session_state["distance_from_home_km"]),
    )


def _score_local(
    predictor: FraudPredictor,
    feature_store: OnlineFeatureStore,
    tenant: Any,
    req: TransactionRequest,
) -> dict[str, Any]:
    velocity = asyncio.run(
        feature_store.get_and_update_user_velocity(
            user_id=req.user_id,
            timestamp=req.timestamp,
            amount=req.amount,
            tenant_id=tenant.tenant_id,
        )
    )
    start = time.perf_counter()
    rule = RuleEngine.evaluate(req, hard_block_amount=tenant.hard_block_amount)
    if rule is not None:
        result = dict(rule)
    else:
        result = predictor.predict(req, velocity, custom_threshold=tenant.custom_threshold)
        result.setdefault("decision_source", "ML_ONNX")
    latency_ms = (time.perf_counter() - start) * 1000.0
    result["latency_ms"] = latency_ms
    result["velocity_context"] = velocity
    return result


def _render_result(result: dict, tenant: Any) -> None:
    risk = result["risk_level"]
    color = _risk_color(risk)
    prob_pct = result["fraud_probability"] * 100

    st.subheader("Prediction")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fraud Probability", f"{prob_pct:.2f}%")
    m2.metric("ONNX/Decision Latency", f"{result['latency_ms']:.2f} ms")
    m3.metric("Decision", "FRAUD" if result["is_fraud"] else "LEGIT")
    m4.metric("Decision Source", str(result.get("decision_source", "ML_ONNX")))

    badge_style = (
        "display:inline-block;margin-top:0.35rem;padding:0.25rem 0.7rem;"
        "border-radius:999px;font-weight:700;"
        f"color:{color};background:rgba(255,255,255,0.04);border:1px solid {color};"
    )
    card_style = (
        "padding:0.75rem 1rem;border-radius:0.75rem;background:#111827;"
        "border:1px solid #263043;margin-bottom:0.75rem;"
    )
    tenant_threshold = (
        tenant.custom_threshold if tenant.custom_threshold is not None else "model default"
    )
    threshold_line = (
        "threshold=" + f"{result['threshold_used']:.3f}"
        + " | tenant_threshold=" + str(tenant_threshold)
    )
    st.markdown(
        f"""
        <div style="{card_style}">
          <span style="color:#9ca3af;font-size:0.9rem;">Risk Tier</span><br/>
          <span style="{badge_style}">{risk}</span>
          <span style="color:#9ca3af;margin-left:0.75rem;font-size:0.85rem;">
            {threshold_line}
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


def _load_flagged_transactions(limit: int = 200) -> list[dict[str, Any]]:
    if not INFERENCE_LOG_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = INFERENCE_LOG_PATH.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        resp = rec.get("response", {}) if isinstance(rec, dict) else {}
        req = rec.get("request", {}) if isinstance(rec, dict) else {}
        risk = resp.get("risk_level")
        is_fraud = bool(resp.get("is_fraud"))
        if is_fraud or risk in {"HIGH", "CRITICAL", "MEDIUM"}:
            rows.append(
                {
                    "logged_at_utc": rec.get("logged_at_utc"),
                    "transaction_id": resp.get("transaction_id") or req.get("transaction_id"),
                    "risk_level": risk,
                    "fraud_probability": resp.get("fraud_probability"),
                    "decision_source": resp.get("decision_source") or rec.get("decision_source"),
                    "amount": req.get("amount"),
                    "merchant_category": req.get("merchant_category"),
                    "user_token": rec.get("user_token"),
                }
            )
    return list(reversed(rows))


def _append_feedback(record: dict[str, Any]) -> None:
    FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _tab_scorer(predictor: FraudPredictor, feature_store: OnlineFeatureStore, tenant: Any) -> None:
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
        st.json(
            {
                "tenant_id": tenant.tenant_id,
                "plan": tenant.plan,
                "tenant_threshold": tenant.custom_threshold,
                "user_id": st.session_state["user_id"],
                "amount": float(st.session_state["amount"]),
                "merchant_category": st.session_state["merchant_category"],
                "card_type": st.session_state["card_type"],
                "device_trust_score": float(st.session_state["device_trust_score"]),
                "ip_country_match": int(st.session_state["ip_country_match"]),
                "distance_from_home_km": float(st.session_state["distance_from_home_km"]),
            }
        )
        st.caption(
            "Tip: score the same user multiple times to see velocity features update per tenant."
        )

    if score_clicked:
        try:
            req = _build_request(tenant.tenant_id)
            result = _score_local(predictor, feature_store, tenant, req)
            st.session_state["last_result"] = result
            st.session_state["last_error"] = None
        except Exception as exc:
            st.session_state["last_error"] = str(exc)

    with right:
        if st.session_state["last_error"]:
            st.error(f"Scoring failed: {st.session_state['last_error']}")
        elif st.session_state["last_result"]:
            _render_result(st.session_state["last_result"], tenant)
        else:
            st.info("Select a preset or enter values, then click **Score Transaction**.")


def _tab_hitl() -> None:
    st.subheader("Analyst Review Queue (HITL)")
    st.caption(
        "Reads recent flagged transactions from `data/processed/inference_logs.jsonl` "
        "and records analyst feedback."
    )
    analyst_id = st.text_input("Analyst ID", value="analyst_demo")
    flagged = _load_flagged_transactions()
    if not flagged:
        st.info("No flagged transactions found yet. Score a risky transaction in Tab 1 first.")
        return
    for i, row in enumerate(flagged[:30]):
        label = (
            f"{row.get('transaction_id')} | {row.get('risk_level')} | "
            f"p={float(row.get('fraud_probability') or 0):.3f} | {row.get('decision_source')}"
        )
        with st.expander(label, expanded=(i == 0)):
            st.json(row)
            c1, c2 = st.columns(2)
            if c1.button("Confirm Fraud", key=f"fraud_{i}_{row.get('transaction_id')}"):
                _append_feedback(
                    {
                        "recorded_at_utc": datetime.now(UTC).isoformat(),
                        "transaction_id": row.get("transaction_id"),
                        "actual_is_fraud": True,
                        "analyst_id": analyst_id,
                        "notes": "Confirmed fraud via dashboard HITL queue",
                    }
                )
                st.success(f"Recorded FRAUD label for {row.get('transaction_id')}")
            if c2.button("Mark Legitimate", key=f"legit_{i}_{row.get('transaction_id')}"):
                _append_feedback(
                    {
                        "recorded_at_utc": datetime.now(UTC).isoformat(),
                        "transaction_id": row.get("transaction_id"),
                        "actual_is_fraud": False,
                        "analyst_id": analyst_id,
                        "notes": "Marked legitimate via dashboard HITL queue",
                    }
                )
                st.success(f"Recorded LEGIT label for {row.get('transaction_id')}")


def _tab_billing(
    tenant: Any, billing: BillingMeter, registry: TenantRegistry, api_key: str
) -> None:
    st.subheader("Usage & Billing Portal")
    usage = billing.get_usage(tenant)
    fraud_prevented_value = int(usage.get("fraud_blocked_count", 0)) * 500
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Plan", str(usage.get("plan")))
    c2.metric("Rate Limit (req/min)", str(tenant.rate_limit_per_min))
    c3.metric("Monthly Scored Requests", str(usage.get("total_requests", 0)))
    c4.metric("Fraud Prevented Value (est.)", f"${fraud_prevented_value:,.0f}")
    c5, c6, c7 = st.columns(3)
    c5.metric("Included Quota", str(usage.get("included_quota", 0)))
    c6.metric("Overage Units", str(usage.get("overage_units", 0)))
    c7.metric("Estimated Invoice (USD)", f"${float(usage.get('estimated_bill_usd', 0.0)):,.4f}")
    st.markdown("#### Current Billing Period Usage")
    st.json(usage)
    st.caption(
        "Usage is metered per tenant and persisted to `data/processed/tenant_usage.json`."
    )

    st.markdown("#### Upgrade Plan (Stripe / PayHere)")
    up1, up2, up3 = st.columns([1, 1, 1])
    with up1:
        provider = st.selectbox("Payment Provider", ["stripe", "payhere"], key="upgrade_provider")
    with up2:
        target_plan = st.selectbox("Target Plan", ["pro", "enterprise"], key="upgrade_target_plan")
    with up3:
        st.write("")
        st.write("")
        create_clicked = st.button("Upgrade Plan (Stripe / PayHere)", type="primary")

    if create_clicked:
        try:
            from fastapi.testclient import TestClient

            from src.api.main import app

            with TestClient(app) as client:
                resp = client.post(
                    "/api/v1/billing/checkout",
                    headers={"X-API-Key": api_key},
                    json={"provider": provider, "target_plan": target_plan},
                )
            if resp.status_code != 200:
                st.error(f"Checkout failed: {resp.status_code} {resp.text}")
            else:
                st.session_state["last_checkout"] = resp.json()
                st.success("Checkout session created.")
        except Exception as exc:
            st.error(f"Checkout error: {exc}")

    checkout = st.session_state.get("last_checkout")
    if checkout:
        st.markdown("##### Checkout / Payment Link")
        st.write(checkout.get("checkout_url", ""))
        st.json(checkout)

        if st.button("Simulate Payment Confirmation (Webhook)"):
            try:
                from fastapi.testclient import TestClient

                from src.api.main import app

                webhook_payload = {
                    "provider": checkout["provider"],
                    "session_id": checkout["session_id"],
                    "tenant_id": checkout["tenant_id"],
                    "target_plan": checkout["target_plan"],
                    "amount_usd": checkout["amount_usd"],
                    "currency": checkout.get("currency", "USD"),
                    "status": "paid",
                    "signature": checkout.get("signature"),
                }
                with TestClient(app) as client:
                    wr = client.post("/api/v1/billing/payment-webhook", json=webhook_payload)
                if wr.status_code == 200:
                    st.session_state["last_payment_confirmation"] = wr.json()
                    registry.reload()
                    st.success("Payment confirmed and tenant plan upgraded.")
                else:
                    st.error(f"Webhook confirmation failed: {wr.status_code} {wr.text}")
            except Exception as exc:
                st.error(f"Webhook simulation error: {exc}")

    confirmation = st.session_state.get("last_payment_confirmation")
    if confirmation:
        st.markdown("##### Payment Confirmation")
        st.json(confirmation)


def _tab_gateway(predictor: FraudPredictor, feature_store: OnlineFeatureStore, tenant: Any) -> None:
    st.subheader("Gateway & Webhook Simulator")
    st.caption(
        "Simulates normalized Stripe/Shopify/PayHere checkout payloads "
        "and returns gateway decisions."
    )
    col1, col2 = st.columns(2)
    with col1:
        provider = st.selectbox("Provider", ["stripe", "shopify", "payhere", "generic"])
        event_id = st.text_input("Event ID", value=f"evt_{int(time.time())}")
        customer_id = st.text_input("Customer ID", value="cus_demo_001")
        amount = st.number_input("Amount", min_value=0.01, max_value=1_000_000.0, value=49.99)
        currency = st.text_input("Currency", value="USD")
    with col2:
        payment_method = st.selectbox(
            "Payment Method",
            ["card", "debit_card", "virtual_card", "wallet", "crypto", "bank_transfer"],
        )
        billing_country = st.text_input("Billing Country", value="US")
        ip_country = st.text_input("IP Country", value="US")
        device_score = st.slider("Device Score (cold-start baseline)", 0.0, 1.0, 0.85, 0.01)

    if st.button("Simulate Gateway Webhook", type="primary"):
        payload = GatewayWebhookRequest(
            provider=provider,
            event_id=event_id,
            customer_id=customer_id,
            amount=amount,
            currency=currency,
            payment_method=payment_method,
            billing_country=billing_country,
            ip_country=ip_country,
            device_score=device_score,
        )
        mapped = _map_gateway_event(payload)
        prediction = _score_local(predictor, feature_store, tenant, mapped)

        class _Resp:
            risk_level = prediction["risk_level"]
            is_fraud = prediction["is_fraud"]

        decision = _gateway_decision(_Resp())  # type: ignore[arg-type]
        st.session_state["gateway_last"] = {
            "provider": provider,
            "event_id": event_id,
            "decision": decision,
            "risk_level": prediction["risk_level"],
            "fraud_probability": prediction["fraud_probability"],
            "mapped_transaction": mapped.model_dump(mode="json"),
            "prediction": {
                k: (
                    v
                    if isinstance(v, (str, int, float, bool, dict, list, type(None)))
                    else str(v)
                )
                for k, v in prediction.items()
            },
        }

    if st.session_state.get("gateway_last"):
        out = st.session_state["gateway_last"]
        st.markdown(f"### Decision: `{out['decision']}`")
        st.json(out)


def main() -> None:
    st.set_page_config(page_title="Sentinel Fraud SaaS Portal", page_icon="🛡️", layout="wide")
    _init_state()
    st.title("🛡️ Sentinel Fraud Detection - Merchant SaaS Portal")
    st.caption(
        "Multi-tenant fraud scoring, analyst HITL review, usage metering, "
        "and gateway webhook simulation."
    )

    predictor, feature_store, registry, billing = bootstrap_services()

    with st.sidebar:
        st.header("Tenant Login")
        st.selectbox("Tenant / API Key", list(TENANT_PRESETS.keys()), key="tenant_choice")
        if TENANT_PRESETS.get(st.session_state.get("tenant_choice")) == "__custom__":
            st.text_input("Custom X-API-Key", key="api_key_input", type="password")
        api_key, tenant = _resolve_tenant(registry)
        if tenant is None:
            st.error("Invalid API key / tenant not found.")
            st.stop()
        st.success(f"Tenant: {tenant.tenant_id} ({tenant.plan})")
        st.caption(
            f"Rate limit: {tenant.rate_limit_per_min}/min | "
            f"Custom threshold: {tenant.custom_threshold}"
        )
        st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Tab 1: Real-Time Risk Scorer",
            "Tab 2: Analyst Review Queue (HITL)",
            "Tab 3: Usage & Billing Portal",
            "Tab 4: Gateway & Webhook Simulator",
        ]
    )
    with tab1:
        _tab_scorer(predictor, feature_store, tenant)
    with tab2:
        _tab_hitl()
    with tab3:
        _tab_billing(tenant, billing, registry, api_key)
    with tab4:
        _tab_gateway(predictor, feature_store, tenant)


if __name__ == "__main__":
    main()
