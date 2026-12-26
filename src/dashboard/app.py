from __future__ import annotations

# ruff: noqa: E501
import os

os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

import asyncio
import csv
import io
import json
import sys
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# Ensure repository root is importable when launched via `streamlit run src/dashboard/app.py`.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.billing import BillingMeter  # noqa: E402
from src.api.feature_store import OnlineFeatureStore  # noqa: E402
from src.api.predictor import FraudPredictor  # noqa: E402
from src.api.rules import RuleEngine  # noqa: E402
from src.api.schemas import GatewayWebhookRequest, RiskFactor, TransactionRequest  # noqa: E402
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
        "LOW": "#00F5D4",
        "MEDIUM": "#F5C451",
        "HIGH": "#FF6B6B",
        "CRITICAL": "#FF2A5F",
    }.get(risk_level, "#94a3b8")


def _inject_luxury_css() -> None:
    st.html("""        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
        <style>
        :root {
            --bg-0:#050811; --bg-1:#0B1120;
            --glass: rgba(15, 23, 42, 0.72);
            --glass-strong: rgba(17, 25, 40, 0.82);
            --border: rgba(255, 255, 255, 0.14);
            --text:#EDF4FF; --muted:#9AA9C2;
            --cyan:#00F5D4; --violet:#7B2CBF; --blue:#3B82F6;
            --gold:#F5C451; --danger:#FF2A5F;
        }
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        }
        .stApp {
            background:
                radial-gradient(1200px 700px at 12% -10%, rgba(0,245,212,0.14), transparent 55%),
                radial-gradient(900px 600px at 88% 0%, rgba(123,44,191,0.18), transparent 52%),
                radial-gradient(900px 500px at 70% 80%, rgba(59,130,246,0.10), transparent 55%),
                radial-gradient(circle at 50% 30%, #0B1120 0%, #050811 45%, #02040A 100%);
            color: var(--text);
        }
        .stApp header { background: transparent; }
        .block-container { padding-top: 1.0rem; max-width: 1520px; }
        h1,h2,h3,h4,h5,h6 {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
            letter-spacing: -0.01em;
            color: #F6FAFF;
        }
        p,label,.stCaption,[data-testid="stMarkdownContainer"] p, .stMarkdown { color: var(--muted); }
        code, pre, .mono { font-family: 'JetBrains Mono', monospace !important; }
        /* KPI / metric cards - glass + animated hover tilt */
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(18,28,48,0.78), rgba(10,16,30,0.72));
            backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 20px;
            padding: 18px 18px 14px 18px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.35), 0 0 0 1px rgba(0,245,212,0.05), 0 0 40px rgba(123,44,191,0.08);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease, border-color 0.35s ease;
            transform-style: preserve-3d;
            position: relative;
            overflow: hidden;
        }
        div[data-testid="stMetric"]::before {
            content:""; position:absolute; inset:0; border-radius:20px; padding:1px;
            background: linear-gradient(135deg, rgba(0,245,212,0.25), rgba(59,130,246,0.10), rgba(123,44,191,0.22));
            -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
            -webkit-mask-composite: xor; mask-composite: exclude; pointer-events:none;
        }
        div[data-testid="stMetric"]:hover {
            transform: perspective(1000px) rotateX(2deg) rotateY(-2deg) translateY(-4px);
            box-shadow: 0 18px 45px rgba(0,0,0,0.45), 0 0 0 1px rgba(0,245,212,0.18), 0 0 55px rgba(0,245,212,0.12);
            border-color: rgba(0,245,212,0.30);
        }
        div[data-testid="stMetric"] label {
            color:#AAB8CC !important; font-weight:600; letter-spacing:0.02em;
            font-family:'Plus Jakarta Sans','Inter',sans-serif !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color:#F7FBFF !important; font-weight:800;
            font-family:'Plus Jakarta Sans','Inter',sans-serif !important;
        }
        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(10,16,30,0.92) 0%, rgba(5,8,17,0.96) 100%);
            border-right: 1px solid rgba(255,255,255,0.10);
            box-shadow: 10px 0 40px rgba(0,0,0,0.35);
        }
        section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
        section[data-testid="stSidebar"] * { font-family:'Plus Jakarta Sans','Inter',sans-serif !important; }
        /* Inputs / selects / number inputs - frosted glass capsules */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > div,
        div[data-testid="stNumberInput"] div[data-baseweb="input"] > div,
        div[data-testid="stTextInput"] div[data-baseweb="input"] > div {
            background: rgba(15, 23, 42, 0.72) !important;
            backdrop-filter: blur(20px) !important;
            -webkit-backdrop-filter: blur(20px) !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-radius: 14px !important;
            color: #ECF3FF !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
            min-height: 46px;
        }
        div[data-baseweb="select"] > div:hover,
        div[data-testid="stTextInput"] div[data-baseweb="input"] > div:hover,
        div[data-testid="stNumberInput"] div[data-baseweb="input"] > div:hover {
            border-color: rgba(0,245,212,0.42) !important;
            box-shadow: 0 0 0 1px rgba(0,245,212,0.16), 0 0 24px rgba(0,245,212,0.10) !important;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input {
            color: #F1F6FF !important;
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        }
        /* select text */
        div[data-baseweb="select"] span { color: #EDF4FF !important; }
        div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
            background: rgba(12, 18, 32, 0.96) !important;
            border: 1px solid rgba(255,255,255,0.12) !important;
            backdrop-filter: blur(18px) !important;
        }
        /* Buttons - glowing gradient border, hover levitation */
        .stButton > button {
            position: relative;
            background: linear-gradient(rgba(15,23,42,0.88), rgba(15,23,42,0.88)) padding-box,
                        linear-gradient(135deg, #00F5D4, #3B82F6) border-box !important;
            border: 1px solid transparent !important;
            color: #F4F9FF !important;
            border-radius: 14px !important;
            padding: 0.72rem 1.15rem !important;
            font-weight: 700 !important;
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
            letter-spacing: 0.01em;
            box-shadow: 0 8px 24px rgba(0,0,0,0.28), 0 0 18px rgba(0,245,212,0.16), 0 0 28px rgba(59,130,246,0.12);
            transition: transform 0.28s ease, box-shadow 0.28s ease, filter 0.28s ease !important;
            backdrop-filter: blur(12px);
        }
        .stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 14px 34px rgba(0,0,0,0.36), 0 0 26px rgba(0,245,212,0.26), 0 0 40px rgba(59,130,246,0.20) !important;
            filter: saturate(1.08);
            color: #FFFFFF !important;
        }
        .stButton > button:active { transform: translateY(0px) !important; }
        .stButton > button[kind="primary"] {
            background: linear-gradient(rgba(8,24,38,0.92), rgba(10,18,34,0.92)) padding-box,
                        linear-gradient(135deg, #00F5D4, #3B82F6, #7B2CBF) border-box !important;
            box-shadow: 0 10px 28px rgba(0,0,0,0.30), 0 0 24px rgba(0,245,212,0.22), 0 0 36px rgba(123,44,191,0.16);
        }
        /* Tabs - frosted glass capsules */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: rgba(15, 23, 42, 0.55);
            padding: 8px;
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.14);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.05), 0 10px 30px rgba(0,0,0,0.20);
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(255,255,255,0.03);
            border-radius: 12px;
            color: #AFC0D8;
            padding: 10px 18px;
            font-weight: 700;
            font-family: 'Plus Jakarta Sans','Inter',sans-serif !important;
            border: 1px solid transparent;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(0,245,212,0.16), rgba(123,44,191,0.14)) !important;
            color: #F6FBFF !important;
            border: 1px solid rgba(0,245,212,0.28) !important;
            box-shadow: 0 0 24px rgba(0,245,212,0.10);
        }
        /* Expanders / alerts / json / plotly / containers */
        div[data-testid="stExpander"], div[data-testid="stAlert"], div[data-testid="stJson"] {
            background: rgba(15, 23, 42, 0.68) !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-radius: 18px !important;
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        }
        div[data-testid="stJson"] pre {
            font-family: 'JetBrains Mono', monospace !important;
            color: #D8E6F8 !important;
        }
        div[data-testid="stPlotlyChart"] {
            background: rgba(15, 23, 42, 0.60);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 20px; padding: 8px;
            backdrop-filter: blur(20px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.28), 0 0 35px rgba(123,44,191,0.06);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease;
        }
        div[data-testid="stPlotlyChart"]:hover {
            transform: perspective(1000px) rotateX(1deg) rotateY(-1deg) translateY(-3px);
            box-shadow: 0 18px 45px rgba(0,0,0,0.38), 0 0 45px rgba(0,245,212,0.10);
        }
        /* Risk/status glass card */
        .sentinel-glass-card {
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 20px; padding: 1.1rem 1.2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.35), 0 0 35px rgba(0,245,212,0.05);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease;
            margin-bottom: 0.9rem;
            position: relative; overflow: hidden;
        }
        .sentinel-glass-card:hover {
            transform: perspective(1000px) rotateX(2deg) rotateY(-2deg) translateY(-4px);
            box-shadow: 0 18px 45px rgba(0,0,0,0.45), 0 0 45px rgba(0,245,212,0.10);
        }
        .sentinel-risk-badge {
            display:inline-block; margin-top:0.35rem; padding:0.38rem 1rem; border-radius:999px;
            font-weight:800; letter-spacing:0.10em; font-family:'Plus Jakarta Sans',sans-serif;
            backdrop-filter: blur(10px);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease;
        }
        .sentinel-risk-badge:hover { transform: perspective(1000px) rotateX(4deg) rotateY(-4deg) translateY(-3px) scale(1.02); }
        .sentinel-kicker { color:#9AA8BF; font-size:0.74rem; text-transform:uppercase; letter-spacing:0.18em; font-weight:700; }
        .sentinel-subtle { color:#AAB8CD; font-size:0.86rem; }
        /* Animated status banners */
        @keyframes pulse-emerald {
            0%,100% { box-shadow: 0 0 0 0 rgba(0,245,212,0.10), 0 10px 30px rgba(0,0,0,0.32), 0 0 35px rgba(0,245,212,0.12); }
            50% { box-shadow: 0 0 0 6px rgba(0,245,212,0.04), 0 10px 35px rgba(0,0,0,0.34), 0 0 55px rgba(0,245,212,0.22); }
        }
        @keyframes pulse-amber {
            0%,100% { box-shadow: 0 0 0 0 rgba(245,196,81,0.10), 0 10px 30px rgba(0,0,0,0.32), 0 0 30px rgba(245,196,81,0.10); }
            50% { box-shadow: 0 0 0 6px rgba(245,196,81,0.05), 0 10px 35px rgba(0,0,0,0.34), 0 0 55px rgba(245,196,81,0.20); }
        }
        @keyframes radar-crimson {
            0% { box-shadow: 0 0 0 0 rgba(255,42,95,0.28), 0 10px 30px rgba(0,0,0,0.35), 0 0 35px rgba(255,42,95,0.18); }
            70% { box-shadow: 0 0 0 14px rgba(255,42,95,0.0), 0 10px 35px rgba(0,0,0,0.36), 0 0 65px rgba(255,42,95,0.28); }
            100% { box-shadow: 0 0 0 0 rgba(255,42,95,0.0), 0 10px 30px rgba(0,0,0,0.35), 0 0 35px rgba(255,42,95,0.18); }
        }
        .risk-banner-low { animation: pulse-emerald 2.8s ease-in-out infinite; border-color: rgba(0,245,212,0.28) !important; }
        .risk-banner-medium, .risk-banner-high { animation: pulse-amber 2.2s ease-in-out infinite; border-color: rgba(245,196,81,0.30) !important; }
        .risk-banner-critical { animation: radar-crimson 1.8s ease-out infinite; border-color: rgba(255,42,95,0.34) !important; }
        /* 3D virtual transaction card */
        .vcard-wrap { perspective: 1200px; margin: 0.25rem 0 1rem 0; }
        .vcard {
            position: relative;
            border-radius: 24px;
            padding: 24px 24px 20px 24px;
            background:
                radial-gradient(600px 220px at 10% 0%, rgba(0,245,212,0.20), transparent 45%),
                radial-gradient(500px 260px at 95% 20%, rgba(123,44,191,0.28), transparent 50%),
                linear-gradient(135deg, rgba(20,30,52,0.88), rgba(8,14,28,0.92));
            border: 1px solid rgba(255,255,255,0.16);
            backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
            box-shadow: 0 20px 50px rgba(0,0,0,0.42), 0 0 50px rgba(0,245,212,0.08), inset 0 1px 0 rgba(255,255,255,0.10);
            transform-style: preserve-3d;
            transition: transform 0.45s cubic-bezier(.2,.8,.2,1), box-shadow 0.45s ease;
            overflow: hidden;
            min-height: 220px;
        }
        .vcard:hover {
            transform: perspective(1200px) rotateX(4deg) rotateY(-6deg) translateY(-6px);
            box-shadow: 0 30px 70px rgba(0,0,0,0.50), 0 0 70px rgba(123,44,191,0.16), 0 0 40px rgba(0,245,212,0.10);
        }
        .vcard::after {
            content:""; position:absolute; top:-40%; right:-10%; width:260px; height:260px; border-radius:50%;
            background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.18), rgba(255,255,255,0.0) 65%);
            pointer-events:none;
        }
        .vcard-top { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; margin-bottom: 28px; }
        .vcard-brand { font-family:'Plus Jakarta Sans',sans-serif; font-weight:800; letter-spacing:0.16em; color:#F2F8FF; font-size:0.88rem; }
        .vcard-chip { width:52px; height:40px; border-radius:10px; background: linear-gradient(135deg, #F6D77A, #B88A2B);
            box-shadow: inset 0 1px 2px rgba(255,255,255,0.5), 0 4px 10px rgba(0,0,0,0.25); position:relative; }
        .vcard-chip::before { content:""; position:absolute; inset:8px; border:1px solid rgba(95,60,10,0.35); border-radius:6px; }
        .vcard-amount {
            font-size: 2rem; font-weight: 800; line-height:1.1; margin: 8px 0 18px 0;
            background: linear-gradient(135deg, #FFFFFF 0%, #00F5D4 45%, #7BDFFF 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
            font-family:'Plus Jakarta Sans',sans-serif;
        }
        .vcard-label { color:#9FB0C8; font-size:0.68rem; text-transform:uppercase; letter-spacing:0.16em; margin-bottom:4px; font-weight:700; }
        .vcard-value { color:#F2F7FF; font-size:0.96rem; font-weight:600; font-family:'JetBrains Mono',monospace; }
        .vcard-row { display:flex; justify-content:space-between; gap:18px; align-items:flex-end; flex-wrap:wrap; }
        .vcard-badge {
            display:inline-flex; align-items:center; gap:8px; padding:8px 12px; border-radius:999px;
            background: rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.14); color:#EAF3FF;
            font-size:0.76rem; font-weight:700; backdrop-filter: blur(10px);
        }
        .vcard-pill {
            display:inline-flex; align-items:center; padding:7px 12px; border-radius:999px; font-size:0.72rem; font-weight:800;
            letter-spacing:0.04em; border:1px solid transparent;
        }
        .pill-ok { color:#00F5D4; background:rgba(0,245,212,0.10); border-color:rgba(0,245,212,0.28); box-shadow:0 0 18px rgba(0,245,212,0.10); }
        .pill-bad { color:#FF6B8A; background:rgba(255,42,95,0.10); border-color:rgba(255,42,95,0.28); box-shadow:0 0 18px rgba(255,42,95,0.10); }
        .trust-track { width:100%; height:8px; background:rgba(255,255,255,0.10); border-radius:999px; overflow:hidden; margin-top:8px; }
        .trust-fill { height:100%; border-radius:999px; background: linear-gradient(90deg, #FF2A5F 0%, #F5C451 45%, #00F5D4 100%); box-shadow:0 0 14px rgba(0,245,212,0.25); }
        .vcard-meta-grid { display:grid; grid-template-columns: 1.2fr 1fr; gap:16px; margin-top: 14px; }
        @media (max-width: 900px) { .vcard-meta-grid { grid-template-columns: 1fr; } .vcard-amount { font-size:1.7rem; } }
        /* Progress bar */
        div[data-testid="stProgress"] > div > div {
            background: linear-gradient(90deg, #00F5D4, #3B82F6, #7B2CBF, #FF2A5F);
            box-shadow: 0 0 18px rgba(0,245,212,0.35);
        }
        div[data-testid="stProgress"] > div { background: rgba(255,255,255,0.08); border-radius: 999px; }
        </style>""")


def _render_hero_header() -> None:
    components.html(
        textwrap.dedent("""
<html><head><meta charset="utf-8"/>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
body{margin:0;background:transparent;overflow:hidden;font-family:'Plus Jakarta Sans','Inter',sans-serif;}
.wrap{position:relative;height:390px;border-radius:28px;overflow:hidden;
  background:
    radial-gradient(900px 420px at 72% 42%, rgba(0,245,212,0.16) 0%, rgba(123,44,191,0.10) 28%, rgba(8,14,28,0.0) 60%),
    radial-gradient(circle at 75% 45%, rgba(35,58,110,0.55) 0%, rgba(8,14,28,0.94) 45%, rgba(2,4,10,1) 100%);
  border:1px solid rgba(255,255,255,0.12);
  box-shadow:0 24px 70px rgba(0,0,0,0.50), 0 0 80px rgba(0,245,212,0.10), 0 0 120px rgba(123,44,191,0.10);}
.grid{position:absolute;inset:0;background-image:linear-gradient(rgba(0,245,212,0.055) 1px, transparent 1px),linear-gradient(90deg, rgba(123,44,191,0.05) 1px, transparent 1px);
  background-size:46px 46px;mask-image:radial-gradient(circle at 72% 45%, black 0%, transparent 75%);opacity:0.75;}
.glow-a{position:absolute;width:420px;height:420px;right:14%;top:2%;border-radius:50%;background:radial-gradient(circle, rgba(0,245,212,0.22), rgba(0,245,212,0.0) 68%);filter:blur(10px);}
.glow-b{position:absolute;width:340px;height:340px;right:24%;top:28%;border-radius:50%;background:radial-gradient(circle, rgba(123,44,191,0.26), rgba(123,44,191,0.0) 70%);filter:blur(12px);}
.content{position:absolute;left:42px;top:50%;transform:translateY(-50%);z-index:6;max-width:48%;}
.eyebrow{color:#95A8C2;font-size:12px;letter-spacing:0.28em;text-transform:uppercase;margin-bottom:14px;font-weight:700;}
.title{font-family:'Plus Jakarta Sans','Inter',sans-serif;font-weight:800;font-size:46px;line-height:1.04;letter-spacing:-0.01em;margin:0;
  background:linear-gradient(95deg,#F7FAFF 0%,#D7EEFF 28%,#00F5D4 58%,#A78BFA 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  filter:drop-shadow(0 0 22px rgba(0,245,212,0.16));}
.sub{margin-top:18px;color:#AAB8CD;font-size:14px;line-height:1.75;max-width:560px;font-family:'Inter',sans-serif;}
.pills{margin-top:24px;display:flex;gap:10px;flex-wrap:wrap;}
.pill{padding:9px 14px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;
  color:#E4EFFB;background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.13);backdrop-filter:blur(12px);
  box-shadow:0 0 18px rgba(0,245,212,0.08), inset 0 1px 0 rgba(255,255,255,0.10);}
.pill.live::before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:#00F5D4;margin-right:8px;vertical-align:middle;box-shadow:0 0 12px #00F5D4;}
canvas{position:absolute;inset:0;width:100%;height:100%;z-index:2;}
.float-card{position:absolute; right:40px; bottom:48px; width:290px; height:176px; z-index:7;border-radius:20px; padding:18px;
  background:radial-gradient(240px 120px at 10% 0%, rgba(0,245,212,0.24), transparent 55%),radial-gradient(220px 140px at 100% 20%, rgba(123,44,191,0.35), transparent 55%),linear-gradient(135deg, rgba(24,36,62,0.78), rgba(10,16,30,0.84));
  border:1px solid rgba(255,255,255,0.18);backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow:0 24px 55px rgba(0,0,0,0.45), 0 0 45px rgba(0,245,212,0.10), 0 0 55px rgba(123,44,191,0.14), inset 0 1px 0 rgba(255,255,255,0.16);
  transform-style:preserve-3d; transition:transform 0.18s ease-out; will-change:transform; overflow:hidden;}
.float-card::after{content:"";position:absolute;top:-30%;right:-10%;width:180px;height:180px;border-radius:50%;background:radial-gradient(circle at 30% 30%, rgba(255,255,255,0.20), rgba(255,255,255,0.0) 68%);pointer-events:none;}
.fc-top{display:flex;justify-content:space-between;align-items:flex-start;}
.fc-brand{font-size:10px;letter-spacing:0.18em;color:#EAF4FF;font-weight:800;}
.fc-chip{width:42px;height:32px;border-radius:8px;background:linear-gradient(135deg,#F6D77A,#B88A2B);box-shadow:inset 0 1px 2px rgba(255,255,255,0.55);}
.fc-label{margin-top:26px;color:#A9B9CF;font-size:9px;letter-spacing:0.16em;text-transform:uppercase;font-weight:700;}
.fc-amt{margin-top:6px;font-size:28px;font-weight:800;letter-spacing:-0.01em;background:linear-gradient(135deg,#FFFFFF,#00F5D4 55%,#C4B5FD);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.fc-row{display:flex;justify-content:space-between;align-items:flex-end;margin-top:18px;gap:10px;}
.fc-mini{font-family:'JetBrains Mono',monospace;font-size:10px;color:#DCE8F8;}
.fc-pill{padding:6px 9px;border-radius:999px;font-size:9px;font-weight:800;color:#00F5D4;background:rgba(0,245,212,0.10);border:1px solid rgba(0,245,212,0.28);box-shadow:0 0 16px rgba(0,245,212,0.10);}
.badge{position:absolute;left:42px;bottom:24px;z-index:6;padding:10px 14px;border-radius:14px;background:rgba(10,18,34,0.55);border:1px solid rgba(255,255,255,0.12);backdrop-filter:blur(12px);color:#CFE0F5;font-size:11px;letter-spacing:0.08em;font-family:'Plus Jakarta Sans','Inter',sans-serif;}
.badge span{color:#00F5D4;} .badge .meta{margin-top:4px;color:#8FA3BA;font-family:'Inter',sans-serif;letter-spacing:0.02em;}
@media (max-width: 980px){.content{max-width:62%;left:24px;}.title{font-size:32px;}.float-card{width:240px;height:160px;right:18px;bottom:58px;}.fc-amt{font-size:24px;}}
@media (max-width: 720px){.float-card{display:none;}.content{max-width:82%;}}
</style></head><body>
  <div class="wrap" id="wrap">
    <div class="grid"></div><div class="glow-a"></div><div class="glow-b"></div>
    <canvas id="c"></canvas>
    <div class="content">
      <div class="eyebrow">Fintech-grade decision intelligence</div>
      <h1 class="title">SENTINEL AI //<br>REAL-TIME FRAUD<br>INTELLIGENCE</h1>
      <div class="sub">Enterprise hybrid defense combining deterministic rules, ONNX machine learning, and real-time velocity signals for instant, auditable risk decisions.</div>
      <div class="pills"><div class="pill live">Live Scoring</div><div class="pill">Rules + ONNX</div><div class="pill">Tenant Isolated</div><div class="pill">Audit Ready</div></div>
    </div>
    <div class="float-card" id="floatCard">
      <div class="fc-top"><div class="fc-brand">SENTINEL // VIRTUAL</div><div class="fc-chip"></div></div>
      <div class="fc-label">Protected Volume</div><div class="fc-amt">$24,890.00</div>
      <div class="fc-row"><div><div class="fc-label" style="margin-top:0;">Cardholder</div><div class="fc-mini">USR_100245</div></div><div class="fc-pill">LOW RISK</div></div>
    </div>
    <div class="badge"><span>●</span> THREAT SURFACE MONITORING <div class="meta">Streaming signals • Entity linkage • Low-latency decisions</div></div>
  </div>
<script>
(function(){
  const canvas=document.getElementById('c'); const wrap=document.getElementById('wrap'); const card=document.getElementById('floatCard');
  const ctx=canvas.getContext('2d');
  let w=0,h=0,dpr=Math.min(window.devicePixelRatio||1,2),t=0,mx=0,my=0,tx=0,ty=0;
  function resize(){const r=wrap.getBoundingClientRect(); w=Math.floor(r.width); h=Math.floor(r.height);
    canvas.width=Math.floor(w*dpr); canvas.height=Math.floor(h*dpr); canvas.style.width=w+'px'; canvas.style.height=h+'px'; ctx.setTransform(dpr,0,0,dpr,0,0);}
  window.addEventListener('resize',resize); resize();
  wrap.addEventListener('mousemove',(e)=>{const r=wrap.getBoundingClientRect(); tx=((e.clientX-r.left)/r.width-0.5)*2; ty=((e.clientY-r.top)/r.height-0.5)*2;
    const cxm=(e.clientX-r.left)/r.width-0.5; const cym=(e.clientY-r.top)/r.height-0.5;
    card.style.transform=`perspective(1200px) rotateY(${cxm*14}deg) rotateX(${-cym*10}deg) translateY(-4px)`;});
  wrap.addEventListener('mouseleave',()=>{tx=0;ty=0; card.style.transform='perspective(1200px) rotateY(-8deg) rotateX(6deg) translateY(0px)';});
  card.style.transform='perspective(1200px) rotateY(-8deg) rotateX(6deg) translateY(0px)';
  const N=120, pts=[];
  for(let i=0;i<N;i++){const u=Math.random(),v=Math.random(),theta=2*Math.PI*u,phi=Math.acos(2*v-1),r=118+Math.random()*18;
    pts.push({x:r*Math.sin(phi)*Math.cos(theta), y:r*Math.sin(phi)*Math.sin(theta), z:r*Math.cos(phi), p:Math.random()*Math.PI*2, s:0.5+Math.random()*1.4, kind:Math.random()<0.16?'risk':(Math.random()<0.72?'safe':'violet')});}
  const arcs=[]; for(let i=0;i<7;i++){arcs.push({a:Math.random()*Math.PI*2,b:Math.random()*Math.PI*2,phase:Math.random()*Math.PI*2,life:Math.random()});}
  function rotY(p,a){const ca=Math.cos(a),sa=Math.sin(a); return {x:p.x*ca+p.z*sa,y:p.y,z:-p.x*sa+p.z*ca};}
  function rotX(p,a){const ca=Math.cos(a),sa=Math.sin(a); return {x:p.x,y:p.y*ca-p.z*sa,z:p.y*sa+p.z*ca};}
  function project(p,cx,cy,fov){const z=p.z+360,s=fov/z; return {x:cx+p.x*s,y:cy+p.y*s,s:s,z:z,qz:p.z};}
  function pointOnSphere(lat,lon,r){return {x:r*Math.cos(lat)*Math.cos(lon), y:r*Math.sin(lat), z:r*Math.cos(lat)*Math.sin(lon)};}
  function drawArc(cx,cy,fov,arc){
    const p1=pointOnSphere(Math.sin(arc.a)*0.9, arc.a, 128);
    const p2=pointOnSphere(Math.cos(arc.b)*0.9, arc.b+1.2, 128);
    const mid={x:(p1.x+p2.x)/2,y:(p1.y+p2.y)/2,z:(p1.z+p2.z)/2}; const mlen=Math.sqrt(mid.x*mid.x+mid.y*mid.y+mid.z*mid.z)||1;
    const ctrl={x:mid.x/mlen*170,y:mid.y/mlen*170,z:mid.z/mlen*170}; let prev=null;
    for(let i=0;i<=42;i++){const tt=i/42,omt=1-tt; let p={x:omt*omt*p1.x+2*omt*tt*ctrl.x+tt*tt*p2.x,y:omt*omt*p1.y+2*omt*tt*ctrl.y+tt*tt*p2.y,z:omt*omt*p1.z+2*omt*tt*ctrl.z+tt*tt*p2.z};
      p=rotX(rotY(p,t*0.35+mx*0.8), -0.35+my*0.5); const pr=project(p,cx,cy,fov);
      if(prev){const pulse=(Math.sin(t*2.2+arc.phase+tt*6)+1)/2; const alpha=(0.04+0.22*pulse)*(tt>arc.life-0.2&&tt<arc.life+0.2?1.8:0.45);
        ctx.beginPath(); ctx.moveTo(prev.x,prev.y); ctx.lineTo(pr.x,pr.y); ctx.strokeStyle=i%2===0?`rgba(0,245,212,${alpha})`:`rgba(123,44,191,${alpha*0.9})`; ctx.lineWidth=1.2; ctx.stroke();}
      prev=pr;}
    arc.life+=0.0035; if(arc.life>1.2){arc.life=0; arc.a=Math.random()*Math.PI*2; arc.b=Math.random()*Math.PI*2;}
  }
  function frame(){t+=0.0085; mx+=(tx-mx)*0.05; my+=(ty-my)*0.05; ctx.clearRect(0,0,w,h);
    const cx=w*0.70, cy=h*0.52, fov=560;
    const g=ctx.createRadialGradient(cx,cy,10,cx,cy,320); g.addColorStop(0,'rgba(0,245,212,0.14)'); g.addColorStop(0.35,'rgba(123,44,191,0.10)'); g.addColorStop(1,'rgba(0,0,0,0)'); ctx.fillStyle=g; ctx.fillRect(0,0,w,h);
    for(let r=0;r<3;r++){const rad=150+r*26; ctx.beginPath(); ctx.ellipse(cx,cy+18,rad*1.12,rad*0.42,-0.22+mx*0.08,0,Math.PI*2); ctx.strokeStyle=r===1?'rgba(123,44,191,0.22)':'rgba(0,245,212,0.16)'; ctx.lineWidth=1; ctx.stroke();}
    const ry=t*0.42+mx*0.9, rx=-0.38+my*0.55;
    for(let lat=-60; lat<=60; lat+=30){ctx.beginPath(); for(let lon=0; lon<=360; lon+=6){let p=pointOnSphere(lat*Math.PI/180, lon*Math.PI/180, 128); p=rotX(rotY(p,ry),rx); const pr=project(p,cx,cy,fov); if(lon===0) ctx.moveTo(pr.x,pr.y); else ctx.lineTo(pr.x,pr.y);} ctx.strokeStyle='rgba(0,245,212,0.11)'; ctx.lineWidth=1; ctx.stroke();}
    for(let lon=0; lon<360; lon+=30){ctx.beginPath(); for(let lat=-90; lat<=90; lat+=6){let p=pointOnSphere(lat*Math.PI/180, lon*Math.PI/180, 128); p=rotX(rotY(p,ry),rx); const pr=project(p,cx,cy,fov); if(lat===-90) ctx.moveTo(pr.x,pr.y); else ctx.lineTo(pr.x,pr.y);} ctx.strokeStyle=(lon%60===0)?'rgba(123,44,191,0.16)':'rgba(0,245,212,0.08)'; ctx.lineWidth=1; ctx.stroke();}
    for(const arc of arcs){ drawArc(cx,cy,fov,arc); }
    const projected=[]; for(const p of pts){let q=rotY(p,ry); q=rotX(q,rx); const pr=project(q,cx,cy,fov); projected.push({...p,...pr,qz:q.z});}
    projected.sort((a,b)=>a.z-b.z);
    for(let i=0;i<projected.length;i++){const a=projected[i]; for(let j=i+1;j<projected.length;j++){const b=projected[j]; const dx=a.x-b.x,dy=a.y-b.y,d=Math.sqrt(dx*dx+dy*dy); if(d<58){const alpha=(1-d/58)*0.20*(0.35+(a.s/700)); ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.strokeStyle=(a.kind==='risk'||b.kind==='risk')?`rgba(255,42,95,${alpha})`:(a.kind==='violet'||b.kind==='violet')?`rgba(123,44,191,${alpha})`:`rgba(0,245,212,${alpha})`; ctx.lineWidth=1; ctx.stroke();}}}
    for(const p of projected){const pulse=0.6+0.4*Math.sin(t*2.2+p.p); const rr=(1.0+p.s*0.75)*p.s*0.55; let color='0,245,212'; if(p.kind==='risk') color='255,42,95'; if(p.kind==='violet') color='167,139,250';
      const alpha=0.35+0.55*((p.qz+150)/300); ctx.beginPath(); ctx.arc(p.x,p.y,rr+2.8*pulse,0,Math.PI*2); ctx.fillStyle=`rgba(${color},${0.10*alpha})`; ctx.fill(); ctx.beginPath(); ctx.arc(p.x,p.y,rr,0,Math.PI*2); ctx.fillStyle=`rgba(${color},${0.88*alpha})`; ctx.fill();}
    ctx.beginPath(); ctx.arc(cx,cy,132,0,Math.PI*2); ctx.strokeStyle='rgba(0,245,212,0.10)'; ctx.lineWidth=8; ctx.stroke();
    ctx.beginPath(); ctx.arc(cx,cy,132,0,Math.PI*2); ctx.strokeStyle='rgba(123,44,191,0.10)'; ctx.lineWidth=2; ctx.stroke();
    requestAnimationFrame(frame);
  }
  frame();
})();
</script></body></html>
        """).strip(),
        height=400,
    )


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


def _render_risk_gauge(probability: float, risk_level: str) -> None:
    color = _risk_color(risk_level)
    value = max(0.0, min(100.0, float(probability) * 100.0))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 42, "color": "#F4FAFF", "family": "Plus Jakarta Sans"}},
            title={"text": "Fraud Risk Gauge", "font": {"size": 15, "color": "#B9C9DD", "family": "Plus Jakarta Sans"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#7F93AA", "tickfont": {"color": "#93A7BE"}},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(0,245,212,0.12)"},
                    {"range": [30, 60], "color": "rgba(245,196,81,0.10)"},
                    {"range": [60, 85], "color": "rgba(255,107,107,0.10)"},
                    {"range": [85, 100], "color": "rgba(255,42,95,0.14)"},
                ],
                "threshold": {"line": {"color": "#7B2CBF", "width": 3}, "thickness": 0.8, "value": value},
            },
        )
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=20, r=20, t=45, b=10), height=300, font={"color": "#DCE8F7", "family": "Plus Jakarta Sans"})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _top_reason_drivers(reasons: list[str], top_n: int = 5) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for reason in reasons[:top_n]:
        text = str(reason)
        feature = "Risk Signal"
        impact = 0.05
        low = text.lower()
        if "rule_hard_block" in low:
            feature, impact = "Rule Hard Block", 1.00
        elif "ip_country_mismatch" in low:
            feature, impact = "IP Country Mismatch", 0.85
        elif "device_trust" in low:
            feature, impact = "Low Device Trust", 0.75
        elif "distance" in low or "home" in low:
            feature, impact = "Distance From Home", 0.70
        elif "amount" in low:
            feature, impact = "Transaction Amount", 0.65
        elif "velocity" in low:
            feature, impact = "Velocity Spike", 0.60
        elif "merchant" in low or "crypto" in low:
            feature, impact = "Merchant Risk", 0.55
        rows.append({"Feature": feature, "Impact Score": float(impact), "Reason": text})
    return pd.DataFrame(rows)


def _render_shap_chart(reason_df: pd.DataFrame) -> None:
    if reason_df.empty:
        return
    plot_df = reason_df.copy()
    plot_df["abs_impact"] = plot_df["Impact Score"].abs()
    plot_df = plot_df.sort_values("abs_impact", ascending=True)
    colors = ["#FF2A5F" if v >= 0 else "#00F5D4" for v in plot_df["Impact Score"]]
    fig = go.Figure(
        go.Bar(
            x=plot_df["Impact Score"], y=plot_df["Feature"], orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.18)", width=1)),
            text=[f"{v:+.4f}" for v in plot_df["Impact Score"]], textposition="outside",
            textfont=dict(color="#EAF2FF", size=12, family="JetBrains Mono"),
            hovertemplate="<b>%{y}</b><br>Impact: %{x:.6f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=20, t=10, b=10), height=320,
        xaxis=dict(title="Impact Score", gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.25)", color="#B8C8DC"),
        yaxis=dict(color="#DCE8F7"), font={"color": "#DCE8F7", "family": "Plus Jakarta Sans"},
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_virtual_transaction_card(payload: dict[str, Any], result: dict[str, Any] | None = None) -> None:
    amount = float(payload.get("amount", 0.0))
    user_id = str(payload.get("user_id", "N/A"))
    card_type = str(payload.get("card_type", "unknown")).replace("_", " ").title()
    merchant = str(payload.get("merchant_category", "unknown")).replace("_", " ").title()
    device_trust = float(payload.get("device_trust_score", 0.0))
    device_pct = int(max(0.0, min(1.0, device_trust)) * 100)
    ip_match = int(payload.get("ip_country_match", 0)) == 1
    ip_label = "IP MATCH VERIFIED" if ip_match else "IP MISMATCH ALERT"
    ip_class = "pill-ok" if ip_match else "pill-bad"
    decision = str((result or {}).get("decision", "PENDING"))
    risk = str((result or {}).get("risk_level", "STANDBY"))
    risk_color = _risk_color(risk) if result else "#00F5D4"
    st.html(textwrap.dedent(f"""
<div class="vcard-wrap"><div class="vcard">
  <div class="vcard-top">
    <div><div class="vcard-brand">SENTINEL // VIRTUAL CARD</div><div style="margin-top:10px;"><span class="vcard-badge">Merchant • {merchant}</span></div></div>
    <div class="vcard-chip"></div>
  </div>
  <div class="vcard-label">Transaction Amount</div>
  <div class="vcard-amount">${amount:,.2f}</div>
  <div class="vcard-meta-grid">
    <div><div class="vcard-row">
      <div><div class="vcard-label">User ID</div><div class="vcard-value">{user_id}</div></div>
      <div><div class="vcard-label">Card Type</div><div class="vcard-value">{card_type}</div></div>
    </div></div>
    <div><div class="vcard-label">IP Status</div><div style="margin-top:6px;"><span class="vcard-pill {ip_class}">{ip_label}</span></div></div>
  </div>
  <div style="margin-top:16px;">
    <div style="display:flex; justify-content:space-between; gap:10px; align-items:center;">
      <div class="vcard-label" style="margin:0;">Device Trust</div>
      <div style="color:#DCE8F8; font-size:0.78rem; font-family:'JetBrains Mono',monospace;">{device_pct}%</div>
    </div>
    <div class="trust-track"><div class="trust-fill" style="width:{device_pct}%;"></div></div>
  </div>
  <div style="margin-top:14px; display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap;">
    <div class="sentinel-subtle" style="font-family:'JetBrains Mono',monospace;">Decision: <span style="color:{risk_color}; font-weight:700;">{decision}</span></div>
    <div class="sentinel-subtle" style="font-family:'JetBrains Mono',monospace;">Risk: <span style="color:{risk_color}; font-weight:700;">{risk}</span></div>
  </div>
</div></div>
""").strip())


def _render_result(result: dict[str, Any], tenant: Any) -> None:
    risk_level = str(result.get("risk_level", "MEDIUM")).upper()
    color = _risk_color(risk_level)
    reasons = result.get("reasons") or []
    if not isinstance(reasons, list):
        reasons = [str(reasons)]
    fraud_prob = float(result.get("fraud_probability", 0.0))
    banner_class = "risk-banner-low" if risk_level == "LOW" else ("risk-banner-critical" if risk_level == "CRITICAL" else "risk-banner-medium")

    st.subheader("Prediction")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Decision", str(result.get("decision", "N/A")))
    k2.metric("Risk Level", risk_level)
    k3.metric("Fraud Probability", f"{fraud_prob:.2%}")
    k4.metric("Latency (ms)", f"{float(result.get('latency_ms', 0.0)):.2f}")

    st.html(textwrap.dedent(f"""
<div class="sentinel-glass-card {banner_class}" style="border-color:{color}55;">
  <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap;">
    <div>
      <div class="sentinel-kicker">Decision Output</div>
      <div style="font-size:1.05rem; color:#EAF2FF; margin-top:0.2rem;">Hybrid rule + ML inference verdict</div>
      <div class="sentinel-risk-badge" style="color:{color}; border:1px solid {color}88; background:{color}14; box-shadow:0 0 24px {color}33;">{risk_level}</div>
      <div class="sentinel-subtle" style="margin-top:10px;">{', '.join(str(r) for r in reasons) if reasons else 'No active risk reasons returned.'}</div>
    </div>
    <div style="text-align:right;">
      <div class="sentinel-kicker">Fraud Probability</div>
      <div style="font-size:2rem; font-weight:800; color:#F6FAFF; font-family:'Plus Jakarta Sans',sans-serif;">{fraud_prob:.2%}</div>
      <div class="sentinel-subtle">Latency: {float(result.get('latency_ms', 0.0)):.2f} ms</div>
      <div class="sentinel-subtle">Source: {str(result.get("decision_source", "N/A"))}</div>
      <div class="sentinel-subtle">Threshold: {float(result.get('threshold_used', 0.0)):.3f} | Tenant: {tenant.custom_threshold if tenant.custom_threshold is not None else 'model default'}</div>
    </div>
  </div>
</div>
""").strip())
    st.progress(min(max(fraud_prob, 0.0), 1.0))
    if bool(result.get("is_fraud")):
        st.error(f"Flag reason: {', '.join(str(r) for r in reasons) if reasons else 'N/A'}")
    else:
        st.success("No fraud signal triggered by the current rule/model stack.")

    st.markdown("#### User Velocity Context")
    v = result.get("velocity_context", {}) if isinstance(result, dict) else {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("10m Txn Count", str(v.get("txn_count_10m", 0)))
    c2.metric("1h Txn Count", str(v.get("txn_count_1h", 0)))
    c3.metric("10m Spend (USD)", f"{float(v.get('amount_sum_10m', 0.0)):.2f}")
    c4.metric("1h Spend (USD)", f"{float(v.get('amount_sum_1h', 0.0)):.2f}")

    top_drivers = _top_reason_drivers(reasons)
    left, right = st.columns([1.05, 1.0])
    with left:
        _render_risk_gauge(fraud_prob, risk_level)
    with right:
        st.html('<div class="sentinel-glass-card" style="padding:0.6rem 0.8rem 0.2rem 0.8rem;">')
        _render_shap_chart(top_drivers)
        st.html("</div>")

    if not top_drivers.empty:
        for _, row in top_drivers.iterrows():
            impact = float(row["Impact Score"])
            chip_color = "#FF2A5F" if impact >= 0 else "#00F5D4"
            st.html(f"<div class='sentinel-subtle' style='margin:0.25rem 0;'>"
                f"<span style='color:{chip_color};font-weight:700;'>{row['Feature']}</span> "
                f"(<code style='color:{chip_color};font-family:JetBrains Mono,monospace;'>{impact:+.4f}</code>): {row['Reason']}</div>")
    st.caption("SHAP panel shows top rule/model reason drivers from the live scoring response (reason-derived).")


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
        st.subheader("Virtual Transaction Card")
        payload = {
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
        _render_virtual_transaction_card(payload, st.session_state.get("last_result"))
        with st.expander("Raw JSON Payload"):
            st.json(payload)
        st.caption("Tip: score the same user multiple times to see velocity features update per tenant.")
        rules = _render_custom_rule_builder(tenant)

    if score_clicked:
        try:
            req = _build_request(tenant.tenant_id)
            custom = _evaluate_custom_rules(req, rules)
            result = custom if custom is not None else _score_local(predictor, feature_store, tenant, req)
            st.session_state["last_result"] = result
            st.session_state["last_error"] = None
        except Exception as exc:
            st.session_state["last_error"] = str(exc)

    with right:
        if st.session_state["last_error"]:
            st.error(f"Scoring failed: {st.session_state['last_error']}")
        elif st.session_state["last_result"]:
            _render_result(st.session_state["last_result"], tenant)
            if score_clicked:
                # show alert preview when a critical block just occurred
                pass
            # Always show preview for current CRITICAL result
            req_preview = _build_request(tenant.tenant_id)
            _render_whatsapp_alert_preview(st.session_state["last_result"], req_preview)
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

    st.markdown("#### One-Click Executive Fraud Report")
    roi = _compute_roi_inputs(50000, 35.0, 2.5, tenant.plan, "USD")
    html_report = _build_executive_report_html(tenant, usage, roi, st.session_state.get(f"trial_result_{tenant.tenant_id}"))
    csv_report = _build_executive_report_csv(tenant, usage, roi)
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Executive Report (.html)",
            data=html_report.encode("utf-8"),
            file_name=f"sentinel_executive_report_{tenant.tenant_id}.html",
            mime="text/html",
            key=f"bill_dl_html_{tenant.tenant_id}",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download Audit Export (.csv)",
            data=csv_report,
            file_name=f"sentinel_executive_export_{tenant.tenant_id}.csv",
            mime="text/csv",
            key=f"bill_dl_csv_{tenant.tenant_id}",
            use_container_width=True,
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


def _currency_symbol(currency: str) -> str:
    return "LKR " if currency == "LKR" else "$"


def _fmt_money(amount: float, currency: str) -> str:
    sym = _currency_symbol(currency)
    if currency == "LKR":
        return f"{sym}{amount:,.0f}"
    return f"{sym}{amount:,.2f}"


def _tenant_custom_rules(tenant: Any) -> list[dict[str, Any]]:
    raw = getattr(tenant, "custom_rules", None) or ()
    rules: list[dict[str, Any]] = []
    for r in raw:
        if isinstance(r, dict):
            rules.append(dict(r))
    return rules


def _get_active_rules(tenant: Any) -> list[dict[str, Any]]:
    key = f"custom_rules_{tenant.tenant_id}"
    if key not in st.session_state:
        st.session_state[key] = _tenant_custom_rules(tenant)
    return st.session_state[key]


def _evaluate_custom_rules(request: TransactionRequest, rules: list[dict[str, Any]]) -> dict[str, Any] | None:
    for rule in rules:
        if not rule.get("enabled", True):
            continue
        action = str(rule.get("action", "REVIEW")).upper()
        reasons: list[str] = []
        amount_gt = rule.get("amount_gt")
        if amount_gt is not None and float(request.amount) > float(amount_gt):
            reasons.append(f"AMOUNT_GT_{float(amount_gt):.2f}")
        if rule.get("ip_mismatch") and int(request.ip_country_match) == 0:
            reasons.append("IP_COUNTRY_MISMATCH")
        cats = [str(c).lower() for c in (rule.get("merchant_categories") or [])]
        if cats and str(request.merchant_category).lower() in cats:
            reasons.append(f"MERCHANT_{str(request.merchant_category).upper()}")
        card_types = [str(c).lower() for c in (rule.get("card_types") or [])]
        if card_types and str(request.card_type).lower() in card_types:
            reasons.append(f"CARD_{str(request.card_type).upper()}")
        if not reasons:
            continue
        if action == "BLOCK":
            return {
                "fraud_probability": 0.99,
                "is_fraud": True,
                "risk_level": "CRITICAL",
                "threshold_used": 0.0,
                "top_risk_reasons": [
                    RiskFactor(
                        feature="custom_rule_block",
                        impact_score=1.0,
                        reason=f"Tenant custom rule triggered: {', '.join(reasons)}",
                    )
                ],
                "decision_source": "CUSTOM_RULE_BLOCK",
            }
        return {
            "fraud_probability": 0.72,
            "is_fraud": True,
            "risk_level": "HIGH",
            "threshold_used": 0.0,
            "top_risk_reasons": [
                RiskFactor(
                    feature="custom_rule_review",
                    impact_score=0.8,
                    reason=f"Tenant custom rule triggered review: {', '.join(reasons)}",
                )
            ],
            "decision_source": "CUSTOM_RULE_REVIEW",
        }
    return None


def _render_whatsapp_alert_preview(result: dict[str, Any], request: TransactionRequest) -> None:
    if str(result.get("risk_level")) != "CRITICAL":
        return
    msg = (
        f"🚨 SENTINEL CRITICAL ALERT\n"
        f"Txn: {request.transaction_id}\n"
        f"User: {request.user_id}\n"
        f"Amount: ${float(request.amount):,.2f}\n"
        f"Risk: {result.get('risk_level')} ({float(result.get('fraud_probability', 0.0)):.1%})\n"
        f"Reason: {(result.get('top_risk_reasons') or [None])[0].reason if (result.get('top_risk_reasons') or []) else 'N/A'}\n"
        f"Action: BLOCKED (0 friction to legitimate users)"
    )
    st.markdown("#### Instant WhatsApp / Telegram Fraud Alert (Preview)")
    st.html(textwrap.dedent(f"""
<div class="sentinel-glass-card" style="border-color:rgba(255,42,95,0.45); box-shadow:0 0 30px rgba(255,42,95,0.18);">
  <div class="sentinel-kicker">CRITICAL alert preview (no external send)</div>
  <pre style="white-space:pre-wrap;margin:10px 0 0 0;color:#F7FBFF;font-family:'JetBrains Mono',monospace;font-size:12px;line-height:1.7;">{msg}</pre>
</div>
""").strip())


def _render_custom_rule_builder(tenant: Any) -> list[dict[str, Any]]:
    st.markdown("#### No-Code Visual Rule Builder")
    st.caption("Merchant-defined rules are evaluated before ML scoring in this dashboard session (tenant-scoped).")
    rules = _get_active_rules(tenant)
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
    with c1:
        amount_gt = st.number_input("Block/Review if amount >", min_value=0.0, value=1000.0, step=50.0, key=f"rb_amt_{tenant.tenant_id}")
    with c2:
        ip_mismatch = st.checkbox("AND IP mismatch", value=True, key=f"rb_ip_{tenant.tenant_id}")
    with c3:
        action = st.selectbox("Action", ["BLOCK", "REVIEW"], key=f"rb_action_{tenant.tenant_id}")
    with c4:
        enabled = st.checkbox("Rule enabled", value=True, key=f"rb_enabled_{tenant.tenant_id}")
    cat = st.multiselect("Also trigger on categories (optional)", ["grocery","electronics","travel","dining","crypto_exchange","luxury","utilities"], default=["crypto_exchange"], key=f"rb_cat_{tenant.tenant_id}")
    card = st.multiselect("Also trigger on card types (optional)", ["debit","credit","virtual"], default=["virtual"], key=f"rb_card_{tenant.tenant_id}")
    if st.button("Save No-Code Rule", key=f"rb_save_{tenant.tenant_id}"):
        st.session_state[f"custom_rules_{tenant.tenant_id}"] = [{
            "name": "Merchant custom rule",
            "enabled": bool(enabled),
            "action": action,
            "amount_gt": float(amount_gt),
            "ip_mismatch": bool(ip_mismatch),
            "merchant_categories": cat,
            "card_types": card,
        }]
        st.success("Custom rule saved for this tenant session.")
        rules = st.session_state[f"custom_rules_{tenant.tenant_id}"]
    if rules:
        st.json(rules)
    return rules


def _compute_roi_inputs(volume: int, aov: float, fraud_rate_pct: float, plan: str, currency: str) -> dict[str, Any]:
    rate = 300.0 if currency == "LKR" else 1.0
    aov_usd = float(aov) / rate
    monthly_volume = int(volume)
    fraud_rate = max(0.0, float(fraud_rate_pct)) / 100.0
    monthly_fraud_orders = monthly_volume * fraud_rate
    monthly_loss_prevented = monthly_fraud_orders * aov_usd * 0.92  # caught/prevented
    monthly_false_positive_churn_saved = monthly_volume * 0.008 * (aov_usd * 0.35)
    plan_cost_monthly = {"starter": 199.0, "pro": 499.0, "enterprise": 1999.0}.get(plan, 499.0)
    annual_net = (monthly_loss_prevented + monthly_false_positive_churn_saved - plan_cost_monthly) * 12
    annual_cost = plan_cost_monthly * 12
    roi = ((monthly_loss_prevented + monthly_false_positive_churn_saved) * 12) / max(annual_cost, 1.0)
    return {
        "currency": currency,
        "rate": rate,
        "monthly_fraud_orders": monthly_fraud_orders,
        "monthly_loss_prevented": monthly_loss_prevented,
        "monthly_false_positive_churn_saved": monthly_false_positive_churn_saved,
        "plan_cost_monthly": plan_cost_monthly,
        "annual_net": annual_net,
        "annual_cost": annual_cost,
        "roi": roi,
        "annual_saved": (monthly_loss_prevented + monthly_false_positive_churn_saved) * 12,
    }


def _render_roi_card(metrics: dict[str, Any]) -> None:
    currency = str(metrics["currency"])
    rate = float(metrics["rate"])
    roi = float(metrics["roi"])
    saved = float(metrics["annual_saved"]) * rate
    net = float(metrics["annual_net"]) * rate
    cost = float(metrics["annual_cost"]) * rate
    st.html(textwrap.dedent(f"""
<div class="sentinel-glass-card" style="border-color:rgba(0,245,212,0.35); box-shadow:0 0 45px rgba(0,245,212,0.12), 0 18px 50px rgba(0,0,0,0.38);">
  <div class="sentinel-kicker">Annual Net Savings & ROI</div>
  <div style="font-size:2rem;font-weight:800;color:#F6FAFF;margin-top:6px;font-family:'Plus Jakarta Sans',sans-serif;">{roi:.1f}x ROI — {_fmt_money(saved, currency)} Saved Annually</div>
  <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px;">
    <div><div class="sentinel-kicker">Prevented Loss + Churn Saved</div><div style="color:#00F5D4;font-size:1.2rem;font-weight:700;">{_fmt_money(saved, currency)}</div></div>
    <div><div class="sentinel-kicker">Sentinel Plan Cost (Annual)</div><div style="color:#F5C451;font-size:1.2rem;font-weight:700;">{_fmt_money(cost, currency)}</div></div>
    <div><div class="sentinel-kicker">Net Annual Impact</div><div style="color:#A78BFA;font-size:1.2rem;font-weight:700;">{_fmt_money(net, currency)}</div></div>
  </div>
  <div class="sentinel-subtle" style="margin-top:14px;">Modeled from volume, AOV, and fraud-rate assumptions. Currency view: {currency} (USD base conversion 1 USD = {rate:,.0f} LKR).</div>
</div>
""").strip())


def _run_shadow_trial_simulation(predictor: FraudPredictor, tenant: Any, volume: int, fraud_rate_pct: float, aov_usd: float) -> dict[str, Any]:
    n = max(50, min(int(volume / 1000), 400))  # bounded simulation sample
    fraud_rate = max(0.0, min(float(fraud_rate_pct), 100.0)) / 100.0
    rng_txn = max(1, n)
    caught = 0
    caught_value = 0.0
    reviewed = 0
    for i in range(rng_txn):
        is_fraud = (i % max(1, int(round(1 / max(fraud_rate, 0.01))))) == 0 and (fraud_rate > 0)
        amount = max(5.0, aov_usd * (0.6 + ((i % 7) * 0.1)))
        req = TransactionRequest(
            transaction_id=f"TRIAL_{tenant.tenant_id}_{i}",
            user_id=f"USR_TRIAL_{i % 23}",
            timestamp=datetime.now(UTC),
            amount=amount * (6.0 if is_fraud else 1.0),
            merchant_category="crypto_exchange" if is_fraud else "grocery",
            card_type="virtual" if is_fraud else "debit",
            device_trust_score=0.12 if is_fraud else 0.92,
            ip_country_match=0 if is_fraud else 1,
            distance_from_home_km=420.0 if is_fraud else 3.0,
        )
        rule = RuleEngine.evaluate(req, hard_block_amount=tenant.hard_block_amount)
        if rule is not None:
            result = dict(rule)
        else:
            velocity = {"tx_count_1h": 12.0 if is_fraud else 1.0, "tx_count_24h": 20.0 if is_fraud else 2.0, "seconds_since_last_tx": 30.0 if is_fraud else 3600.0, "amount_to_user_avg_ratio": 8.0 if is_fraud else 1.0}
            result = predictor.predict(req, velocity, custom_threshold=tenant.custom_threshold)
        if bool(result.get("is_fraud")) or str(result.get("risk_level")) in {"HIGH", "CRITICAL"}:
            caught += 1
            caught_value += float(req.amount)
            if str(result.get("risk_level")) in {"MEDIUM", "HIGH"}:
                reviewed += 1
    # Scale sample to 14-day estimate
    scale = (volume / 2.0) / rng_txn  # 14 days ~= half month
    est_caught = int(caught * scale)
    est_value = caught_value * scale
    return {
        "sample_size": rng_txn,
        "estimated_caught_orders": est_caught,
        "estimated_caught_value_usd": est_value,
        "customer_friction_pct": 0.0,
        "reviewed_cases_sample": reviewed,
    }


def _build_executive_report_html(tenant: Any, usage: dict[str, Any], roi: dict[str, Any], trial: dict[str, Any] | None) -> str:
    trial_block = "<p>No shadow-trial simulation run in this session.</p>"
    if trial:
        trial_block = f"<p>During the 14-day passive shadow trial, Sentinel silently flagged <b>{trial['estimated_caught_orders']}</b> suspicious orders worth <b>${trial['estimated_caught_value_usd']:,.2f}</b> with <b>{trial['customer_friction_pct']:.1f}%</b> checkout friction.</p>"
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Sentinel Executive Fraud & ROI Report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#111}} .card{{border:1px solid #ddd;border-radius:10px;padding:16px;margin:12px 0}} h1,h2{{margin:0 0 8px 0}} table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ddd;padding:8px;text-align:left}}</style></head>
<body><h1>Sentinel — Executive Fraud & ROI Summary</h1>
<div class='card'><h2>Tenant</h2><table>
<tr><th>Tenant</th><td>{tenant.tenant_id}</td></tr><tr><th>Plan</th><td>{tenant.plan}</td></tr><tr><th>Rate limit</th><td>{tenant.rate_limit_per_min}/min</td></tr></table></div>
<div class='card'><h2>Usage & Risk</h2><table>
<tr><th>Total requests</th><td>{usage.get('total_requests',0)}</td></tr><tr><th>Fraud blocked</th><td>{usage.get('fraud_blocked_count',0)}</td></tr><tr><th>ML inferences</th><td>{usage.get('ml_inferences',0)}</td></tr><tr><th>Rule fast passes</th><td>{usage.get('rule_fast_passes',0)}</td></tr></table></div>
<div class='card'><h2>ROI (Modeled)</h2><table>
<tr><th>Annual saved (USD)</th><td>${float(roi['annual_saved']):,.2f}</td></tr><tr><th>Annual cost (USD)</th><td>${float(roi['annual_cost']):,.2f}</td></tr><tr><th>Net annual impact (USD)</th><td>${float(roi['annual_net']):,.2f}</td></tr><tr><th>ROI multiplier</th><td>{float(roi['roi']):.2f}x</td></tr></table></div>
<div class='card'><h2>14-Day Shadow Trial Proof</h2>{trial_block}</div>
<div class='card'><h2>Compliance & Controls</h2><ul><li>PII tokenization in audit logs (HMAC-SHA256)</li><li>Tamper-evident audit hash per decision</li><li>Tenant-isolated rate limiting and usage metering</li><li>Rule + ML hybrid scoring with explainable reasons</li></ul></div>
<p style='color:#555'>Generated at {datetime.now(UTC).isoformat()}</p></body></html>"""


def _build_executive_report_csv(tenant: Any, usage: dict[str, Any], roi: dict[str, Any]) -> str:
    rows = [
        ["tenant_id", tenant.tenant_id],
        ["plan", tenant.plan],
        ["total_requests", usage.get("total_requests", 0)],
        ["fraud_blocked_count", usage.get("fraud_blocked_count", 0)],
        ["ml_inferences", usage.get("ml_inferences", 0)],
        ["annual_saved_usd", f"{float(roi['annual_saved']):.2f}"],
        ["annual_cost_usd", f"{float(roi['annual_cost']):.2f}"],
        ["annual_net_usd", f"{float(roi['annual_net']):.2f}"],
        ["roi_multiplier", f"{float(roi['roi']):.2f}"],
    ]
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["metric", "value"])
    w.writerows(rows)
    return out.getvalue()


def _tab_roi(predictor: FraudPredictor, tenant: Any, billing: BillingMeter) -> None:
    st.subheader("ROI & Executive Insights")
    st.caption("Model business value, run a zero-risk shadow trial simulation, and export an executive report.")

    usage = billing.get_usage(tenant)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        currency = st.selectbox("Currency", ["USD", "LKR"], key=f"roi_currency_{tenant.tenant_id}")
    with c2:
        monthly_volume = st.slider("Monthly Transaction Volume", 1000, 1000000, 50000, step=1000, key=f"roi_vol_{tenant.tenant_id}")
    with c3:
        aov_default = 35.0 if currency == "USD" else 10500.0
        aov = st.number_input(f"Average Order Value ({currency})", min_value=1.0, value=float(aov_default), step=1.0, key=f"roi_aov_{tenant.tenant_id}")
    with c4:
        fraud_rate_pct = st.slider("Estimated Fraud Rate (%)", 0.1, 15.0, 2.5, step=0.1, key=f"roi_rate_{tenant.tenant_id}")

    roi = _compute_roi_inputs(monthly_volume, float(aov), float(fraud_rate_pct), tenant.plan, currency)
    _render_roi_card(roi)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### 14-Day Zero-Risk Shadow Trial Simulator")
        st.caption("Passive observe-only replay (no customer friction, no blocking in production).")
        if st.button("Run 14-Day Shadow Trial Audit", type="primary", key=f"trial_{tenant.tenant_id}"):
            aov_usd = float(aov) / (300.0 if currency == "LKR" else 1.0)
            st.session_state[f"trial_result_{tenant.tenant_id}"] = _run_shadow_trial_simulation(
                predictor, tenant, int(monthly_volume), float(fraud_rate_pct), aov_usd
            )
        trial = st.session_state.get(f"trial_result_{tenant.tenant_id}")
        if trial:
            st.html(textwrap.dedent(f"""
<div class="sentinel-glass-card" style="border-color:rgba(123,44,191,0.35); box-shadow:0 0 45px rgba(123,44,191,0.12);">
  <div class="sentinel-kicker">Shadow Trial Proof (Passive / Observe-Only)</div>
  <div style="font-size:1.1rem;color:#F4FAFF;line-height:1.7;margin-top:8px;">
    During your <b>14-day passive trial</b>, Sentinel silently caught <b>{trial['estimated_caught_orders']:,}</b> fraudulent orders worth
    <b>${trial['estimated_caught_value_usd']:,.2f}</b> with <b>{trial['customer_friction_pct']:.1f}%</b> checkout friction.
  </div>
  <div class="sentinel-subtle" style="margin-top:10px;">Sample replay: {trial['sample_size']} transactions · reviewed cases (sample): {trial['reviewed_cases_sample']}</div>
</div>
""").strip())
        else:
            st.info("Run the shadow trial audit to generate a proof-of-value card.")

    with right:
        st.markdown("#### One-Click Executive Fraud Report")
        st.caption("Download a board-ready summary for stakeholders / compliance.")
        trial = st.session_state.get(f"trial_result_{tenant.tenant_id}")
        html_report = _build_executive_report_html(tenant, usage, roi, trial)
        csv_report = _build_executive_report_csv(tenant, usage, roi)
        st.download_button(
            "Download Executive Report (.html)",
            data=html_report.encode("utf-8"),
            file_name=f"sentinel_executive_report_{tenant.tenant_id}.html",
            mime="text/html",
            key=f"dl_html_{tenant.tenant_id}",
            use_container_width=True,
        )
        st.download_button(
            "Download Audit Export (.csv)",
            data=csv_report,
            file_name=f"sentinel_executive_export_{tenant.tenant_id}.csv",
            mime="text/csv",
            key=f"dl_csv_{tenant.tenant_id}",
            use_container_width=True,
        )
        st.markdown("##### Top Threat Vectors (Current Plan)")
        st.markdown("- Crypto/virtual-card velocity bursts\n- IP country mismatch + low device trust\n- High-ticket anomaly spikes\n- Cross-account device/linkage fraud rings")


def main() -> None:
    st.set_page_config(page_title="Sentinel Fraud SaaS Portal", page_icon="🛡️", layout="wide")
    _init_state()
    _inject_luxury_css()
    _render_hero_header()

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

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Tab 1: Real-Time Risk Scorer",
            "Tab 2: Analyst Review Queue (HITL)",
            "Tab 3: Usage & Billing Portal",
            "Tab 4: Gateway & Webhook Simulator",
            "Tab 5: ROI & Executive Insights",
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
    with tab5:
        _tab_roi(predictor, tenant, billing)


if __name__ == "__main__":
    main()



