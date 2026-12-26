from __future__ import annotations

# ruff: noqa: E501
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
        "LOW": "#00F5D4",
        "MEDIUM": "#F5C451",
        "HIGH": "#FF6B6B",
        "CRITICAL": "#FF2A5F",
    }.get(risk_level, "#94a3b8")


def _inject_luxury_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Inter:wght@400;500;600;700&display=swap');
        :root {
            --bg-0:#050811; --bg-1:#0B1120; --glass:rgba(17,25,40,0.65);
            --glass-strong:rgba(17,25,40,0.82); --border:rgba(255,255,255,0.12);
            --text:#E8EEF8; --muted:#9AA8BF; --cyan:#00F5D4; --gold:#D4AF37; --danger:#FF2A5F;
        }
        .stApp {
            background:
                radial-gradient(1200px 700px at 15% -10%, rgba(0,245,212,0.12), transparent 55%),
                radial-gradient(900px 500px at 85% 0%, rgba(212,175,55,0.10), transparent 50%),
                radial-gradient(circle at 50% 30%, #0B1120 0%, #050811 45%, #02040A 100%);
            color: var(--text);
            font-family: 'Inter', sans-serif;
        }
        .stApp header { background: transparent; }
        .block-container { padding-top: 1.1rem; max-width: 1500px; }
        h1,h2,h3,h4 { font-family:'Orbitron','Inter',sans-serif; letter-spacing:0.03em; color:#F4F7FB; }
        p,label,.stCaption,[data-testid="stMarkdownContainer"] p { color: var(--muted); }

        /* Glass KPI metric cards */
        div[data-testid="stMetric"] {
            background: var(--glass);
            backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--border); border-radius: 18px;
            padding: 18px 18px 14px 18px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.35), 0 0 0 1px rgba(0,245,212,0.04), 0 0 35px rgba(0,245,212,0.06);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease, border-color 0.35s ease;
            transform-style: preserve-3d;
        }
        div[data-testid="stMetric"]:hover {
            transform: perspective(1000px) rotateX(2deg) rotateY(-2deg) translateY(-4px);
            box-shadow: 0 18px 45px rgba(0,0,0,0.45), 0 0 0 1px rgba(0,245,212,0.18), 0 0 45px rgba(0,245,212,0.12);
            border-color: rgba(0,245,212,0.28);
        }
        div[data-testid="stMetric"] label { color:#AAB7CC !important; font-weight:600; letter-spacing:0.02em; }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#F6FAFF !important; font-weight:700; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(10,16,30,0.92) 0%, rgba(5,8,17,0.96) 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
            box-shadow: 10px 0 40px rgba(0,0,0,0.35);
        }
        section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] label { color:#C8D5E8; }

        /* Inputs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > div,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextInput"] input {
            background: rgba(10,18,32,0.72) !important;
            border: 1px solid rgba(255,255,255,0.10) !important;
            color: #ECF3FF !important; border-radius: 12px !important; backdrop-filter: blur(10px);
        }
        div[data-baseweb="select"] > div:hover,
        div[data-testid="stTextInput"] input:hover,
        div[data-testid="stNumberInput"] input:hover {
            border-color: rgba(0,245,212,0.35) !important;
            box-shadow: 0 0 0 1px rgba(0,245,212,0.15), 0 0 20px rgba(0,245,212,0.08);
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, rgba(0,245,212,0.16), rgba(212,175,55,0.10));
            color: #F2F8FF; border: 1px solid rgba(0,245,212,0.28); border-radius: 14px;
            padding: 0.7rem 1.1rem; font-weight: 600; letter-spacing: 0.02em;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 24px rgba(0,0,0,0.28), 0 0 24px rgba(0,245,212,0.08);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease, border-color 0.35s ease;
            transform-style: preserve-3d;
        }
        .stButton > button:hover {
            transform: perspective(1000px) rotateX(2deg) rotateY(-2deg) translateY(-4px);
            border-color: rgba(0,245,212,0.55);
            box-shadow: 0 14px 36px rgba(0,0,0,0.38), 0 0 35px rgba(0,245,212,0.18);
            color:#FFFFFF;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, rgba(0,245,212,0.28), rgba(0,140,255,0.18));
            border-color: rgba(0,245,212,0.55);
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px; background: rgba(10,16,30,0.45); padding: 8px; border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.08); backdrop-filter: blur(12px);
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(255,255,255,0.02); border-radius: 12px; color:#AFC0D8;
            padding: 10px 16px; font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(0,245,212,0.18), rgba(212,175,55,0.10)) !important;
            color:#F5FBFF !important; border: 1px solid rgba(0,245,212,0.25);
            box-shadow: 0 0 24px rgba(0,245,212,0.10);
        }

        /* Expanders / alerts / json / plotly containers */
        div[data-testid="stExpander"], div[data-testid="stAlert"], div[data-testid="stJson"] {
            background: rgba(13,20,36,0.62) !important;
            border: 1px solid rgba(255,255,255,0.10); border-radius: 16px;
            backdrop-filter: blur(14px); box-shadow: 0 8px 28px rgba(0,0,0,0.25);
        }
        div[data-testid="stPlotlyChart"] {
            background: rgba(13,20,36,0.55); border: 1px solid rgba(255,255,255,0.10);
            border-radius: 18px; padding: 8px; backdrop-filter: blur(14px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.28), 0 0 35px rgba(0,245,212,0.05);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease;
        }
        div[data-testid="stPlotlyChart"]:hover {
            transform: perspective(1000px) rotateX(1deg) rotateY(-1deg) translateY(-3px);
            box-shadow: 0 18px 45px rgba(0,0,0,0.38), 0 0 45px rgba(0,245,212,0.10);
        }

        /* Risk badge / glass card */
        .sentinel-glass-card {
            background: rgba(17,25,40,0.65); backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(255,255,255,0.12); border-radius: 18px; padding: 1rem 1.1rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.35), 0 0 35px rgba(0,245,212,0.06);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease; margin-bottom: 0.9rem;
        }
        .sentinel-glass-card:hover {
            transform: perspective(1000px) rotateX(2deg) rotateY(-2deg) translateY(-4px);
            box-shadow: 0 18px 45px rgba(0,0,0,0.45), 0 0 45px rgba(0,245,212,0.10);
        }
        .sentinel-risk-badge {
            display:inline-block; margin-top:0.35rem; padding:0.35rem 0.9rem; border-radius:999px;
            font-weight:800; letter-spacing:0.08em; font-family:'Orbitron',sans-serif;
            backdrop-filter: blur(10px);
            transition: transform 0.35s cubic-bezier(.2,.8,.2,1), box-shadow 0.35s ease;
        }
        .sentinel-risk-badge:hover { transform: perspective(1000px) rotateX(4deg) rotateY(-4deg) translateY(-3px) scale(1.02); }
        .sentinel-kicker { color:#9AA8BF; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.16em; }
        .sentinel-subtle { color:#AAB8CD; font-size:0.85rem; }

        /* Progress bar */
        div[data-testid="stProgress"] > div > div {
            background: linear-gradient(90deg, #00F5D4, #D4AF37, #FF2A5F);
            box-shadow: 0 0 18px rgba(0,245,212,0.35);
        }
        div[data-testid="stProgress"] > div { background: rgba(255,255,255,0.08); border-radius: 999px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_header() -> None:
    components.html(
        """
        <!DOCTYPE html><html><head><meta charset="utf-8"/>
        <style>
          html,body{margin:0;padding:0;background:transparent;overflow:hidden;font-family:Inter,Arial,sans-serif;}
          #wrap{position:relative;height:340px;border-radius:24px;overflow:hidden;
            background:
              radial-gradient(900px 400px at 20% 10%, rgba(0,245,212,0.16), transparent 55%),
              radial-gradient(700px 350px at 80% 20%, rgba(212,175,55,0.14), transparent 55%),
              linear-gradient(135deg, rgba(8,14,28,0.95), rgba(3,6,14,0.98));
            border:1px solid rgba(255,255,255,0.12);
            box-shadow:0 20px 60px rgba(0,0,0,0.45), inset 0 0 0 1px rgba(0,245,212,0.06), 0 0 80px rgba(0,245,212,0.08);}
          canvas{position:absolute;inset:0;width:100%;height:100%;display:block;}
          .overlay{position:absolute;inset:0;display:flex;align-items:center;justify-content:space-between;padding:28px 34px;pointer-events:none;}
          .glass-title{max-width:58%;padding:22px 26px;border-radius:20px;background:rgba(12,20,38,0.38);
            border:1px solid rgba(255,255,255,0.14);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);
            box-shadow:0 10px 40px rgba(0,0,0,0.35), 0 0 40px rgba(0,245,212,0.08);}
          .kicker{color:#8FEFE3;font-size:12px;letter-spacing:0.28em;text-transform:uppercase;margin-bottom:10px;font-weight:700;}
          .title{margin:0;color:#F5FAFF;font-size:34px;line-height:1.1;font-weight:800;letter-spacing:0.06em;text-shadow:0 0 30px rgba(0,245,212,0.18);}
          .title span{color:#00F5D4;}
          .sub{margin-top:12px;color:#B8C7DB;font-size:13px;line-height:1.7;max-width:760px;}
          .status{align-self:flex-start;margin-top:10px;padding:14px 16px;border-radius:16px;background:rgba(8,16,30,0.42);
            border:1px solid rgba(255,255,255,0.12);backdrop-filter:blur(14px);color:#DCE8F7;min-width:220px;box-shadow:0 10px 30px rgba(0,0,0,0.25);}
          .status .dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#00F5D4;box-shadow:0 0 14px #00F5D4;margin-right:8px;vertical-align:middle;}
          .status .label{font-size:11px;color:#9FB1C8;letter-spacing:0.16em;text-transform:uppercase;}
          .status .value{margin-top:8px;font-size:14px;font-weight:700;color:#F3F8FF;}
          .status .meta{margin-top:8px;font-size:11px;color:#AFC0D6;line-height:1.7;}
          @media (max-width:900px){#wrap{height:360px;}.overlay{flex-direction:column;align-items:flex-start;gap:14px;}.glass-title{max-width:100%;}.title{font-size:26px;}.status{align-self:stretch;min-width:unset;}}
        </style></head>
        <body>
          <div id="wrap">
            <canvas id="c"></canvas>
            <div class="overlay">
              <div class="glass-title">
                <div class="kicker">Sentinel Command Console</div>
                <h1 class="title">SENTINEL AI <span>//</span> REAL-TIME FRAUD INTELLIGENCE</h1>
                <div class="sub">Adaptive risk orchestration across transactions, devices, and fraud rings. Real-time scoring, analyst oversight, and tenant-aware controls in a unified glass command surface.</div>
              </div>
              <div class="status">
                <div class="label"><span class="dot"></span>Live Mesh Status</div>
                <div class="value">3D Threat Graph Active</div>
                <div class="meta">Streaming signals • Entity linkage • Low-latency decisions</div>
              </div>
            </div>
          </div>
        <script>
        (function(){
          const canvas=document.getElementById('c'); const wrap=document.getElementById('wrap'); const ctx=canvas.getContext('2d');
          let w=0,h=0,dpr=Math.min(window.devicePixelRatio||1,2),t=0,mx=0,my=0,tx=0,ty=0;
          function resize(){const r=wrap.getBoundingClientRect(); w=Math.floor(r.width); h=Math.floor(r.height);
            canvas.width=Math.floor(w*dpr); canvas.height=Math.floor(h*dpr); canvas.style.width=w+'px'; canvas.style.height=h+'px'; ctx.setTransform(dpr,0,0,dpr,0,0);}
          window.addEventListener('resize',resize); resize();
          wrap.addEventListener('mousemove',(e)=>{const r=wrap.getBoundingClientRect(); tx=((e.clientX-r.left)/r.width-0.5)*2; ty=((e.clientY-r.top)/r.height-0.5)*2;});
          wrap.addEventListener('mouseleave',()=>{tx=0;ty=0;});
          const N=90, pts=[];
          for(let i=0;i<N;i++){const u=Math.random(),v=Math.random(),theta=2*Math.PI*u,phi=Math.acos(2*v-1),r=105+Math.random()*28;
            pts.push({x:r*Math.sin(phi)*Math.cos(theta), y:r*Math.sin(phi)*Math.sin(theta), z:r*Math.cos(phi), p:Math.random()*Math.PI*2, s:0.6+Math.random()*1.6, kind:Math.random()<0.18?'risk':(Math.random()<0.5?'safe':'gold')});}
          function rotY(p,a){const ca=Math.cos(a),sa=Math.sin(a); return {x:p.x*ca+p.z*sa,y:p.y,z:-p.x*sa+p.z*ca};}
          function rotX(p,a){const ca=Math.cos(a),sa=Math.sin(a); return {x:p.x,y:p.y*ca-p.z*sa,z:p.y*sa+p.z*ca};}
          function project(p,cx,cy,fov){const z=p.z+340,s=fov/z; return {x:cx+p.x*s,y:cy+p.y*s,s:s,z:z,qz:p.z};}
          function drawShield(cx,cy,scale,alpha){ctx.save();ctx.translate(cx,cy);ctx.scale(scale,scale);ctx.beginPath();
            ctx.moveTo(0,-110);ctx.lineTo(78,-72);ctx.lineTo(78,10);ctx.quadraticCurveTo(70,72,0,118);ctx.quadraticCurveTo(-70,72,-78,10);ctx.lineTo(-78,-72);ctx.closePath();
            const grad=ctx.createLinearGradient(0,-120,0,120); grad.addColorStop(0,'rgba(0,245,212,'+(0.22*alpha)+')'); grad.addColorStop(0.5,'rgba(120,180,255,'+(0.08*alpha)+')'); grad.addColorStop(1,'rgba(212,175,55,'+(0.18*alpha)+')');
            ctx.fillStyle=grad; ctx.fill(); ctx.strokeStyle='rgba(0,245,212,'+(0.55*alpha)+')'; ctx.lineWidth=2; ctx.shadowColor='rgba(0,245,212,0.8)'; ctx.shadowBlur=18; ctx.stroke();
            ctx.shadowBlur=0; ctx.strokeStyle='rgba(255,255,255,'+(0.18*alpha)+')'; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(0,-86);ctx.lineTo(58,-56);ctx.lineTo(58,10);ctx.quadraticCurveTo(52,58,0,92);ctx.quadraticCurveTo(-52,58,-58,10);ctx.lineTo(-58,-56);ctx.closePath(); ctx.stroke();
            ctx.strokeStyle='rgba(240,250,255,'+(0.75*alpha)+')'; ctx.lineWidth=2.2; ctx.beginPath(); if(ctx.roundRect){ctx.roundRect(-20,-5,40,34,8);} else {ctx.rect(-20,-5,40,34);} ctx.stroke();
            ctx.beginPath(); ctx.arc(0,-10,14,Math.PI,0); ctx.stroke(); ctx.beginPath(); ctx.arc(0,12,2.8,0,Math.PI*2); ctx.fillStyle='rgba(0,245,212,'+(0.9*alpha)+')'; ctx.fill(); ctx.restore();}
          function frame(){t+=0.008; mx+=(tx-mx)*0.04; my+=(ty-my)*0.04; ctx.clearRect(0,0,w,h);
            const cx=w*0.70, cy=h*0.52, fov=520;
            const g=ctx.createRadialGradient(cx,cy,10,cx,cy,280); g.addColorStop(0,'rgba(0,245,212,0.10)'); g.addColorStop(0.45,'rgba(64,120,255,0.05)'); g.addColorStop(1,'rgba(0,0,0,0)'); ctx.fillStyle=g; ctx.fillRect(0,0,w,h);
            for(let r=0;r<3;r++){const rad=130+r*28; ctx.beginPath(); ctx.ellipse(cx,cy+20,rad*1.15,rad*0.42,-0.25+mx*0.08,0,Math.PI*2); ctx.strokeStyle=r===1?'rgba(212,175,55,0.18)':'rgba(0,245,212,0.14)'; ctx.lineWidth=1; ctx.stroke();}
            const projected=[]; const ry=t*0.55+mx*0.8, rx=-0.35+my*0.5;
            for(const p of pts){let q=rotY(p,ry); q=rotX(q,rx); const pr=project(q,cx,cy,fov); projected.push({...p,...pr,qz:q.z});}
            projected.sort((a,b)=>a.z-b.z);
            for(let i=0;i<projected.length;i++){const a=projected[i]; for(let j=i+1;j<projected.length;j++){const b=projected[j]; const dx=a.x-b.x,dy=a.y-b.y,d=Math.sqrt(dx*dx+dy*dy); if(d<72){const alpha=(1-d/72)*0.22*(0.35+(a.s/620)); ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.strokeStyle=(a.kind==='risk'||b.kind==='risk')?`rgba(255,42,95,${alpha})`:`rgba(0,245,212,${alpha})`; ctx.lineWidth=1; ctx.stroke();}}}
            for(const p of projected){const pulse=0.6+0.4*Math.sin(t*2+p.p); const r=(1.2+p.s*0.8)*p.s*0.55; let color='0,245,212'; if(p.kind==='risk') color='255,42,95'; if(p.kind==='gold') color='212,175,55'; const alpha=0.35+0.55*((p.qz+140)/280);
              ctx.beginPath(); ctx.arc(p.x,p.y,r+2.5*pulse,0,Math.PI*2); ctx.fillStyle=`rgba(${color},${0.10*alpha})`; ctx.fill();
              ctx.beginPath(); ctx.arc(p.x,p.y,r,0,Math.PI*2); ctx.fillStyle=`rgba(${color},${0.85*alpha})`; ctx.fill();}
            drawShield(cx,cy,1.0+Math.sin(t*0.8)*0.01,1);
            for(let i=0;i<10;i++){const px=(w*0.08)+((i*37)%(w*0.35))+Math.sin(t*0.8+i)*18; const py=(h*0.18)+((i*53)%(h*0.68))+Math.cos(t*0.6+i)*10; ctx.beginPath(); ctx.arc(px,py,1.6,0,Math.PI*2); ctx.fillStyle=i%3===0?'rgba(255,42,95,0.55)':'rgba(0,245,212,0.45)'; ctx.fill(); ctx.beginPath(); ctx.moveTo(px-30,py); ctx.lineTo(px,py); ctx.strokeStyle=i%3===0?'rgba(255,42,95,0.10)':'rgba(0,245,212,0.10)'; ctx.stroke();}
            requestAnimationFrame(frame);
          }
          frame();
        })();
        </script></body></html>
        """,
        height=360,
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
            number={"suffix": "%", "font": {"size": 42, "color": "#F4FAFF", "family": "Orbitron"}},
            title={"text": "Fraud Risk Gauge", "font": {"size": 16, "color": "#B9C9DD"}},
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
                "threshold": {
                    "line": {"color": "#D4AF37", "width": 3},
                    "thickness": 0.8,
                    "value": value,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=45, b=10),
        height=290,
        font={"color": "#DCE8F7", "family": "Inter"},
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_shap_chart(reason_df: pd.DataFrame) -> None:
    if reason_df.empty:
        return
    plot_df = reason_df.copy()
    plot_df["abs_impact"] = plot_df["Impact Score"].abs()
    plot_df = plot_df.sort_values("abs_impact", ascending=True)
    colors = ["#FF2A5F" if v >= 0 else "#00F5D4" for v in plot_df["Impact Score"]]
    fig = go.Figure(
        go.Bar(
            x=plot_df["Impact Score"],
            y=plot_df["Feature"],
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="rgba(255,255,255,0.18)", width=1),
            ),
            text=[f"{v:+.4f}" for v in plot_df["Impact Score"]],
            textposition="outside",
            textfont=dict(color="#EAF2FF", size=12),
            hovertemplate="<b>%{y}</b><br>Impact: %{x:.6f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=10, b=10),
        height=320,
        xaxis=dict(
            title="Impact Score",
            gridcolor="rgba(255,255,255,0.08)",
            zerolinecolor="rgba(255,255,255,0.25)",
            color="#B8C8DC",
        ),
        yaxis=dict(color="#DCE8F7"),
        font={"color": "#DCE8F7", "family": "Inter"},
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _render_result(result: dict, tenant: Any) -> None:
    risk = result["risk_level"]
    color = _risk_color(risk)
    prob_pct = result["fraud_probability"] * 100
    glow = "rgba(0,245,212,0.28)" if risk == "LOW" else "rgba(255,42,95,0.30)"

    st.subheader("Prediction")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fraud Probability", f"{prob_pct:.2f}%")
    m2.metric("ONNX/Decision Latency", f"{result['latency_ms']:.2f} ms")
    m3.metric("Decision", "FRAUD" if result["is_fraud"] else "LEGIT")
    m4.metric("Decision Source", str(result.get("decision_source", "ML_ONNX")))

    tenant_threshold = (
        tenant.custom_threshold if tenant.custom_threshold is not None else "model default"
    )
    threshold_line = (
        "threshold=" + f"{result['threshold_used']:.3f}"
        + " | tenant_threshold=" + str(tenant_threshold)
    )
    badge_style = (
        f"color:{color};background:rgba(255,255,255,0.04);border:1px solid {color};"
        f"box-shadow:0 0 20px {glow}, inset 0 0 12px rgba(255,255,255,0.03);"
    )
    st.markdown(
        f"""
        <div class="sentinel-glass-card">
          <div class="sentinel-kicker">Risk Tier</div>
          <div class="sentinel-risk-badge" style="{badge_style}">{risk}</div>
          <div class="sentinel-subtle" style="margin-top:0.75rem;">{threshold_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_risk_gauge(result["fraud_probability"], risk)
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
        _render_shap_chart(reason_df)
        for _, row in reason_df.iterrows():
            impact = float(row["Impact Score"])
            chip_color = "#FF2A5F" if impact >= 0 else "#00F5D4"
            st.markdown(
                f"<div class='sentinel-subtle' style='margin:0.25rem 0;'>"
                f"<span style='color:{chip_color};font-weight:700;'>{row['Feature']}</span> "
                f"(<code style='color:{chip_color};'>+{impact:.4f}</code>): {row['Reason']}</div>",
                unsafe_allow_html=True,
            )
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
