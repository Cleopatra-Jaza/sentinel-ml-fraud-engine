from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from urllib import request as urlrequest

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import HTMLResponse
from fastapi.security import APIKeyHeader
from loguru import logger
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from sqlalchemy import text

from src.api.bandit import BANDIT_EXPLORATION_DECISIONS_TOTAL, ExplorationPolicy
from src.api.billing import TENANT_API_REQUESTS_TOTAL, BillingMeter
from src.api.database import (
    init_db,
    persist_analyst_feedback,
    persist_inference_audit_log,
    session_scope,
)
from src.api.entity_graph import EntityGraphEngine
from src.api.feature_store import OnlineFeatureStore
from src.api.idempotency import (
    IdempotencyGuard,
    _json_to_response,
    _response_to_json,
)
from src.api.outbox import AsyncAuditOutbox
from src.api.predictor import FraudPredictor
from src.api.rules import RuleEngine
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    BillingCheckoutRequest,
    BillingCheckoutResponse,
    BillingPaymentWebhookRequest,
    BillingPaymentWebhookResponse,
    BillingUsageResponse,
    FeedbackRequest,
    FeedbackResponse,
    GatewayWebhookRequest,
    GatewayWebhookResponse,
    HealthResponse,
    PredictionResponse,
    RiskFactor,
    TransactionRequest,
)
from src.api.security import hash_pii
from src.api.tenants import TenantConfig, TenantRateLimiter, TenantRegistry
from src.features.engineering import ALL_MODEL_FEATURES
from src.utils.config import load_config

_JSONL_MAX_BYTES = 25 * 1024 * 1024  # 25 MB


def _rotate_jsonl(path: Path) -> None:
    """Rotate the JSONL audit file when it exceeds 25 MB."""
    try:
        if path.exists() and path.stat().st_size >= _JSONL_MAX_BYTES:
            rotated = path.with_suffix(path.suffix + f".{int(time.time())}.rotated")
            path.replace(rotated)
    except Exception:
        # Never let rotation failures break the hot path.
        pass


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _rotate_jsonl(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _risk_level(probability: float) -> str:
    if probability >= 0.85:
        return "CRITICAL"
    if probability >= 0.60:
        return "HIGH"
    if probability >= 0.30:
        return "MEDIUM"
    return "LOW"


FRAUD_PREDICTIONS_TOTAL = Counter(
    "fraud_predictions_total",
    "Total fraud prediction decisions by risk level",
    ["risk_level"],
)
SHADOW_DISAGREEMENTS_TOTAL = Counter(
    "shadow_disagreements_total",
    "Total champion vs challenger decision disagreements in shadow mode",
)
ANALYST_FEEDBACK_TOTAL = Counter(
    "analyst_feedback_total",
    "Total analyst-verified ground-truth feedback labels",
    ["label"],
)
# Imported for registration at module import time.
_TENANT_API_REQUESTS_TOTAL = TENANT_API_REQUESTS_TOTAL
_BANDIT_EXPLORATION_DECISIONS_TOTAL = BANDIT_EXPLORATION_DECISIONS_TOTAL
GATEWAY_WEBHOOK_EVENTS_TOTAL = Counter(
    "gateway_webhook_events_total",
    "Total gateway webhook events by provider and decision",
    ["provider", "decision"],
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _webhook_secret() -> str:
    return os.getenv("SENTINEL_WEBHOOK_SECRET", "dev-webhook-secret")


PLAN_PRICES_USD: dict[str, float] = {"pro": 499.0, "enterprise": 1999.0}


def _checkout_secret(provider: str) -> str:
    if provider == "stripe":
        return os.getenv("STRIPE_WEBHOOK_SECRET", "dev-stripe-webhook-secret")
    return os.getenv("PAYHERE_MERCHANT_SECRET", "dev-payhere-secret")


def _billing_signature(
    *,
    provider: str,
    session_id: str,
    tenant_id: str,
    target_plan: str,
    amount_usd: float,
    currency: str,
    status: str = "pending",
) -> str:
    # Signature covers stable session identity fields (status is carried separately).
    secret = _checkout_secret(provider)
    canonical = "|".join(
        [
            provider,
            session_id,
            tenant_id,
            target_plan,
            f"{amount_usd:.2f}",
            currency.upper(),
        ]
    )
    return hmac.new(secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def _payhere_hashes(
    *, order_id: str, amount_usd: float, currency: str
) -> tuple[str, str, str]:
    merchant_id = os.getenv("PAYHERE_MERCHANT_ID", "1211149")
    merchant_secret = _checkout_secret("payhere")
    amount_fmt = f"{amount_usd:.2f}"
    secret_hash = hashlib.md5(merchant_secret.encode("utf-8")).hexdigest().upper()  # noqa: S324
    md5_hash = hashlib.md5(  # noqa: S324
        f"{merchant_id}{order_id}{amount_fmt}{currency.upper()}{secret_hash}".encode()
    ).hexdigest().upper()
    sha256_hash = hashlib.sha256(
        f"{merchant_id}|{order_id}|{amount_fmt}|{currency.upper()}|{merchant_secret}".encode()
    ).hexdigest()
    return merchant_id, md5_hash, sha256_hash


def _stripe_metadata(
    *, tenant_id: str, target_plan: str, session_id: str, amount_usd: float, currency: str
) -> dict[str, str]:
    return {
        "tenant_id": tenant_id,
        "target_plan": target_plan,
        "session_id": session_id,
        "amount_usd": f"{amount_usd:.2f}",
        "currency": currency.upper(),
        "product": "sentinel_saas_plan",
    }


def _dispatch_critical_alert(
    tenant: TenantConfig, response: PredictionResponse, request_payload: dict[str, Any]
) -> None:
    if not tenant.webhook_url or response.risk_level != "CRITICAL":
        return
    payload = {
        "event": "fraud.alert.critical",
        "sent_at_utc": datetime.now(UTC).isoformat(),
        "tenant_id": tenant.tenant_id,
        "plan": tenant.plan,
        "transaction_id": response.transaction_id,
        "user_token": hash_pii(response.user_id),
        "risk_level": response.risk_level,
        "fraud_probability": response.fraud_probability,
        "is_fraud": response.is_fraud,
        "decision_source": response.decision_source,
        "threshold_used": response.threshold_used,
        "amount": request_payload.get("amount"),
        "merchant_category": request_payload.get("merchant_category"),
    }
    body = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    signature = hmac.new(_webhook_secret().encode("utf-8"), body, hashlib.sha256).hexdigest()
    req = urlrequest.Request(
        tenant.webhook_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-Sentinel-Signature": f"sha256={signature}",
            "X-Sentinel-Event": "fraud.alert.critical",
        },
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=2) as resp:  # noqa: S310 - tenant-configured URL
            resp.read()
    except Exception as exc:
        logger.warning(f"Critical alert webhook dispatch failed for {tenant.tenant_id}: {exc}")


def _schedule_critical_alert(
    app: FastAPI,
    tenant: TenantConfig,
    response: PredictionResponse,
    request_payload: dict[str, Any],
) -> None:
    if not tenant.webhook_url or response.risk_level != "CRITICAL":
        return
    executor: ThreadPoolExecutor = app.state.webhook_executor
    try:
        executor.submit(_dispatch_critical_alert, tenant, response, dict(request_payload))
    except Exception as exc:
        logger.warning(f"Failed to schedule webhook alert: {exc}")


async def require_tenant(
    request: Request, api_key: str | None = Security(api_key_header)
) -> TenantConfig:
    registry: TenantRegistry = request.app.state.tenant_registry
    tenant = registry.resolve(api_key)
    if tenant is None:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    limiter: TenantRateLimiter = request.app.state.rate_limiter
    feature_store: OnlineFeatureStore = request.app.state.feature_store
    allowed, remaining = await limiter.check_and_consume(
        tenant, redis_client=feature_store.redis_client
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for tenant {tenant.tenant_id}",
            headers={"Retry-After": "60", "X-RateLimit-Remaining": str(remaining)},
        )
    request.state.tenant = tenant
    return tenant


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = load_config("configs/config.yaml")
    app.state.settings = cfg
    app.state.tenant_registry = TenantRegistry("configs/tenants.json")
    app.state.rate_limiter = TenantRateLimiter()
    engine, session_factory = init_db()
    app.state.db_engine = engine
    app.state.db_session_factory = session_factory
    app.state.billing_meter = BillingMeter(
        "data/processed/tenant_usage.json", session_factory=session_factory
    )
    app.state.webhook_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="webhook")
    app.state.exploration_policy = ExplorationPolicy()
    app.state.audit_outbox = AsyncAuditOutbox(maxsize=2000, workers=1)
    app.state.idempotency_guard = IdempotencyGuard(max_keys=10_000, ttl_seconds=86400)

    feature_store = OnlineFeatureStore(cfg.redis)
    await feature_store.connect()
    app.state.feature_store = feature_store
    with contextlib.suppress(Exception):
        app.state.idempotency_guard.bind_redis(feature_store.redis_client)

    entity_graph = EntityGraphEngine(cfg.redis)
    await entity_graph.connect()
    app.state.entity_graph = entity_graph

    predictor = FraudPredictor("artifacts")
    try:
        predictor.load()
        app.state.predictor = predictor
        app.state.model_load_error = None
    except Exception as exc:
        logger.error(f"Failed to load predictor artifacts: {exc}")
        app.state.predictor = predictor
        app.state.model_load_error = str(exc)

    logger.info("FastAPI lifespan startup complete.")
    try:
        yield
    finally:
        app.state.webhook_executor.shutdown(wait=False, cancel_futures=False)
        with contextlib.suppress(Exception):
            app.state.audit_outbox.close(drain=True)
        with contextlib.suppress(Exception):
            await app.state.idempotency_guard.close()
        await feature_store.close()
        await entity_graph.close()
        logger.info("FastAPI lifespan shutdown complete.")


app = FastAPI(title="Sentinel Fraud Detection API", version="0.1.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sentinel Fraud Detection Sandbox</title>
  <style>
    :root {
      --bg: #0b1020; --panel: #121a2f; --panel2:#0f172a; --text:#e5e7eb; --muted:#9ca3af;
      --border:#24314f; --accent:#60a5fa; --good:#22c55e; --warn:#f59e0b; --bad:#ef4444;
        --crit:#fb7185;
    }
    * { box-sizing: border-box; }
    body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
      background:linear-gradient(180deg,#070b16,#0b1020); color:var(--text); }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 24px; }
    .top { display:flex; justify-content:space-between; gap:16px; align-items:flex-start;
      margin-bottom:18px; }
    h1 { margin:0; font-size: 28px; letter-spacing: .2px; }
    .sub { color:var(--muted); margin-top:6px; line-height:1.4; }
    .links a { color:var(--accent); text-decoration:none; margin-left:14px; font-size:14px; }
    .links a:hover { text-decoration:underline; }
    .grid { display:grid; grid-template-columns: 1.05fr .95fr; gap:18px; }
    .card { background:rgba(18,26,47,.92); border:1px solid var(--border); border-radius:14px;
      padding:18px; box-shadow:0 8px 30px rgba(0,0,0,.25); }
    .card h2 { margin:0 0 14px 0; font-size:16px; color:#dbeafe; font-weight:600; }
    .row { display:grid; grid-template-columns: 1fr 1fr; gap:12px; }
    label { display:block; font-size:12px; color:var(--muted); margin-bottom:6px; }
    input, select { width:100%; background:#0b1326; color:var(--text); border:1px solid #2a3658;
      border-radius:10px; padding:10px 11px; outline:none; }
    input:focus, select:focus { border-color:#4f7dd8; box-shadow:0 0 0 3px rgba(96,165,250,.12); }
    .actions { display:flex; gap:10px; flex-wrap:wrap; margin-top:14px; }
    button { border:1px solid #35528a; background:#18305f; color:#eaf2ff; padding:10px 14px;
      border-radius:10px; cursor:pointer; font-weight:600; }
    button:hover { background:#20407d; }
    button.secondary { background:#121a2f; border-color:#334366; color:#d1d5db; }
    button.ghost { background:transparent; border-color:#334366; color:#cbd5e1; }
    .status { margin-top:10px; font-size:13px; color:var(--muted); min-height:18px; }
    .metrics { display:grid; grid-template-columns: repeat(4,1fr); gap:10px; margin-bottom:14px; }
    .metric { background:var(--panel2); border:1px solid var(--border); border-radius:10px;
      padding:12px; }
    .metric .k { font-size:11px; color:var(--muted); margin-bottom:6px; }
    .metric .v { font-size:18px; font-weight:700; }
    .bar-wrap { background:#0a1224; border:1px solid #2a3658; border-radius:999px; height:14px;
      overflow:hidden; margin:8px 0 6px; }
    .bar { height:100%; width:0%; background:linear-gradient(90deg,#22c55e,#f59e0b,#ef4444);
      transition:width .25s ease; }
    .bar-meta { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); }
    .badge { display:inline-block; padding:5px 10px; border-radius:999px; font-size:12px;
      font-weight:700; border:1px solid transparent; }
    .LOW { background:rgba(34,197,94,.12); color:#86efac; border-color:rgba(34,197,94,.35); }
    .MEDIUM { background:rgba(245,158,11,.12); color:#fcd34d; border-color:rgba(245,158,11,.35); }
    .HIGH { background:rgba(239,68,68,.12); color:#fca5a5; border-color:rgba(239,68,68,.35); }
    .CRITICAL { background:rgba(251,113,133,.14); color:#fda4af; border-color:rgba(251,113,133,.4);
      }
    .section-title { margin:14px 0 8px; font-size:13px; color:#cbd5e1; font-weight:600; }
    .reasons { display:grid; gap:8px; }
    .reason { background:#0b1326; border:1px solid #263252; border-radius:10px; padding:10px 11px; }
    .reason .topline { display:flex; justify-content:space-between; gap:10px; font-size:13px;
      margin-bottom:4px; }
    .reason .feat { color:#dbeafe; font-weight:600; }
    .reason .impact { color:#fca5a5; font-variant-numeric: tabular-nums; }
    .reason .why { color:var(--muted); font-size:12px; line-height:1.4; }
    .kv { display:grid; grid-template-columns: 1fr auto; gap:6px 10px; font-size:12px; }
    .kv div:nth-child(odd) { color:var(--muted); }
    .kv div:nth-child(even) { color:#d1d5db; font-variant-numeric: tabular-nums; text-align:right; }
    .foot { margin-top:14px; font-size:12px; color:#94a3b8; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } .metrics {
      grid-template-columns: repeat(2,1fr); } }
    @media (max-width: 640px) { .row { grid-template-columns: 1fr; } .top { flex-direction:column;
      } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <div>
        <h1>Sentinel Fraud Detection Sandbox</h1>
        <div class="sub">Interactive demo for real-time scoring (ONNX + Redis velocity features +
          SHAP explanations).</div>
      </div>
      <div class="links">
        <a href="/docs" target="_blank" rel="noopener">API Docs</a>
        <a href="/health" target="_blank" rel="noopener">Health</a>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>Transaction Input</h2>
        <div class="row">
          <div><label for="transaction_id">Transaction ID</label><input id="transaction_id"
            value="TXN_DEMO_0001" /></div>
          <div><label for="user_id">User ID</label><input id="user_id" value="USR_100245" /></div>
        </div>
        <div class="row" style="margin-top:10px;">
          <div><label for="timestamp">Timestamp (ISO)</label><input id="timestamp" /></div>
          <div><label for="amount">Amount (USD)</label><input id="amount" type="number" min="0.01"
            step="0.01" value="42.50" /></div>
        </div>
        <div class="row" style="margin-top:10px;">
          <div>
            <label for="merchant_category">Merchant Category</label>
            <select id="merchant_category">
              <option>grocery</option><option>electronics</option><option>travel</option><option>dining</option>
              <option>crypto_exchange</option><option>luxury</option><option>utilities</option>
            </select>
          </div>
          <div>
            <label for="card_type">Card Type</label>
            <select id="card_type">
              <option>debit</option><option>credit</option><option>virtual</option>
            </select>
          </div>
        </div>
        <div class="row" style="margin-top:10px;">
          <div><label for="device_trust_score">Device Trust Score (0-1)</label><input
            id="device_trust_score" type="number" min="0" max="1" step="0.01" value="0.92" /></div>
          <div>
            <label for="ip_country_match">IP Country Match</label>
            <select id="ip_country_match"><option value="1">1 (match)</option><option value="0">0
              (mismatch)</option></select>
          </div>
        </div>
        <div class="row" style="margin-top:10px;">
          <div><label for="distance_from_home_km">Distance From Home (km)</label><input
            id="distance_from_home_km" type="number" min="0" step="0.1" value="3.2" /></div>
          <div><label>&nbsp;</label><div class="foot">Tip: submit multiple times with same User ID
            to see velocity features change.</div></div>
        </div>

        <div class="actions">
          <button id="btn-legit" class="secondary" type="button">Preset: Legit Purchase</button>
          <button id="btn-fraud" class="ghost" type="button">Preset: High-Risk Crypto Fraud</button>
          <button id="btn-score" type="button">Score Transaction</button>
        </div>
        <div id="status" class="status"></div>
      </div>

      <div class="card">
        <h2>Risk Decision</h2>
        <div class="metrics">
          <div class="metric"><div class="k">Fraud Probability</div><div class="v"
            id="m-prob">—</div></div>
          <div class="metric"><div class="k">Risk Level</div><div class="v" id="m-risk"><span
            class="badge LOW">LOW</span></div></div>
          <div class="metric"><div class="k">Latency</div><div class="v" id="m-lat">—</div></div>
          <div class="metric"><div class="k">Threshold</div><div class="v" id="m-thr">—</div></div>
        </div>
        <div class="bar-wrap"><div id="prob-bar" class="bar"></div></div>
        <div class="bar-meta"><span>0%</span><span id="prob-pct">0.0%</span><span>100%</span></div>

        <div class="section-title">Top SHAP Risk Reasons</div>
        <div id="reasons" class="reasons">
          <div class="reason"><div class="why">Run a prediction to see model
            explanations.</div></div>
        </div>

        <div class="section-title">Velocity Context (online feature store)</div>
        <div class="kv" id="velocity">
          <div>tx_count_1h</div><div>—</div>
          <div>tx_count_24h</div><div>—</div>
          <div>seconds_since_last_tx</div><div>—</div>
          <div>amount_to_user_avg_ratio</div><div>—</div>
        </div>
        <div class="foot mono" id="meta">model: —</div>
      </div>
    </div>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);
    const nowIso = () => new Date().toISOString();
    const fmtPct = (x) => (x * 100).toFixed(2) + '%';
    const fmtMs = (x) => Number(x).toFixed(2) + ' ms';
    const rndId = () => 'TXN_DEMO_' + Math.floor(Date.now() / 1000) + '_' +
      Math.floor(Math.random()*900+100);
    const API_KEY = 'dev-secret-key';

    function setStatus(msg, isErr=false) {
      const el = $('status');
      el.textContent = msg;
      el.style.color = isErr ? '#fca5a5' : '#9ca3af';
    }

    function setPreset(kind) {
      $('transaction_id').value = rndId();
      $('timestamp').value = nowIso();
      if (kind === 'legit') {
        $('user_id').value = 'USR_100245';
        $('amount').value = '42.50';
        $('merchant_category').value = 'grocery';
        $('card_type').value = 'debit';
        $('device_trust_score').value = '0.92';
        $('ip_country_match').value = '1';
        $('distance_from_home_km').value = '3.2';
      } else {
        $('user_id').value = 'USR_900777';
        $('amount').value = '9500.00';
        $('merchant_category').value = 'crypto_exchange';
        $('card_type').value = 'virtual';
        $('device_trust_score').value = '0.12';
        $('ip_country_match').value = '0';
        $('distance_from_home_km').value = '420.0';
      }
      setStatus('Preset loaded. Click "Score Transaction".');
    }

    function payload() {
      return {
        transaction_id: $('transaction_id').value.trim(),
        user_id: $('user_id').value.trim(),
        timestamp: $('timestamp').value.trim(),
        amount: Number($('amount').value),
        merchant_category: $('merchant_category').value,
        card_type: $('card_type').value,
        device_trust_score: Number($('device_trust_score').value),
        ip_country_match: Number($('ip_country_match').value),
        distance_from_home_km: Number($('distance_from_home_km').value)
      };
    }

    function renderResult(data) {
      const p = Number(data.fraud_probability || 0);
      $('m-prob').textContent = fmtPct(p);
      $('m-lat').textContent = fmtMs(data.latency_ms || 0);
      $('m-thr').textContent = Number(data.threshold_used || 0).toFixed(3);
      $('m-risk').innerHTML = `<span class="badge ${data.risk_level}">${data.risk_level}</span>`;
      $('prob-bar').style.width = Math.max(0, Math.min(100, p * 100)) + '%';
      $('prob-pct').textContent = fmtPct(p);

      const reasons = Array.isArray(data.top_risk_reasons) ? data.top_risk_reasons : [];
      $('reasons').innerHTML = reasons.length ? reasons.map(r => `
        <div class="reason">
          <div class="topline">
            <div class="feat">${r.feature}</div>
            <div class="impact">+${Number(r.impact_score).toFixed(4)}</div>
          </div>
          <div class="why">${r.reason}</div>
        </div>
      `).join('') : '<div class="reason"><div class="why">No positive risk contributors
        returned.</div></div>';

      const v = data.velocity_context || {};
      $('velocity').innerHTML = `
        <div>tx_count_1h</div><div>${Number(v.tx_count_1h ?? 0).toFixed(0)}</div>
        <div>tx_count_24h</div><div>${Number(v.tx_count_24h ?? 0).toFixed(0)}</div>
        <div>seconds_since_last_tx</div><div>${Number(v.seconds_since_last_tx ??
          0).toFixed(1)}</div>
        <div>amount_to_user_avg_ratio</div><div>${Number(v.amount_to_user_avg_ratio ??
          1).toFixed(3)}</div>
      `;
      $('meta').textContent = `model: ${data.model_name || 'xgboost'} | txn: ${data.transaction_id}
        | user: ${data.user_id}`;
    }

    async function score() {
      const body = payload();
      setStatus('Scoring transaction...');
      try {
        const res = await fetch('/api/v1/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-API-Key': API_KEY },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        if (!res.ok) {
          const detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail
            || data);
          throw new Error(detail || ('HTTP ' + res.status));
        }
        // include model name from /health if missing in response
        if (!data.model_name) {
          try { const h = await (await fetch('/health')).json(); data.model_name = h.model_name; }
            catch {}
        }
        renderResult(data);
        setStatus(`Scored ${data.transaction_id} (${data.risk_level},
          ${fmtPct(Number(data.fraud_probability))}).`);
        $('transaction_id').value = rndId();
        $('timestamp').value = nowIso();
      } catch (err) {
        console.error(err);
        setStatus('Prediction failed: ' + (err.message || err), true);
      }
    }

    $('btn-legit').addEventListener('click', () => setPreset('legit'));
    $('btn-fraud').addEventListener('click', () => setPreset('fraud'));
    $('btn-score').addEventListener('click', score);
    $('timestamp').value = nowIso();
    setPreset('legit');
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def demo_ui() -> HTMLResponse:
    return HTMLResponse(content=DEMO_HTML)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    predictor: FraudPredictor = request.app.state.predictor
    feature_store: OnlineFeatureStore = request.app.state.feature_store
    return HealthResponse(
        status="ok" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        redis_connected=feature_store.redis_connected,
        model_name=predictor.model_name,
    )


@app.get("/health/ready")
async def health_ready(request: Request) -> dict[str, Any]:
    """Deep readiness probe. Returns 503 if model artifacts are missing or DB is unreachable."""
    predictor: FraudPredictor = request.app.state.predictor
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "reason": "model artifacts not loaded",
                "model_load_error": getattr(request.app.state, "model_load_error", None),
            },
        )

    # Verify database connectivity.
    session_factory = request.app.state.db_session_factory
    if session_factory is not None:
        try:
            with session_scope(session_factory) as session:
                session.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "not_ready",
                    "reason": "database connectivity failed",
                    "error": str(exc),
                },
            ) from exc

    return {"status": "ready", "model_loaded": True, "model_name": predictor.model_name}


def _graph_risk_reasons(graph_context: dict[str, Any]) -> list[RiskFactor]:
    reasons: list[RiskFactor] = []
    linked_users = int(graph_context.get("linked_users_on_device", 0) or 0)
    linked_devices = int(graph_context.get("linked_devices_for_user", 0) or 0)
    if linked_users >= 3:
        reasons.append(
            RiskFactor(
                feature="graph_linked_users_on_device",
                impact_score=min(1.0, 0.25 + 0.1 * max(0, linked_users - 2)),
                reason=(
                    "Device '"
                    + str(graph_context.get("device_id"))
                    + f"' is linked to {linked_users} users; "
                    "possible fraud ring/account takeover cluster."
                ),
            )
        )
    if linked_devices >= 4:
        reasons.append(
            RiskFactor(
                feature="graph_linked_devices_for_user",
                impact_score=min(1.0, 0.2 + 0.08 * max(0, linked_devices - 3)),
                reason=(
                    "User '"
                    + str(graph_context.get("user_id"))
                    + f"' is linked to {linked_devices} devices; "
                    "possible mule/ring behavior."
                ),
            )
        )
    return reasons


def _apply_graph_risk(
    result: dict[str, Any], graph_context: dict[str, Any]
) -> dict[str, Any]:
    if not graph_context.get("is_fraud_ring_suspect"):
        return result

    updated = dict(result)
    reasons = list(updated.get("top_risk_reasons", []))
    existing_features = {
        (r.feature if hasattr(r, "feature") else r.get("feature")) for r in reasons
    }
    for reason in _graph_risk_reasons(graph_context):
        if reason.feature not in existing_features:
            reasons.insert(0, reason)
    updated["top_risk_reasons"] = reasons[:5]

    if str(updated.get("decision_source", "")) == "RULE_FAST_PASS":
        return updated

    prob = float(updated.get("fraud_probability", 0.0))
    elevated = max(prob, 0.75)
    updated["fraud_probability"] = elevated
    updated["is_fraud"] = True
    updated["risk_level"] = "HIGH" if elevated < 0.85 else "CRITICAL"
    if str(updated.get("decision_source", "")) == "ML_ONNX":
        updated["decision_source"] = "ML_ONNX_GRAPH_RING"
    return updated


async def _score_transaction(
    request: Request, payload: TransactionRequest, tenant: TenantConfig
) -> PredictionResponse:
    predictor: FraudPredictor = request.app.state.predictor
    feature_store: OnlineFeatureStore = request.app.state.feature_store
    entity_graph: EntityGraphEngine = request.app.state.entity_graph

    if not predictor.is_loaded:
        error = getattr(request.app.state, "model_load_error", "unknown error")
        raise HTTPException(status_code=503, detail=f"Model artifacts not loaded: {error}")

    # ---- Idempotency guard: short-circuit duplicate transactions ----
    idempotency_guard: IdempotencyGuard = request.app.state.idempotency_guard
    cached = await idempotency_guard.get(tenant.tenant_id, payload.transaction_id)
    if cached is not None:
        return _json_to_response(cached)

    start = time.perf_counter()
    velocity_context = await feature_store.get_and_update_user_velocity(
        user_id=payload.user_id,
        timestamp=payload.timestamp,
        amount=payload.amount,
        tenant_id=tenant.tenant_id,
    )
    graph_context = await entity_graph.assess_transaction(
        tenant_id=tenant.tenant_id,
        user_id=payload.user_id,
        device_id=payload.device_id,
        ip_address=payload.ip_address,
    )

    rule_result = RuleEngine.evaluate(payload, hard_block_amount=tenant.hard_block_amount)
    if rule_result is not None:
        result = rule_result
    else:
        result = predictor.predict(
            payload,
            velocity_context,
            shadow_disagreement_counter=SHADOW_DISAGREEMENTS_TOTAL,
            custom_threshold=tenant.custom_threshold,
        )
        result.setdefault("decision_source", "ML_ONNX")

    result = _apply_graph_risk(result, graph_context)
    exploration_policy: ExplorationPolicy = request.app.state.exploration_policy
    result, explored = exploration_policy.maybe_apply(
        tenant_id=tenant.tenant_id,
        transaction_id=payload.transaction_id,
        user_id=payload.user_id,
        result=result,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    response = PredictionResponse(
        transaction_id=payload.transaction_id,
        user_id=payload.user_id,
        fraud_probability=float(result["fraud_probability"]),
        is_fraud=bool(result["is_fraud"]),
        risk_level=result["risk_level"],
        threshold_used=float(result["threshold_used"]),
        latency_ms=float(latency_ms),
        top_risk_reasons=result["top_risk_reasons"],
        velocity_context={k: float(v) for k, v in velocity_context.items()},
        decision_source=str(result.get("decision_source", "ML_ONNX")),
        graph_context={
            k: (v if isinstance(v, (str, int, float, bool)) else str(v))
            for k, v in graph_context.items()
        },
        is_exploration_traffic=bool(result.get("is_exploration_traffic", explored)),
    )

    FRAUD_PREDICTIONS_TOTAL.labels(risk_level=response.risk_level).inc()
    billing_meter: BillingMeter = request.app.state.billing_meter
    billing_meter.record_prediction(tenant, response)
    _schedule_critical_alert(request.app, tenant, response, payload.model_dump(mode="json"))

    request_payload = payload.model_dump(mode="json")
    response_payload = response.model_dump(mode="json")
    user_token = hash_pii(payload.user_id)
    request_payload.pop("user_id", None)
    response_payload.pop("user_id", None)
    request_payload["user_token"] = user_token
    response_payload["user_token"] = user_token

    model_version = str(
        predictor.metadata.get("model_version")
        or predictor.metadata.get("version")
        or predictor.model_name
        or "unknown"
    )
    audit_payload = {
        "transaction_id": response.transaction_id,
        "user_token": user_token,
        "model_version": model_version,
        "decision_source": response.decision_source,
        "threshold_used": response.threshold_used,
        "fraud_probability": response.fraud_probability,
        "is_fraud": response.is_fraud,
        "risk_level": response.risk_level,
        "latency_ms": response.latency_ms,
        "velocity_context": response_payload.get("velocity_context", {}),
    }
    canonical = json.dumps(
        audit_payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    audit_hash = hashlib.sha256(canonical).hexdigest()

    log_record = {
        "logged_at_utc": datetime.now(UTC).isoformat(),
        "user_token": user_token,
        "model_version": model_version,
        "decision_source": response.decision_source,
        "threshold_used": response.threshold_used,
        "audit_hash": audit_hash,
        "request": request_payload,
        "response": response_payload,
        "model_name": predictor.model_name,
        "feature_contract": ALL_MODEL_FEATURES,
    }
    outbox: AsyncAuditOutbox = request.app.state.audit_outbox
    outbox.enqueue(
        _append_jsonl,
        Path("data/processed/inference_logs.jsonl"),
        log_record,
        name="inference_jsonl_log",
    )
    outbox.enqueue(
        persist_inference_audit_log,
        request.app.state.db_session_factory,
        name="inference_db_audit_log",
        transaction_id=response.transaction_id,
        tenant_id=tenant.tenant_id,
        user_token=user_token,
        fraud_probability=response.fraud_probability,
        is_fraud=response.is_fraud,
        risk_level=response.risk_level,
        decision_source=response.decision_source,
        threshold_used=response.threshold_used,
        audit_hash=audit_hash,
        created_at=datetime.now(UTC),
    )

    logger.info(
        "prediction txn_id={} user_id={} prob={:.6f} fraud={} risk={} latency_ms={:.3f}",
        response.transaction_id,
        response.user_id,
        response.fraud_probability,
        response.is_fraud,
        response.risk_level,
        response.latency_ms,
    )

    # Cache response for idempotency (24h TTL) so duplicates skip side-effects.
    await idempotency_guard.set(
        tenant.tenant_id,
        payload.transaction_id,
        _response_to_json(response),
    )

    return response


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    payload: TransactionRequest,
    tenant: Annotated[TenantConfig, Depends(require_tenant)],
) -> PredictionResponse:
    return await _score_transaction(request, payload, tenant)


@app.post("/api/v1/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: Request,
    payload: BatchPredictionRequest,
    tenant: Annotated[TenantConfig, Depends(require_tenant)],
) -> BatchPredictionResponse:
    started = time.perf_counter()
    predictions: list[PredictionResponse] = []
    for tx in payload.transactions:
        predictions.append(await _score_transaction(request, tx, tenant))
    total_ms = (time.perf_counter() - started) * 1000.0

    summary = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0, "total": len(predictions)}
    for pred in predictions:
        summary[pred.risk_level] = summary.get(pred.risk_level, 0) + 1

    return BatchPredictionResponse(
        predictions=predictions,
        total_processing_time_ms=total_ms,
        summary=summary,
    )


@app.post("/api/v1/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: Request,
    payload: FeedbackRequest,
    tenant: Annotated[TenantConfig, Depends(require_tenant)],
) -> FeedbackResponse:
    recorded_at = datetime.now(UTC)
    record = {
        "recorded_at_utc": recorded_at.isoformat(),
        "transaction_id": payload.transaction_id,
        "tenant_id": tenant.tenant_id,
        "actual_is_fraud": bool(payload.actual_is_fraud),
        "analyst_id": payload.analyst_id,
        "notes": payload.notes,
    }
    try:
        _append_jsonl(Path("data/processed/ground_truth_feedback.jsonl"), record)
    except Exception as exc:
        logger.error(f"Failed to persist analyst feedback: {exc}")
        raise HTTPException(status_code=500, detail="Failed to persist feedback") from exc

    try:
        persist_analyst_feedback(
            request.app.state.db_session_factory,
            transaction_id=payload.transaction_id,
            tenant_id=tenant.tenant_id,
            actual_is_fraud=payload.actual_is_fraud,
            analyst_id=payload.analyst_id,
            notes=payload.notes,
            created_at=recorded_at,
        )
    except Exception as exc:
        logger.error(f"Failed to persist analyst feedback to DB: {exc}")
        raise HTTPException(status_code=500, detail="Failed to persist feedback") from exc

    ANALYST_FEEDBACK_TOTAL.labels(label="fraud" if payload.actual_is_fraud else "legit").inc()
    return FeedbackResponse(
        status="recorded",
        transaction_id=payload.transaction_id,
        actual_is_fraud=payload.actual_is_fraud,
        analyst_id=payload.analyst_id,
        recorded_at_utc=recorded_at,
    )


@app.get("/api/v1/billing/usage", response_model=BillingUsageResponse)
async def billing_usage(
    request: Request,
    tenant: Annotated[TenantConfig, Depends(require_tenant)],
) -> BillingUsageResponse:
    billing_meter: BillingMeter = request.app.state.billing_meter
    usage = billing_meter.get_usage(tenant)
    return BillingUsageResponse(**usage)


@app.post("/api/v1/billing/checkout", response_model=BillingCheckoutResponse)
async def billing_checkout(
    request: Request,
    payload: BillingCheckoutRequest,
    tenant: Annotated[TenantConfig, Depends(require_tenant)],
) -> BillingCheckoutResponse:
    target_plan = payload.target_plan.lower()
    if target_plan not in PLAN_PRICES_USD:
        raise HTTPException(status_code=400, detail="Unsupported plan")
    amount_usd = float(PLAN_PRICES_USD[target_plan])
    currency = "USD"
    session_id = f"chk_{payload.provider}_{tenant.tenant_id}_{int(time.time() * 1000)}"
    signature = _billing_signature(
        provider=payload.provider,
        session_id=session_id,
        tenant_id=tenant.tenant_id,
        target_plan=target_plan,
        amount_usd=amount_usd,
        currency=currency,
        status="pending",
    )

    payhere_md5_hash = None
    payhere_sha256_hash = None
    stripe_session_metadata = None
    if payload.provider == "stripe":
        base = os.getenv("STRIPE_CHECKOUT_BASE_URL", "https://checkout.stripe.com/pay")
        checkout_url = f"{base.rstrip('/')}/{session_id}"
        stripe_session_metadata = _stripe_metadata(
            tenant_id=tenant.tenant_id,
            target_plan=target_plan,
            session_id=session_id,
            amount_usd=amount_usd,
            currency=currency,
        )
        stripe_session_metadata["signature"] = signature
    else:
        base = os.getenv("PAYHERE_CHECKOUT_BASE_URL", "https://sandbox.payhere.lk/pay")
        checkout_url = f"{base.rstrip('/')}?order_id={session_id}"
        _merchant_id, payhere_md5_hash, payhere_sha256_hash = _payhere_hashes(
            order_id=session_id, amount_usd=amount_usd, currency=currency
        )

    return BillingCheckoutResponse(
        provider=payload.provider,
        target_plan=target_plan,  # type: ignore[arg-type]
        tenant_id=tenant.tenant_id,
        checkout_url=checkout_url,
        session_id=session_id,
        amount_usd=amount_usd,
        currency=currency,
        status="pending",
        signature=signature,
        payhere_md5_hash=payhere_md5_hash,
        payhere_sha256_hash=payhere_sha256_hash,
        stripe_session_metadata=stripe_session_metadata,
    )


@app.post("/api/v1/billing/payment-webhook", response_model=BillingPaymentWebhookResponse)
async def billing_payment_webhook(
    request: Request,
    payload: BillingPaymentWebhookRequest,
) -> BillingPaymentWebhookResponse:
    expected = _billing_signature(
        provider=payload.provider,
        session_id=payload.session_id,
        tenant_id=payload.tenant_id,
        target_plan=payload.target_plan,
        amount_usd=payload.amount_usd,
        currency=payload.currency,
        status=payload.status,
    )

    provided_sig = payload.signature or payload.stripe_signature or payload.payhere_md5sig
    valid = False
    if payload.provider == "stripe":
        candidate = payload.signature or payload.stripe_signature
        valid = bool(candidate) and hmac.compare_digest(candidate, expected)
    else:
        # Accept either direct HMAC signature or PayHere MD5 hash for the order.
        _merchant_id, md5_hash, _sha256_hash = _payhere_hashes(
            order_id=payload.session_id, amount_usd=payload.amount_usd, currency=payload.currency
        )
        if payload.signature:
            valid = hmac.compare_digest(payload.signature, expected)
        elif payload.payhere_md5sig:
            valid = hmac.compare_digest(payload.payhere_md5sig.upper(), md5_hash.upper())
        valid = valid and bool(provided_sig)

    if not valid:
        raise HTTPException(status_code=401, detail="Invalid payment webhook signature")

    if payload.status.lower() not in {"paid", "success"}:
        return BillingPaymentWebhookResponse(
            ok=True,
            provider=payload.provider,
            tenant_id=payload.tenant_id,
            target_plan=payload.target_plan,
            plan_updated=False,
            rate_limit_per_min=None,
            message=f"Payment status '{payload.status}' ignored (no plan change).",
        )

    registry: TenantRegistry = request.app.state.tenant_registry
    updated = registry.upgrade_plan(payload.tenant_id, payload.target_plan)
    if updated is None:
        raise HTTPException(status_code=404, detail="Tenant not found")

    return BillingPaymentWebhookResponse(
        ok=True,
        provider=payload.provider,
        tenant_id=updated.tenant_id,
        target_plan=updated.plan,
        plan_updated=True,
        rate_limit_per_min=updated.rate_limit_per_min,
        message=f"Tenant upgraded to {updated.plan} ({updated.rate_limit_per_min}/min).",
    )


def _map_gateway_event(payload: GatewayWebhookRequest) -> TransactionRequest:
    """Map normalized gateway checkout/payment event to internal transaction schema."""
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

    pm = payment_method
    if "crypto" in pm:
        merchant_category = "crypto_exchange"
        card_type = "virtual"
    elif "bank" in pm or "ach" in pm or "debit" in pm:
        card_type = "debit"
    elif "virtual" in pm or "wallet" in pm:
        card_type = "virtual"
    else:
        card_type = "credit"

    ip_country_match = 1 if billing_country == ip_country else 0
    distance_from_home_km = 5.0 if ip_country_match else 500.0
    # Cold-start baseline: when only a coarse device score is known, use it directly.
    device_trust_score = float(max(0.0, min(1.0, payload.device_score)))
    if currency != "USD":
        # Slightly reduce trust for cross-currency/cross-border normalization uncertainty.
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


def _gateway_decision(response: PredictionResponse) -> str:
    if response.risk_level in {"HIGH", "CRITICAL"} or response.is_fraud:
        return "DECLINE"
    if response.risk_level == "MEDIUM":
        return "REVIEW"
    return "APPROVE"


@app.post("/api/v1/webhooks/gateway", response_model=GatewayWebhookResponse)
async def gateway_webhook(
    request: Request,
    payload: GatewayWebhookRequest,
    tenant: Annotated[TenantConfig, Depends(require_tenant)],
) -> GatewayWebhookResponse:
    mapped = _map_gateway_event(payload)
    prediction = await _score_transaction(request, mapped, tenant)
    decision = _gateway_decision(prediction)
    GATEWAY_WEBHOOK_EVENTS_TOTAL.labels(provider=payload.provider, decision=decision).inc()
    return GatewayWebhookResponse(
        provider=payload.provider,
        event_id=payload.event_id,
        customer_id=payload.customer_id,
        decision=decision,
        risk_level=prediction.risk_level,
        fraud_probability=prediction.fraud_probability,
        transaction_id=prediction.transaction_id,
        mapped_transaction=mapped,
        prediction=prediction,
    )
