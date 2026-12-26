# Sentinel ML Fraud Engine

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://sentinel-ml-fraud-engine-9iinzpp7qclyg8wde7ajdf.streamlit.app)
[![CI Pipeline](https://github.com/Cleopatra-Jaza/sentinel-ml-fraud-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Cleopatra-Jaza/sentinel-ml-fraud-engine/actions/workflows/ci.yml)
[![Pytest Coverage](https://img.shields.io/badge/Coverage-90%25-brightgreen?logo=pytest&logoColor=white)](https://github.com/Cleopatra-Jaza/sentinel-ml-fraud-engine/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Inference-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)

Production-style, end-to-end fraud detection MLOps platform for real-time transaction risk scoring. The system covers contract-validated ingestion, leak-free temporal feature engineering, Optuna-tuned model training with MLflow tracking and ONNX export, a low-latency FastAPI inference service with Redis-backed online velocity features and SHAP explanations, and Evidently-based drift monitoring.

## Business Impact
- **Reduces fraud loss exposure** by scoring transactions in real time with a calibrated fraud probability and risk tier (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`).
- **Improves analyst/actioning throughput** by returning top SHAP-based risk reasons alongside each decision (explainable "why flagged" context).
- **Protects model quality in production** with temporal validation (no leakage), schema contracts, and automated data/prediction drift reporting.
- **Supports deployment portability** via ONNX inference artifacts, Dockerized services, and CI checks (lint + tests + image build).

## Live Interactive Demo

**Live app:** https://sentinel-ml-fraud-engine-9iinzpp7qclyg8wde7ajdf.streamlit.app

The hosted Streamlit dashboard is fully self-bootstrapping (if model artifacts are missing, it runs ingestion + training automatically) and uses the same scoring logic as the API stack.

Try it:
- Click **"Legitimate Grocery Transaction"** to score a low-risk baseline purchase.
- Click **"High-Risk Crypto Velocity Attack"** to score a high-risk virtual-card crypto transaction.
- Submit multiple transactions for the same `user_id` to observe **real-time velocity accumulation** (`tx_count_1h`, `tx_count_24h`, `seconds_since_last_tx`, `amount_to_user_avg_ratio`) update across requests (in-memory feature store fallback when Redis is not present).
- Inspect the **Top 3 SHAP/tree feature risk attributions** and the reported **ONNX inference latency (ms)** for each scored transaction.

Run locally:

```powershell
streamlit run src/dashboard/app.py
```

## End-to-End Architecture

```mermaid
flowchart LR
    A[Raw Transactions\nCSV/Parquet/Generator] --> B[Pandera Schema Validation\nsrc/data/schema.py + ingest.py]
    B --> C[Leak-free Temporal Feature Engineering\nsrc/features/engineering.py]
    C --> D[Chronological Split\ntrain/val/test]
    D --> E[Optuna Tuning\nXGBoost + LightGBM]
    E --> F[MLflow Tracking\nparams/metrics/model]
    E --> G[Champion Selection\nmax test PR-AUC]
    G --> H[ONNX Export + Parity Check\nartifacts/fraud_model.onnx]
    G --> I[Local Artifacts\npreprocessor + best_model + metadata]

    subgraph Online Serving
      J[Async FastAPI\nPOST /api/v1/predict] --> K[Redis Online Feature Store\nuser velocity: 1h/24h/recency/ratio]
      K --> L[Preprocess + ONNX Runtime Inference]
      L --> M[SHAP / Tree Contributions\nTop risk reasons]
      J --> N[JSONL Inference Logs\ndata/processed/inference_logs.jsonl]
    end

    I --> J
    H --> J
    N --> O[Evidently Drift Monitor\nData/Prediction Drift]
    C --> O
    O --> P[reports/drift_report.html\nreports/drift_summary.json]
```

## Model Benchmarks (Latest Local Run)
Artifacts are produced by `python -m src.training.train` and summarized in `artifacts/model_metadata.json`.

| Model | Val PR-AUC (Optuna) | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost (winner) | 0.6479 | 0.9830 | 0.6830 | 0.6541 | 0.6472 | 0.6611 | Exported to ONNX; selected by highest test PR-AUC |
| LightGBM | Benchmarked in Linux/Docker CI | See CI/MLflow run logs | See CI/MLflow run logs | See CI/MLflow run logs | See CI/MLflow run logs | See CI/MLflow run logs | Training/tuning path implemented (Optuna + PR-AUC + cost-threshold optimization). Recommended benchmark/serving path is Linux/Docker for cross-platform stability; local Windows runs may skip LightGBM and promote the best available XGBoost candidate via the champion gate. |

**ONNX runtime check (winner, 5-row sample, CPU):**
- Mean latency: `0.123 ms` / sample (`artifacts/model_metadata.json` verification)
- Parity check: `max_abs_diff = 6.29e-08` (ONNX vs sklearn probabilities, pass)

> PR-AUC is the primary selection metric due to class imbalance.

## Repository Structure

```text
.
├── .github/workflows/
│   ├── ci.yml                        # Lint + tests + Docker build CI
│   └── retrain.yml                   # Scheduled/manual retrain workflow
├── artifacts/                        # Trained model artifacts (generated)
│   └── .gitkeep
├── configs/
│   ├── config.yaml                   # Project/data/MLflow/Redis config
│   ├── prometheus.yml                # Prometheus scrape config (API /metrics)
│   └── tenants.json                  # Tenant plan/rate-limit config (optional override)
├── data/
│   ├── raw/                          # Raw validated transactions (parquet)
│   └── processed/                    # Inference logs / usage / feedback / drift inputs
├── docker/
│   └── Dockerfile                    # Multi-stage API image
├── docs/
│   └── screenshots/                  # Product screenshots (add images here)
│       └── .gitkeep
├── reports/                          # Drift HTML/JSON reports
├── src/
│   ├── api/
│   │   ├── billing.py                # Usage metering, quotas, overage estimation
│   │   ├── database.py               # SQLAlchemy models/repository (SQLite/Postgres)
│   │   ├── feature_store.py          # Redis + in-memory fallback online velocity features
│   │   ├── main.py                   # FastAPI app (predict, feedback, billing, webhooks)
│   │   ├── predictor.py              # ONNX inference + SHAP explanations + shadow mode
│   │   ├── rules.py                  # Hybrid deterministic rule engine (hard-block/fast-pass)
│   │   ├── schemas.py                # Pydantic request/response contracts
│   │   ├── security.py               # PII HMAC tokenization helpers
│   │   └── tenants.py                # Multi-tenant registry, rate limiting, plan upgrades
│   ├── dashboard/
│   │   └── app.py                    # Streamlit 4-tab merchant SaaS portal (self-bootstrapping)
│   ├── data/
│   │   ├── ingest.py                 # Synthetic + creditcard CSV adapter + validation + parquet
│   │   └── schema.py                 # Pandera transaction contract
│   ├── features/
│   │   └── engineering.py            # Leak-free temporal/behavioral feature pipeline
│   ├── monitoring/
│   │   └── drift.py                  # Evidently drift report + JSON summary
│   ├── training/
│   │   └── train.py                  # Optuna + MLflow + ONNX export pipeline
│   └── utils/
│       └── config.py                 # Typed config loader
├── tests/
│   ├── integration/
│   │   ├── test_api.py               # FastAPI integration tests
│   │   ├── test_billing_checkout.py  # Checkout + payment webhook tests
│   │   ├── test_feedback.py          # Analyst feedback endpoint tests
│   │   └── test_saas_features.py     # Multi-tenant/rate-limit/billing/gateway/webhook tests
│   ├── load/
│   │   └── locustfile.py             # Locust load-test scenario
│   └── unit/
│       ├── test_api_components.py
│       ├── test_creditcard_adapter.py
│       ├── test_database.py
│       ├── test_predictor_resilience.py
│       ├── test_rules_and_security.py
│       └── test_schema_and_features.py
├── docker-compose.yml                # Redis + MLflow + API + Prometheus + Grafana stack
├── packages.txt                      # Streamlit Cloud system packages
├── pyproject.toml
└── requirements.txt                  # Streamlit Cloud Python install entrypoint
```

## Local Setup (Windows / PowerShell)

```powershell
# 1) Create / activate venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Install dependencies
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3) Generate validated raw data
python -m src.data.ingest

# 4) Train + tune + export artifacts (MLflow falls back locally if server unavailable)
$env:MLFLOW_HTTP_REQUEST_TIMEOUT = "5"
$env:MLFLOW_HTTP_REQUEST_MAX_RETRIES = "1"
python -m src.training.train

# 5) Run tests / lint
ruff check src/ tests/
pytest -v

# 6) Start API locally
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

## Docker Compose Stack

```powershell
# Build and start Redis + MLflow + API + Prometheus + Grafana
docker compose up --build

# Stop
docker compose down
```

Services:
- API: `http://localhost:8000` (`/health`, `/docs`, `/metrics`)
- MLflow: `http://localhost:5000`
- Redis: `localhost:6379`
- Prometheus: `http://localhost:9090` (scrapes API `/metrics` every 5s)
- Grafana: `http://localhost:3000` (default login: `admin` / `admin`)

## API Example (PowerShell / curl)

### Authentication
Protected endpoints require `X-API-Key`.
- Header: `X-API-Key: <key>`
- Config: `SENTINEL_API_KEY` environment variable (default: `dev-secret-key` for local dev/tests)
- Public endpoints: `GET /health`, `GET /metrics`, `GET /`

### Single Prediction (`POST /api/v1/predict`)

```powershell
curl -X POST "http://localhost:8000/api/v1/predict" `
  -H "Content-Type: application/json" `
  -H "X-API-Key: dev-secret-key" `
  -d '{
    "transaction_id": "TXN_API_0001",
    "user_id": "USR_000123",
    "timestamp": "2025-01-15T02:30:00Z",
    "amount": 9500.0,
    "merchant_category": "crypto_exchange",
    "card_type": "virtual",
    "device_trust_score": 0.12,
    "ip_country_match": 0,
    "distance_from_home_km": 420.0
  }'
```

### Batch Prediction (`POST /api/v1/predict/batch`)

```powershell
curl -X POST "http://localhost:8000/api/v1/predict/batch" `
  -H "Content-Type: application/json" `
  -H "X-API-Key: dev-secret-key" `
  -d '{
    "transactions": [
      {
        "transaction_id": "TXN_BATCH_001",
        "user_id": "USR_000123",
        "timestamp": "2025-01-15T02:30:00Z",
        "amount": 42.50,
        "merchant_category": "grocery",
        "card_type": "debit",
        "device_trust_score": 0.92,
        "ip_country_match": 1,
        "distance_from_home_km": 3.2
      },
      {
        "transaction_id": "TXN_BATCH_002",
        "user_id": "USR_000123",
        "timestamp": "2025-01-15T02:40:00Z",
        "amount": 9500.0,
        "merchant_category": "crypto_exchange",
        "card_type": "virtual",
        "device_trust_score": 0.12,
        "ip_country_match": 0,
        "distance_from_home_km": 420.0
      }
    ]
  }'
```

Batch response includes:
- `predictions[]` (same schema as single prediction response)
- `total_processing_time_ms`
- `summary` risk counts (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`, `total`)

Example response fields (single prediction):
- `fraud_probability`, `is_fraud`, `risk_level`, `threshold_used`
- `latency_ms`
- `top_risk_reasons` (feature-level SHAP/contribution explanations)
- `velocity_context` (`tx_count_1h`, `tx_count_24h`, `seconds_since_last_tx`, `amount_to_user_avg_ratio`)

## Drift Monitoring (Evidently)

```powershell
# Generates synthetic drifted batch automatically if < 50 inference logs exist
python -m src.monitoring.drift
```

Outputs:
- `reports/drift_report.html` (interactive Evidently report)
- `reports/drift_summary.json` (machine-readable summary: drift flag/count/share + feature drift scores)

## Observability (Prometheus + Grafana)

- **Prometheus** (`http://localhost:9090`): scrapes the API `GET /metrics` endpoint every 5s (`configs/prometheus.yml`, target `api:8000`).
- **Grafana** (`http://localhost:3000`): default credentials `admin` / `admin`; add Prometheus datasource (`http://prometheus:9090`) to visualize API metrics.
- **API metrics exposed**: standard FastAPI HTTP request metrics (count/latency/status) via `prometheus-fastapi-instrumentator` plus custom `fraud_predictions_total{risk_level="..."}` counter.

## Cost-Based Threshold Optimization

- During training, the winning model's decision threshold is optimized on the **validation** split (not test) by minimizing business cost:
  - `Cost = (False_Negatives * 500) + (False_Positives * 10)` (configurable in `configs/config.yaml` under `training.cost_fn` / `training.cost_fp`)
- The selected `optimal_threshold` and threshold details are saved to `artifacts/model_metadata.json`.
- The API (`FraudPredictor`) loads `optimal_threshold` from metadata at startup (no hardcoded 0.5 decision threshold).

## Load Test Benchmarks (Locust)

Run locally (API must be running):

```powershell
pip install -e ".[dev]"
locust -f tests/load/locustfile.py --host http://localhost:8000
```

Scenario mix:
- 80% low-risk grocery transactions
- 20% high-risk crypto velocity transactions
- Randomized `user_id`s, `X-API-Key` auth header included

| Scenario | Users | Spawn Rate | RPS | P50 Latency (ms) | P95 Latency (ms) | Error Rate |
|---|---:|---:|---:|---:|---:|---:|
| Local API (FastAPI + ONNX, in-memory feature store) | 20 | 5 users/s | 31.65 | 24 | 85 | 0.00% (0/608) |

> Measured with: `locust -f tests/load/locustfile.py --host http://127.0.0.1:8001 --headless -u 20 -r 5 --run-time 20s --only-summary` (local dev machine, in-memory feature store, warm model).

## Principal Architect & Distributed Scale Capabilities

### Fraud Ring Entity Graph
- `src/api/entity_graph.py` implements a real-time `EntityGraphEngine` (Redis Sets with in-memory fallback, tenant-isolated) linking `user_id`, `device_id`, and hashed `ip_address` (`ip_hash`, PII-safe).
- `TransactionRequest` accepts optional `device_id` / `ip_address` (defaults preserve backward compatibility). Graph signals (`linked_users_on_device`, `linked_devices_for_user`, `is_fraud_ring_suspect`) are computed per request.
- Ring rule: suspect when `linked_users_on_device >= 3` or `linked_devices_for_user >= 4`; risk is elevated and graph attribution is appended to `top_risk_reasons`. `graph_context` is returned in `PredictionResponse` and wired into `/api/v1/predict` and `/api/v1/predict/batch`.

### Multi-Armed Bandit Censored-Data Exploration
- `src/api/bandit.py` implements deterministic `ExplorationPolicy` controlled by `EXPLORATION_RATE` (default `0.02`, 2%).
- Eligible only for borderline `MEDIUM`/`HIGH` scores in `[0.35, 0.75)`; never explores `CRITICAL` or `RULE_HARD_BLOCK` decisions.
- When triggered, response is marked `is_exploration_traffic=true` and passed through as controlled non-fraud (`is_fraud=false`) to observe ground-truth labels and reduce selection bias.
- Prometheus counter: `bandit_exploration_decisions_total{tenant_id}`.

### Cost-Sensitive Sample Weighting
- `src/training/train.py` supports `training.cost_sensitive_objective: true` (`configs/config.yaml`).
- Applies asymmetric sample weights using the `fn_cost / fp_cost` ratio during XGBoost/LightGBM fit/tuning so tree splits optimize financial loss (missed-fraud cost) alongside threshold optimization.

### Async Outbox Hot-Path
- `src/api/outbox.py` provides a thread-safe bounded `AsyncAuditOutbox` with background flush worker.
- SQLAlchemy audit writes and JSONL inference-log appends are enqueued off the prediction hot path; `flush()` is exposed for deterministic tests.

### Automated Canary Rollback
- `src/api/predictor.py` supports canary rollout via `CANARY_TRAFFIC_PERCENT` (default `0`, clamped `0..100`) routing selected traffic to `artifacts/challenger_model.onnx`.
- Tracks disagreement/false-positive canary outcomes over a sliding window; if disagreement rate exceeds 25% (min samples), triggers automated rollback (`canary_rolled_back=true`, traffic reset to 0%) and increments Prometheus `canary_auto_rollbacks_total`.

### Kubernetes HPA Manifests
- `deploy/k8s/deployment.yaml`: FastAPI Deployment with `/health` readiness/liveness probes, CPU/memory requests+limits, and `DATABASE_URL` / `REDIS_URL` (plus optional API key) secret refs.
- `deploy/k8s/service.yaml`: ClusterIP Service exposing port `80 -> 8000`.
- `deploy/k8s/hpa.yaml`: HorizontalPodAutoscaler scaling `2..10` replicas at `70%` average CPU utilization.

## Platform Visuals & Merchant Portal

Add screenshots/artifacts to `docs/screenshots/` for demos and stakeholder review (the folder includes `.gitkeep`).

### 4-Tab Merchant SaaS Portal (`src/dashboard/app.py`)
- **Tab 1: Real-Time Risk Scorer** — tenant-aware scoring with `decision_source`, tenant threshold, velocity context, and SHAP explanations.
- **Tab 2: Analyst Review Queue (HITL)** — reviews flagged transactions from `data/processed/inference_logs.jsonl` and records Confirm Fraud / Mark Legitimate feedback.
- **Tab 3: Usage & Billing Portal** — plan/rate-limit/quota visibility, monthly scored requests, fraud-prevented value, estimated invoice, and Stripe/PayHere upgrade checkout flow.
- **Tab 4: Gateway & Webhook Simulator** — simulates Stripe/Shopify/PayHere checkout payloads and shows `APPROVE / REVIEW / DECLINE` decisions.

Suggested screenshots:
- `docs/screenshots/portal-tab1-risk-scorer.png`
- `docs/screenshots/portal-tab2-hitl-queue.png`
- `docs/screenshots/portal-tab3-billing-upgrade.png`
- `docs/screenshots/portal-tab4-gateway-simulator.png`

### Grafana Observability Dashboard
- Prometheus scrapes API metrics (`/metrics`) including request/latency metrics and fraud/risk counters.
- Recommended panels: prediction throughput, p95 latency, risk-level distribution (`fraud_predictions_total`), tenant traffic, and shadow disagreement rate.
- Suggested screenshot: `docs/screenshots/grafana-observability-dashboard.png`

### Evidently Drift Report
- `python -m src.monitoring.drift` generates `reports/drift_report.html` and `reports/drift_summary.json`.
- Use the HTML report for feature/prediction drift investigation and the JSON summary for automation/alerting.
- Suggested screenshot: `docs/screenshots/evidently-drift-report.png`

## Commercial SaaS & Multi-Tenant Capabilities

### Multi-Tenancy
- `src/api/tenants.py` provides `TenantConfig` + `TenantRegistry` (loads `configs/tenants.json` when present, with built-in defaults).
- Built-in tenants: `dev-secret-key` (`tenant_default`, enterprise, 1000 req/min, model default threshold, $15,000 hard-block) and `demo-starter-key` (`tenant_starter`, starter, 60 req/min, custom threshold `0.65`, $5,000 hard-block).
- `X-API-Key` auth resolves tenant context per request; Redis velocity keys are tenant-isolated (`tenant:{tenant_id}:user:{user_id}:...`) to prevent cross-tenant data leakage.
- Sliding-window per-tenant rate limiting enforces plan quotas (Redis-backed with in-memory fallback) and returns `429 Too Many Requests` when exceeded.
- Tenant-specific controls apply in-line: `custom_threshold` (predictor decision boundary) and `hard_block_amount` (rule engine hard-block).

### Usage Metering
- `src/api/billing.py` meters monthly usage per tenant (`total_requests`, `rule_fast_passes`, `ml_inferences`, `fraud_blocked_count`) and persists to `data/processed/tenant_usage.json`.
- Prometheus counter `tenant_api_requests_total{tenant_id,plan}` tracks tenant traffic for observability/billing reconciliation.
- `GET /api/v1/billing/usage` (authenticated) returns current billing period, plan tier, included quota, overage units, and estimated bill (USD).

### Payment Gateway Adapters
- `POST /api/v1/webhooks/gateway` (authenticated) accepts normalized checkout/payment events from `stripe`, `shopify`, `payhere`, or `generic` providers.
- Adapter maps gateway fields into the internal transaction schema (merchant/card/risk signals, cold-start `device_score` baseline) and scores through the same hybrid rule+ML engine.
- Returns an actionable decision: `APPROVE`, `REVIEW`, or `DECLINE` (with mapped transaction and full prediction payload).
- Prometheus counter `gateway_webhook_events_total{provider,decision}` tracks gateway integration traffic.
- For `CRITICAL` fraud decisions on tenants with `webhook_url` configured, `src/api/main.py` dispatches a non-blocking signed JSON alert (`X-Sentinel-Signature` HMAC-SHA256, `SENTINEL_WEBHOOK_SECRET`) without impacting inference latency.

### Self-Serve Merchant Portal
- `src/dashboard/app.py` is a multi-tab Streamlit SaaS portal with sidebar tenant login (Enterprise/Starter presets or custom `X-API-Key`).
- **Tab 1: Real-Time Risk Scorer** — interactive scoring with `decision_source`, tenant threshold, velocity context, and SHAP explanations.
- **Tab 2: Analyst Review Queue (HITL)** — reviews flagged transactions from `data/processed/inference_logs.jsonl` and records "Confirm Fraud" / "Mark Legitimate" feedback.
- **Tab 3: Usage & Billing Portal** — shows tenant plan, rate limit/quota, monthly scored requests, fraud-prevented value, and estimated SaaS invoice.
- **Tab 4: Gateway & Webhook Simulator** — simulates Stripe/Shopify/PayHere checkout payloads and displays `APPROVE / REVIEW / DECLINE` decisions.

## Enterprise Architecture Extensions

### Hybrid Rule+ML Engine
- `src/api/rules.py` applies deterministic pre-ML rules before model inference.
- **Hard block (`RULE_HARD_BLOCK`)**: high amount + IP country mismatch + low device trust => immediate `CRITICAL` fraud decision.
- **Fast pass (`RULE_FAST_PASS`)**: trusted low-value grocery transaction => immediate `LOW` legit decision.
- All other traffic falls through to ONNX model scoring (`ML_ONNX`), preserving latency for obvious cases and ML coverage for ambiguous ones.

### Circuit Breaker
- `FraudPredictor.predict()` wraps champion ONNX inference with a timeout/bounded executor path.
- On inference timeout/error, the API degrades to a deterministic heuristic fallback (`CIRCUIT_BREAKER_FALLBACK`) with rule-style reason codes instead of failing the request.
- Responses remain schema-consistent (`fraud_probability`, `is_fraud`, `risk_level`, `top_risk_reasons`, `decision_source`).

### Shadow Deployment
- Champion decisions are served exclusively from the production (champion) model path.
- Optional challenger runs asynchronously/non-blocking when `artifacts/challenger_model.onnx` exists, or when `ENABLE_SHADOW_MODE=true` (simulated challenger via `best_model.joblib` if no challenger ONNX is present).
- Shadow comparisons log `champion_prob`, `challenger_prob`, `prob_diff`, `decision_agreement` to `data/processed/shadow_logs.jsonl`.
- Prometheus exposes `shadow_disagreements_total` for champion/challenger decision drift monitoring.

### PCI-DSS PII Tokenization
- `src/api/security.py` provides `hash_pii()` (HMAC-SHA256) keyed by `SENTINEL_PII_SALT` (default: `dev-pii-salt` for local dev).
- Inference logs store `user_token` (hashed) instead of raw `user_id` PII.
- Each inference log includes `model_version`, `decision_source`, `threshold_used`, and a SHA-256 `audit_hash` over a canonical decision payload for tamper-evident auditability.

### Analyst Feedback Loop
- `POST /api/v1/feedback` (protected by `X-API-Key`) accepts analyst-verified labels: `transaction_id`, `actual_is_fraud`, `analyst_id`, optional `notes`.
- Verified ground truth is appended to `data/processed/ground_truth_feedback.jsonl` for retraining/monitoring pipelines.
- Prometheus counter `analyst_feedback_total{label="fraud|legit"}` tracks confirmed fraud vs legit outcomes.

## Notes / Production Considerations
- The Redis feature store uses an **in-memory fallback** when Redis is unavailable (keeps local tests/dev reliable); production deployments should run with Redis healthy.
- Training logs to MLflow when reachable and falls back to a local SQLite-backed MLflow store when unavailable.
- Inference logs are appended to `data/processed/inference_logs.jsonl` to support production drift monitoring.
- Set a strong `SENTINEL_API_KEY` and `SENTINEL_PII_SALT` in production (do not use dev defaults).
