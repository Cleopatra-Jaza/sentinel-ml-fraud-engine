from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from loguru import logger

from src.api.feature_store import OnlineFeatureStore
from src.api.predictor import FraudPredictor
from src.api.schemas import HealthResponse, PredictionResponse, TransactionRequest
from src.features.engineering import ALL_MODEL_FEATURES
from src.utils.config import load_config


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = load_config("configs/config.yaml")
    app.state.settings = cfg

    feature_store = OnlineFeatureStore(cfg.redis)
    await feature_store.connect()
    app.state.feature_store = feature_store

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
        await feature_store.close()
        logger.info("FastAPI lifespan shutdown complete.")


app = FastAPI(title="Sentinel Fraud Detection API", version="0.1.0", lifespan=lifespan)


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


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(request: Request, payload: TransactionRequest) -> PredictionResponse:
    predictor: FraudPredictor = request.app.state.predictor
    feature_store: OnlineFeatureStore = request.app.state.feature_store

    if not predictor.is_loaded:
        error = getattr(request.app.state, "model_load_error", "unknown error")
        raise HTTPException(status_code=503, detail=f"Model artifacts not loaded: {error}")

    start = time.perf_counter()
    velocity_context = await feature_store.get_and_update_user_velocity(
        user_id=payload.user_id,
        timestamp=payload.timestamp,
        amount=payload.amount,
    )

    result = predictor.predict(payload, velocity_context)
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
    )

    log_record = {
        "logged_at_utc": datetime.now(UTC).isoformat(),
        "request": payload.model_dump(mode="json"),
        "response": response.model_dump(mode="json"),
        "model_name": predictor.model_name,
        "feature_contract": ALL_MODEL_FEATURES,
    }
    try:
        _append_jsonl(Path("data/processed/inference_logs.jsonl"), log_record)
    except Exception as exc:
        logger.warning(f"Failed to append inference log: {exc}")

    logger.info(
        "prediction txn_id={} user_id={} prob={:.6f} fraud={} risk={} latency_ms={:.3f}",
        response.transaction_id,
        response.user_id,
        response.fraud_probability,
        response.is_fraud,
        response.risk_level,
        response.latency_ms,
    )

    return response
