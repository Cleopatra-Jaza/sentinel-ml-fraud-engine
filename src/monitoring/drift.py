from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.api.predictor import FraudPredictor
from src.api.schemas import TransactionRequest
from src.features.engineering import (
    ALL_MODEL_FEATURES,
    NUMERIC_FEATURES,
    compute_behavioral_features,
)

REPORT_HTML_PATH = Path("reports/drift_report.html")
REPORT_JSON_PATH = Path("reports/drift_summary.json")
RAW_DATA_PATH = Path("data/raw/transactions.parquet")
INFERENCE_LOG_PATH = Path("data/processed/inference_logs.jsonl")


def _load_reference_data(sample_size: int = 5000, seed: int = 42) -> pd.DataFrame:
    df = pd.read_parquet(RAW_DATA_PATH)
    # stratified-ish sample by is_fraud when present
    if "is_fraud" in df.columns and df["is_fraud"].nunique() > 1:
        fraud = df[df["is_fraud"] == 1]
        non_fraud = df[df["is_fraud"] == 0]
        n_fraud = min(len(fraud), max(1, int(sample_size * (len(fraud) / max(len(df), 1)))))
        n_fraud = max(n_fraud, min(len(fraud), 50))
        n_non = min(len(non_fraud), sample_size - n_fraud)
        ref = pd.concat(
            [
                fraud.sample(n=n_fraud, random_state=seed),
                non_fraud.sample(n=n_non, random_state=seed),
            ],
            ignore_index=True,
        )
    else:
        ref = df.sample(n=min(sample_size, len(df)), random_state=seed).reset_index(drop=True)
    return ref.sort_values("timestamp").reset_index(drop=True)


def _score_dataframe(predictor: FraudPredictor, df: pd.DataFrame) -> pd.DataFrame:
    """Compute model features + fraud_probability for a raw transaction frame."""
    featured = compute_behavioral_features(df)
    probs: list[float] = []
    for row in featured.itertuples(index=False):
        request = TransactionRequest(
            transaction_id=str(row.transaction_id),
            user_id=str(row.user_id),
            timestamp=row.timestamp.to_pydatetime(),
            amount=float(row.amount),
            merchant_category=str(row.merchant_category),
            card_type=str(row.card_type),
            device_trust_score=float(row.device_trust_score),
            ip_country_match=int(row.ip_country_match),
            distance_from_home_km=float(row.distance_from_home_km),
        )
        velocity = {
            "tx_count_1h": float(row.tx_count_1h),
            "tx_count_24h": float(row.tx_count_24h),
            "seconds_since_last_tx": float(row.seconds_since_last_tx),
            "amount_to_user_avg_ratio": float(row.amount_to_user_avg_ratio),
        }
        pred = predictor.predict(request, velocity)
        probs.append(float(pred["fraud_probability"]))
    scored = featured[ALL_MODEL_FEATURES].copy()
    scored["fraud_probability"] = probs
    return scored


def _load_production_from_logs(
    predictor: FraudPredictor, min_rows: int = 50
) -> pd.DataFrame | None:
    if not INFERENCE_LOG_PATH.exists():
        return None
    rows: list[dict[str, Any]] = []
    with INFERENCE_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            req = rec.get("request", {})
            resp = rec.get("response", {})
            if not req:
                continue
            row = {
                "transaction_id": req.get("transaction_id"),
                "user_id": req.get("user_id"),
                "timestamp": req.get("timestamp"),
                "amount": req.get("amount"),
                "merchant_category": req.get("merchant_category"),
                "card_type": req.get("card_type"),
                "device_trust_score": req.get("device_trust_score"),
                "ip_country_match": req.get("ip_country_match"),
                "distance_from_home_km": req.get("distance_from_home_km"),
            }
            # Keep response probability if present; otherwise recompute.
            row["_logged_fraud_probability"] = resp.get("fraud_probability")
            rows.append(row)
    if len(rows) < min_rows:
        return None
    raw = pd.DataFrame(rows)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    featured = compute_behavioral_features(raw)
    if raw["_logged_fraud_probability"].notna().all():
        scored = featured[ALL_MODEL_FEATURES].copy()
        # Align probabilities to featured order (featured was sorted by timestamp)
        prob_map = {
            str(r.transaction_id): float(r._logged_fraud_probability)
            for r in raw.itertuples(index=False)
        }
        scored["fraud_probability"] = [
            float(prob_map.get(str(tid), 0.0)) for tid in featured["transaction_id"].astype(str)
        ]
        return scored
    return _score_dataframe(predictor, raw.drop(columns=["_logged_fraud_probability"]))


def _synthesize_drifted_production(
    reference_raw: pd.DataFrame, n: int = 1000, seed: int = 7
) -> pd.DataFrame:
    """Create a realistic drifted batch (amount/trust/ip_country_match shifted)."""
    rng = np.random.default_rng(seed)
    base = reference_raw.sample(n=min(n, len(reference_raw)), random_state=seed).copy()
    if len(base) < n:
        extra = reference_raw.sample(n=n - len(base), replace=True, random_state=seed + 1).copy()
        base = pd.concat([base, extra], ignore_index=True)

    # Shift amount upward (inflation/fraud burst) and widen spread.
    base["amount"] = np.clip(
        base["amount"].astype(float) * rng.uniform(1.4, 3.2, size=len(base))
        + rng.normal(120.0, 60.0, size=len(base)),
        1.0,
        1_000_000.0,
    ).round(2)
    # Degrade device trust and increase country mismatch rate.
    base["device_trust_score"] = np.clip(
        base["device_trust_score"].astype(float) * rng.uniform(0.2, 0.75, size=len(base)),
        0.0,
        1.0,
    ).round(4)
    mismatch_mask = rng.random(len(base)) < 0.35
    base.loc[mismatch_mask, "ip_country_match"] = 0
    # More high-risk categories and virtual cards.
    high_risk = np.array(["crypto_exchange", "luxury", "electronics"])
    cat_mask = rng.random(len(base)) < 0.45
    base.loc[cat_mask, "merchant_category"] = rng.choice(high_risk, size=cat_mask.sum())
    card_mask = rng.random(len(base)) < 0.40
    base.loc[card_mask, "card_type"] = "virtual"
    # Shift distances upward.
    base["distance_from_home_km"] = np.clip(
        base["distance_from_home_km"].astype(float) + rng.exponential(scale=120.0, size=len(base)),
        0.0,
        None,
    ).round(2)
    # Move timestamps forward to look like recent traffic.
    max_ts = pd.to_datetime(reference_raw["timestamp"]).max()
    offsets = pd.to_timedelta(rng.uniform(0, 7 * 24 * 3600, size=len(base)), unit="s")
    base["timestamp"] = max_ts + offsets
    base = base.sort_values("timestamp").reset_index(drop=True)
    # New transaction IDs to avoid confusion.
    base["transaction_id"] = [f"DRIFT_{i:08d}" for i in range(len(base))]
    return base


def _build_report(reference: pd.DataFrame, current: pd.DataFrame):
    """Build Evidently report with compatibility across 0.4.x and 0.7.x APIs."""
    # Evidently 0.7+
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        metrics: list[Any] = [DataDriftPreset()]
        # Try to add target/prediction drift preset if available in this version.
        try:
            from evidently.presets import TargetDriftPreset  # type: ignore

            metrics.append(TargetDriftPreset())
        except Exception:
            try:
                from evidently.presets import RegressionPreset  # not ideal, but fallback

                # skip unsuitable preset
                _ = RegressionPreset
            except Exception:
                pass
        report = Report(metrics=metrics)
        result = report.run(reference_data=reference, current_data=current)
        return result, "evidently>=0.7"
    except Exception:
        pass

    # Evidently 0.4.x legacy API
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset  # type: ignore
    from evidently.report import Report  # type: ignore

    report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    return report, "evidently<0.7"


def _extract_summary(result: Any, reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    """Extract a stable summary from Evidently result/report across versions."""
    summary: dict[str, Any] = {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "dataset_drift_detected": None,
        "drifted_feature_count": None,
        "share_of_drifted_columns": None,
        "feature_drift_scores": {},
    }

    payload: dict[str, Any] = {}
    try:
        if hasattr(result, "dict"):
            payload = result.dict()
        elif hasattr(result, "json"):
            payload = json.loads(result.json())
    except Exception:
        payload = {}

    # Try Evidently 0.7 structure.
    try:
        metrics = payload.get("metrics", [])
        for metric in metrics:
            metric_result = metric.get("result", {})
            if "drift_share" in metric_result and "number_of_drifted_columns" in metric_result:
                summary["dataset_drift_detected"] = bool(
                    metric_result.get("dataset_drift", metric_result.get("drift_share", 0) > 0)
                )
                summary["drifted_feature_count"] = int(
                    metric_result.get("number_of_drifted_columns", 0)
                )
                summary["share_of_drifted_columns"] = float(metric_result.get("drift_share", 0.0))
            # Per-column drift details sometimes appear under different keys.
            drift_by_columns = metric_result.get("drift_by_columns") or {}
            for feature, info in drift_by_columns.items():
                if isinstance(info, dict):
                    score = info.get("drift_score")
                    if score is not None:
                        summary["feature_drift_scores"][feature] = {
                            "drift_score": float(score),
                            "drift_detected": bool(info.get("drift_detected", False)),
                        }
    except Exception:
        pass

    # Try legacy 0.4.x structure.
    if summary["dataset_drift_detected"] is None:
        try:
            data = result.as_dict() if hasattr(result, "as_dict") else {}
            for metric in data.get("metrics", []):
                res = metric.get("result", {})
                if "dataset_drift" in res:
                    summary["dataset_drift_detected"] = bool(res.get("dataset_drift"))
                    summary["drifted_feature_count"] = int(res.get("number_of_drifted_columns", 0))
                    summary["share_of_drifted_columns"] = float(
                        res.get("share_of_drifted_columns", 0.0)
                    )
                    for feature, info in (res.get("drift_by_columns") or {}).items():
                        if isinstance(info, dict) and "drift_score" in info:
                            summary["feature_drift_scores"][feature] = {
                                "drift_score": float(info["drift_score"]),
                                "drift_detected": bool(info.get("drift_detected", False)),
                            }
        except Exception:
            pass

    # Fallback: simple PSI-like numeric drift heuristic if Evidently parsing failed.
    if summary["dataset_drift_detected"] is None:
        drift_scores = {}
        drifted = 0
        numeric_cols = [
            c for c in [*NUMERIC_FEATURES, "fraud_probability"] if c in reference.columns
        ]
        for col in numeric_cols:
            ref = reference[col].astype(float)
            cur = current[col].astype(float)
            # Population Stability Index (simple binned)
            bins = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()) + 1e-9, 11)
            ref_hist, _ = np.histogram(ref, bins=bins)
            cur_hist, _ = np.histogram(cur, bins=bins)
            ref_pct = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-6, None)
            cur_pct = np.clip(cur_hist / max(cur_hist.sum(), 1), 1e-6, None)
            psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
            detected = psi >= 0.2
            drift_scores[col] = {"drift_score": psi, "drift_detected": detected}
            if detected:
                drifted += 1
        summary["dataset_drift_detected"] = drifted > 0
        summary["drifted_feature_count"] = drifted
        summary["share_of_drifted_columns"] = float(drifted / max(len(numeric_cols), 1))
        summary["feature_drift_scores"] = drift_scores
        summary["summary_source"] = "fallback_psi"
    else:
        summary["summary_source"] = "evidently"

    return summary


def run_drift_monitoring() -> dict[str, Any]:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Reference data not found: {RAW_DATA_PATH}")

    logger.info("Loading predictor for drift scoring...")
    predictor = FraudPredictor("artifacts")
    predictor.load()

    reference_raw = _load_reference_data(sample_size=5000)
    logger.info(f"Reference raw rows: {len(reference_raw)}")

    current_scored = _load_production_from_logs(predictor, min_rows=50)
    if current_scored is None:
        logger.warning(
            "Fewer than 50 production inference logs found; synthesizing drifted production batch."
        )
        current_raw = _synthesize_drifted_production(reference_raw, n=1000)
        current_scored = _score_dataframe(predictor, current_raw)
        current_source = "synthetic_drifted_batch"
    else:
        current_source = "inference_logs"
        logger.info(f"Loaded {len(current_scored)} production rows from inference logs.")

    reference_scored = _score_dataframe(predictor, reference_raw)

    # Keep only model-relevant columns for drift report.
    report_cols = [
        c for c in [*ALL_MODEL_FEATURES, "fraud_probability"] if c in reference_scored.columns
    ]
    reference_scored = reference_scored[report_cols].copy()
    current_scored = current_scored[report_cols].copy()

    logger.info("Running Evidently drift report...")
    result, mode = _build_report(reference_scored, current_scored)

    REPORT_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(result, "save_html"):
        result.save_html(str(REPORT_HTML_PATH))
    elif hasattr(result, "save"):
        # some Evidently versions
        try:
            result.save(str(REPORT_HTML_PATH))
        except Exception:
            REPORT_HTML_PATH.write_text(
                "<html><body><h1>Drift report generated</h1></body></html>",
                encoding="utf-8",
            )
    else:
        REPORT_HTML_PATH.write_text(
            "<html><body><h1>Drift report generated</h1></body></html>",
            encoding="utf-8",
        )

    summary = _extract_summary(result, reference_scored, current_scored)
    summary["report_mode"] = mode
    summary["current_data_source"] = current_source
    summary["report_html"] = str(REPORT_HTML_PATH)
    summary["report_json"] = str(REPORT_JSON_PATH)

    REPORT_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Drift summary: dataset_drift_detected={} drifted_feature_count={} share={}",
        summary["dataset_drift_detected"],
        summary["drifted_feature_count"],
        summary["share_of_drifted_columns"],
    )
    logger.info(f"Saved drift report to {REPORT_HTML_PATH} and {REPORT_JSON_PATH}")
    return summary


if __name__ == "__main__":
    result = run_drift_monitoring()
    logger.success(json.dumps(result, indent=2))
