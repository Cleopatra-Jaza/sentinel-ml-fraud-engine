from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pandera as pa
from loguru import logger

from src.data.schema import TransactionSchema
from src.utils.config import load_config


def generate_realistic_fraud_dataset(
    n_samples: int = 120_000,
    n_users: int = 8_000,
    fraud_rate: float = 0.018,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic imbalanced financial transaction dataset."""
    rng = np.random.default_rng(seed)
    logger.info(f"Generating {n_samples:,} synthetic transactions across {n_users:,} users...")

    user_ids = np.array([f"USR_{i:06d}" for i in range(n_users)])
    assigned_users = rng.choice(user_ids, size=n_samples, replace=True)

    start_ts = pd.Timestamp("2025-01-01 00:00:00")
    offsets_sec = np.sort(rng.uniform(0, 30 * 86400, size=n_samples))
    timestamps = (start_ts + pd.to_timedelta(offsets_sec, unit="s")).to_numpy().copy()

    categories = [
        "grocery",
        "electronics",
        "travel",
        "dining",
        "crypto_exchange",
        "luxury",
        "utilities",
    ]
    cat_probs = [0.28, 0.14, 0.10, 0.25, 0.05, 0.06, 0.12]
    merchant_category = rng.choice(categories, size=n_samples, p=cat_probs)

    card_type = rng.choice(["debit", "credit", "virtual"], size=n_samples, p=[0.50, 0.40, 0.10])
    amount = np.clip(np.round(rng.lognormal(mean=3.8, sigma=1.1, size=n_samples), 2), 1.0, 25_000.0)

    device_trust_score = np.round(rng.beta(a=5.0, b=1.5, size=n_samples), 4)
    ip_country_match = rng.choice([0, 1], size=n_samples, p=[0.06, 0.94])
    distance_from_home_km = np.round(rng.exponential(scale=18.0, size=n_samples), 2)

    high_risk_cat = np.isin(merchant_category, ["crypto_exchange", "luxury", "electronics"]).astype(
        float
    )
    is_virtual = (card_type == "virtual").astype(float)
    hour_of_day = pd.DatetimeIndex(timestamps).hour
    late_night = ((hour_of_day >= 1) & (hour_of_day <= 5)).astype(float)

    risk_logit = (
        -5.8
        + 1.6 * (1.0 - device_trust_score)
        + 1.8 * (1 - ip_country_match)
        + 0.008 * np.minimum(distance_from_home_km, 300.0)
        + 0.9 * high_risk_cat
        + 0.7 * is_virtual
        + 0.6 * late_night
        + 0.45 * np.log1p(amount / 100.0)
        + rng.normal(0, 0.6, size=n_samples)
    )

    probs = 1.0 / (1.0 + np.exp(-risk_logit))
    threshold = np.quantile(probs, 1.0 - fraud_rate)
    is_fraud = (probs >= threshold).astype(int)

    fraud_indices = np.where(is_fraud == 1)[0]
    burst_seeds = rng.choice(fraud_indices, size=min(350, len(fraud_indices)), replace=False)
    for idx in burst_seeds:
        if idx + 2 < n_samples:
            assigned_users[idx + 1] = assigned_users[idx]
            assigned_users[idx + 2] = assigned_users[idx]
            timestamps[idx + 1] = timestamps[idx] + pd.Timedelta(seconds=int(rng.integers(15, 180)))
            timestamps[idx + 2] = timestamps[idx + 1] + pd.Timedelta(
                seconds=int(rng.integers(15, 180))
            )
            is_fraud[idx + 1] = 1
            is_fraud[idx + 2] = 1

    df = (
        pd.DataFrame(
            {
                "transaction_id": [f"TXN_{i:08d}" for i in range(n_samples)],
                "user_id": assigned_users,
                "timestamp": timestamps,
                "amount": amount,
                "merchant_category": merchant_category,
                "card_type": card_type,
                "device_trust_score": device_trust_score,
                "ip_country_match": ip_country_match,
                "distance_from_home_km": distance_from_home_km,
                "is_fraud": is_fraud,
            }
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df


def _sigmoid(x: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    arr = np.clip(arr, -20, 20)
    return 1.0 / (1.0 + np.exp(-arr))


def load_creditcard_csv_dataset(csv_path: str | Path, seed: int = 42) -> pd.DataFrame:
    """Map Kaggle/ULB creditcard.csv schema into the project's TransactionSchema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Credit card CSV not found: {path}")

    logger.info(f"Loading real-world credit card dataset from {path} ...")
    raw = pd.read_csv(path)
    required = {"Time", "Amount", "Class", *[f"V{i}" for i in range(1, 29)]}
    missing = sorted(required - set(raw.columns))
    if missing:
        preview = missing[:8]
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(f"CSV missing required columns: {preview}{suffix}")

    df = raw.copy()
    n = len(df)
    if n == 0:
        raise ValueError("Credit card CSV is empty")

    # Time is seconds elapsed in the original dataset; map to deterministic ISO timestamps.
    base_ts = pd.Timestamp("2025-01-01T00:00:00Z")
    df["timestamp"] = base_ts + pd.to_timedelta(
        pd.to_numeric(df["Time"], errors="coerce").fillna(0), unit="s"
    )

    # Stable pseudo-user assignment derived from PCA-like components.
    v1_rank = pd.to_numeric(df["V1"], errors="coerce").fillna(0).rank(method="average")
    v2_rank = pd.to_numeric(df["V2"], errors="coerce").fillna(0).rank(method="average")
    user_bucket = ((v1_rank * 997).astype(int) + (v2_rank * 991).astype(int)) % max(
        1000, min(20000, n)
    )
    df["user_id"] = "USR_CC_" + user_bucket.astype(str).str.zfill(6)
    df["transaction_id"] = [f"TXN_CC_{i:08d}" for i in range(n)]

    amount = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.01).clip(
        lower=0.01, upper=1_000_000.0
    )
    df["amount"] = amount.astype(float)

    # Derive categorical/context fields from principal components (deterministic mapping).
    v1 = pd.to_numeric(df["V1"], errors="coerce").fillna(0.0)
    v2 = pd.to_numeric(df["V2"], errors="coerce").fillna(0.0)
    v3 = pd.to_numeric(df["V3"], errors="coerce").fillna(0.0)
    v4 = pd.to_numeric(df["V4"], errors="coerce").fillna(0.0)
    v6 = pd.to_numeric(df["V6"], errors="coerce").fillna(0.0)
    v10 = pd.to_numeric(df["V10"], errors="coerce").fillna(0.0)
    v12 = pd.to_numeric(df["V12"], errors="coerce").fillna(0.0)
    v14 = pd.to_numeric(df["V14"], errors="coerce").fillna(0.0)

    categories = np.array(
        ["grocery", "electronics", "travel", "dining", "crypto_exchange", "luxury", "utilities"]
    )
    cat_idx = (
        (v2.rank(method="average", pct=True) * len(categories))
        .astype(int)
        .clip(0, len(categories) - 1)
    )
    df["merchant_category"] = categories[cat_idx.to_numpy()]

    card_score = _sigmoid(v4 - 0.25 * v1)
    df["card_type"] = np.where(
        card_score < 0.50,
        "debit",
        np.where(card_score < 0.85, "credit", "virtual"),
    )

    # device_trust_score and distance_from_home_km derived from PCs.
    trust_raw = 0.55 - 0.10 * v14 - 0.08 * v10 - 0.05 * v12 + 0.04 * (-v3) + 0.02 * v6
    df["device_trust_score"] = (
        pd.Series(_sigmoid(trust_raw), index=df.index).clip(0.0, 1.0).round(4)
    )

    distance_raw = (
        np.abs(v1) * 18.0 + np.abs(v3) * 10.0 + np.abs(v12) * 8.0 + np.abs(amount) / 250.0
    )
    df["distance_from_home_km"] = (
        pd.Series(distance_raw, index=df.index).clip(0.0, 5000.0).round(2)
    )

    ip_match_prob = pd.Series(_sigmoid(0.8 - 0.35 * np.abs(v4) - 0.15 * np.abs(v2)), index=df.index)
    rng = np.random.default_rng(seed)
    df["ip_country_match"] = (rng.random(n) < ip_match_prob.to_numpy()).astype(int)

    # Preserve real fraud label.
    df["is_fraud"] = pd.to_numeric(df["Class"], errors="coerce").fillna(0).astype(int).clip(0, 1)

    out = df[
        [
            "transaction_id",
            "user_id",
            "timestamp",
            "amount",
            "merchant_category",
            "card_type",
            "device_trust_score",
            "ip_country_match",
            "distance_from_home_km",
            "is_fraud",
        ]
    ].copy()

    out = out.sort_values("timestamp").reset_index(drop=True)
    logger.info(
        "Loaded credit card dataset rows={} fraud_rate={:.4f}%",
        len(out),
        out["is_fraud"].mean() * 100,
    )
    return out


def run_ingestion(
    config_path: str = "configs/config.yaml",
    source: str = "synthetic",
    csv_path: str | Path | None = None,
) -> Path:
    cfg = load_config(config_path)
    raw_path = Path(cfg.data.raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if source == "synthetic":
        df = generate_realistic_fraud_dataset(
            fraud_rate=cfg.data.fraud_rate_target,
            seed=cfg.project.random_seed,
        )
    elif source == "creditcard":
        if not csv_path:
            raise ValueError("--csv-path is required when --source creditcard")
        df = load_creditcard_csv_dataset(csv_path=csv_path, seed=cfg.project.random_seed)
    else:
        raise ValueError(f"Unsupported source '{source}'. Use 'synthetic' or 'creditcard'.")

    logger.info("Validating dataset against Pandera TransactionSchema...")
    try:
        validated_df = TransactionSchema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        logger.error(f"Data validation failed:\n{err.failure_cases}")
        raise

    validated_df.to_parquet(raw_path, index=False)
    fraud_pct = validated_df["is_fraud"].mean() * 100
    logger.success(
        f"Saved {len(validated_df):,} validated transactions to {raw_path} "
        f"(source={source}, Fraud rate: {fraud_pct:.2f}%)"
    )
    return raw_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest transaction data for Sentinel.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument(
        "--source",
        choices=["synthetic", "creditcard"],
        default="synthetic",
        help="Data source to ingest",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Path to creditcard.csv (required when --source creditcard)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_ingestion(config_path=args.config, source=args.source, csv_path=args.csv_path)
