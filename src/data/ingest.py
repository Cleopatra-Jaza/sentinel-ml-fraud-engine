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


def run_ingestion(config_path: str = "configs/config.yaml") -> Path:
    cfg = load_config(config_path)
    raw_path = Path(cfg.data.raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_realistic_fraud_dataset(
        fraud_rate=cfg.data.fraud_rate_target,
        seed=cfg.project.random_seed,
    )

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
        f"(Fraud rate: {fraud_pct:.2f}%)"
    )
    return raw_path


if __name__ == "__main__":
    run_ingestion()
