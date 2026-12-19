from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "amount",
    "log_amount",
    "device_trust_score",
    "ip_country_match",
    "distance_from_home_km",
    "hour_sin",
    "hour_cos",
    "is_late_night",
    "is_weekend",
    "tx_count_1h",
    "tx_count_24h",
    "seconds_since_last_tx",
    "amount_to_user_avg_ratio",
]
CATEGORICAL_FEATURES = ["merchant_category", "card_type"]
ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def compute_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free temporal and behavioral features.

    All per-user statistics are strictly backward-looking (exclude the current
    transaction) to prevent future leakage.
    """
    out = df.sort_values(["user_id", "timestamp"], kind="mergesort").copy().reset_index(drop=True)

    out["log_amount"] = np.log1p(out["amount"].astype(float))

    hour = out["timestamp"].dt.hour.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["is_late_night"] = (
        (out["timestamp"].dt.hour >= 1) & (out["timestamp"].dt.hour <= 5)
    ).astype(int)
    out["is_weekend"] = (out["timestamp"].dt.dayofweek >= 5).astype(int)

    # Strictly backward-looking: time since the user's previous transaction.
    prev_ts = out.groupby("user_id")["timestamp"].shift(1)
    out["seconds_since_last_tx"] = (out["timestamp"] - prev_ts).dt.total_seconds()
    out["seconds_since_last_tx"] = out["seconds_since_last_tx"].fillna(86400.0).astype(float)

    # Strictly backward-looking rolling counts per user over 1h/24h windows.
    # The time-based rolling includes the current row; subtract 1 to count only
    # prior transactions in the window. Index is preserved for safe alignment.
    def _rolling_count(group: pd.DataFrame, window: str) -> pd.Series:
        rolled = (
            group.set_index("timestamp")["amount"].rolling(window).count().subtract(1).clip(lower=0)
        )
        rolled.index = group.index
        return rolled.astype(float)

    out["tx_count_1h"] = out.groupby("user_id", group_keys=False).apply(_rolling_count, window="1h")
    out["tx_count_24h"] = out.groupby("user_id", group_keys=False).apply(
        _rolling_count, window="24h"
    )

    # Strictly backward-looking expanding mean: exclude current transaction.
    expanding_mean = (
        out.groupby("user_id")["amount"]
        .apply(lambda s: s.shift(1).expanding().mean())
        .reset_index(level=0, drop=True)
    )
    out["amount_to_user_avg_ratio"] = (out["amount"] / expanding_mean).replace(
        [np.inf, -np.inf], 1.0
    )
    out["amount_to_user_avg_ratio"] = out["amount_to_user_avg_ratio"].fillna(1.0).astype(float)

    return out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def temporal_train_val_test_split(
    df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.20
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically ordered DataFrame into train/val/test by time."""
    n = len(df)
    train_end = int(n * (1 - val_size - test_size))
    val_end = int(n * (1 - test_size))
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    return train, val, test


def build_preprocessor() -> ColumnTransformer:
    """Build a sklearn preprocessor for model-ready numeric/categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
