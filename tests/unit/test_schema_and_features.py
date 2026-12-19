from __future__ import annotations

import numpy as np
import pandas as pd
import pandera as pa
import pytest

from src.data.schema import TransactionSchema
from src.features.engineering import (
    compute_behavioral_features,
    temporal_train_val_test_split,
)


def _valid_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["TXN_0001", "TXN_0002"],
            "user_id": ["USR_001", "USR_002"],
            "timestamp": pd.to_datetime(["2025-01-01 10:00:00", "2025-01-01 10:05:00"]),
            "amount": [120.50, 45.00],
            "merchant_category": ["grocery", "travel"],
            "card_type": ["debit", "credit"],
            "device_trust_score": [0.95, 0.70],
            "ip_country_match": [1, 0],
            "distance_from_home_km": [2.0, 120.5],
            "is_fraud": [0, 1],
        }
    )


def test_transaction_schema_accepts_valid_data() -> None:
    validated = TransactionSchema.validate(_valid_transactions(), lazy=True)
    assert len(validated) == 2
    assert validated["transaction_id"].is_unique


def test_transaction_schema_rejects_invalid_amount_and_category() -> None:
    bad = _valid_transactions()
    bad.loc[0, "amount"] = -10.0
    bad.loc[1, "merchant_category"] = "unknown_category"

    with pytest.raises(pa.errors.SchemaErrors) as exc_info:
        TransactionSchema.validate(bad, lazy=True)

    failure_cases = exc_info.value.failure_cases
    failed_columns = set(failure_cases["column"].astype(str))
    assert "amount" in failed_columns
    assert "merchant_category" in failed_columns


def test_compute_behavioral_features_no_leakage_and_non_negative_counts() -> None:
    df = pd.DataFrame(
        {
            "transaction_id": ["T1", "T2", "T3", "T4"],
            "user_id": ["U1", "U1", "U2", "U1"],
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01 10:00:00",  # U1
                    "2025-01-01 10:30:00",  # U1 (30m later)
                    "2025-01-01 10:15:00",  # U2
                    "2025-01-01 09:00:00",  # U1 earlier tx but placed out of order
                ]
            ),
            "amount": [100.0, 200.0, 50.0, 10.0],
            "merchant_category": ["grocery", "electronics", "dining", "travel"],
            "card_type": ["debit", "credit", "debit", "virtual"],
            "device_trust_score": [0.9, 0.8, 0.7, 0.6],
            "ip_country_match": [1, 1, 0, 1],
            "distance_from_home_km": [1.0, 2.0, 3.0, 4.0],
            "is_fraud": [0, 0, 0, 0],
        }
    )

    # Intentionally shuffled input order.
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    out = compute_behavioral_features(shuffled)

    # Non-negative rolling counts.
    assert (out["tx_count_1h"] >= 0).all()
    assert (out["tx_count_24h"] >= 0).all()

    # First transaction per user has no prior history.
    first_u1 = out[out["user_id"] == "U1"].sort_values("timestamp").iloc[0]
    first_u2 = out[out["user_id"] == "U2"].iloc[0]
    assert first_u1["tx_count_1h"] == 0.0
    assert first_u1["tx_count_24h"] == 0.0
    assert first_u1["seconds_since_last_tx"] == 86400.0
    assert first_u1["amount_to_user_avg_ratio"] == 1.0
    assert first_u2["tx_count_1h"] == 0.0
    assert first_u2["tx_count_24h"] == 0.0

    # Leakage guard: counts include only prior transactions (not current/future).
    u1 = out[out["user_id"] == "U1"].sort_values("timestamp").reset_index(drop=True)
    # u1 rows are T4(09:00), T1(10:00), T2(10:30)
    # At 10:00, previous is 09:00 (exactly 60m ago; pandas time rolling boundary may exclude).
    assert u1.loc[1, "tx_count_24h"] == 1.0
    # At 10:30, previous within 1h is 10:00 only (09:00 is 90m ago).
    assert u1.loc[2, "tx_count_1h"] == 1.0
    assert u1.loc[2, "tx_count_24h"] == 2.0
    # Ratio uses shifted expanding mean (excludes current amount).
    # T1 amount=100, previous only T4 amount=10 => ratio 100/10 = 10
    assert np.isclose(u1.loc[1, "amount_to_user_avg_ratio"], 100.0 / 10.0)


def test_temporal_train_val_test_split_enforces_chronological_order() -> None:
    ts = pd.date_range("2025-01-01", periods=100, freq="h")
    df = (
        pd.DataFrame(
            {
                "transaction_id": [f"TXN_{i:03d}" for i in range(len(ts))],
                "timestamp": ts,
                "user_id": ["USR_001"] * len(ts),
                "amount": np.linspace(1.0, 100.0, len(ts)),
            }
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    train, val, test = temporal_train_val_test_split(df, val_size=0.15, test_size=0.20)

    assert len(train) + len(val) + len(test) == len(df)
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()
    # No overlap by transaction_id.
    assert set(train["transaction_id"]).isdisjoint(set(val["transaction_id"]))
    assert set(train["transaction_id"]).isdisjoint(set(test["transaction_id"]))
    assert set(val["transaction_id"]).isdisjoint(set(test["transaction_id"]))
