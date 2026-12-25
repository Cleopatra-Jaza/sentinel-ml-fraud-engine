from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.ingest import load_creditcard_csv_dataset, run_ingestion
from src.data.schema import TransactionSchema


def _make_creditcard_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Time": np.sort(rng.integers(0, 172800, size=n)),
            "Amount": np.round(rng.uniform(0.5, 500.0, size=n), 2),
            "Class": rng.choice([0, 1], size=n, p=[0.97, 0.03]),
        }
    )
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(0, 1, size=n)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def test_load_creditcard_csv_maps_and_validates(tmp_path) -> None:
    csv = tmp_path / "creditcard.csv"
    _make_creditcard_df().to_csv(csv, index=False)

    mapped = load_creditcard_csv_dataset(csv, seed=42)
    validated = TransactionSchema.validate(mapped, lazy=True)

    assert len(validated) == 200
    assert set(validated.columns) == {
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
    }
    assert validated["is_fraud"].isin([0, 1]).all()
    assert validated["ip_country_match"].isin([0, 1]).all()
    assert validated["device_trust_score"].between(0, 1).all()
    assert (validated["distance_from_home_km"] >= 0).all()
    assert (validated["amount"] > 0).all()
    assert validated["timestamp"].is_monotonic_increasing
    raw = pd.read_csv(csv)
    assert int(validated["is_fraud"].sum()) == int(raw["Class"].sum())


def test_run_ingestion_creditcard_source_writes_parquet(tmp_path) -> None:
    csv = tmp_path / "creditcard.csv"
    _make_creditcard_df(n=120).to_csv(csv, index=False)

    raw_out = tmp_path / "out" / "transactions.parquet"
    cfg = tmp_path / "config.yaml"
    processed = (tmp_path / "processed").as_posix()
    cfg.write_text(
        "\n".join(
            [
                "project:",
                "  name: test",
                "  random_seed: 42",
                "data:",
                f"  raw_path: {raw_out.as_posix()}",
                f"  processed_dir: {processed}",
                "  test_size: 0.15",
                "  val_size: 0.15",
                "  fraud_rate_target: 0.02",
                "mlflow:",
                "  tracking_uri: mlruns",
                "  experiment_name: x",
                "  registered_model_name: x",
                "redis:",
                "  host: localhost",
                "  port: 6379",
                "  db: 0",
                "  ttl_seconds: 60",
                "training:",
                "  n_jobs: 1",
                "  n_trials: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    out = run_ingestion(config_path=str(cfg), source="creditcard", csv_path=csv)
    assert out.exists()
    saved = pd.read_parquet(out)
    assert len(saved) == 120
    assert "is_fraud" in saved.columns


def test_load_creditcard_missing_columns_raises(tmp_path) -> None:
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [1], "Amount": [1.0]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_creditcard_csv_dataset(csv)


def test_load_creditcard_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_creditcard_csv_dataset(tmp_path / "nope.csv")


def test_run_ingestion_creditcard_requires_csv_path(tmp_path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "\n".join(
            [
                "project: {name: test, random_seed: 1}",
                (
                    "data: {raw_path: out.parquet, processed_dir: p, test_size: 0.1, "
                    "val_size: 0.1, fraud_rate_target: 0.01}"
                ),
                "mlflow: {tracking_uri: mlruns, experiment_name: x, registered_model_name: x}",
                "redis: {host: localhost, port: 6379, db: 0, ttl_seconds: 60}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--csv-path is required"):
        run_ingestion(config_path=str(cfg), source="creditcard", csv_path=None)
