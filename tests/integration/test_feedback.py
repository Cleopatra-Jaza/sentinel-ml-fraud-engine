from __future__ import annotations

import os
from datetime import datetime

from fastapi.testclient import TestClient

os.environ.setdefault("REDIS_HOST", "127.0.0.1")
os.environ.setdefault("REDIS_PORT", "6399")
os.environ.setdefault("SENTINEL_API_KEY", "dev-secret-key")

from src.api.main import app  # noqa: E402

API_KEY_HEADER = {"X-API-Key": os.environ["SENTINEL_API_KEY"]}


def test_feedback_endpoint_records_ground_truth(monkeypatch) -> None:
    records = []

    def fake_append(path, record):
        records.append((str(path), record))

    monkeypatch.setattr("src.api.main._append_jsonl", fake_append)

    with TestClient(app) as client:
        unauth = client.post(
            "/api/v1/feedback",
            json={
                "transaction_id": "TXN_FB_1",
                "actual_is_fraud": True,
                "analyst_id": "analyst_42",
                "notes": "confirmed fraud",
            },
        )
        assert unauth.status_code == 401

        resp = client.post(
            "/api/v1/feedback",
            headers=API_KEY_HEADER,
            json={
                "transaction_id": "TXN_FB_1",
                "actual_is_fraud": True,
                "analyst_id": "analyst_42",
                "notes": "confirmed fraud",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "recorded"
        assert body["transaction_id"] == "TXN_FB_1"
        assert body["actual_is_fraud"] is True
        assert body["analyst_id"] == "analyst_42"
        assert "recorded_at_utc" in body

        # verify persisted record
        assert len(records) == 1
        path, rec = records[0]
        assert path.replace("\\", "/").endswith("data/processed/ground_truth_feedback.jsonl")
        assert rec["transaction_id"] == "TXN_FB_1"
        assert rec["actual_is_fraud"] is True
        assert rec["analyst_id"] == "analyst_42"
        assert rec["notes"] == "confirmed fraud"
        # ISO timestamp parseable
        datetime.fromisoformat(rec["recorded_at_utc"])

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "analyst_feedback_total" in metrics.text
