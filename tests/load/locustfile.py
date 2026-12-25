from __future__ import annotations

import os
import random
import uuid
from datetime import UTC, datetime

from locust import HttpUser, between, task


class FraudScoringUser(HttpUser):
    """Simulates mixed fraud-scoring traffic against the prediction API."""

    wait_time = between(0.1, 1.0)
    api_key = os.getenv("SENTINEL_API_KEY", "dev-secret-key")

    def on_start(self) -> None:
        self.headers = {"X-API-Key": self.api_key, "Content-Type": "application/json"}

    def _base_payload(self, *, amount: float, merchant_category: str, card_type: str,
                      device_trust_score: float, ip_country_match: int,
                      distance_from_home_km: float) -> dict:
        return {
            "transaction_id": f"TXN_LOCUST_{uuid.uuid4().hex[:12]}",
            "user_id": f"USR_{random.randint(1, 5000):06d}",
            "timestamp": datetime.now(UTC).isoformat(),
            "amount": round(amount, 2),
            "merchant_category": merchant_category,
            "card_type": card_type,
            "device_trust_score": device_trust_score,
            "ip_country_match": ip_country_match,
            "distance_from_home_km": round(distance_from_home_km, 2),
        }

    def _low_risk_payload(self) -> dict:
        return self._base_payload(
            amount=random.uniform(5.0, 120.0),
            merchant_category="grocery",
            card_type=random.choice(["debit", "credit"]),
            device_trust_score=random.uniform(0.75, 0.99),
            ip_country_match=1,
            distance_from_home_km=random.uniform(0.1, 25.0),
        )

    def _high_risk_payload(self) -> dict:
        return self._base_payload(
            amount=random.uniform(1500.0, 9800.0),
            merchant_category="crypto_exchange",
            card_type="virtual",
            device_trust_score=random.uniform(0.01, 0.35),
            ip_country_match=0,
            distance_from_home_km=random.uniform(150.0, 1500.0),
        )

    @task(8)
    def score_low_risk_grocery(self) -> None:
        with self.client.post(
            "/api/v1/predict",
            json=self._low_risk_payload(),
            headers=self.headers,
            name="/api/v1/predict [low-risk]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected status {response.status_code}: {response.text[:200]}")

    @task(2)
    def score_high_risk_crypto_velocity(self) -> None:
        with self.client.post(
            "/api/v1/predict",
            json=self._high_risk_payload(),
            headers=self.headers,
            name="/api/v1/predict [high-risk-crypto]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected status {response.status_code}: {response.text[:200]}")
