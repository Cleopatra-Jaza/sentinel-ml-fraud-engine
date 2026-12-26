from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from prometheus_client import Counter

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None
from loguru import logger

from src.api.schemas import RiskFactor, TransactionRequest
from src.features.engineering import ALL_MODEL_FEATURES

CANARY_AUTO_ROLLBACKS_TOTAL = Counter(
    "canary_auto_rollbacks_total",
    "Total automatic canary rollbacks triggered by disagreement spikes",
)


class FraudPredictor:
    """Loads model artifacts once and serves low-latency fraud predictions."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.preprocessor = None
        self.onnx_session: ort.InferenceSession | None = None
        self.best_model = None
        self.metadata: dict[str, Any] = {}
        self.explainer: shap.TreeExplainer | None = None
        self.feature_names: list[str] = list(ALL_MODEL_FEATURES)
        self.optimal_threshold: float = 0.5
        self.model_name: str = "unknown"
        self._onnx_input_name: str = "input"
        self.shadow_session: ort.InferenceSession | None = None
        self._shadow_input_name: str = "input"
        self.shadow_mode = False
        self.shadow_source: str | None = None
        self._shadow_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow-model")

        # Canary rollout / automated rollback state.
        self.canary_traffic_percent: int = self._read_canary_percent()
        self.canary_rolled_back: bool = False
        self._canary_lock = Lock()
        self._canary_window: deque[bool] = deque(maxlen=40)
        self._canary_min_samples = 10
        self._canary_disagreements = 0
        self._canary_false_positives = 0
        self._canary_total = 0

    def load(self) -> None:
        preprocessor_path = self.artifacts_dir / "preprocessor.joblib"
        onnx_path = self.artifacts_dir / "fraud_model.onnx"
        model_path = self.artifacts_dir / "best_model.joblib"
        metadata_path = self.artifacts_dir / "model_metadata.json"

        missing = [
            str(p)
            for p in (preprocessor_path, onnx_path, model_path, metadata_path)
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(f"Missing required artifact(s): {', '.join(missing)}")

        self.preprocessor = joblib.load(preprocessor_path)
        self.best_model = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.feature_names = list(self.metadata.get("feature_names", ALL_MODEL_FEATURES))
        threshold = self.metadata.get("optimal_threshold", 0.5)
        try:
            self.optimal_threshold = float(threshold)
        except (TypeError, ValueError):
            logger.warning(
                f"Invalid optimal_threshold={threshold!r} in metadata; falling back to 0.5"
            )
            self.optimal_threshold = 0.5
        self.model_name = str(self.metadata.get("winner_model", "unknown"))

        self.onnx_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._onnx_input_name = self.onnx_session.get_inputs()[0].name

        self._configure_shadow_mode(onnx_path)

        # TreeExplainer is initialized once for fast local SHAP explanations.
        self.explainer = self._build_explainer(self.best_model)
        logger.info(
            f"Loaded fraud predictor artifacts from {self.artifacts_dir} (model={self.model_name})"
        )

    @staticmethod
    def _read_canary_percent() -> int:
        raw = os.getenv("CANARY_TRAFFIC_PERCENT", "0").strip()
        try:
            value = int(float(raw))
        except ValueError:
            value = 0
        return max(0, min(100, value))

    @staticmethod
    def _deterministic_bucket(*parts: str) -> int:
        key = "|".join(parts).encode("utf-8")
        digest = hashlib.sha256(key).hexdigest()
        return int(digest[:8], 16) % 100

    def _build_explainer(self, model: Any) -> shap.TreeExplainer | None:
        try:
            return shap.TreeExplainer(model)
        except Exception as exc:
            logger.warning(
                f"SHAP TreeExplainer unavailable ({exc}); using native tree contribution fallback."
            )
            return None

    def _configure_shadow_mode(self, champion_onnx_path: Path) -> None:
        """Configure optional challenger/shadow model for side-by-side comparison."""
        shadow_enabled = os.getenv("ENABLE_SHADOW_MODE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        challenger_onnx = self.artifacts_dir / "challenger_model.onnx"
        if challenger_onnx.exists():
            try:
                self.shadow_session = ort.InferenceSession(
                    str(challenger_onnx), providers=["CPUExecutionProvider"]
                )
                self._shadow_input_name = self.shadow_session.get_inputs()[0].name
                self.shadow_mode = True
                self.shadow_source = "challenger_onnx"
                logger.info(f"Shadow deployment enabled using challenger ONNX: {challenger_onnx}")
                return
            except Exception as exc:
                logger.warning(f"Failed to load challenger ONNX for shadow mode ({exc}).")

        if shadow_enabled:
            # No challenger ONNX: simulate shadow challenger using best_model.joblib.
            # Keeps comparison non-blocking and never affects live champion response.
            if self.best_model is None:
                logger.warning("Shadow mode requested but best_model.joblib is unavailable.")
                return
            self.shadow_session = None
            self.shadow_mode = True
            self.shadow_source = "simulated_best_model_joblib"
            logger.info(
                "Shadow deployment enabled via ENABLE_SHADOW_MODE=true "
                "(simulated challenger using best_model.joblib)."
            )

    @property
    def is_loaded(self) -> bool:
        return (
            self.preprocessor is not None
            and self.onnx_session is not None
            and self.best_model is not None
        )

    @staticmethod
    def _risk_level(probability: float) -> str:
        if probability >= 0.85:
            return "CRITICAL"
        if probability >= 0.60:
            return "HIGH"
        if probability >= 0.30:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _to_epoch_seconds(ts: pd.Timestamp) -> float:
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return float(ts.timestamp())

    def _build_feature_frame(
        self, request: TransactionRequest, velocity_context: dict[str, float]
    ) -> pd.DataFrame:
        ts = pd.Timestamp(request.timestamp)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        hour = float(ts.hour)
        amount = float(request.amount)

        row = {
            "amount": amount,
            "log_amount": float(np.log1p(amount)),
            "device_trust_score": float(request.device_trust_score),
            "ip_country_match": int(request.ip_country_match),
            "distance_from_home_km": float(request.distance_from_home_km),
            "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
            "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
            "is_late_night": int(1 <= ts.hour <= 5),
            "is_weekend": int(ts.dayofweek >= 5),
            "tx_count_1h": float(velocity_context.get("tx_count_1h", 0.0)),
            "tx_count_24h": float(velocity_context.get("tx_count_24h", 0.0)),
            "seconds_since_last_tx": float(velocity_context.get("seconds_since_last_tx", 86400.0)),
            "amount_to_user_avg_ratio": float(
                velocity_context.get("amount_to_user_avg_ratio", 1.0)
            ),
            "merchant_category": request.merchant_category,
            "card_type": request.card_type,
        }
        return pd.DataFrame([row], columns=ALL_MODEL_FEATURES)

    def _predict_probability_onnx(self, transformed: np.ndarray) -> float:
        if self.onnx_session is None:
            raise RuntimeError("ONNX session is not loaded.")
        return self._predict_probability_from_session(
            self.onnx_session, self._onnx_input_name, transformed
        )

    def _predict_probability_from_session(
        self, session: ort.InferenceSession, input_name: str, transformed: np.ndarray
    ) -> float:
        x = np.asarray(transformed, dtype=np.float32)
        outputs = session.run(None, {input_name: x})
        # Common ONNX layout: [label, probabilities]. Probabilities may be list[dict] or array.
        raw = outputs[0] if len(outputs) == 1 else outputs[1]
        prob = self._extract_positive_probability(raw)
        return float(np.clip(prob, 0.0, 1.0))

    def _predict_probability_shadow(self, transformed: np.ndarray) -> float:
        """Run shadow/challenger inference (ONNX challenger or simulated joblib model)."""
        if self.shadow_session is not None:
            return self._predict_probability_from_session(
                self.shadow_session, self._shadow_input_name, transformed
            )
        if self.best_model is None:
            raise RuntimeError("Shadow model is not available.")
        x = np.asarray(transformed, dtype=np.float32)
        prob = float(self.best_model.predict_proba(x)[:, 1][0])
        return float(np.clip(prob, 0.0, 1.0))

    def _canary_eligible(self, request: TransactionRequest) -> bool:
        return (
            self.shadow_session is not None
            and not self.canary_rolled_back
            and self.canary_traffic_percent > 0
        )

    def _select_canary(self, request: TransactionRequest) -> bool:
        if not self._canary_eligible(request):
            return False
        bucket = self._deterministic_bucket(
            str(request.user_id), str(request.transaction_id), str(request.timestamp)
        )
        return bucket < self.canary_traffic_percent

    def _record_canary_outcome(
        self,
        *,
        champion_prob: float,
        challenger_prob: float,
        champion_is_fraud: bool,
        challenger_is_fraud: bool,
    ) -> dict[str, Any]:
        disagreement = champion_is_fraud != challenger_is_fraud
        false_positive = bool(challenger_is_fraud and not champion_is_fraud)
        with self._canary_lock:
            self._canary_total += 1
            self._canary_window.append(disagreement)
            if disagreement:
                self._canary_disagreements += 1
            if false_positive:
                self._canary_false_positives += 1

            window_total = len(self._canary_window)
            window_disagreements = sum(1 for v in self._canary_window if v)
            disagreement_rate = (
                float(window_disagreements) / float(window_total) if window_total else 0.0
            )
            fp_rate = (
                float(self._canary_false_positives) / float(self._canary_total)
                if self._canary_total
                else 0.0
            )
            rolled_back = False
            if (
                window_total >= self._canary_min_samples
                and disagreement_rate > 0.25
                and not self.canary_rolled_back
            ):
                self.canary_rolled_back = True
                self.canary_traffic_percent = 0
                rolled_back = True
                with contextlib.suppress(Exception):
                    CANARY_AUTO_ROLLBACKS_TOTAL.inc()
                logger.warning(
                    "Canary auto-rollback triggered: "
                    f"disagreement_rate={disagreement_rate:.3f} over {window_total} samples "
                    f"(disagreements={window_disagreements}, "
                    f"fp_count={self._canary_false_positives}, "
                    f"fp_rate={fp_rate:.3f}); canary traffic reset to 0%."
                )

            return {
                "canary_evaluated": True,
                "canary_disagreement": disagreement,
                "canary_false_positive": false_positive,
                "canary_disagreement_rate_window": disagreement_rate,
                "canary_false_positive_rate": fp_rate,
                "canary_window_size": window_total,
                "canary_rolled_back": self.canary_rolled_back,
                "canary_rollback_triggered": rolled_back,
                "canary_traffic_percent": self.canary_traffic_percent,
                "champion_prob": float(champion_prob),
                "challenger_prob": float(challenger_prob),
            }

    def _append_shadow_log(self, record: dict[str, Any]) -> None:
        path = Path("data/processed/shadow_logs.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def _shadow_compare_and_log(
        self,
        *,
        transformed: np.ndarray,
        champion_prob: float,
        champion_is_fraud: bool,
        request: TransactionRequest,
        disagreement_counter: Any | None = None,
    ) -> None:
        try:
            challenger_prob = self._predict_probability_shadow(transformed)
            challenger_is_fraud = bool(challenger_prob >= self.optimal_threshold)
            prob_diff = float(challenger_prob - champion_prob)
            decision_agreement = bool(champion_is_fraud == challenger_is_fraud)
            record = {
                "logged_at_utc": datetime.now(UTC).isoformat(),
                "transaction_id": request.transaction_id,
                "user_id": request.user_id,
                "champion_prob": float(champion_prob),
                "challenger_prob": float(challenger_prob),
                "prob_diff": prob_diff,
                "decision_agreement": decision_agreement,
                "champion_is_fraud": bool(champion_is_fraud),
                "challenger_is_fraud": bool(challenger_is_fraud),
                "shadow_source": self.shadow_source,
            }
            self._append_shadow_log(record)
            if not decision_agreement and disagreement_counter is not None:
                with contextlib.suppress(Exception):
                    disagreement_counter.inc()
        except Exception as exc:
            logger.warning(f"Shadow comparison failed (non-blocking): {exc}")

    def _schedule_shadow_comparison(
        self,
        *,
        transformed: np.ndarray,
        champion_prob: float,
        champion_is_fraud: bool,
        request: TransactionRequest,
        disagreement_counter: Any | None = None,
    ) -> None:
        if not self.shadow_mode:
            return
        try:
            # Copy transformed input to avoid accidental mutation across threads.
            payload = np.array(transformed, copy=True)
            self._shadow_executor.submit(
                self._shadow_compare_and_log,
                transformed=payload,
                champion_prob=float(champion_prob),
                champion_is_fraud=bool(champion_is_fraud),
                request=request,
                disagreement_counter=disagreement_counter,
            )
        except Exception as exc:
            logger.warning(f"Failed to schedule shadow comparison: {exc}")

    @staticmethod
    def _extract_positive_probability(raw_output: Any) -> float:
        arr = np.asarray(raw_output)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return float(arr[0, 1])
        if arr.ndim == 1:
            if arr.dtype == object and len(arr) > 0:
                first = arr[0]
                if isinstance(first, dict):
                    if 1 in first:
                        return float(first[1])
                    if "1" in first:
                        return float(first["1"])
                    return float(next(iter(first.values())))
                return float(first)
            # 1D numeric can be [p] or label-like; treat as probability scalar.
            return float(arr[0])
        if arr.dtype == object and arr.size > 0:
            first = arr.reshape(-1)[0]
            if isinstance(first, dict):
                if 1 in first:
                    return float(first[1])
                if "1" in first:
                    return float(first["1"])
                return float(next(iter(first.values())))
        return float(arr.reshape(-1)[0])

    def _transformed_feature_names(self) -> list[str]:
        if self.preprocessor is None:
            return []
        names = self.preprocessor.get_feature_names_out()
        return [str(n) for n in names]

    @staticmethod
    def _base_feature_name(transformed_name: str) -> str:
        # ColumnTransformer(verbose_feature_names_out=False) yields original numeric
        # names and one-hot names like "<feature>_<category>".
        if transformed_name.startswith("merchant_category_"):
            return "merchant_category"
        if transformed_name.startswith("card_type_"):
            return "card_type"
        return transformed_name

    def _aggregate_shap(self, transformed: np.ndarray) -> dict[str, float]:
        values: np.ndarray | None = None
        if self.explainer is not None:
            shap_values = self.explainer.shap_values(transformed)
            # TreeExplainer may return list[class] or ndarray.
            if isinstance(shap_values, list):
                # Binary classifiers usually return [neg, pos].
                values = np.asarray(shap_values[-1])[0]
            else:
                arr = np.asarray(shap_values)
                if arr.ndim == 3:
                    # (samples, features, classes)
                    values = arr[0, :, -1]
                elif arr.ndim == 2:
                    values = arr[0]
                else:
                    values = arr.reshape(-1)

        if values is None:
            # Fallback for XGBoost when SHAP parsing is unavailable: native pred_contribs.
            if hasattr(self.best_model, "get_booster"):
                import xgboost as xgb  # local import to avoid hard dependency at module import

                booster = self.best_model.get_booster()
                contrib_names = [f"f{i}" for i in range(transformed.shape[1])]
                contribs = booster.predict(
                    xgb.DMatrix(transformed, feature_names=contrib_names),
                    pred_contribs=True,
                )
                # last column is bias term
                values = np.asarray(contribs)[0, :-1]
            else:
                # Generic fallback: no per-feature explanation available.
                return {}

        feature_names = self._transformed_feature_names()
        if len(feature_names) != len(values):
            # Fallback: truncate/pad to avoid crashing explanation path.
            n = min(len(feature_names), len(values))
            feature_names = feature_names[:n]
            values = values[:n]

        aggregated: dict[str, float] = {}
        for name, impact in zip(feature_names, values, strict=False):
            base = self._base_feature_name(name)
            aggregated[base] = aggregated.get(base, 0.0) + float(impact)
        return aggregated

    def _reason_for_feature(
        self, feature: str, impact: float, request: TransactionRequest, velocity: dict[str, float]
    ) -> str:
        amount = float(request.amount)
        if feature == "amount_to_user_avg_ratio":
            ratio = float(velocity.get("amount_to_user_avg_ratio", 1.0))
            return f"Transaction amount is {ratio:.2f}x the user's historical average."
        if feature == "tx_count_1h":
            count = int(velocity.get("tx_count_1h", 0))
            return f"High velocity: {count} prior transaction(s) in the last hour."
        if feature == "tx_count_24h":
            count = int(velocity.get("tx_count_24h", 0))
            return f"Elevated activity: {count} prior transaction(s) in the last 24 hours."
        if feature == "seconds_since_last_tx":
            secs = float(velocity.get("seconds_since_last_tx", 86400.0))
            return f"Only {secs:.0f}s since the user's previous transaction."
        if feature == "device_trust_score":
            return f"Low device trust score ({request.device_trust_score:.2f}) increases risk."
        if feature == "ip_country_match":
            return (
                "IP country mismatch detected."
                if int(request.ip_country_match) == 0
                else "IP country matched."
            )
        if feature == "distance_from_home_km":
            return f"Transaction occurred {request.distance_from_home_km:.1f} km from home."
        if feature == "merchant_category":
            return f"Merchant category '{request.merchant_category}' contributed to the risk score."
        if feature == "card_type":
            return f"Card type '{request.card_type}' contributed to the risk score."
        if feature == "is_late_night":
            return "Late-night transaction timing increased risk."
        if feature == "is_weekend":
            return "Weekend transaction timing contributed to risk."
        if feature == "amount":
            return f"Transaction amount (${amount:,.2f}) influenced the risk score."
        if feature == "log_amount":
            return f"Log-scaled amount ({np.log1p(amount):.2f}) influenced the risk score."
        direction = "increased" if impact > 0 else "decreased"
        return f"Feature '{feature}' {direction} the fraud risk score."

    def _build_top_risk_factors(
        self,
        transformed: np.ndarray,
        request: TransactionRequest,
        velocity_context: dict[str, float],
        top_k: int = 3,
    ) -> list[RiskFactor]:
        aggregated = self._aggregate_shap(transformed)
        ranked = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
        positive = [(name, score) for name, score in ranked if score > 0]
        selected = positive[:top_k] if positive else ranked[:top_k]

        factors: list[RiskFactor] = []
        for feature, impact in selected:
            factors.append(
                RiskFactor(
                    feature=feature,
                    impact_score=float(round(impact, 6)),
                    reason=self._reason_for_feature(feature, impact, request, velocity_context),
                )
            )
        return factors

    def _heuristic_fallback_probability(
        self, request: TransactionRequest, velocity_context: dict[str, float]
    ) -> float:
        """Lightweight deterministic fallback when ONNX inference is unavailable/slow."""
        score = 0.05
        amount = float(request.amount)
        ratio = float(velocity_context.get("amount_to_user_avg_ratio", 1.0))
        tx_1h = float(velocity_context.get("tx_count_1h", 0.0))
        trust = float(request.device_trust_score)
        ip_match = int(request.ip_country_match)

        if amount >= 5000:
            score += 0.25
        elif amount >= 1000:
            score += 0.10
        if ratio >= 4:
            score += 0.20
        elif ratio >= 2:
            score += 0.10
        if tx_1h >= 5:
            score += 0.20
        elif tx_1h >= 2:
            score += 0.10
        if trust < 0.3:
            score += 0.15
        if ip_match == 0:
            score += 0.15
        if request.merchant_category in {"crypto_exchange", "luxury"}:
            score += 0.10
        if request.card_type == "virtual":
            score += 0.05
        return float(np.clip(score, 0.0, 0.99))

    def _fallback_reasons(
        self, request: TransactionRequest, velocity_context: dict[str, float]
    ) -> list[RiskFactor]:
        ratio = float(velocity_context.get("amount_to_user_avg_ratio", 1.0))
        tx_1h = int(velocity_context.get("tx_count_1h", 0))
        return [
            RiskFactor(
                feature="amount_to_user_avg_ratio",
                impact_score=round(max(0.0, ratio - 1.0), 6),
                reason=f"Circuit-breaker fallback: amount is {ratio:.2f}x user average.",
            ),
            RiskFactor(
                feature="tx_count_1h",
                impact_score=float(tx_1h),
                reason=f"Circuit-breaker fallback: {tx_1h} prior transaction(s) in the last hour.",
            ),
            RiskFactor(
                feature="device_trust_score",
                impact_score=round(1.0 - float(request.device_trust_score), 6),
                reason=(
                    "Circuit-breaker fallback: using device trust / rule signals because ML "
                    "inference was unavailable or exceeded timeout."
                ),
            ),
        ]

    def predict(
        self,
        request: TransactionRequest,
        velocity_context: dict[str, float],
        timeout_ms: float = 50.0,
        shadow_disagreement_counter: Any | None = None,
        custom_threshold: float | None = None,
    ) -> dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("FraudPredictor is not loaded.")

        threshold = (
            float(custom_threshold)
            if custom_threshold is not None
            else float(self.optimal_threshold)
        )

        features_df = self._build_feature_frame(request, velocity_context)
        transformed = np.asarray(self.preprocessor.transform(features_df), dtype=np.float32)

        decision_source = "ML_ONNX"
        fraud_probability: float
        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._predict_probability_onnx, transformed)
                fraud_probability = float(future.result(timeout=max(timeout_ms, 1.0) / 1000.0))
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if elapsed_ms > timeout_ms:
                raise TimeoutError(f"ONNX inference exceeded timeout ({elapsed_ms:.2f}ms)")
        except (FuturesTimeoutError, Exception) as exc:
            logger.warning(
                f"ML inference fallback activated (circuit breaker): {type(exc).__name__}: {exc}"
            )
            fraud_probability = self._heuristic_fallback_probability(request, velocity_context)
            top_risk_reasons = self._fallback_reasons(request, velocity_context)
            return {
                "fraud_probability": fraud_probability,
                "is_fraud": bool(fraud_probability >= threshold),
                "risk_level": self._risk_level(fraud_probability),
                "threshold_used": float(threshold),
                "top_risk_reasons": top_risk_reasons,
                "decision_source": "CIRCUIT_BREAKER_FALLBACK",
            }

        is_fraud = bool(fraud_probability >= threshold)
        top_risk_reasons = self._build_top_risk_factors(transformed, request, velocity_context)

        selected_by_canary = self._select_canary(request)
        canary_info: dict[str, Any] = {
            "canary_enabled": self.shadow_session is not None and self.canary_traffic_percent > 0,
            "canary_selected": bool(selected_by_canary),
            "canary_traffic_percent": int(self.canary_traffic_percent),
            "canary_rolled_back": bool(self.canary_rolled_back),
        }

        # Shadow comparison is async/non-blocking and never alters champion response.
        self._schedule_shadow_comparison(
            transformed=transformed,
            champion_prob=fraud_probability,
            champion_is_fraud=is_fraud,
            request=request,
            disagreement_counter=shadow_disagreement_counter,
        )

        if selected_by_canary:
            try:
                challenger_prob = self._predict_probability_shadow(transformed)
                challenger_is_fraud = bool(challenger_prob >= threshold)
                canary_eval = self._record_canary_outcome(
                    champion_prob=fraud_probability,
                    challenger_prob=challenger_prob,
                    champion_is_fraud=is_fraud,
                    challenger_is_fraud=challenger_is_fraud,
                )
                canary_info.update(canary_eval)
                # After rollback trigger, keep serving champion; before trigger this request
                # was routed to canary.
                if not canary_eval.get("canary_rollback_triggered", False):
                    fraud_probability = challenger_prob
                    is_fraud = challenger_is_fraud
                    decision_source = "ML_ONNX_CANARY"
                    top_risk_reasons = self._build_top_risk_factors(
                        transformed, request, velocity_context
                    )
                else:
                    decision_source = "ML_ONNX_CANARY_ROLLED_BACK"
            except Exception as exc:
                logger.warning(f"Canary inference failed ({exc}); serving champion.")

        response = {
            "fraud_probability": fraud_probability,
            "is_fraud": is_fraud,
            "risk_level": self._risk_level(fraud_probability),
            "threshold_used": float(threshold),
            "top_risk_reasons": top_risk_reasons,
            "decision_source": decision_source,
        }
        response.update(canary_info)
        return response
