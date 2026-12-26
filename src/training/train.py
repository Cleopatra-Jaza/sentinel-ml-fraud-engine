from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import onnxmltools
import onnxruntime as ort
import optuna
import pandas as pd
import xgboost as xgb
from loguru import logger
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features.engineering import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    compute_behavioral_features,
    temporal_train_val_test_split,
)
from src.utils.config import load_config

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _ensure_dirs() -> Path:
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir


def _to_float32(matrix: Any) -> np.ndarray:
    return np.asarray(matrix, dtype=np.float32)


def _feature_frame(matrix: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(matrix, dtype=np.float32), columns=feature_names)


def _optimal_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve returns len(thresholds) + 1 points; align to thresholds.
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1_scores))
    return float(thresholds[best_idx])


def _cost_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_fn: float = 500.0,
    cost_fp: float = 10.0,
) -> tuple[float, dict[str, float]]:
    """Choose threshold that minimizes business cost on validation data.

    Cost = (False_Negatives * cost_fn) + (False_Positives * cost_fp)
    """
    thresholds = np.unique(np.asarray(y_proba, dtype=float))
    if len(thresholds) == 0:
        return 0.5, {"threshold": 0.5, "cost": 0.0, "fp": 0.0, "fn": 0.0}
    # Evaluate a bounded grid including edges for stability and speed.
    if len(thresholds) > 512:
        thresholds = np.quantile(y_proba, np.linspace(0.0, 1.0, 512))

    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    best_threshold = 0.5
    best_cost = float("inf")
    best_fp = 0
    best_fn = 0
    for threshold in thresholds:
        y_pred = (y_proba >= float(threshold)).astype(int)
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        cost = (fn * float(cost_fn)) + (fp * float(cost_fp))
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
            best_fp = fp
            best_fn = fn
    return best_threshold, {
        "threshold": float(best_threshold),
        "cost": float(best_cost),
        "fp": float(best_fp),
        "fn": float(best_fn),
        "cost_fn": float(cost_fn),
        "cost_fp": float(cost_fp),
    }


def _evaluate(
    model: Any, x: np.ndarray, y_true: np.ndarray, threshold: float | None = None
) -> dict[str, float]:
    y_proba = model.predict_proba(x)[:, 1]
    if threshold is None:
        threshold = _optimal_f1_threshold(y_true, y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "optimal_threshold": float(threshold),
    }


def _set_mlflow(cfg_tracking_uri: str, experiment_name: str) -> None:
    # Fast local fallback when the configured tracking server is unreachable.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    try:
        mlflow.set_tracking_uri(cfg_tracking_uri)
        # Probe the tracking server; fall back to local store if unreachable.
        mlflow.search_experiments(max_results=1)
        logger.info(f"Using MLflow tracking URI: {cfg_tracking_uri}")
    except Exception as exc:
        local_db = Path("mlruns") / "mlflow.db"
        local_db.parent.mkdir(parents=True, exist_ok=True)
        local_uri = f"sqlite:///{local_db.resolve().as_posix()}"
        logger.warning(
            f"MLflow tracking server unreachable ({exc}); falling back to local {local_uri}"
        )
        mlflow.set_tracking_uri(local_uri)
    mlflow.set_experiment(experiment_name)


def _tune_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_trials: int,
    n_jobs: int = 1,
    sample_weight: np.ndarray | None = None,
) -> tuple[dict[str, Any], float]:
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    # When explicit cost-sensitive sample weights are provided, avoid double-counting.
    if sample_weight is not None:
        scale_pos_weight = 1.0
    else:
        scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "objective": "binary:logistic",
            "random_state": seed,
            "n_jobs": n_jobs,
            "tree_method": "hist",
        }
        model = xgb.XGBClassifier(**params)
        model.fit(
            x_train,
            y_train,
            sample_weight=sample_weight,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        proba = model.predict_proba(x_val)[:, 1]
        return float(average_precision_score(y_val, proba))

    study = optuna.create_study(direction="maximize", study_name="xgboost_fraud")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    best_params.update(
        {
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "objective": "binary:logistic",
            "random_state": seed,
            "n_jobs": n_jobs,
            "tree_method": "hist",
        }
    )
    return best_params, float(study.best_value)


def _tune_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_trials: int,
    n_jobs: int = 1,
    sample_weight: np.ndarray | None = None,
) -> tuple[dict[str, Any], float]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_for_bin": trial.suggest_int("subsample_for_bin", 20000, 300000),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "is_unbalance": True,
            "objective": "binary",
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(x_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=30, verbose=False)],
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(x_train, y_train, **fit_kwargs)
        proba = model.predict_proba(x_val)[:, 1]
        return float(average_precision_score(y_val, proba))

    study = optuna.create_study(direction="maximize", study_name="lightgbm_fraud")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    lgb_extra: dict[str, Any] = {
        "objective": "binary",
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    # Avoid conflicting class-weight strategies when explicit sample weights are used.
    if sample_weight is None:
        lgb_extra["is_unbalance"] = True
    best_params.update(lgb_extra)
    return best_params, float(study.best_value)


def _fit_best_model(
    model_name: str,
    params: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> Any:
    if model_name == "xgboost":
        model = xgb.XGBClassifier(**params)
        model.fit(
            x_train,
            y_train,
            sample_weight=sample_weight,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        return model
    if model_name == "lightgbm":
        model = lgb.LGBMClassifier(**params)
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(x_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=30, verbose=False)],
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(x_train, y_train, **fit_kwargs)
        return model
    raise ValueError(f"Unsupported model_name: {model_name}")


def _onnx_feature_names(n_features: int) -> list[str]:
    return [f"f{i}" for i in range(n_features)]


def _export_onnx(model: Any, model_name: str, n_features: int, output_path: Path) -> None:
    initial_types = [("input", FloatTensorType([None, n_features]))]
    onnx_feature_names = _onnx_feature_names(n_features)

    # onnxmltools converters for XGBoost/LightGBM require feature names f0..fN-1.
    model_to_export = model
    if hasattr(model, "get_booster"):
        # XGBoost sklearn wrapper: set booster feature names for conversion.
        booster = model.get_booster()
        booster.feature_names = onnx_feature_names
        model_to_export = booster
    elif model_name == "lightgbm":
        # LightGBM sklearn wrapper is accepted directly by onnxmltools.
        model_to_export = model

    if model_name == "xgboost":
        onnx_model = onnxmltools.convert_xgboost(model_to_export, initial_types=initial_types)
    elif model_name == "lightgbm":
        onnx_model = onnxmltools.convert_lightgbm(model_to_export, initial_types=initial_types)
    else:
        raise ValueError(f"Unsupported model_name for ONNX export: {model_name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(onnx_model.SerializeToString())
    logger.info(f"Exported ONNX model to {output_path}")


def _extract_onnx_positive_proba(raw_output: Any) -> np.ndarray:
    """Extract positive-class probabilities from ONNX runtime output."""
    arr = np.asarray(raw_output)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1].astype(float)
    if arr.ndim == 1:
        # Could be labels or a vector of probabilities.
        if arr.dtype == object:
            probs = []
            for row in arr:
                if isinstance(row, dict):
                    probs.append(float(row.get(1, row.get("1", next(iter(row.values()))))))
                else:
                    probs.append(float(row))
            return np.asarray(probs, dtype=float)
        return arr.astype(float)

    # Sequence of dicts (zipmap) case.
    if arr.dtype == object and arr.ndim >= 1:
        probs = []
        for row in raw_output:
            if isinstance(row, dict):
                if 1 in row:
                    probs.append(float(row[1]))
                elif "1" in row:
                    probs.append(float(row["1"]))
                else:
                    # Fallback: take max key as positive class.
                    probs.append(float(row[max(row.keys())]))
            else:
                probs.append(float(row))
        return np.asarray(probs, dtype=float)

    return arr.reshape(-1).astype(float)


def _verify_onnx(
    onnx_path: Path, model: Any, x_sample: np.ndarray | pd.DataFrame
) -> dict[str, float | bool]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    sample = np.asarray(x_sample, dtype=np.float32)

    # Warmup
    session.run(None, {input_name: sample})

    runs = 20
    start = time.perf_counter()
    for _ in range(runs):
        outputs = session.run(None, {input_name: sample})
    latency_ms = ((time.perf_counter() - start) / runs) * 1000.0

    # ONNX outputs vary by converter/model: [label, probabilities] is common.
    if len(outputs) == 1:
        onnx_proba = _extract_onnx_positive_proba(outputs[0])
    else:
        onnx_proba = _extract_onnx_positive_proba(outputs[1])

    model_input = _feature_frame(sample, _onnx_feature_names(sample.shape[1]))
    sklearn_proba = model.predict_proba(model_input)[:, 1].astype(float)
    max_abs_diff = float(np.max(np.abs(onnx_proba - sklearn_proba)))
    parity_ok = bool(max_abs_diff <= 1e-3)

    logger.info(
        f"ONNX verification: latency_ms={latency_ms:.4f}, max_abs_diff={max_abs_diff:.8f}, "
        f"parity_ok={parity_ok}"
    )
    return {
        "onnx_latency_ms": float(latency_ms),
        "onnx_max_abs_diff": max_abs_diff,
        "onnx_parity_ok": parity_ok,
    }


def _log_candidate_run(
    model_name: str,
    params: dict[str, Any],
    val_pr_auc: float,
    test_metrics: dict[str, float],
    registered_model_name: str,
    model: Any,
    log_model: bool,
) -> None:
    with mlflow.start_run(run_name=f"{model_name}_best"):
        mlflow.log_param("model_family", model_name)
        mlflow.log_params({k: v for k, v in params.items()})
        mlflow.log_metric("val_pr_auc", float(val_pr_auc))
        for key, value in test_metrics.items():
            mlflow.log_metric(f"test_{key}", float(value))
        mlflow.set_tag("candidate", model_name)
        if log_model:
            try:
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    registered_model_name=registered_model_name,
                )
            except Exception as exc:
                logger.warning(
                    f"MLflow model logging failed ({exc}); continuing with local artifacts."
                )


def _load_existing_champion(metadata_path: Path) -> dict[str, Any] | None:
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(
            f"Could not read existing champion metadata ({exc}); treating as no champion."
        )
        return None


def run_training(config_path: str = "configs/config.yaml", force: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    artifacts_dir = _ensure_dirs()

    raw_path = Path(cfg.data.raw_path)
    logger.info(f"Loading raw data from {raw_path}")
    df = pd.read_parquet(raw_path)

    logger.info("Computing behavioral features...")
    featured_df = compute_behavioral_features(df)
    train_df, val_df, test_df = temporal_train_val_test_split(
        featured_df,
        val_size=cfg.data.val_size,
        test_size=cfg.data.test_size,
    )

    x_train_raw = train_df[ALL_MODEL_FEATURES]
    x_val_raw = val_df[ALL_MODEL_FEATURES]
    x_test_raw = test_df[ALL_MODEL_FEATURES]
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    logger.info("Fitting preprocessor on training split only...")
    preprocessor = build_preprocessor()
    x_train_mat = preprocessor.fit_transform(x_train_raw)
    feature_names = _onnx_feature_names(x_train_mat.shape[1])
    x_train = _feature_frame(x_train_mat, feature_names)
    x_val = _feature_frame(preprocessor.transform(x_val_raw), feature_names)
    x_test = _feature_frame(preprocessor.transform(x_test_raw), feature_names)

    _set_mlflow(cfg.mlflow.tracking_uri, cfg.mlflow.experiment_name)

    n_trials = int(getattr(cfg.training, "n_trials", 12))
    n_jobs = int(getattr(cfg.training, "n_jobs", 1))
    cost_fn = float(getattr(cfg.training, "cost_fn", 500.0))
    cost_fp = float(getattr(cfg.training, "cost_fp", 10.0))
    cost_sensitive_objective = bool(getattr(cfg.training, "cost_sensitive_objective", False))
    seed = cfg.project.random_seed
    sample_weight = None
    if cost_sensitive_objective:
        # Asymmetric sample weights: penalize missed fraud (FN) more than false alarms (FP).
        # Weight ratio is fn_cost/fp_cost while keeping negative-class weight at 1.0.
        fn_weight = (cost_fn / cost_fp) if cost_fp > 0 else 1.0
        sample_weight = np.where(y_train == 1, float(fn_weight), 1.0).astype(np.float32)
        logger.info(
            "Cost-sensitive training enabled: applying sample weights "
            f"(fraud_weight={fn_weight:.4f}, legit_weight=1.0, "
            f"cost_fn={cost_fn}, cost_fp={cost_fp})"
        )
    candidates: list[dict[str, Any]] = []

    logger.info("Tuning XGBoost (maximizing validation PR-AUC)...")
    xgb_params, xgb_val_pr_auc = _tune_xgboost(
        x_train,
        y_train,
        x_val,
        y_val,
        seed,
        n_trials,
        n_jobs=n_jobs,
        sample_weight=sample_weight,
    )
    xgb_model = _fit_best_model(
        "xgboost", xgb_params, x_train, y_train, x_val, y_val, sample_weight=sample_weight
    )
    xgb_test_metrics = _evaluate(xgb_model, x_test, y_test)
    candidates.append(
        {
            "name": "xgboost",
            "params": xgb_params,
            "val_pr_auc": xgb_val_pr_auc,
            "test_metrics": xgb_test_metrics,
            "model": xgb_model,
        }
    )
    logger.info(
        f"XGBoost best val PR-AUC={xgb_val_pr_auc:.6f} test PR-AUC={xgb_test_metrics['pr_auc']:.6f}"
    )

    logger.info("Tuning LightGBM (maximizing validation PR-AUC)...")
    try:
        lgb_params, lgb_val_pr_auc = _tune_lightgbm(
            x_train,
            y_train,
            x_val,
            y_val,
            seed,
            n_trials,
            n_jobs=n_jobs,
            sample_weight=sample_weight,
        )
        lgb_model = _fit_best_model(
            "lightgbm", lgb_params, x_train, y_train, x_val, y_val, sample_weight=sample_weight
        )
        lgb_test_metrics = _evaluate(lgb_model, x_test, y_test)
        candidates.append(
            {
                "name": "lightgbm",
                "params": lgb_params,
                "val_pr_auc": lgb_val_pr_auc,
                "test_metrics": lgb_test_metrics,
                "model": lgb_model,
            }
        )
        logger.info(
            "LightGBM best val PR-AUC="
            f"{lgb_val_pr_auc:.6f} test PR-AUC={lgb_test_metrics['pr_auc']:.6f}"
        )
    except Exception as exc:
        logger.warning(
            f"LightGBM tuning/training failed ({exc}); continuing with XGBoost-only candidate. "
            "Benchmark table remains valid for successful candidates."
        )

    winner = max(candidates, key=lambda c: c["test_metrics"]["pr_auc"])
    logger.success(
        f"Winning model: {winner['name']} (test PR-AUC={winner['test_metrics']['pr_auc']:.6f})"
    )

    # Cost-based threshold optimization on validation set for the winning model.
    winner_val_proba = winner["model"].predict_proba(x_val)[:, 1]
    optimal_threshold, threshold_details = _cost_optimal_threshold(
        y_val, winner_val_proba, cost_fn=cost_fn, cost_fp=cost_fp
    )
    winner["test_metrics"] = _evaluate(winner["model"], x_test, y_test, threshold=optimal_threshold)
    winner["test_metrics"]["f1_optimal_threshold"] = float(
        _optimal_f1_threshold(y_test, winner["model"].predict_proba(x_test)[:, 1])
    )
    winner["test_metrics"]["optimal_threshold"] = float(optimal_threshold)
    logger.info(
        "Selected cost-optimized threshold on validation set: "
        f"threshold={optimal_threshold:.6f} cost={threshold_details['cost']:.2f} "
        f"(fn={int(threshold_details['fn'])}, fp={int(threshold_details['fp'])}, "
        f"cost_fn={cost_fn:.2f}, cost_fp={cost_fp:.2f})"
    )

    # Log candidate runs; log/register the winning model.
    for candidate in candidates:
        _log_candidate_run(
            model_name=candidate["name"],
            params=candidate["params"],
            val_pr_auc=candidate["val_pr_auc"],
            test_metrics=candidate["test_metrics"],
            registered_model_name=cfg.mlflow.registered_model_name,
            model=candidate["model"],
            log_model=(candidate["name"] == winner["name"]),
        )

    metadata_path = artifacts_dir / "model_metadata.json"
    existing_champion = _load_existing_champion(metadata_path)
    existing_pr_auc = None
    if existing_champion:
        existing_pr_auc = (
            (existing_champion.get("winner_test_metrics") or {}).get("pr_auc")
            or existing_champion.get("test_pr_auc")
        )
        try:
            existing_pr_auc = float(existing_pr_auc) if existing_pr_auc is not None else None
        except (TypeError, ValueError):
            existing_pr_auc = None

    new_pr_auc = float(winner["test_metrics"]["pr_auc"])
    promote = force or existing_pr_auc is None or new_pr_auc >= float(existing_pr_auc)
    if not promote:
        logger.warning(
            "Champion gate: skipping artifact promotion. "
            f"New test_pr_auc={new_pr_auc:.6f} < "
            f"champion test_pr_auc={float(existing_pr_auc):.6f}. "
            "Use --force to override."
        )
        return {
            "winner": winner["name"],
            "promoted": False,
            "force": force,
            "test_metrics": winner["test_metrics"],
            "threshold_details": threshold_details,
            "artifacts_dir": str(artifacts_dir),
            "existing_champion_pr_auc": existing_pr_auc,
        }

    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    logger.info(f"Saved preprocessor to {preprocessor_path}")

    onnx_path = artifacts_dir / "fraud_model.onnx"
    _export_onnx(winner["model"], winner["name"], x_train.shape[1], onnx_path)
    onnx_check = _verify_onnx(onnx_path, winner["model"], x_test[:5])

    best_model_path = artifacts_dir / "best_model.joblib"
    joblib.dump(winner["model"], best_model_path)
    logger.info(f"Saved best model to {best_model_path}")

    # Log ONNX verification to the winning run context as a standalone record.
    with mlflow.start_run(run_name=f"{winner['name']}_onnx_verification"):
        mlflow.log_param("model_family", winner["name"])
        mlflow.log_metric("onnx_latency_ms", float(onnx_check["onnx_latency_ms"]))
        mlflow.log_metric("onnx_max_abs_diff", float(onnx_check["onnx_max_abs_diff"]))
        mlflow.log_metric("onnx_parity_ok", 1.0 if onnx_check["onnx_parity_ok"] else 0.0)
        mlflow.log_artifact(str(onnx_path), artifact_path="onnx")

    metadata = {
        "feature_names": list(ALL_MODEL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "optimal_threshold": float(optimal_threshold),
        "threshold_optimization": threshold_details,
        "cost_sensitive_objective": bool(cost_sensitive_objective),
        "winner_model": winner["name"],
        "winner_test_metrics": {k: float(v) for k, v in winner["test_metrics"].items()},
        "onnx_verification": onnx_check,
        "promoted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(f"Saved model metadata to {metadata_path}")

    return {
        "winner": winner["name"],
        "promoted": True,
        "force": force,
        "test_metrics": winner["test_metrics"],
        "onnx_verification": onnx_check,
        "threshold_details": threshold_details,
        "artifacts_dir": str(artifacts_dir),
        "existing_champion_pr_auc": existing_pr_auc,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train and optionally promote fraud model artifacts."
    )
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Promote artifacts even if challenger test PR-AUC is below champion.",
    )
    args = parser.parse_args()
    result = run_training(config_path=args.config, force=args.force)
    logger.success(f"Training complete: {json.dumps(result, default=str)}")
