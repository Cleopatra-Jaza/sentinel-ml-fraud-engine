from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class DataConfig(BaseModel):
    raw_path: Path
    processed_dir: Path
    test_size: float
    val_size: float
    fraud_rate_target: float


class MLflowConfig(BaseModel):
    tracking_uri: str
    experiment_name: str
    registered_model_name: str


class RedisConfig(BaseModel):
    host: str
    port: int
    db: int
    ttl_seconds: int


class ProjectConfig(BaseModel):
    name: str
    random_seed: int


class TrainingConfig(BaseModel):
    n_jobs: int = 1
    n_trials: int = 12
    cost_fn: float = 500.0
    cost_fp: float = 10.0
    cost_sensitive_objective: bool = False


class Settings(BaseModel):
    project: ProjectConfig
    data: DataConfig
    mlflow: MLflowConfig
    redis: RedisConfig
    training: TrainingConfig = TrainingConfig()


def load_config(config_path: str | Path = "configs/config.yaml") -> Settings:
    with open(config_path, encoding="utf-8") as f:
        raw_cfg: dict[str, Any] = yaml.safe_load(f)
    return Settings(**raw_cfg)
