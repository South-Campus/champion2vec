from dataclasses import dataclass
from typing import Literal
import os
import yaml


PoolingType = Literal["max", "average"]


@dataclass
class InferenceConfig:
    """Configuration for running inference and generating champion embeddings."""

    db_name: str  # Database name without .duckdb extension
    model_name: str  # Model directory name under artifacts/runs
    row_limit: int  # Number of rows to process from player_text table
    pooling: PoolingType  # Pooling method: "max" or "average"
    batch_size: int = 16
    random_seed: int = 42


def load_inference_config(filename: str) -> tuple[InferenceConfig, str]:
    """Load inference configuration from YAML file in experiments/inference_configs/.

    Returns:
        tuple: (InferenceConfig, output_name) where output_name is derived from config values.
    """
    config_path = os.path.join("experiments/inference_configs", filename)
    if not config_path.endswith(".yaml"):
        config_path += ".yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = InferenceConfig(**raw)
    output_name = (
        f"{cfg.db_name}__{cfg.model_name}__rows_{cfg.row_limit}__pool_{cfg.pooling}"
    )
    return cfg, output_name
