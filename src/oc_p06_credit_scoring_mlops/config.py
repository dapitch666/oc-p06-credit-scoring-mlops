"""Paths, random seed and MLflow tracking URI shared by the notebooks and scripts."""

import os
from pathlib import Path

SEED: int = 42
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR_ENV = "DATA_DIR"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"


def data_dir() -> Path:
    """Return the data root, from DATA_DIR or the project's data folder."""
    override = os.environ.get(DATA_DIR_ENV)
    return Path(override) if override else PROJECT_ROOT / "data"


def raw_dir() -> Path:
    """Return the folder holding the raw Home Credit CSV files."""
    return data_dir() / "raw"


def processed_dir() -> Path:
    """Return the folder holding the processed Parquet files."""
    return data_dir() / "processed"


def tuning_dir() -> Path:
    """Return the folder holding the Optuna study files."""
    return data_dir() / "tuning"


def tracking_uri() -> str:
    """Return the MLflow tracking URI, from MLFLOW_TRACKING_URI or the local default."""
    return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
