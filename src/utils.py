"""Shared utilities for the transaction risk analytics platform."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_DATA_PATH = DATA_DIR / "creditcard.csv"

MODEL_PATH = MODEL_DIR / "xgboost_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"
METRICS_PATH = MODEL_DIR / "metrics.csv"
REGISTRY_PATH = MODEL_DIR / "model_registry.pkl"
THRESHOLD_PATH = MODEL_DIR / "decision_threshold.pkl"

OPENML_DATASET_ID = 42397
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def ensure_directories() -> None:
    """Create required project directories if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset(destination: Path = DEFAULT_DATA_PATH) -> Path:
    """Download the credit card fraud dataset and persist it as creditcard.csv."""
    if destination.exists():
        return destination

    ensure_directories()
    logging.info("Downloading dataset from public mirror.")

    try:
        import urllib.request

        with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
            destination.write_bytes(response.read())
        validated = validate_dataset(pd.read_csv(destination))
        validated.to_csv(destination, index=False)
        logging.info("Saved dataset to %s", destination)
        return destination
    except Exception as mirror_error:
        logging.warning("Mirror download failed (%s). Trying OpenML.", mirror_error)

    try:
        from sklearn.datasets import fetch_openml
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError("scikit-learn is required to download the dataset.") from exc

    dataset = fetch_openml(data_id=OPENML_DATASET_ID, as_frame=True, parser="auto")
    frame = dataset.frame.copy()
    frame.columns = [str(column) for column in frame.columns]

    if "class" in frame.columns and TARGET_COLUMN not in frame.columns:
        frame = frame.rename(columns={"class": TARGET_COLUMN})

    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Downloaded dataset is missing columns: {', '.join(sorted(missing_columns))}")

    validated = validate_dataset(frame)
    validated.to_csv(destination, index=False)
    logging.info("Saved dataset to %s", destination)
    return destination


def artifact_paths_exist() -> dict[str, bool]:
    """Return availability of production model artifacts."""
    return {
        "model": MODEL_PATH.exists(),
        "scaler": SCALER_PATH.exists(),
        "feature_columns": FEATURE_COLUMNS_PATH.exists(),
    }


def load_metrics_table() -> pd.DataFrame | None:
    """Load persisted model comparison metrics if available."""
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return None
