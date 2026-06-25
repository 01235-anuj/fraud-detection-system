"""Prediction service utilities."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import get_prediction_scores
from src.preprocess import BASE_FEATURE_COLUMNS, FEATURE_COLUMNS, engineer_features, transform_features
from src.utils import FEATURE_COLUMNS_PATH, MODEL_PATH, SCALER_PATH, THRESHOLD_PATH


def load_model(model_path: str | Path = MODEL_PATH):
    """Load a persisted risk scoring model."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train` first.")
    return joblib.load(path)


def load_scaler(scaler_path: str | Path = SCALER_PATH):
    """Load the fitted StandardScaler."""
    path = Path(scaler_path)
    if not path.exists():
        raise FileNotFoundError("Scaler artifact not found. Run `python -m src.train` first.")
    return joblib.load(path)


def load_feature_columns(feature_columns_path: str | Path = FEATURE_COLUMNS_PATH) -> list[str]:
    """Load the ordered feature column list used during training."""
    path = Path(feature_columns_path)
    if not path.exists():
        return FEATURE_COLUMNS
    return list(joblib.load(path))


def validate_transaction(transaction: dict[str, float] | pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a single transaction or batch of transactions."""
    if isinstance(transaction, dict):
        df = pd.DataFrame([transaction])
    else:
        df = transaction.copy()

    missing = set(BASE_FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Transaction is missing required features: {', '.join(sorted(missing))}")

    df = df[BASE_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        raise ValueError("Transaction contains non-numeric or missing feature values.")

    engineered = engineer_features(df)
    feature_columns = load_feature_columns()
    return engineered[feature_columns]


def prepare_features(
    transaction: dict[str, float] | pd.DataFrame,
    model_path: str | Path = MODEL_PATH,
    scaler_path: str | Path = SCALER_PATH,
) -> pd.DataFrame:
    """Validate, engineer, and scale transaction features."""
    features = validate_transaction(transaction)
    scaler = load_scaler(scaler_path)
    del model_path
    return transform_features(features, scaler)


def risk_band(probability: float) -> str:
    """Convert fraud probability into a business-friendly risk band."""
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.5:
        return "High"
    if probability >= 0.25:
        return "Medium"
    return "Low"


def load_decision_threshold(threshold_path: str | Path = THRESHOLD_PATH) -> float:
    """Load the operating decision threshold for fraud classification."""
    path = Path(threshold_path)
    if not path.exists():
        return 0.5
    return float(joblib.load(path))


def predict_transaction(
    transaction: dict[str, float] | pd.DataFrame,
    model_path: str | Path = MODEL_PATH,
    scaler_path: str | Path = SCALER_PATH,
    threshold_path: str | Path = THRESHOLD_PATH,
) -> dict[str, object]:
    """Predict fraud probability, class label, and risk score."""
    model = load_model(model_path)
    features = prepare_features(transaction, model_path=model_path, scaler_path=scaler_path)
    probability = float(get_prediction_scores(model, features)[0])
    threshold = load_decision_threshold(threshold_path)
    prediction = int(probability >= threshold)
    return {
        "fraud_probability": probability,
        "prediction": "Fraud" if prediction else "Genuine",
        "risk_score": round(probability * 100, 2),
        "risk_band": risk_band(probability),
    }
