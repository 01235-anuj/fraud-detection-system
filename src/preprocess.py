"""Data loading, validation, feature engineering, and resampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "Class"
BASE_FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
ENGINEERED_COLUMNS = ["LogAmount", "HourOfDay"]
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + ENGINEERED_COLUMNS
SCALED_COLUMNS = ["Time", "Amount", "LogAmount"]


@dataclass(frozen=True)
class DataSplit:
    """Container for a stratified train/test split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class PreparedData:
    """Container for scaled and resampled training data."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_resampled: pd.DataFrame
    y_train_resampled: pd.Series
    scaler: StandardScaler


def load_dataset(path: str | Path = "data/creditcard.csv") -> pd.DataFrame:
    """Load the credit card fraud dataset from disk."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/, "
            "or run `python -m src.train` to fetch an equivalent OpenML copy."
        )

    df = pd.read_csv(dataset_path)
    return validate_dataset(df)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required schema, missing values, and target labels."""
    required_columns = set(BASE_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cleaned = df.copy()
    cleaned[BASE_FEATURE_COLUMNS] = cleaned[BASE_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")

    missing_value_count = int(cleaned[BASE_FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum())
    if missing_value_count:
        cleaned = cleaned.dropna(subset=BASE_FEATURE_COLUMNS + [TARGET_COLUMN])

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    invalid_targets = set(cleaned[TARGET_COLUMN].unique()) - {0, 1}
    if invalid_targets:
        raise ValueError("Target column must contain only 0 for genuine and 1 for fraud.")

    return engineer_features(cleaned)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transaction risk features used by the scoring engine."""
    engineered = df.copy()
    engineered["LogAmount"] = np.log1p(engineered["Amount"].clip(lower=0))
    engineered["HourOfDay"] = ((engineered["Time"] // 3600).astype(int) % 24).astype(float)
    return engineered


def get_feature_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a validated dataframe into model features and target."""
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DataSplit:
    """Create a reproducible stratified train/test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def fit_scaler(X_train: pd.DataFrame, random_state: int = 42) -> StandardScaler:
    """Fit a StandardScaler on selected transaction columns."""
    del random_state  # Reserved for future reproducibility hooks.
    scaler = StandardScaler()
    scaler.fit(X_train[SCALED_COLUMNS])
    return scaler


def transform_features(X: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Apply fitted scaling while preserving PCA feature values."""
    transformed = X.copy()
    transformed[SCALED_COLUMNS] = scaler.transform(X[SCALED_COLUMNS])
    return transformed


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Balance the training data with SMOTE."""
    minority_count = int((y_train == 1).sum())
    k_neighbors = max(1, min(5, minority_count - 1))
    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return pd.DataFrame(X_resampled, columns=X_train.columns), pd.Series(y_resampled, name=y_train.name)


def prepare_training_data(
    dataset_path: str | Path = "data/creditcard.csv",
    random_state: int = 42,
) -> PreparedData:
    """Validate, engineer, split, scale, and resample the training dataset."""
    df = load_dataset(dataset_path)
    X, y = get_feature_target(df)
    split = split_data(X, y, random_state=random_state)

    scaler = fit_scaler(split.X_train)
    X_train_scaled = transform_features(split.X_train, scaler)
    X_resampled, y_resampled = apply_smote(X_train_scaled, split.y_train, random_state=random_state)

    return PreparedData(
        X_train=split.X_train,
        X_test=split.X_test,
        y_train=split.y_train,
        y_test=split.y_test,
        X_train_resampled=X_resampled,
        y_train_resampled=y_resampled,
        scaler=scaler,
    )


def class_imbalance_report(y: pd.Series) -> pd.DataFrame:
    """Return class counts and percentages for portfolio imbalance analysis."""
    counts = y.value_counts().sort_index()
    labels = {0: "Genuine", 1: "Fraud"}
    return pd.DataFrame(
        {
            "class": [labels[index] for index in counts.index],
            "count": counts.values,
            "percentage": (counts.values / len(y) * 100).round(4),
        }
    )


def eda_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Return high-level dataset statistics for dashboards and reporting."""
    fraud_count = int(df[TARGET_COLUMN].sum())
    total = int(len(df))
    return {
        "transactions": total,
        "fraud_transactions": fraud_count,
        "genuine_transactions": total - fraud_count,
        "fraud_rate_percent": round((fraud_count / total) * 100, 4) if total else 0.0,
        "missing_values": int(df.isna().sum().sum()),
        "average_amount": round(float(df["Amount"].mean()), 2) if total else 0.0,
        "median_amount": round(float(df["Amount"].median()), 2) if total else 0.0,
    }
