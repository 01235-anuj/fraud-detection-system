import pandas as pd
import pytest

from src.preprocess import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    class_imbalance_report,
    eda_summary,
    engineer_features,
    validate_dataset,
)


def build_sample_row(label: int = 0, amount: float = 10.0) -> dict[str, float | int]:
    row = {column: 0.0 for column in BASE_FEATURE_COLUMNS}
    row["Amount"] = amount
    row[TARGET_COLUMN] = label
    return row


def test_validate_dataset_keeps_expected_schema():
    df = pd.DataFrame([build_sample_row(label=1)])

    validated = validate_dataset(df)

    assert list(validated[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert validated[TARGET_COLUMN].iloc[0] == 1


def test_engineer_features_adds_log_amount_and_hour():
    df = pd.DataFrame([build_sample_row()])
    engineered = engineer_features(df)

    assert "LogAmount" in engineered.columns
    assert "HourOfDay" in engineered.columns


def test_eda_summary_and_class_report():
    rows = [build_sample_row(label=1 if index == 0 else 0, amount=float(index)) for index in range(10)]
    df = pd.DataFrame(rows)
    df = validate_dataset(df)

    summary = eda_summary(df)
    report = class_imbalance_report(df[TARGET_COLUMN])

    assert summary["transactions"] == 10
    assert summary["fraud_transactions"] == 1
    assert summary["fraud_rate_percent"] == 10.0
    assert set(report["class"]) == {"Genuine", "Fraud"}


def test_validate_dataset_rejects_invalid_target():
    row = build_sample_row(label=2)
    with pytest.raises(ValueError):
        validate_dataset(pd.DataFrame([row]))
