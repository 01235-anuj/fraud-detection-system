import pandas as pd
import pytest

from src.predict import risk_band, validate_transaction
from src.preprocess import BASE_FEATURE_COLUMNS


def test_risk_band_thresholds():
    assert risk_band(0.9) == "Critical"
    assert risk_band(0.55) == "High"
    assert risk_band(0.3) == "Medium"
    assert risk_band(0.1) == "Low"


def test_validate_transaction_requires_all_features():
    with pytest.raises(ValueError):
        validate_transaction({"Amount": 10.0})


def test_validate_transaction_returns_engineered_dataframe():
    transaction = {column: 0.0 for column in BASE_FEATURE_COLUMNS}
    transaction["Amount"] = 25.0

    validated = validate_transaction(transaction)

    assert isinstance(validated, pd.DataFrame)
    assert "LogAmount" in validated.columns
    assert "HourOfDay" in validated.columns
