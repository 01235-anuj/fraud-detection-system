"""SHAP-based model explanation utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from src.predict import load_model, prepare_features


def get_classifier(model):
    """Return the fitted classifier from a pipeline or estimator."""
    return model.named_steps["classifier"] if hasattr(model, "named_steps") else model


def shap_explainer(model, background: pd.DataFrame | None = None):
    """Build a SHAP explainer for the fitted classifier."""
    classifier = get_classifier(model)
    if classifier.__class__.__name__.lower().startswith(("randomforest", "xgb")):
        return shap.TreeExplainer(classifier)

    if background is None:
        raise ValueError("A background dataset is required for non-tree model explanations.")
    return shap.LinearExplainer(classifier, background)


def global_feature_importance(
    sample: pd.DataFrame,
    model_path: str | Path = "models/xgboost_model.pkl",
    scaler_path: str | Path = "models/scaler.pkl",
    max_rows: int = 1000,
) -> pd.DataFrame:
    """Compute global SHAP feature importance from a sample dataset."""
    model = load_model(model_path)
    transformed = prepare_features(sample, model_path=model_path, scaler_path=scaler_path).head(max_rows)
    explainer = shap_explainer(model, transformed)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[:, :, 1]

    importance = np.abs(values).mean(axis=0)
    return (
        pd.DataFrame({"feature": transformed.columns, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_transaction(
    transaction: dict[str, float] | pd.DataFrame,
    model_path: str | Path = "models/xgboost_model.pkl",
    scaler_path: str | Path = "models/scaler.pkl",
) -> pd.DataFrame:
    """Explain a single transaction and return top SHAP contributors."""
    model = load_model(model_path)
    transformed = prepare_features(transaction, model_path=model_path, scaler_path=scaler_path).head(1)
    explainer = shap_explainer(model, transformed)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    if values.ndim == 3:
        values = values[:, :, 1]

    explanation = pd.DataFrame(
        {
            "feature": transformed.columns,
            "feature_value": transformed.iloc[0].values,
            "shap_value": values[0],
            "impact": np.where(values[0] >= 0, "Increases fraud risk", "Decreases fraud risk"),
        }
    )
    ranked_index = explanation["shap_value"].abs().sort_values(ascending=False).index
    return explanation.reindex(ranked_index).reset_index(drop=True)
