"""Model evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def get_prediction_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class scores from an estimator."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1 / (1 + np.exp(-scores))
    raise TypeError("Model must expose predict_proba or decision_function.")


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute standard fraud classification metrics."""
    y_pred = model.predict(X_test)
    y_score = get_prediction_scores(model, X_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
    }


def evaluate_models(
    models: dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate several fitted models and return a ranked metrics table."""
    rows = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        rows.append({"model": name, **metrics})
    return pd.DataFrame(rows).sort_values(["roc_auc", "recall", "f1_score"], ascending=False)


def confusion_matrix_frame(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Return confusion matrix as a labeled dataframe."""
    matrix = confusion_matrix(y_test, model.predict(X_test), labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["Actual Genuine", "Actual Fraud"],
        columns=["Predicted Genuine", "Predicted Fraud"],
    )


def roc_curve_frame(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Return false-positive and true-positive rates for ROC plotting."""
    y_score = get_prediction_scores(model, X_test)
    fpr, tpr, thresholds = roc_curve(y_test, y_score)
    return pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr, "threshold": thresholds})


def precision_recall_curve_frame(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Return precision and recall values for PR curve plotting."""
    y_score = get_prediction_scores(model, X_test)
    precision, recall, thresholds = precision_recall_curve(y_test, y_score)
    return pd.DataFrame(
        {
            "precision": precision[:-1],
            "recall": recall[:-1],
            "threshold": thresholds,
        }
    )


def select_best_model(
    metrics: pd.DataFrame,
    min_roc_auc: float = 0.975,
    min_recall: float = 0.85,
) -> str:
    """Select the strongest model for fraud screening operations."""
    required_columns = {"model", "roc_auc", "recall", "f1_score"}
    if not required_columns.issubset(metrics.columns):
        raise ValueError(f"Metrics must include: {', '.join(sorted(required_columns))}")

    qualified = metrics[(metrics["roc_auc"] >= min_roc_auc) & (metrics["recall"] >= min_recall)]
    ranked = (qualified if not qualified.empty else metrics).sort_values(
        ["recall", "roc_auc", "f1_score"],
        ascending=False,
    )
    return str(ranked.iloc[0]["model"])


def find_operating_threshold(
    y_true: pd.Series,
    y_score: np.ndarray,
    target_recall: float = 0.92,
) -> float:
    """Select a decision threshold that targets operational recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if thresholds.size == 0:
        return 0.5

    candidates = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision[:-1],
            "recall": recall[:-1],
        }
    )
    meeting_target = candidates[candidates["recall"] >= target_recall]
    if meeting_target.empty:
        best_row = candidates.loc[candidates["recall"].idxmax()]
    else:
        best_row = meeting_target.sort_values(["precision", "recall"], ascending=False).iloc[0]
    return float(best_row["threshold"])
