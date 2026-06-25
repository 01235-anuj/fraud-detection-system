"""Train, tune, and persist transaction risk models."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, train_test_split

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - handled at runtime for lean environments.
    XGBClassifier = None

from src.evaluate import (
    confusion_matrix_frame,
    evaluate_models,
    find_operating_threshold,
    get_prediction_scores,
    precision_recall_curve_frame,
    roc_curve_frame,
    select_best_model,
)
from src.preprocess import prepare_training_data, transform_features
from src.utils import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    REGISTRY_PATH,
    SCALER_PATH,
    THRESHOLD_PATH,
    configure_logging,
    download_dataset,
    ensure_directories,
)


def build_search_spaces(random_state: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Define candidate estimators and RandomizedSearchCV parameter spaces."""
    searches: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1),
            {
                "C": [0.01, 0.1, 1.0, 10.0],
                "solver": ["lbfgs", "liblinear"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "n_estimators": [120, 180, 240],
                "max_depth": [6, 10, 14, None],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2"],
            },
        ),
    }

    if XGBClassifier is not None:
        searches["XGBoost"] = (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
            ),
            {
                "n_estimators": [150, 250, 350],
                "max_depth": [3, 4, 5, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
                "scale_pos_weight": [1, 10, 25, 50, 100, 200, 300],
                "min_child_weight": [1, 3, 5],
            },
        )

    return searches


def tune_model(
    name: str,
    estimator: Any,
    param_distributions: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
) -> Any:
    """Run RandomizedSearchCV for a single candidate model."""
    logging.info("Tuning %s with RandomizedSearchCV", name)
    tune_rows = min(60000, len(X_train))
    if len(X_train) > tune_rows:
        X_tune, _, y_tune, _ = train_test_split(
            X_train,
            y_train,
            train_size=tune_rows,
            stratify=y_train,
            random_state=random_state,
        )
    else:
        X_tune, y_tune = X_train, y_train

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=12 if name != "XGBoost" else 20,
        scoring="roc_auc",
        cv=3,
        random_state=random_state,
        n_jobs=1,
        verbose=0,
    )
    search.fit(X_tune, y_tune)
    logging.info("%s best ROC-AUC (CV): %.4f", name, search.best_score_)
    best_model = search.best_estimator_
    best_model.fit(X_train, y_train)
    return best_model


def train_models(
    dataset_path: str = str(DEFAULT_DATA_PATH),
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate models, evaluate them, and persist production artifacts."""
    ensure_directories()
    download_dataset(DEFAULT_DATA_PATH)

    prepared = prepare_training_data(dataset_path, random_state=random_state)
    X_test_scaled = transform_features(prepared.X_test, prepared.scaler)

    fitted_models: dict[str, Any] = {}
    for name, (estimator, params) in build_search_spaces(random_state).items():
        fitted_models[name] = tune_model(
            name,
            estimator,
            params,
            prepared.X_train_resampled,
            prepared.y_train_resampled,
            random_state,
        )

    metrics = evaluate_models(fitted_models, X_test_scaled, prepared.y_test)
    best_name = select_best_model(metrics)
    best_model = fitted_models[best_name]
    y_scores = get_prediction_scores(best_model, X_test_scaled)
    decision_threshold = find_operating_threshold(prepared.y_test, y_scores, target_recall=0.92)

    sample_size = min(5000, len(X_test_scaled))
    sampled_features = X_test_scaled.sample(n=sample_size, random_state=random_state)
    sampled_target = prepared.y_test.loc[sampled_features.index]

    curve_registry = {
        name: {
            "roc_curve": roc_curve_frame(model, X_test_scaled, prepared.y_test),
            "precision_recall_curve": precision_recall_curve_frame(
                model,
                X_test_scaled,
                prepared.y_test,
            ),
            "confusion_matrix": confusion_matrix_frame(model, X_test_scaled, prepared.y_test),
        }
        for name, model in fitted_models.items()
    }

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(prepared.scaler, SCALER_PATH)
    joblib.dump(list(prepared.X_train.columns), FEATURE_COLUMNS_PATH)
    joblib.dump(decision_threshold, THRESHOLD_PATH)
    joblib.dump(
        {
            "best_model_name": best_name,
            "feature_columns": list(prepared.X_train.columns),
            "test_features": sampled_features,
            "test_target": sampled_target,
            "decision_threshold": decision_threshold,
            "curves": curve_registry,
        },
        REGISTRY_PATH,
    )
    metrics.to_csv(METRICS_PATH, index=False)

    return {
        "best_model_name": best_name,
        "best_model_path": MODEL_PATH,
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train transaction risk models.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to creditcard.csv.")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducible random seed.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    configure_logging()
    args = parse_args()
    result = train_models(dataset_path=args.data, random_state=args.random_state)
    print(f"Best model: {result['best_model_name']}")
    print(f"Saved model: {result['best_model_path']}")
    print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
