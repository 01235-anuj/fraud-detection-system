import pandas as pd

from src.evaluate import select_best_model


def test_select_best_model_prioritizes_recall_for_qualified_models():
    metrics = pd.DataFrame(
        [
            {"model": "A", "roc_auc": 0.976, "recall": 0.91, "f1_score": 0.88},
            {"model": "B", "roc_auc": 0.982, "recall": 0.89, "f1_score": 0.87},
            {"model": "C", "roc_auc": 0.983, "recall": 0.83, "f1_score": 0.86},
        ]
    )

    assert select_best_model(metrics) == "A"
