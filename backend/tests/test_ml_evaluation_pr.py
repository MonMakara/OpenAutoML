"""Step 8 tests: Precision-Recall curves, Average Precision vs trapezoidal PR-AUC (AML-090)."""

import numpy as np

from app.ml_engine.evaluation.pr_analysis import compute_precision_recall_analysis


def test_binary_and_multiclass_precision_recall_with_prevalence_and_conventions() -> None:
    yt = np.array([0, 0, 0, 0, 1, 1])
    proba = np.array([[0.95, 0.05], [0.85, 0.15], [0.7, 0.3], [0.6, 0.4], [0.2, 0.8], [0.1, 0.9]])
    res = compute_precision_recall_analysis(
        yt, classes=["neg", "pos"], positive_index=1, y_proba=proba
    )
    assert res["available"] is True
    assert res["average_precision"] == 1.0
    assert res["trapezoidal_pr_auc"] == 1.0
    assert res["prevalence_baseline"] == round(2 / 6, 6)
    assert "not interchangeable" in res["convention_note"]
    assert "imbalanced" in res["imbalance_guidance"]

    # Zero positive rows -> unavailable
    res_zero = compute_precision_recall_analysis(
        np.zeros(6, dtype=int), classes=["neg", "pos"], positive_index=1, y_proba=proba
    )
    assert res_zero["available"] is False

    # Multiclass OvR
    yt_m = np.array([0, 0, 1, 1, 2, 2])
    pm = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.85, 0.05],
            [0.05, 0.05, 0.9],
            [0.1, 0.1, 0.8],
        ]
    )
    res_m = compute_precision_recall_analysis(yt_m, classes=["A", "B", "C"], y_proba=pm)
    assert res_m["available"] is True
    assert res_m["macro_average_precision"] == 1.0
    assert len(res_m["curves"]) == 3
