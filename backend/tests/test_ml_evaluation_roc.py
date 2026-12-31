"""Step 7 tests: Binary & multiclass OvR ROC curves and AUC correctness (AML-090)."""

import numpy as np

from app.ml_engine.evaluation.roc_analysis import compute_roc_analysis


def test_binary_roc_exact_auc_decision_scores_and_single_class_guard() -> None:
    yt = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8], [0.1, 0.9]])
    res = compute_roc_analysis(yt, classes=["neg", "pos"], positive_index=1, y_proba=proba)
    assert res["available"] is True
    assert res["auc"] == 1.0
    assert res["score_source"] == "predict_proba"
    assert res["reference_line"] == [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]

    # Decision scores without predict_proba: note clearly states NOT calibrated probabilities
    margins = np.array([-2.0, -0.5, 0.8, 3.0])
    res_dec = compute_roc_analysis(
        yt, classes=["neg", "pos"], positive_index=1, decision_scores=margins
    )
    assert res_dec["available"] is True
    assert res_dec["auc"] == 1.0
    assert res_dec["score_source"] == "decision_function"
    assert "not calibrated probabilities" in res_dec["score_note"]

    # Single-class partition -> unavailable, never fabricated
    res_one = compute_roc_analysis(
        np.array([1, 1, 1, 1]), classes=["neg", "pos"], positive_index=1, y_proba=proba
    )
    assert res_one["available"] is False

    # No score outputs -> unavailable
    res_none = compute_roc_analysis(yt, classes=["neg", "pos"], positive_index=1)
    assert res_none["available"] is False


def test_multiclass_ovr_roc_and_missing_class_handling() -> None:
    yt = np.array([0, 0, 1, 1, 2, 2])
    proba = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.85, 0.05],
            [0.05, 0.05, 0.9],
            [0.1, 0.1, 0.8],
        ]
    )
    res = compute_roc_analysis(yt, classes=["A", "B", "C"], y_proba=proba)
    assert res["available"] is True
    assert res["mode"] == "multiclass_ovr"
    assert res["macro_auc"] == 1.0
    assert res["weighted_auc"] == 1.0
    assert len(res["curves"]) == 3

    # Missing class C in evaluation partition is reported explicitly
    yt_miss = np.array([0, 0, 1, 1])
    res_miss = compute_roc_analysis(yt_miss, classes=["A", "B", "C"], y_proba=proba[:4])
    assert res_miss["available"] is True
    assert len(res_miss["unavailable_classes"]) == 1
    assert res_miss["unavailable_classes"][0]["class_label"] == "C"
