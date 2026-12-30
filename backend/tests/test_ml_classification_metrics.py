"""Step 8 tests: Independently verified classification metric calculations."""

import numpy as np

from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.metrics import compute_classification_metrics


def test_binary_metrics_match_hand_calculated_values() -> None:
    # Hand-calculated confusion counts (pos=1, neg=0):
    # TP=3, FN=2, FP=1, TN=2 (total=8)
    # accuracy = 5/8 = 0.625
    # precision = 3/4 = 0.75
    # recall = 3/5 = 0.6
    # specificity = 2/3 = 0.666667
    # balanced_accuracy = (0.6 + 2/3) / 2 = 0.633333
    # f1 = 2 * 0.75 * 0.6 / (0.75 + 0.6) = 0.666667
    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0])
    y_proba = np.array(
        [
            [0.1, 0.9],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.7, 0.3],
            [0.4, 0.6],
            [0.8, 0.2],
            [0.9, 0.1],
        ]
    )
    mgr = TargetLabelManager(problem_type="binary_classification", positive_label=1).fit([0, 1])

    res = compute_classification_metrics(
        y_true,
        y_pred,
        label_manager=mgr,
        y_proba=y_proba,
        averaging="binary",
    )
    vals = res["values"]
    assert np.isclose(vals["accuracy"], 0.625)
    assert np.isclose(vals["precision"], 0.75)
    assert np.isclose(vals["recall"], 0.6)
    assert np.isclose(vals["specificity"], 2.0 / 3.0, atol=1e-5)
    assert np.isclose(vals["balanced_accuracy"], (0.6 + 2.0 / 3.0) / 2.0, atol=1e-5)
    assert np.isclose(vals["f1"], 2.0 / 3.0, atol=1e-5)
    assert vals["roc_auc"] is not None and 0.0 <= vals["roc_auc"] <= 1.0
    assert vals["pr_auc"] is not None and 0.0 <= vals["pr_auc"] <= 1.0
    assert vals["log_loss"] is not None and vals["log_loss"] > 0.0
    assert res["per_class"]["1"]["support"] == 5
    assert res["per_class"]["0"]["support"] == 3


def test_decision_scores_never_used_for_log_loss_and_single_class_reports_unavailable() -> None:
    mgr = TargetLabelManager(problem_type="binary_classification").fit(["no", "yes"])

    # Decision scores only (no predict_proba): roc_auc works, log_loss explicitly unavailable.
    res_dec = compute_classification_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        label_manager=mgr,
        y_proba=None,
        decision_scores=np.array([-1.2, 0.1, 0.8, 1.5]),
    )
    assert res_dec["values"]["roc_auc"] is not None
    assert res_dec["values"]["log_loss"] is None
    assert "predict_proba" in res_dec["unavailable"]["log_loss"]

    # Single-class evaluation partition: roc_auc & pr_auc explicitly unavailable (never fabricated).
    res_single = compute_classification_metrics(
        np.array([0, 0, 0, 0]),
        np.array([0, 0, 0, 0]),
        label_manager=mgr,
        y_proba=np.array([[0.9, 0.1]] * 4),
    )
    assert res_single["values"]["roc_auc"] is None
    assert "roc_auc" in res_single["unavailable"]
    assert res_single["values"]["matthews_corrcoef"] is None
    assert "matthews_corrcoef" in res_single["unavailable"]


def test_multiclass_metrics_and_per_class_breakdown() -> None:
    mgr = TargetLabelManager(problem_type="multiclass_classification").fit(["cat", "dog", "bird"])
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 2])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.3, 0.6, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.7, 0.2],
            [0.1, 0.1, 0.8],
            [0.05, 0.05, 0.9],
        ]
    )
    res = compute_classification_metrics(
        y_true, y_pred, label_manager=mgr, y_proba=y_proba, averaging="macro"
    )
    assert np.isclose(res["values"]["accuracy"], 5.0 / 6.0, atol=1e-5)
    assert res["values"]["roc_auc"] is not None
    assert res["values"]["log_loss"] is not None
    assert res["values"]["specificity"] is None
    assert "binary" in res["unavailable"]["specificity"].lower()
    assert set(res["per_class"].keys()) == {"bird", "cat", "dog"}
