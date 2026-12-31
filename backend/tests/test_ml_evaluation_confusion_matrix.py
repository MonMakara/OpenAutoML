"""Step 5 tests: Hand-verified binary & multiclass confusion matrices (AML-090)."""

import numpy as np

from app.ml_engine.evaluation.classification_cm import compute_confusion_matrix_bundle


def test_binary_confusion_matrix_hand_verified_and_configurable_positive_class() -> None:
    # Actual:    [0, 0, 0, 1, 1, 1, 1, 1]
    # Predicted: [0, 0, 1, 1, 1, 1, 0, 0]
    # With pos=1: TP=3, FN=2, FP=1, TN=2
    yt = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    yp = np.array([0, 0, 1, 1, 1, 1, 0, 0])

    res = compute_confusion_matrix_bundle(
        yt, yp, classes=["neg", "pos"], positive_index=1, evaluation_source="held_out_test"
    )
    assert res["matrices"]["raw"] == [[2, 1], [2, 3]]
    assert res["matrices"]["true"][0] == [round(2 / 3, 6), round(1 / 3, 6)]
    assert res["matrices"]["true"][1] == [0.4, 0.6]
    assert res["matrices"]["pred"][0] == [0.5, 0.25]
    assert res["matrices"]["all"] == [[0.25, 0.125], [0.25, 0.375]]

    bb = res["binary_breakdown"]
    assert bb is not None
    assert (bb["tp"], bb["tn"], bb["fp"], bb["fn"]) == (3, 2, 1, 2)
    assert bb["tpr"] == 0.6
    assert bb["fpr"] == round(1 / 3, 6)

    # Flipping positive_index=0 swaps TP/TN and FP/FN cleanly
    res_flip = compute_confusion_matrix_bundle(yt, yp, classes=["neg", "pos"], positive_index=0)
    bb_flip = res_flip["binary_breakdown"]
    assert (bb_flip["tp"], bb_flip["tn"], bb_flip["fp"], bb_flip["fn"]) == (2, 3, 2, 1)


def test_multiclass_missing_classes_and_high_cardinality_display_cap() -> None:
    # Class 2 missing in both actual & predicted; class 1 never predicted
    yt = np.array([0, 0, 1, 1])
    yp = np.array([0, 0, 0, 0])
    res = compute_confusion_matrix_bundle(yt, yp, classes=["A", "B", "C"])
    assert res["binary_breakdown"] is None
    assert res["missing_actual_classes"] == ["C"]
    assert res["missing_predicted_classes"] == ["B", "C"]
    assert res["matrices"]["raw"] == [[2, 0, 0], [2, 0, 0], [0, 0, 0]]
    # Zero rows/cols never produce NaN
    assert res["matrices"]["true"][2] == [0.0, 0.0, 0.0]

    # High-cardinality truncation
    many_classes = [f"c{i}" for i in range(40)]
    yt_big = np.arange(40)
    res_big = compute_confusion_matrix_bundle(yt_big, yt_big, classes=many_classes, max_classes=10)
    assert res_big["truncated_for_display"] is True
    assert len(res_big["displayed_classes"]) == 10
    assert res_big["total_classes"] == 40
