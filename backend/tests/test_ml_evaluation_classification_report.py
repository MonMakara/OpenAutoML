"""Step 6 tests: Detailed classification report & explicit zero-division handling (AML-090)."""

import numpy as np
import pandas as pd

from app.ml_engine.evaluation.classification_report import compute_detailed_classification_report
from app.ml_engine.training.classification.labels import TargetLabelManager


def test_detailed_classification_report_binary_and_zero_division_transparency() -> None:
    lm = TargetLabelManager(problem_type="binary_classification", positive_label="yes").fit(
        pd.Series(["no", "yes", "no", "yes"])
    )
    # Class "yes" is index 1, "no" is index 0
    # Predict all 0 ("no"): precision for "yes" has zero denominator -> None + explicit reason!
    yt = np.array([0, 0, 1, 1])
    yp = np.array([0, 0, 0, 0])

    rep = compute_detailed_classification_report(
        yt,
        yp,
        label_manager=lm,
        evaluation_source="validation_partition",
    )
    assert rep["evaluation_source"] == "validation_partition"
    assert rep["metrics"]["accuracy"]["value"] == 0.5
    assert rep["metrics"]["accuracy"]["direction"] == "maximize"
    assert rep["metrics"]["specificity"]["value"] == 1.0
    assert rep["metrics"]["log_loss"]["available"] is False
    assert rep["metrics"]["log_loss"]["unavailable_reason"] is not None

    yes_row = next(r for r in rep["per_class"] if r["class_label"] == "yes")
    assert yes_row["predicted_count"] == 0
    assert yes_row["precision"] is None
    assert "Zero predicted" in (yes_row["precision_unavailable_reason"] or "")
    assert yes_row["recall"] == 0.0
    assert "binary" in rep["averages"] and "macro" in rep["averages"]


def test_detailed_classification_report_multiclass_metrics_and_averages() -> None:
    lm = TargetLabelManager(problem_type="multiclass_classification").fit(
        pd.Series(["cat", "dog", "bird"])
    )
    yt = np.array([0, 0, 1, 1, 2, 2])
    yp = np.array([0, 1, 1, 1, 2, 2])
    rep = compute_detailed_classification_report(
        yt, yp, label_manager=lm, evaluation_source="held_out_test"
    )
    assert rep["metrics"]["accuracy"]["value"] == round(5 / 6, 6)
    assert rep["metrics"]["specificity"]["available"] is False
    assert "binary" not in rep["averages"]
    assert rep["averages"]["micro"]["f1"] == round(5 / 6, 6)
    assert len(rep["per_class"]) == 3
