"""Step 6 tests: Binary and multiclass target label management."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.exceptions import TrainingCompatibilityError


def test_binary_string_and_positive_label_ordering() -> None:
    y = pd.Series(["churn", "stay", "stay", "churn"])
    mgr = TargetLabelManager(
        problem_type="binary_classification",
        positive_label="churn",
    ).fit(y)

    assert mgr.classes_ == ["stay", "churn"]
    assert mgr.positive_label_ == "churn"
    assert mgr.positive_index_ == 1
    encoded = mgr.transform(y)
    assert encoded.tolist() == [1, 0, 0, 1]
    assert mgr.inverse_transform(encoded) == ["churn", "stay", "stay", "churn"]


def test_boolean_and_nonconsecutive_multiclass_labels_and_probability_alignment() -> None:
    # Boolean binary
    b_mgr = TargetLabelManager(problem_type="binary_classification").fit(
        pd.Series([True, False, True])
    )
    assert b_mgr.classes_ == ["False", "True"]
    assert b_mgr.transform([True, False]).tolist() == [1, 0]

    # Nonconsecutive integer multiclass
    m_mgr = TargetLabelManager(problem_type="multiclass_classification").fit(
        pd.Series([10, 50, 20, 10])
    )
    assert m_mgr.classes_ == ["10", "20", "50"]
    assert m_mgr.transform([50, 10, 20]).tolist() == [2, 0, 1]
    assert m_mgr.missing_classes_in(np.array([0, 2])) == ["20"]

    # Probability alignment when a fold saw only classes [0, 2]
    partial_proba = np.array([[0.7, 0.3], [0.2, 0.8]])
    aligned = m_mgr.align_probabilities(partial_proba, estimator_classes=[0, 2])
    assert aligned.shape == (2, 3)
    assert np.allclose(aligned[0], [0.7, 0.0, 0.3])


def test_reject_invalid_class_counts_missing_targets_and_unseen_labels() -> None:
    with pytest.raises(TrainingCompatibilityError, match="exactly 2"):
        TargetLabelManager(problem_type="binary_classification").fit(["a", "b", "c"])

    with pytest.raises(TrainingCompatibilityError, match="missing values"):
        TargetLabelManager(problem_type="binary_classification").fit(["a", None, "b"])

    mgr = TargetLabelManager(problem_type="binary_classification").fit(["no", "yes"])
    with pytest.raises(TrainingCompatibilityError, match="unseen target class"):
        mgr.transform(["maybe"])
