"""Step 10 tests: Development-only binary threshold analysis & held-out guard (AML-090)."""

import numpy as np
import pytest

from app.ml_engine.evaluation.common import EvaluationSourceType, ThresholdObjective
from app.ml_engine.evaluation.exceptions import EvaluationSourceError
from app.ml_engine.evaluation.threshold_analysis import (
    compute_threshold_analysis,
    select_development_threshold,
)


def test_threshold_selection_on_dev_and_strict_block_on_held_out_test() -> None:
    # Optimal threshold sits clearly around ~0.35 rather than 0.5
    yt = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs_pos = np.array([0.05, 0.10, 0.20, 0.25, 0.35, 0.40, 0.45, 0.80])
    y_proba = np.column_stack([1.0 - probs_pos, probs_pos])

    # Development selection finds threshold that achieves F1 == 1.0
    sel = select_development_threshold(
        yt,
        classes=["neg", "pos"],
        positive_index=1,
        evaluation_source=EvaluationSourceType.VALIDATION_PARTITION,
        objective=ThresholdObjective.F1,
        y_proba=y_proba,
        n_thresholds=101,
    )
    assert sel["score_type"] == "probability"
    assert sel["operating_point"]["f1"] == 1.0
    assert 0.25 < sel["selected_threshold"] <= 0.35

    # Strictly forbidden to optimize threshold on held_out_test or training_diagnostics
    for bad_src in (
        EvaluationSourceType.HELD_OUT_TEST,
        EvaluationSourceType.TRAINING_DIAGNOSTICS,
    ):
        with pytest.raises(EvaluationSourceError):
            select_development_threshold(
                yt,
                classes=["neg", "pos"],
                positive_index=1,
                evaluation_source=bad_src,
                y_proba=y_proba,
            )

    # Read-only threshold analysis on held_out_test marks selection_allowed=False
    ro = compute_threshold_analysis(
        yt,
        classes=["neg", "pos"],
        positive_index=1,
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        y_proba=y_proba,
    )
    assert ro["available"] is True
    assert ro["selection_allowed"] is False

    # Decision-score threshold distinguishes score_type == "decision_score"
    sel_dec = select_development_threshold(
        yt,
        classes=["neg", "pos"],
        positive_index=1,
        evaluation_source=EvaluationSourceType.CROSS_VALIDATION,
        decision_scores=np.array([-3.0, -2.0, -1.0, -0.5, 0.2, 0.8, 1.5, 2.5]),
    )
    assert sel_dec["score_type"] == "decision_score"
    assert sel_dec["operating_point"]["f1"] == 1.0
