"""Step 9 tests: Probability calibration analysis & dev-only calibrator fitting (AML-090)."""

import numpy as np
import pytest

from app.ml_engine.evaluation.calibration import (
    DevelopmentProbabilityCalibrator,
    compute_calibration_analysis,
)
from app.ml_engine.evaluation.common import CalibrationMethod, EvaluationSourceType
from app.ml_engine.evaluation.exceptions import EvaluationSourceError


def test_calibration_measurement_binary_multiclass_and_no_proba_guard() -> None:
    # Binary Brier score hand-check: y=[0, 1], p_pos=[0.2, 0.9] -> mean(0.04, 0.01) = 0.025
    yt = np.array([0, 1, 0, 1])
    proba = np.array([[0.8, 0.2], [0.1, 0.9], [0.8, 0.2], [0.1, 0.9]])
    res = compute_calibration_analysis(
        yt, classes=["neg", "pos"], positive_index=1, y_proba=proba, n_bins=5
    )
    assert res["available"] is True
    assert res["brier_score"] == 0.025
    assert res["log_loss"] > 0.0
    assert "does not guarantee" in res["caveat"]

    # Missing probabilities -> unavailable (never uses raw margins)
    res_none = compute_calibration_analysis(yt, classes=["neg", "pos"], y_proba=None)
    assert res_none["available"] is False

    # Multiclass Brier 1950 score hand-check
    yt_m = np.array([0, 1, 2])
    pm = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    # Each row error = (0.2)^2 + (0.1)^2 + (0.1)^2 = 0.06
    res_m = compute_calibration_analysis(yt_m, classes=["A", "B", "C"], y_proba=pm, n_bins=5)
    assert res_m["available"] is True
    assert res_m["brier_score"] == 0.06


def test_development_only_calibrator_fitting_blocks_held_out_test() -> None:
    rng = np.random.default_rng(12)
    scores = rng.normal(0, 1.5, 60)
    yt = (scores + rng.normal(0, 0.5, 60) > 0).astype(int)

    # Strictly block fitting calibrator on held_out_test or training_diagnostics
    for bad_source in (
        EvaluationSourceType.HELD_OUT_TEST,
        EvaluationSourceType.TRAINING_DIAGNOSTICS,
    ):
        cal = DevelopmentProbabilityCalibrator(method=CalibrationMethod.SIGMOID, n_classes=2)
        with pytest.raises(EvaluationSourceError):
            cal.fit(yt, evaluation_source=bad_source, decision_scores=scores)

    # Sigmoid & Isotonic fit cleanly on validation_partition
    for method in (CalibrationMethod.SIGMOID, CalibrationMethod.ISOTONIC):
        cal = DevelopmentProbabilityCalibrator(method=method, n_classes=2).fit(
            yt,
            evaluation_source=EvaluationSourceType.VALIDATION_PARTITION,
            decision_scores=scores,
        )
        out = cal.transform_scores(decision_scores=scores[:10])
        assert out.shape == (10, 2)
        assert np.all((out >= 0.0) & (out <= 1.0))
        assert np.allclose(out.sum(axis=1), 1.0)
