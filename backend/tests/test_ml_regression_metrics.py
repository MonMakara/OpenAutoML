"""Step 8 tests: Independently hand-verified regression metric calculations."""

import math

import numpy as np
import pytest

from app.ml_engine.training.exceptions import TrainingExecutionError
from app.ml_engine.training.regression.metrics import compute_regression_metrics


def test_regression_metrics_match_hand_calculated_values() -> None:
    # Hand-calculated:
    # y_true = [10, 20, 30, 40], mean = 25, SS_tot = 225 + 25 + 25 + 225 = 500
    # y_pred = [12, 18, 33, 37], errors = [-2, 2, -3, 3], abs_err = [2, 2, 3, 3]
    # MAE = (2+2+3+3)/4 = 2.5
    # MSE = (4+4+9+9)/4 = 6.5, RMSE = sqrt(6.5) = 2.549510
    # R2 = 1 - 26/500 = 0.948, MedianAE = 2.5
    # MAPE = 100 * mean([2/10, 2/20, 3/30, 3/40]) = 100 * mean([0.2, 0.1, 0.1, 0.075]) = 11.875%
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 37.0])

    res = compute_regression_metrics(y_true, y_pred)
    v = res["values"]
    assert np.isclose(v["mae"], 2.5)
    assert np.isclose(v["mse"], 6.5)
    assert np.isclose(v["rmse"], math.sqrt(6.5), atol=1e-5)
    assert np.isclose(v["r2"], 0.948, atol=1e-5)
    assert np.isclose(v["median_ae"], 2.5)
    assert np.isclose(v["explained_variance"], 0.948, atol=1e-5)
    assert np.isclose(v["mape"], 11.875, atol=1e-5)
    assert v["smape"] is not None and 0.0 < v["smape"] < 200.0
    expected_msle = float(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
    assert np.isclose(v["msle"], expected_msle, atol=1e-5)
    assert np.isclose(v["rmsle"], math.sqrt(expected_msle), atol=1e-5)


def test_negative_r2_visible_zero_mape_negative_msle_constant_target_and_nan_rejection() -> None:
    # Negative R2 remains visible (worse than constant mean predictor).
    res_neg_r2 = compute_regression_metrics(
        np.array([10.0, 20.0, 30.0]), np.array([100.0, -50.0, 90.0])
    )
    assert res_neg_r2["values"]["r2"] is not None and res_neg_r2["values"]["r2"] < 0.0
    assert res_neg_r2["values"]["msle"] is None
    assert "negative" in res_neg_r2["unavailable"]["msle"].lower()

    # Zero target -> MAPE unavailable, SMAPE defined.
    res_zero = compute_regression_metrics(np.array([0.0, 10.0, 20.0]), np.array([0.0, 12.0, 18.0]))
    assert res_zero["values"]["mape"] is None
    assert "zero" in res_zero["unavailable"]["mape"].lower()
    assert res_zero["values"]["smape"] is not None

    # Constant target -> R2 and explained_variance explicitly unavailable.
    res_const = compute_regression_metrics(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 6.0]))
    assert res_const["values"]["r2"] is None
    assert res_const["values"]["explained_variance"] is None

    # Non-finite predictions raise explicit failure.
    with pytest.raises(TrainingExecutionError, match="non-finite"):
        compute_regression_metrics(np.array([1.0, 2.0]), np.array([1.0, np.nan]))
