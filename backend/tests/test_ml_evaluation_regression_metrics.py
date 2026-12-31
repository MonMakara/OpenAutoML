"""Step 12 tests: Comprehensive regression metrics envelope & edge handling (AML-090)."""

import numpy as np
import pytest

from app.ml_engine.evaluation.exceptions import EvaluationExecutionError
from app.ml_engine.evaluation.regression_metrics import compute_comprehensive_regression_metrics


def test_comprehensive_regression_metrics_hand_verified_and_edge_cases() -> None:
    # Exact hand-checked values: y_true=[2, 4, 6, 8], y_pred=[3, 3, 7, 7]
    # errors = [-1, 1, -1, 1] -> MAE=1.0, MSE=1.0, RMSE=1.0, Median AE=1.0, Var(y)=5.0 -> R²=0.8
    yt = np.array([2.0, 4.0, 6.0, 8.0])
    yp = np.array([3.0, 3.0, 7.0, 7.0])
    res = compute_comprehensive_regression_metrics(
        yt, yp, evaluation_source="held_out_test", target_column="price", target_units="USD"
    )
    assert res["n_observations"] == 4
    m = res["metrics"]
    assert m["mae"]["value"] == 1.0
    assert m["mse"]["value"] == 1.0
    assert m["rmse"]["value"] == 1.0
    assert m["median_ae"]["value"] == 1.0
    assert m["r2"]["value"] == 0.8
    assert m["r2"]["direction"] == "maximize"
    assert m["rmse"]["direction"] == "minimize"
    assert m["rmse"]["unit"] == "USD"
    assert m["msle"]["available"] is True
    assert "not prediction accuracy" in res["interpretation_note"]

    # Negative R² preserved visibly + zero target makes MAPE unavailable
    res_neg = compute_comprehensive_regression_metrics(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([10.0, 10.0, 10.0, 10.0]),
        evaluation_source="validation_partition",
    )
    assert res_neg["metrics"]["r2"]["value"] is not None
    assert res_neg["metrics"]["r2"]["value"] < 0.0
    assert res_neg["metrics"]["mape"]["available"] is False

    # Constant target makes R² unavailable
    res_const = compute_comprehensive_regression_metrics(
        np.array([5.0, 5.0, 5.0]),
        np.array([5.0, 5.1, 4.9]),
        evaluation_source="validation_partition",
    )
    assert res_const["metrics"]["r2"]["available"] is False

    # Non-finite predictions raise EvaluationExecutionError
    with pytest.raises(EvaluationExecutionError):
        compute_comprehensive_regression_metrics(
            np.array([1.0, 2.0]),
            np.array([1.0, float("nan")]),
            evaluation_source="held_out_test",
        )
