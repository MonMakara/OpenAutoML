"""Step 9 tests: Regression baseline evaluation using DummyRegressor."""

import numpy as np
import pandas as pd

from app.ml_engine.training.regression.baseline import (
    REGRESSION_BASELINE_STRATEGIES_CATALOG,
    evaluate_regression_baseline_on_partition,
)


def test_regression_baseline_mean_median_quantile_and_constant() -> None:
    assert len(REGRESSION_BASELINE_STRATEGIES_CATALOG) == 4
    X_tr = pd.DataFrame({"x": np.arange(10, dtype=float)})
    y_tr = np.array(
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 110.0]
    )  # mean=20, median=10
    X_va = pd.DataFrame({"x": np.arange(4, dtype=float)})
    y_va = np.array([10.0, 12.0, 8.0, 10.0])

    res_mean = evaluate_regression_baseline_on_partition(
        X_tr, y_tr, X_va, y_va, selected_features=["x"], target_column="y", strategy="mean"
    )
    res_med = evaluate_regression_baseline_on_partition(
        X_tr, y_tr, X_va, y_va, selected_features=["x"], target_column="y", strategy="median"
    )
    res_q = evaluate_regression_baseline_on_partition(
        X_tr,
        y_tr,
        X_va,
        y_va,
        selected_features=["x"],
        target_column="y",
        strategy="quantile",
        quantile=0.5,
    )
    res_c = evaluate_regression_baseline_on_partition(
        X_tr,
        y_tr,
        X_va,
        y_va,
        selected_features=["x"],
        target_column="y",
        strategy="constant",
        constant=10.0,
    )

    assert res_mean["is_baseline"] is True
    # Median baseline predicts 10.0 (MAE=1.0) vs Mean baseline predicts 20.0 (MAE=10.0)
    assert np.isclose(res_med["metrics"]["values"]["mae"], 1.0)
    assert np.isclose(res_mean["metrics"]["values"]["mae"], 10.0)
    assert np.isclose(res_q["metrics"]["values"]["mae"], 1.0)
    assert np.isclose(res_c["metrics"]["values"]["mae"], 1.0)
