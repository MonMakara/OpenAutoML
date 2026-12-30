"""Numerical correctness and leakage-prevention tests for feature scaling."""

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.scaling import NumericalScalerTransformer


def test_standard_minmax_robust_maxabs_and_constant_columns() -> None:
    train = pd.DataFrame({"x": [10.0, 20.0, 30.0, 40.0], "const": [5.0, 5.0, 5.0, 5.0]})
    test = pd.DataFrame({"x": [50.0, 25.0], "const": [5.0, 5.0]})
    test_snap = test.copy(deep=True)

    # StandardScaler: train mean=25, population std=sqrt(125)=11.180339887...
    std_scaler = NumericalScalerTransformer("standard_scale", columns=["x", "const"]).fit(train)
    std_out = std_scaler.transform(test)
    assert np.isclose(std_out["x"].iloc[1], 0.0)  # 25 == train mean
    assert np.isclose(std_out["x"].iloc[0], (50.0 - 25.0) / np.std([10, 20, 30, 40], ddof=0))
    assert np.all(np.isfinite(std_out["const"].to_numpy()))
    assert len(std_scaler.warnings_) == 1  # constant column warning

    # MinMaxScaler with custom range [-1, 1]: train min=10, max=40 -> 25 maps to 0.0, 50 maps to 1.6667.
    mm = NumericalScalerTransformer("minmax_scale", columns=["x"], feature_range=(-1.0, 1.0)).fit(
        train
    )
    mm_out = mm.transform(test)
    assert np.isclose(mm_out["x"].iloc[1], 0.0)
    assert mm_out["x"].iloc[0] > 1.0  # uses train bounds, not test max!

    # RobustScaler: train median=25, IQR=15 -> 25 maps to 0.0, 50 maps to 25/15.
    rob = NumericalScalerTransformer("robust_scale", columns=["x"]).fit(train)
    rob_out = rob.transform(test)
    assert np.isclose(rob_out["x"].iloc[1], 0.0)

    # MaxAbsScaler: train maxabs=40 -> 25 maps to 0.625, 50 maps to 1.25.
    ma = NumericalScalerTransformer("maxabs_scale", columns=["x"]).fit(train)
    ma_out = ma.transform(test)
    assert np.isclose(ma_out["x"].iloc[1], 0.625)
    assert np.isclose(ma_out["x"].iloc[0], 1.25)

    # No scaling leaves test unchanged.
    noop = NumericalScalerTransformer("no_scaling", columns=["x"]).fit(train)
    pd.testing.assert_frame_equal(noop.transform(test), test_snap)
    pd.testing.assert_frame_equal(test, test_snap)
