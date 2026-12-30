"""Unit tests for statistical outlier detection (IQR and Z-score)."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.eda.common import EDACompatibilityError, EDAParameterError
from app.ml_engine.eda.outliers import compute_outlier_analysis


def test_iqr_and_zscore_detect_known_synthetic_outliers() -> None:
    # 19 evenly spaced values in [10, 28] plus one extreme outlier 500 at index 19.
    # Q1 = 14.0, Q3 = 24.0, IQR = 10.0 => fences [-1.0, 39.0]; Z(500) > 4.0.
    values = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0] * 2
    values[-1] = 500.0
    df = pd.DataFrame(
        {
            "metric": values,
            "constant": [5.0] * 20,
            "tiny": [1.0, 2.0, 3.0] + [np.nan] * 17,
            "label": ["a"] * 20,
        }
    )
    snapshot = df.copy(deep=True)

    result = compute_outlier_analysis(df, method="both", iqr_multiplier=1.5, z_threshold=3.0)
    by_col = {c["column"]: c for c in result["columns"]}

    # Metric column: index 19 (500.0) must be the sole outlier for both IQR and Z-score.
    metric = by_col["metric"]
    assert metric["iqr"]["applicable"] is True
    assert metric["iqr"]["q1"] == 14.0
    assert metric["iqr"]["q3"] == 24.0
    assert metric["iqr"]["iqr"] == 10.0
    assert metric["iqr"]["lower_bound"] == -1.0
    assert metric["iqr"]["upper_bound"] == 39.0
    assert metric["iqr"]["outlier_count"] == 1
    assert metric["iqr"]["sample_outliers"][0]["row_index"] == 19
    assert metric["iqr"]["sample_outliers"][0]["value"] == 500.0

    assert metric["zscore"]["applicable"] is True
    assert metric["zscore"]["outlier_count"] == 1
    assert metric["zscore"]["sample_outliers"][0]["row_index"] == 19
    assert metric["zscore"]["sample_outliers"][0]["z_score"] > 3.0
    assert metric["skewness_note"] is not None

    # Constant column: Z-score is cleanly marked not applicable (std == 0), IQR has 0 outliers.
    const = by_col["constant"]
    assert const["zscore"]["applicable"] is False
    assert const["zscore"]["std"] == 0.0
    assert const["iqr"]["outlier_count"] == 0

    # Tiny column (< 4 valid values): IQR marked not applicable; Z-score runs on 3 values.
    tiny = by_col["tiny"]
    assert tiny["iqr"]["applicable"] is False
    assert tiny["zscore"]["applicable"] is True

    # Original DataFrame must remain untouched.
    pd.testing.assert_frame_equal(df, snapshot)


def test_outlier_validation_rejects_bad_methods_bounds_and_non_numeric() -> None:
    df = pd.DataFrame({"num": [1, 2, 3, 4, 5], "cat": ["a", "b", "c", "d", "e"]})

    with pytest.raises(EDAParameterError):
        compute_outlier_analysis(df, method="dbscan")
    with pytest.raises(EDAParameterError):
        compute_outlier_analysis(df, iqr_multiplier=0.1)
    with pytest.raises(EDAParameterError):
        compute_outlier_analysis(df, z_threshold=20.0)
    with pytest.raises(EDACompatibilityError):
        compute_outlier_analysis(df, columns=["cat"])
