"""Tests for leakage-safe outlier treatment (IQR clip, manual clip, Z-flag, row filter)."""

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.outliers import OutlierTreatmentTransformer, remove_outlier_rows


def test_iqr_clip_learns_bounds_strictly_on_train_and_clips_test() -> None:
    # Train: 10..28 evenly spaced => Q1=14.0, Q3=24.0, IQR=10.0 => fences [-1.0, 39.0].
    train_vals = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0] * 2
    train_df = pd.DataFrame({"x": train_vals, "const": [5.0] * 20})
    test_df = pd.DataFrame({"x": [-50.0, 20.0, 500.0, np.nan], "const": [5.0, 5.0, 5.0, 5.0]})
    test_snap = test_df.copy(deep=True)

    clipper = OutlierTreatmentTransformer("iqr_clip", columns=["x", "const"], multiplier=1.5).fit(
        train_df
    )
    out = clipper.transform(test_df)

    # Test values clipped strictly using training-derived bounds [-1.0, 39.0] (not test stats!).
    assert out["x"].iloc[0] == clipper.bounds_["x"][0]
    assert out["x"].iloc[1] == 20.0
    assert out["x"].iloc[2] == clipper.bounds_["x"][1]
    assert pd.isna(out["x"].iloc[3])

    impact = clipper.summarize_impact(test_df, out)
    x_impact = next(c for c in impact["columns"] if c["column"] == "x")
    assert x_impact["affected_count"] == 2
    assert len(clipper.warnings_) == 1  # constant column warning
    pd.testing.assert_frame_equal(test_df, test_snap)


def test_zscore_flag_and_stage_a_row_removal() -> None:
    vals = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0] * 2
    vals[-1] = 500.0
    df = pd.DataFrame({"x": vals})

    flagger = OutlierTreatmentTransformer("zscore_flag", columns=["x"], threshold=3.0).fit(df)
    flagged = flagger.transform(df)
    assert flagged["x__is_zscore_outlier"].sum() == 1
    assert flagged["x__is_zscore_outlier"].iloc[-1] == 1

    cleaned, report = remove_outlier_rows(df, columns=["x"], method="iqr", threshold=1.5)
    assert report["removed_row_count"] == 1
    assert report["remaining_row_count"] == 19
    assert len(cleaned) == 19
