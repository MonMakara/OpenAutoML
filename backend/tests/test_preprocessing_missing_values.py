"""Tests for leakage-safe missing value handling and row-level missing-value helpers."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingDomainError,
)
from app.ml_engine.preprocessing.missing_values import (
    MissingValueImputer,
    drop_missing_rows,
    drop_missing_target_rows,
    estimate_missing_impact,
)


def test_imputers_fit_strictly_on_training_data_preventing_leakage() -> None:
    # Train has mean=10, median=10; test has huge values (1000) + missing cell.
    train_df = pd.DataFrame(
        {
            "num": [8.0, 10.0, 12.0, np.nan],
            "cat": ["A", "A", "B", None],
            "all_null": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    test_df = pd.DataFrame(
        {
            "num": [1000.0, np.nan],
            "cat": ["B", None],
            "all_null": [np.nan, 5.0],
        }
    )
    train_snap = train_df.copy(deep=True)
    test_snap = test_df.copy(deep=True)

    mean_imp = MissingValueImputer("impute_mean", columns=["num"]).fit(train_df)
    test_mean_out = mean_imp.transform(test_df)
    assert test_mean_out["num"].iloc[1] == 10.0  # learned from train, NOT 1000.0

    mode_imp = MissingValueImputer("impute_most_frequent", columns=["cat"]).fit(train_df)
    test_mode_out = mode_imp.transform(test_df)
    assert test_mode_out["cat"].iloc[1] == "A"  # learned from train, NOT "B"

    # Missingness indicator + constant fill.
    ind_imp = MissingValueImputer("add_missing_indicator", columns=["num"]).fit(train_df)
    ind_out = ind_imp.transform(test_df)
    assert ind_out["num__was_missing"].tolist() == [0, 1]

    # Drop high-missingness columns learned from train (> 50% drops all_null only).
    drop_imp = MissingValueImputer("drop_missing_columns", threshold_percentage=50.0).fit(train_df)
    assert drop_imp.columns_to_drop_ == ["all_null"]
    assert "all_null" not in drop_imp.transform(test_df).columns

    # Originals untouched.
    pd.testing.assert_frame_equal(train_df, train_snap)
    pd.testing.assert_frame_equal(test_df, test_snap)


def test_target_protection_invalid_constant_and_row_removal_impact() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0, 4.0],
            "y": ["yes", "no", None, "yes"],
        }
    )

    with pytest.raises(PreprocessingCompatibilityError):
        MissingValueImputer("impute_most_frequent", columns=["y"], target_column="y").fit(df)

    with pytest.raises(PreprocessingDomainError):
        MissingValueImputer("impute_constant", columns=["x"], fill_value="not_a_number").fit(df)

    impact = estimate_missing_impact(df, operation="drop_missing_rows", target_column="y")
    assert impact["removed_row_count"] == 1
    assert impact["remaining_row_count"] == 3

    cleaned_x, rep_x = drop_missing_rows(df, columns=["x"], target_column="y")
    assert len(cleaned_x) == 3
    assert rep_x["removed_row_count"] == 1

    cleaned_y, rep_y = drop_missing_target_rows(df, "y")
    assert len(cleaned_y) == 3
    assert rep_y["removed_row_count"] == 1
