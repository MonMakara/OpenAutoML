"""Tests for datetime, numerical, and categorical feature engineering operations."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.preprocessing.common import PreprocessingConfigError
from app.ml_engine.preprocessing.feature_engineering import FeatureEngineeringTransformer


def test_datetime_binning_interactions_ratios_polynomial_and_category_grouping() -> None:
    train = pd.DataFrame(
        {
            "dt": ["2025-01-04", "2025-06-15", "2025-10-01", "2025-12-25", "2025-03-10"],
            "a": [2.0, 4.0, 6.0, 8.0, 10.0],
            "b": [1.0, 0.0, 2.0, 4.0, 5.0],
            "cat": ["NY", "NY", "NY", "CA", "rare_city"],
        }
    )

    # Datetime extraction
    dt_fe = FeatureEngineeringTransformer(
        "extract_datetime_features",
        columns=["dt"],
        params={"parts": ["year", "month", "quarter", "is_weekend"], "drop_original": True},
    ).fit(train)
    dt_out = dt_fe.transform(train)
    assert "dt" not in dt_out.columns
    assert dt_out["dt__year"].tolist() == [2025] * 5
    assert dt_out["dt__is_weekend"].iloc[0] == True  # 2025-01-04 is Saturday  # noqa: E712

    # Numerical quantile binning (learned on train)
    bin_fe = FeatureEngineeringTransformer(
        "numeric_binning", columns=["a"], params={"n_bins": 3, "strategy": "quantile"}
    ).fit(train)
    bin_out = bin_fe.transform(train)
    assert "a__bin" in bin_out.columns
    assert np.all(np.isfinite(bin_out["a__bin"].to_numpy()))

    # Interactions & safe ratios (zero denominator handled cleanly without inf)
    inter = FeatureEngineeringTransformer(
        "numeric_interactions",
        params={"pairs": [{"left": "a", "right": "b", "op": "multiply"}]},
    ).fit_transform(train)
    assert inter["a__multiply__b"].tolist() == [2.0, 0.0, 12.0, 32.0, 50.0]

    ratio = FeatureEngineeringTransformer(
        "numeric_ratios",
        params={"ratios": [{"numerator": "a", "denominator": "b", "zero_fill": 0.0}]},
    ).fit_transform(train)
    assert ratio["a__div__b"].tolist() == [2.0, 0.0, 3.0, 2.0, 2.0]

    # Polynomial degree 2
    poly = FeatureEngineeringTransformer(
        "polynomial_features", columns=["a", "b"], params={"degree": 2}
    ).fit(train)
    poly_out = poly.transform(train)
    assert "poly__a_pow2" in poly_out.columns
    assert "poly__a__x__b" in poly_out.columns
    assert poly_out["poly__a_pow2"].iloc[0] == 4.0

    # Rare category grouping (learned from train: NY=60%, CA=20%, rare_city=20%; threshold 25% -> only NY kept)
    rare = FeatureEngineeringTransformer(
        "rare_category_group",
        columns=["cat"],
        params={"min_frequency_pct": 25.0, "other_label": "Other"},
    ).fit(train)
    test = pd.DataFrame({"cat": ["NY", "Unseen", None]})
    rare_out = rare.transform(test)
    assert rare_out["cat"].iloc[0] == "NY"
    assert rare_out["cat"].iloc[1] == "Other"
    assert pd.isna(rare_out["cat"].iloc[2])


def test_feature_engineering_enforces_polynomial_bounds() -> None:
    df = pd.DataFrame({f"c{i}": [1.0, 2.0, 3.0] for i in range(6)})
    with pytest.raises(PreprocessingConfigError):
        FeatureEngineeringTransformer(
            "polynomial_features", columns=[f"c{i}" for i in range(6)], params={"degree": 2}
        ).fit(df)
    with pytest.raises(PreprocessingConfigError):
        FeatureEngineeringTransformer(
            "polynomial_features", columns=["c0", "c1"], params={"degree": 5}
        ).fit(df)
