"""Tests for numerical transformations and strict mathematical domain validation."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.preprocessing.common import PreprocessingDomainError
from app.ml_engine.preprocessing.transformations import NumericalTransformTransformer


def test_log_log1p_sqrt_boxcox_yeojohnson_and_clip() -> None:
    pos_df = pd.DataFrame({"x": [1.0, 4.0, 9.0, 16.0, 100.0]})
    zero_df = pd.DataFrame({"x": [0.0, 1.0, 4.0, 9.0]})
    neg_df = pd.DataFrame({"x": [-5.0, 0.0, 5.0, 20.0]})

    # Log on strictly positive
    log_out = NumericalTransformTransformer("log_transform", ["x"]).fit_transform(pos_df)
    assert np.allclose(log_out["x"].to_numpy(), np.log(pos_df["x"].to_numpy()))

    # Log1p and sqrt on non-negative
    log1p_out = NumericalTransformTransformer("log1p_transform", ["x"]).fit_transform(zero_df)
    assert np.allclose(log1p_out["x"].to_numpy(), np.log1p(zero_df["x"].to_numpy()))

    sqrt_out = NumericalTransformTransformer("sqrt_transform", ["x"]).fit_transform(zero_df)
    assert np.allclose(sqrt_out["x"].to_numpy(), [0.0, 1.0, 2.0, 3.0])

    # Box-Cox on strictly positive reduces right skew on skewed data
    bc = NumericalTransformTransformer("box_cox", ["x"]).fit(pos_df)
    bc_out = bc.transform(pos_df)
    assert np.all(np.isfinite(bc_out["x"].to_numpy()))
    summary = bc.summarize_distribution_change(pos_df, bc_out)
    assert summary[0]["before"]["skewness"] > summary[0]["after"]["skewness"]

    # Yeo-Johnson handles negative, zero, and positive cleanly
    yj = NumericalTransformTransformer("yeo_johnson", ["x"]).fit(neg_df)
    yj_out = yj.transform(neg_df)
    assert np.all(np.isfinite(yj_out["x"].to_numpy()))

    # Explicit shift makes log_transform work reproducibly on non-positive values
    shifted_log = NumericalTransformTransformer("log_transform", ["x"], shift=10.0).fit_transform(
        neg_df
    )
    assert np.allclose(shifted_log["x"].to_numpy(), np.log(neg_df["x"].to_numpy() + 10.0))

    # Configurable clipping
    clipped = NumericalTransformTransformer(
        "clip_values", ["x"], lower=0.0, upper=10.0
    ).fit_transform(neg_df)
    assert clipped["x"].tolist() == [0.0, 0.0, 5.0, 10.0]


def test_domain_violations_raise_clear_errors_instead_of_silent_shift_or_nan() -> None:
    non_pos = pd.DataFrame({"x": [0.0, 2.0, 4.0]})
    neg = pd.DataFrame({"x": [-1.0, 2.0, 4.0]})

    with pytest.raises(PreprocessingDomainError):
        NumericalTransformTransformer("log_transform", ["x"]).fit(non_pos)
    with pytest.raises(PreprocessingDomainError):
        NumericalTransformTransformer("box_cox", ["x"]).fit(non_pos)
    with pytest.raises(PreprocessingDomainError):
        NumericalTransformTransformer("sqrt_transform", ["x"]).fit(neg)
    with pytest.raises(PreprocessingDomainError):
        NumericalTransformTransformer("log1p_transform", ["x"]).fit(neg)
