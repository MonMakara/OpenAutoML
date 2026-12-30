"""Unit tests for shared EDA architecture helpers and deterministic sampling."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.eda.common import (
    EDAColumnNotFoundError,
    EDAParameterError,
    deterministic_sample_df,
    ensure_columns_exist,
    extract_finite_numeric,
    round_or_none,
)


def test_round_or_none_handles_finite_non_finite_and_missing():
    assert round_or_none(3.1415926, 4) == 3.1416
    assert round_or_none(float("nan")) is None
    assert round_or_none(float("inf")) is None
    assert round_or_none(float("-inf")) is None
    assert round_or_none(None) is None


def test_ensure_columns_exist_validates_and_raises_on_missing():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert ensure_columns_exist(df, ["a", "b"]) == ["a", "b"]
    with pytest.raises(EDAColumnNotFoundError, match="ghost"):
        ensure_columns_exist(df, ["a", "ghost"])


def test_extract_finite_numeric_counts_missing_and_non_finite():
    s = pd.Series([1.0, np.nan, np.inf, -np.inf, 5.0])
    finite, missing, non_finite = extract_finite_numeric(s)
    assert list(finite) == [1.0, 5.0]
    assert missing == 1
    assert non_finite == 2


def test_deterministic_sample_df_is_reproducible_and_discloses_sampling():
    df = pd.DataFrame({"x": list(range(50))})

    exact_df, exact_meta = deterministic_sample_df(df, max_rows=100)
    assert exact_meta.sampled is False
    assert exact_meta.original_count == 50
    assert exact_meta.analyzed_count == 50
    assert len(exact_df) == 50

    s1, meta1 = deterministic_sample_df(df, max_rows=10, seed=42)
    s2, meta2 = deterministic_sample_df(df, max_rows=10, seed=42)
    assert meta1.sampled is True
    assert meta1.original_count == 50
    assert meta1.analyzed_count == 10
    assert meta1.seed == 42
    assert list(s1["x"]) == list(s2["x"])
    assert meta1 == meta2

    with pytest.raises(EDAParameterError):
        deterministic_sample_df(df, max_rows=0)
