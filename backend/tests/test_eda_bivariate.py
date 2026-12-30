"""Unit tests for bivariate exploratory relationship analysis."""

import json

import pandas as pd
import pytest

from app.ml_engine.eda.bivariate import compute_bivariate_analysis
from app.ml_engine.eda.common import EDACompatibilityError


def test_bivariate_numerical_vs_numerical_correlations_and_sampling():
    n = 120
    df = pd.DataFrame(
        {
            "x": [float(i) for i in range(n)],
            "y": [float(i * 2 + 5) for i in range(n)],
            "const": [3.0] * n,
        }
    )

    res = compute_bivariate_analysis(df, "x", "y", max_points=25)
    assert json.dumps(res, allow_nan=False)
    assert res["relationship_type"] == "numerical_vs_numerical"
    assert res["valid_count"] == n
    assert res["pearson_correlation"] == 1.0
    assert res["spearman_correlation"] == 1.0
    assert len(res["points"]) == 25
    assert res["sampling"]["sampled"] is True
    assert res["sampling"]["original_count"] == n
    assert "causation" in res["note"].lower()

    const_res = compute_bivariate_analysis(df, "x", "const")
    assert const_res["pearson_correlation"] is None
    assert "constant" in const_res["undefined_reasons"]["pearson"].lower()


def test_bivariate_numerical_vs_categorical_and_categorical_vs_categorical():
    df = pd.DataFrame(
        {
            "dept": ["Eng", "Eng", "Sales", "Sales", "HR", None],
            "salary": [100.0, 120.0, 80.0, 90.0, 70.0, 50.0],
            "remote": [True, False, True, True, False, True],
        }
    )

    num_cat = compute_bivariate_analysis(df, "dept", "salary", max_groups=2)
    assert json.dumps(num_cat, allow_nan=False)
    assert num_cat["relationship_type"] == "numerical_vs_categorical"
    assert num_cat["valid_count"] == 5
    assert num_cat["total_groups"] == 3
    assert num_cat["omitted_groups"] == 1
    assert len(num_cat["groups"]) == 2

    cat_cat = compute_bivariate_analysis(df, "dept", "remote")
    assert json.dumps(cat_cat, allow_nan=False)
    assert cat_cat["relationship_type"] == "categorical_vs_categorical"
    assert cat_cat["valid_count"] == 5
    assert cat_cat["row_totals"]["Eng"] == 2


def test_bivariate_datetime_vs_numerical_and_validation_errors():
    df = pd.DataFrame(
        {
            "d1": ["2026-01-01", "2026-01-01", "2026-02-01"],
            "d2": ["2026-01-02", "2026-01-03", "2026-02-02"],
            "sales": [10.0, 20.0, 30.0],
        }
    )

    dt_num = compute_bivariate_analysis(
        df, "d1", "sales", aggregation="mean", time_interval="month"
    )
    assert json.dumps(dt_num, allow_nan=False)
    assert dt_num["relationship_type"] == "datetime_vs_numerical"
    assert dt_num["points"] == [
        {"period": "2026-01", "value": 15.0, "count": 2},
        {"period": "2026-02", "value": 30.0, "count": 1},
    ]

    with pytest.raises(EDACompatibilityError):
        compute_bivariate_analysis(df, "sales", "sales")

    with pytest.raises(EDACompatibilityError):
        compute_bivariate_analysis(df, "d1", "d2")
