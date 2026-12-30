"""Tests for target variable selection, validation, and missing-target policies."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.target_validation import validate_target_column


def test_target_validation_classification_and_missing_target_policy() -> None:
    df = pd.DataFrame(
        {
            "x": list(range(15)),
            "y": ["no"] * 10 + ["yes"] * 4 + [None],
        }
    )

    # Default policy 'error' refuses silent imputation of missing targets.
    res_err = validate_target_column(
        df, "y", "binary_classification", missing_target_policy="error"
    )
    assert res_err["valid"] is False
    assert any(e["code"] == "MISSING_TARGET_VALUES" for e in res_err["errors"])

    # Explicit 'drop_rows' policy passes and reports exact excluded row index.
    res_drop = validate_target_column(
        df, "y", "binary_classification", missing_target_policy="drop_rows"
    )
    assert res_drop["valid"] is True
    assert res_drop["eligible_row_count"] == 14
    assert res_drop["excluded_rows"] == [{"row_position": 14, "reason": "missing_target"}]
    assert res_drop["summary"]["classification"]["num_classes"] == 2

    # Selecting multiclass on a 2-class target fails cleanly.
    res_mc = validate_target_column(
        df, "y", "multiclass_classification", missing_target_policy="drop_rows"
    )
    assert res_mc["valid"] is False
    assert any(e["code"] == "MULTICLASS_REQUIRES_THREE_PLUS_CLASSES" for e in res_mc["errors"])


def test_target_validation_regression_checks_numeric_and_finite() -> None:
    df = pd.DataFrame(
        {
            "x": list(range(12)),
            "y_ok": [float(i) * 1.5 for i in range(12)],
            "y_inf": [1.0] * 11 + [float("inf")],
            "y_str": ["a", "b"] * 6,
            "y_const": [5.0] * 12,
        }
    )

    assert validate_target_column(df, "y_ok", "regression")["valid"] is True
    assert validate_target_column(df, "y_inf", "regression")["valid"] is False
    assert validate_target_column(df, "y_str", "regression")["valid"] is False
    assert validate_target_column(df, "y_const", "regression")["valid"] is False

    # With drop_rows, non-finite target row is explicitly reported and excluded.
    res_inf_drop = validate_target_column(
        df, "y_inf", "regression", missing_target_policy="drop_rows"
    )
    # Remaining 11 values are constant 1.0 -> caught as CONSTANT_TARGET!
    assert any(e["code"] == "CONSTANT_TARGET" for e in res_inf_drop["errors"])
    assert res_inf_drop["excluded_rows"] == [{"row_position": 11, "reason": "non_finite_target"}]

    # Tiny dataset rejected cleanly.
    tiny = pd.DataFrame({"x": [1, 2], "y": [1.0, 2.0]})
    res_tiny = validate_target_column(tiny, "y", "regression")
    assert res_tiny["valid"] is False
    assert any(e["code"] == "INSUFFICIENT_OBSERVATIONS" for e in res_tiny["errors"])
    assert np.isfinite(1.0)
