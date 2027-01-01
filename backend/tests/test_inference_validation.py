"""Tests for secure schema-driven prediction input validation (Step 4)."""

from __future__ import annotations

import pandas as pd
import pytest

from app.inference.exceptions import InferenceValidationError
from app.inference.input_schema import FeatureFieldSpec, PredictionInputSchema
from app.inference.input_validation import (
    MAX_STRING_VALUE_LEN,
    validate_batch_dataframe,
    validate_single_record,
)


def _sample_schema() -> PredictionInputSchema:
    return PredictionInputSchema(
        model_version_id="mv-val-1",
        artifact_id="art-1",
        problem_type="binary_classification",
        target_column="y",
        original_input_features=[
            FeatureFieldSpec(name="age", position=0, data_type="numerical", nullable=True),
            FeatureFieldSpec(
                name="plan",
                position=1,
                data_type="categorical",
                nullable=True,
                allowed_categories=["basic", "pro"],
                unknown_category_behavior="ignore",
            ),
            FeatureFieldSpec(name="active", position=2, data_type="boolean", nullable=False),
            FeatureFieldSpec(name="signup_date", position=3, data_type="datetime", nullable=True),
        ],
        generated_preprocessing_features=[],
        transformed_estimator_features=["num__age", "cat__plan_basic", "cat__plan_pro"],
    )


def test_single_record_validation_checks_types_nan_inf_extra_fields_and_nullability() -> None:
    schema = _sample_schema()

    # Valid record including unseen category (allowed when handle_unknown='ignore') & null numerical
    res = validate_single_record(
        {"age": None, "plan": "enterprise", "active": True, "signup_date": "2026-05-01"},
        schema,
    )
    assert res.valid is True
    assert pd.isna(res.cleaned_values["age"])
    assert res.cleaned_values["plan"] == "enterprise"

    # Unknown extra column rejected under reject_unknown
    with pytest.raises(InferenceValidationError) as exc_info:
        validate_single_record(
            {"age": 25, "plan": "basic", "active": True, "signup_date": None, "rogue": 1},
            schema,
            extra_columns_policy="reject_unknown",
        )
    assert any(e["code"] == "UNKNOWN_FEATURE" for e in exc_info.value.field_errors)

    # Rejects boolean for numerical, Infinity, non-nullable null, invalid date, oversized string
    bad = validate_single_record(
        {
            "age": float("inf"),
            "plan": "x" * (MAX_STRING_VALUE_LEN + 5),
            "active": None,
            "signup_date": "not-a-date",
        },
        schema,
        raise_on_error=False,
    )
    assert bad.valid is False
    codes = {e["code"] for e in bad.field_errors}
    assert {"NON_FINITE_NUMBER", "STRING_TOO_LONG", "NULL_NOT_ALLOWED", "INVALID_DATETIME"} <= codes


def test_batch_dataframe_validation_preserves_row_indices_and_supports_mapping() -> None:
    schema = _sample_schema()
    df = pd.DataFrame(
        {
            "user_age": [30, "bad_num", 45],
            "plan": ["basic", "pro", "basic"],
            "active": [True, True, False],
            "signup_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "ignored_id": [101, 102, 103],
        }
    )

    valid_df, row_errors, ignored = validate_batch_dataframe(
        df,
        schema,
        column_mapping={"user_age": "age"},
        extra_columns_policy="ignore_extra",
    )
    assert list(valid_df.index) == [0, 2]
    assert len(row_errors) == 1
    assert row_errors[0]["row_index"] == 1
    assert ignored == ["ignored_id"]
