"""Secure, schema-driven prediction input validation (Step 4 / AML-130).

Policies:
- Never silently imputes missing values outside the fitted preprocessing pipeline.
- Never silently coerces invalid numbers, NaN, Infinity, or unparseable datetimes.
- Unknown/extra columns follow an explicit policy:
  * `reject_unknown` (default for single predictions): returns field-level validation errors.
  * `ignore_extra` (supported for batch tables): records ignored columns explicitly without passing
    them to the fitted pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd

from app.inference.exceptions import InferenceValidationError
from app.inference.input_schema import FeatureFieldSpec, PredictionInputSchema

MAX_STRING_VALUE_LEN = 2000
MAX_FEATURE_COUNT = 500
VALID_EXTRA_COLUMN_POLICIES = frozenset({"reject_unknown", "ignore_extra"})


@dataclass
class ValidatedRecordResult:
    """Validation outcome for a single prediction observation."""

    valid: bool
    cleaned_values: dict[str, Any] = field(default_factory=dict)
    field_errors: list[dict[str, str]] = field(default_factory=list)
    ignored_extra_fields: list[str] = field(default_factory=list)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
            return True
    except (TypeError, ValueError):
        pass
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _validate_field_value(
    spec: FeatureFieldSpec, raw_value: Any
) -> tuple[bool, Any, dict[str, str] | None]:
    name = spec.name

    # Reject nested complex objects outright
    if isinstance(raw_value, (dict, list, tuple, set)):
        return (
            False,
            None,
            {
                "field": name,
                "code": "INVALID_TYPE",
                "message": f"Feature '{name}' must be a scalar value, not a container.",
            },
        )

    # Reject NUL bytes in strings
    if isinstance(raw_value, str) and "\x00" in raw_value:
        return (
            False,
            None,
            {
                "field": name,
                "code": "INVALID_CHARACTERS",
                "message": f"Feature '{name}' contains prohibited NUL byte characters.",
            },
        )

    # Explicit non-finite numerical check (before missing check so NaN/Inf strings & floats are caught)
    if isinstance(raw_value, (float, np.floating)) and not math.isfinite(float(raw_value)):
        if math.isinf(float(raw_value)):
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "NON_FINITE_NUMBER",
                    "message": f"Feature '{name}' must be a finite number (Infinity is not allowed).",
                },
            )
    if isinstance(raw_value, str) and raw_value.strip().lower() in {
        "nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }:
        return (
            False,
            None,
            {
                "field": name,
                "code": "NON_FINITE_NUMBER",
                "message": f"Feature '{name}' cannot contain non-finite literal '{raw_value}'.",
            },
        )

    if _is_missing(raw_value):
        if not spec.nullable:
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "NULL_NOT_ALLOWED",
                    "message": f"Feature '{name}' does not accept missing values for this model.",
                },
            )
        # Preserve missing value for the fitted pipeline's own imputer (never invent defaults).
        return True, np.nan if spec.data_type == "numerical" else None, None

    if spec.data_type == "numerical":
        if isinstance(raw_value, bool):
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "INVALID_NUMERICAL",
                    "message": f"Feature '{name}' expects a numerical value, not boolean.",
                },
            )
        try:
            num = float(raw_value)
        except (TypeError, ValueError):
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "INVALID_NUMERICAL",
                    "message": f"Feature '{name}' expects a valid finite number.",
                },
            )
        if not math.isfinite(num):
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "NON_FINITE_NUMBER",
                    "message": f"Feature '{name}' must be a finite number.",
                },
            )
        return True, num, None

    if spec.data_type == "boolean":
        if isinstance(raw_value, bool):
            return True, raw_value, None
        if isinstance(raw_value, (int, np.integer)) and int(raw_value) in (0, 1):
            return True, bool(raw_value), None
        if isinstance(raw_value, str):
            low = raw_value.strip().lower()
            if low in {"true", "1", "yes"}:
                return True, True, None
            if low in {"false", "0", "no"}:
                return True, False, None
        return (
            False,
            None,
            {
                "field": name,
                "code": "INVALID_BOOLEAN",
                "message": f"Feature '{name}' expects a boolean value (true/false).",
            },
        )

    if spec.data_type == "datetime":
        text = str(raw_value).strip()
        if len(text) > MAX_STRING_VALUE_LEN:
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "STRING_TOO_LONG",
                    "message": f"Feature '{name}' exceeds max length ({MAX_STRING_VALUE_LEN}).",
                },
            )
        try:
            parsed = pd.to_datetime(text, errors="raise")
        except (TypeError, ValueError):
            return (
                False,
                None,
                {
                    "field": name,
                    "code": "INVALID_DATETIME",
                    "message": f"Feature '{name}' must be a valid ISO-8601 date/datetime string.",
                },
            )
        return True, parsed.isoformat(), None

    # Categorical / text / unknown scalar
    text_val = str(raw_value)
    if len(text_val) > MAX_STRING_VALUE_LEN:
        return (
            False,
            None,
            {
                "field": name,
                "code": "STRING_TOO_LONG",
                "message": (
                    f"Feature '{name}' length ({len(text_val)}) exceeds max "
                    f"({MAX_STRING_VALUE_LEN} characters)."
                ),
            },
        )
    if (
        spec.data_type == "categorical"
        and spec.unknown_category_behavior == "error"
        and spec.allowed_categories
        and text_val not in spec.allowed_categories
    ):
        return (
            False,
            None,
            {
                "field": name,
                "code": "UNSUPPORTED_CATEGORY",
                "message": (
                    f"Feature '{name}' value '{text_val}' is not among supported categories "
                    "for this fitted encoder."
                ),
            },
        )
    return True, text_val, None


def validate_single_record(
    raw_features: Any,
    schema: PredictionInputSchema,
    *,
    extra_columns_policy: str = "reject_unknown",
    raise_on_error: bool = True,
) -> ValidatedRecordResult:
    """Validate one dictionary of raw feature values against the model's input schema."""
    if extra_columns_policy not in VALID_EXTRA_COLUMN_POLICIES:
        raise InferenceValidationError(
            f"Unsupported extra_columns_policy '{extra_columns_policy}'."
        )
    if not isinstance(raw_features, dict):
        err = [
            {
                "field": "features",
                "code": "INVALID_PAYLOAD",
                "message": "Prediction features must be a JSON object mapping feature names to values.",
            }
        ]
        if raise_on_error:
            raise InferenceValidationError(
                "Prediction features must be a JSON object.", field_errors=err
            )
        return ValidatedRecordResult(valid=False, field_errors=err)

    if len(raw_features) > MAX_FEATURE_COUNT:
        err = [
            {
                "field": "features",
                "code": "TOO_MANY_FEATURES",
                "message": f"Input contains {len(raw_features)} fields, exceeding max {MAX_FEATURE_COUNT}.",
            }
        ]
        if raise_on_error:
            raise InferenceValidationError("Too many input features provided.", field_errors=err)
        return ValidatedRecordResult(valid=False, field_errors=err)

    expected_names = set(schema.feature_names)
    provided_names = {str(k) for k in raw_features}
    extra_fields = sorted(provided_names - expected_names)
    field_errors: list[dict[str, str]] = []
    ignored_extra: list[str] = []

    if extra_fields:
        if extra_columns_policy == "reject_unknown":
            for col in extra_fields:
                field_errors.append(
                    {
                        "field": col,
                        "code": "UNKNOWN_FEATURE",
                        "message": f"Unexpected feature '{col}' is not in this model's input schema.",
                    }
                )
        else:
            ignored_extra = extra_fields

    cleaned: dict[str, Any] = {}
    for spec in schema.original_input_features:
        if spec.name not in raw_features:
            if spec.required:
                field_errors.append(
                    {
                        "field": spec.name,
                        "code": "MISSING_REQUIRED_FIELD",
                        "message": f"Required input feature '{spec.name}' is missing.",
                    }
                )
            else:
                cleaned[spec.name] = np.nan if spec.data_type == "numerical" else None
            continue

        ok, val, err = _validate_field_value(spec, raw_features[spec.name])
        if not ok and err is not None:
            field_errors.append(err)
        else:
            cleaned[spec.name] = val

    valid = len(field_errors) == 0
    if not valid and raise_on_error:
        raise InferenceValidationError(
            f"Prediction input validation failed with {len(field_errors)} field error(s).",
            field_errors=field_errors,
        )
    return ValidatedRecordResult(
        valid=valid,
        cleaned_values=cleaned if valid else {},
        field_errors=field_errors,
        ignored_extra_fields=ignored_extra,
    )


def build_single_row_dataframe(
    cleaned_values: dict[str, Any], schema: PredictionInputSchema
) -> pd.DataFrame:
    """Build a strictly ordered 1-row DataFrame matching schema.feature_names."""
    ordered = {col: [cleaned_values.get(col)] for col in schema.feature_names}
    return pd.DataFrame(ordered, columns=schema.feature_names)


def validate_batch_dataframe(
    df: pd.DataFrame,
    schema: PredictionInputSchema,
    *,
    column_mapping: dict[str, str] | None = None,
    extra_columns_policy: str = "ignore_extra",
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    """Validate batch DataFrame columns and every row, preserving exact row indices.

    Returns `(aligned_valid_df, row_errors, ignored_extra_columns)`:
    - `aligned_valid_df` has index equal to the original integer row positions of valid rows.
    - `row_errors` lists `{"row_index": int, "errors": list[dict[str, str]]}` for invalid rows.
    """
    if extra_columns_policy not in VALID_EXTRA_COLUMN_POLICIES:
        raise InferenceValidationError(
            f"Unsupported extra_columns_policy '{extra_columns_policy}'."
        )

    work = df.copy()
    if column_mapping:
        # Map {source_col: target_feature_name} strictly without ambiguous collisions
        missing_sources = [src for src in column_mapping if src not in work.columns]
        if missing_sources:
            raise InferenceValidationError(
                f"Mapped source column(s) not found in uploaded file: {', '.join(missing_sources)}."
            )
        targets = list(column_mapping.values())
        if len(targets) != len(set(targets)):
            raise InferenceValidationError(
                "Ambiguous column mapping: multiple source columns map to the same feature."
            )
        work = work.rename(columns=column_mapping)

    expected = schema.feature_names
    missing_cols = [c for c in expected if c not in work.columns]
    if missing_cols:
        raise InferenceValidationError(
            f"Uploaded dataset is missing required model input column(s): {', '.join(missing_cols)}.",
            field_errors=[
                {
                    "field": c,
                    "code": "MISSING_REQUIRED_COLUMN",
                    "message": f"Required column '{c}' is absent from uploaded file.",
                }
                for c in missing_cols
            ],
        )

    extra_cols = sorted(set(str(c) for c in work.columns) - set(expected))
    if extra_cols and extra_columns_policy == "reject_unknown":
        raise InferenceValidationError(
            f"Uploaded dataset contains unexpected column(s): {', '.join(extra_cols)}.",
            field_errors=[
                {
                    "field": c,
                    "code": "UNKNOWN_COLUMN",
                    "message": f"Unexpected column '{c}' is not in model input schema.",
                }
                for c in extra_cols
            ],
        )

    valid_records: list[dict[str, Any]] = []
    valid_indices: list[int] = []
    row_errors: list[dict[str, Any]] = []

    sub = work[expected]
    for row_idx, raw_dict in enumerate(sub.to_dict(orient="records")):
        res = validate_single_record(
            raw_dict,
            schema,
            extra_columns_policy="ignore_extra",
            raise_on_error=False,
        )
        if res.valid:
            valid_records.append(res.cleaned_values)
            valid_indices.append(row_idx)
        else:
            row_errors.append({"row_index": row_idx, "errors": res.field_errors})

    if valid_records:
        valid_df = pd.DataFrame(valid_records, index=valid_indices, columns=expected)
    else:
        valid_df = pd.DataFrame(columns=expected)
    return valid_df, row_errors, extra_cols
