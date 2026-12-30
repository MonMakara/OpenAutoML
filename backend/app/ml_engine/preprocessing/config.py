"""Declarative, validated, JSON-serializable preprocessing configuration models & validator."""

from dataclasses import dataclass
import math
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.preprocessing.common import (
    LEARNED_OPERATIONS,
    MAX_BINNING_BINS,
    MAX_INTERACTION_PAIRS,
    MAX_ONEHOT_CARDINALITY,
    MAX_POLY_COLUMNS,
    MAX_POLY_DEGREE,
    MAX_PREPROCESSING_STEPS,
    MIN_BINNING_BINS,
    PREPROCESSING_SCHEMA_VERSION,
    ROW_LEVEL_OPERATIONS,
    STEP_STAGE_ORDER,
)

StepCategory = Literal[
    "column_management",
    "duplicates",
    "missing_values",
    "outliers",
    "feature_engineering",
    "transformations",
    "encoding",
    "scaling",
]


@dataclass(frozen=True)
class OperationSpec:
    """Metadata describing an allowlisted preprocessing operation."""

    operation: str
    category: str
    label: str
    description: str
    requires_columns: bool = True
    allowed_column_types: tuple[str, ...] = ()  # empty = any type
    target_only: bool = False
    is_row_level: bool = False
    is_learned: bool = False
    inference_compatible: bool = True


OPERATION_CATALOG: dict[str, OperationSpec] = {
    # Stage 10: Column management
    "include_columns": OperationSpec(
        "include_columns",
        "column_management",
        "Include Columns",
        "Keep only the explicitly listed feature columns (protected target is preserved).",
    ),
    "exclude_columns": OperationSpec(
        "exclude_columns",
        "column_management",
        "Exclude Columns",
        "Exclude selected columns from the derived feature set without altering original data.",
    ),
    "rename_columns": OperationSpec(
        "rename_columns",
        "column_management",
        "Rename Columns",
        "Rename feature columns using an explicit mapping while preventing collisions.",
        requires_columns=False,
    ),
    "convert_type": OperationSpec(
        "convert_type",
        "column_management",
        "Convert Column Type",
        "Convert selected columns to numerical, categorical, boolean, datetime, or text.",
    ),
    # Stage 20: Duplicates (row-level, training/dataset preparation only)
    "preserve_duplicates": OperationSpec(
        "preserve_duplicates",
        "duplicates",
        "Preserve Duplicates",
        "Explicitly keep duplicate rows untouched.",
        requires_columns=False,
        inference_compatible=True,
    ),
    "drop_duplicates": OperationSpec(
        "drop_duplicates",
        "duplicates",
        "Remove Duplicate Rows",
        "Remove duplicate rows across all or selected subset columns (keep first, last, or none).",
        requires_columns=False,
        is_row_level=True,
        inference_compatible=False,
    ),
    # Stage 30: Missing value handling
    "preserve_missing": OperationSpec(
        "preserve_missing",
        "missing_values",
        "Preserve Missing Values",
        "Keep missing values untouched for selected columns.",
    ),
    "impute_mean": OperationSpec(
        "impute_mean",
        "missing_values",
        "Mean Imputation",
        "Impute missing numerical values with the training-set mean.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "impute_median": OperationSpec(
        "impute_median",
        "missing_values",
        "Median Imputation",
        "Impute missing numerical values with the training-set median.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "impute_most_frequent": OperationSpec(
        "impute_most_frequent",
        "missing_values",
        "Most Frequent Imputation",
        "Impute missing values with the training-set mode (numerical, categorical, or boolean).",
        is_learned=True,
    ),
    "impute_constant": OperationSpec(
        "impute_constant",
        "missing_values",
        "Constant Value Imputation",
        "Fill missing values with an explicit user-supplied constant value.",
    ),
    "add_missing_indicator": OperationSpec(
        "add_missing_indicator",
        "missing_values",
        "Add Missingness Indicator",
        "Create binary indicator columns marking where original values were missing.",
    ),
    "drop_missing_rows": OperationSpec(
        "drop_missing_rows",
        "missing_values",
        "Remove Rows with Missing Values",
        "Drop rows containing missing values in all or selected feature columns (training prep only).",
        requires_columns=False,
        is_row_level=True,
        inference_compatible=False,
    ),
    "drop_missing_target": OperationSpec(
        "drop_missing_target",
        "missing_values",
        "Remove Rows with Missing Target",
        "Drop rows where the protected target column is missing (training prep only).",
        requires_columns=False,
        target_only=True,
        is_row_level=True,
        inference_compatible=False,
    ),
    "drop_missing_columns": OperationSpec(
        "drop_missing_columns",
        "missing_values",
        "Drop High-Missing Columns",
        "Remove feature columns whose missing percentage exceeds a configured threshold.",
        requires_columns=False,
        is_learned=True,
    ),
    # Stage 40: Outlier treatment
    "preserve_outliers": OperationSpec(
        "preserve_outliers",
        "outliers",
        "Preserve Outliers",
        "Keep extreme numerical values untouched.",
        allowed_column_types=("numerical",),
    ),
    "iqr_clip": OperationSpec(
        "iqr_clip",
        "outliers",
        "IQR Winsorization / Clipping",
        "Clip numerical values to training-learned [Q1 - k*IQR, Q3 + k*IQR] fences.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "manual_clip": OperationSpec(
        "manual_clip",
        "outliers",
        "Configurable Numerical Clipping",
        "Clip numerical values to explicit lower and/or upper bounds.",
        allowed_column_types=("numerical",),
    ),
    "zscore_flag": OperationSpec(
        "zscore_flag",
        "outliers",
        "Z-Score Outlier Flag",
        "Add binary indicator columns flagging |z| > threshold using training mean/std.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "remove_outlier_rows": OperationSpec(
        "remove_outlier_rows",
        "outliers",
        "Remove Outlier Rows (Training Only)",
        "Remove rows exceeding IQR or Z-score bounds on training data only; never applied at inference.",
        allowed_column_types=("numerical",),
        is_row_level=True,
        is_learned=True,
        inference_compatible=False,
    ),
    # Stage 50: Feature engineering
    "extract_datetime_features": OperationSpec(
        "extract_datetime_features",
        "feature_engineering",
        "Extract Datetime Features",
        "Derive year, month, day, day_of_week, quarter, and is_weekend columns from dates.",
        allowed_column_types=("datetime",),
    ),
    "numeric_binning": OperationSpec(
        "numeric_binning",
        "feature_engineering",
        "Numerical Binning",
        "Discretize numerical columns into uniform or quantile bins.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "numeric_interactions": OperationSpec(
        "numeric_interactions",
        "feature_engineering",
        "Numerical Interactions",
        "Create explicit pairwise multiplication, sum, or difference features.",
        requires_columns=False,
        allowed_column_types=("numerical",),
    ),
    "numeric_ratios": OperationSpec(
        "numeric_ratios",
        "feature_engineering",
        "Safe Numerical Ratios",
        "Compute numerator / denominator ratios with explicit zero-division handling.",
        requires_columns=False,
        allowed_column_types=("numerical",),
    ),
    "polynomial_features": OperationSpec(
        "polynomial_features",
        "feature_engineering",
        "Polynomial Features",
        "Generate bounded polynomial / interaction terms (degree 2 or 3, max 5 columns).",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "category_group": OperationSpec(
        "category_group",
        "feature_engineering",
        "Explicit Category Grouping",
        "Map explicit sets of category values into named consolidated groups.",
        allowed_column_types=("categorical", "text", "boolean"),
    ),
    "rare_category_group": OperationSpec(
        "rare_category_group",
        "feature_engineering",
        "Rare Category Grouping",
        "Group infrequent categories below a learned training frequency threshold into 'Other'.",
        allowed_column_types=("categorical", "text"),
        is_learned=True,
    ),
    # Stage 60: Numerical transformations
    "log_transform": OperationSpec(
        "log_transform",
        "transformations",
        "Log Transformation (ln)",
        "Apply natural log to strictly positive numerical columns (with optional explicit shift).",
        allowed_column_types=("numerical",),
    ),
    "log1p_transform": OperationSpec(
        "log1p_transform",
        "transformations",
        "Log1p Transformation",
        "Apply ln(1 + x) to numerical columns >= 0 (with optional explicit shift).",
        allowed_column_types=("numerical",),
    ),
    "sqrt_transform": OperationSpec(
        "sqrt_transform",
        "transformations",
        "Square-Root Transformation",
        "Apply sqrt(x) to non-negative numerical columns (with optional explicit shift).",
        allowed_column_types=("numerical",),
    ),
    "yeo_johnson": OperationSpec(
        "yeo_johnson",
        "transformations",
        "Yeo-Johnson Power Transform",
        "Apply training-fitted Yeo-Johnson power transformation (handles negative/zero/positive).",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "box_cox": OperationSpec(
        "box_cox",
        "transformations",
        "Box-Cox Power Transform",
        "Apply training-fitted Box-Cox power transformation (strictly positive values required).",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "clip_values": OperationSpec(
        "clip_values",
        "transformations",
        "Configurable Value Clipping",
        "Clip numerical feature values to explicit lower and/or upper bounds.",
        allowed_column_types=("numerical",),
    ),
    # Stage 70: Categorical encoding
    "one_hot_encode": OperationSpec(
        "one_hot_encode",
        "encoding",
        "One-Hot Encoding",
        "Expand categorical columns into deterministic binary indicator columns with unknown-category safety.",
        allowed_column_types=("categorical", "boolean", "text"),
        is_learned=True,
    ),
    "ordinal_encode": OperationSpec(
        "ordinal_encode",
        "encoding",
        "Ordinal Encoding",
        "Encode ordered categorical columns to integers using explicit or alphabetical order.",
        allowed_column_types=("categorical", "boolean", "text"),
        is_learned=True,
    ),
    # Stage 80: Numerical scaling
    "no_scaling": OperationSpec(
        "no_scaling",
        "scaling",
        "No Scaling",
        "Explicitly leave numerical columns in their current scale.",
        allowed_column_types=("numerical",),
    ),
    "standard_scale": OperationSpec(
        "standard_scale",
        "scaling",
        "StandardScaler (z-score)",
        "Center to training mean 0 and unit training variance.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "minmax_scale": OperationSpec(
        "minmax_scale",
        "scaling",
        "MinMaxScaler",
        "Rescale numerical features to a configurable [min, max] range using training bounds.",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "robust_scale": OperationSpec(
        "robust_scale",
        "scaling",
        "RobustScaler",
        "Scale using training median and IQR (less sensitive to extreme outliers).",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
    "maxabs_scale": OperationSpec(
        "maxabs_scale",
        "scaling",
        "MaxAbsScaler",
        "Scale each feature by its maximum absolute training value into [-1, 1].",
        allowed_column_types=("numerical",),
        is_learned=True,
    ),
}


def _check_safe_json_value(value: Any, depth: int = 0) -> None:
    """Reject deeply nested, non-finite, or non-JSON-primitive parameter payloads."""
    if depth > 6:
        raise ValueError("Parameter nesting depth exceeds allowed maximum (6).")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float values (NaN/Infinity) are not allowed.")
        return
    if isinstance(value, list):
        if len(value) > 200:
            raise ValueError("Parameter list exceeds maximum allowed length (200).")
        for item in value:
            _check_safe_json_value(item, depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 100:
            raise ValueError("Parameter dict exceeds maximum allowed keys (100).")
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("Parameter dict keys must be strings.")
            _check_safe_json_value(v, depth + 1)
        return
    raise ValueError(f"Unsupported parameter value type: {type(value).__name__}.")


class PreprocessingStepConfig(BaseModel):
    """Single validated, declarative transformation step (no executable code)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=64)
    category: StepCategory
    operation: str = Field(..., min_length=1, max_length=64)
    columns: list[str] = Field(default_factory=list, max_length=200)
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    name: str | None = Field(default=None, max_length=120)

    @field_validator("params")
    @classmethod
    def validate_params_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_safe_json_value(value)
        return value

    @model_validator(mode="after")
    def validate_operation_and_category(self) -> "PreprocessingStepConfig":
        spec = OPERATION_CATALOG.get(self.operation)
        if spec is None:
            raise ValueError(
                f"Unsupported preprocessing operation '{self.operation}'. "
                "Only allowlisted operations are permitted."
            )
        if spec.category != self.category:
            raise ValueError(
                f"Operation '{self.operation}' belongs to category '{spec.category}', "
                f"not '{self.category}'."
            )
        return self


class PreprocessingConfig(BaseModel):
    """Declarative, versioned preprocessing configuration bound to a dataset."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=PREPROCESSING_SCHEMA_VERSION, max_length=16)
    name: str = Field(default="Untitled Preprocessing Configuration", min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    dataset_id: str | None = Field(default=None, max_length=64)
    dataset_checksum: str | None = Field(default=None, max_length=128)
    version: int = Field(default=1, ge=1)
    selected_features: list[str] = Field(default_factory=list, max_length=500)
    excluded_features: list[str] = Field(default_factory=list, max_length=500)
    target_column: str | None = Field(default=None, min_length=1, max_length=256)
    steps: list[PreprocessingStepConfig] = Field(
        default_factory=list, max_length=MAX_PREPROCESSING_STEPS
    )
    created_at: str | None = None
    updated_at: str | None = None

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(cls, value: str) -> str:
        if value != PREPROCESSING_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported preprocessing schema_version '{value}'. "
                f"Expected '{PREPROCESSING_SCHEMA_VERSION}'."
            )
        return value

    @model_validator(mode="after")
    def validate_unique_step_ids(self) -> "PreprocessingConfig":
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"Duplicate preprocessing step id '{step.id}'.")
            seen.add(step.id)
        return self


def _validate_step_params(
    step: PreprocessingStepConfig,
    errors: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> None:
    """Validate operation-specific parameter ranges and types."""
    op = step.operation
    p = step.params

    if op == "drop_duplicates":
        keep = p.get("keep", "first")
        if keep not in ("first", "last", False):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "drop_duplicates 'keep' must be 'first', 'last', or false.",
                }
            )
    elif op == "drop_missing_columns":
        thresh = p.get("threshold_percentage", 50.0)
        if not isinstance(thresh, (int, float)) or thresh <= 0 or thresh > 100:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "threshold_percentage must be in (0, 100].",
                }
            )
    elif op == "impute_constant":
        if "fill_value" not in p:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "MISSING_PARAM",
                    "message": "impute_constant requires a 'fill_value' parameter.",
                }
            )
    elif op == "iqr_clip":
        mult = p.get("multiplier", 1.5)
        if not isinstance(mult, (int, float)) or mult < 0.5 or mult > 10.0:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "iqr_clip 'multiplier' must be between 0.5 and 10.0.",
                }
            )
    elif op == "zscore_flag":
        thresh = p.get("threshold", 3.0)
        if not isinstance(thresh, (int, float)) or thresh < 1.0 or thresh > 10.0:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "zscore_flag 'threshold' must be between 1.0 and 10.0.",
                }
            )
    elif op == "remove_outlier_rows":
        method = p.get("method", "iqr")
        if method not in ("iqr", "zscore"):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "remove_outlier_rows 'method' must be 'iqr' or 'zscore'.",
                }
            )
        val = p.get("threshold", 1.5 if method == "iqr" else 3.0)
        if not isinstance(val, (int, float)) or val < 0.5 or val > 10.0:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "remove_outlier_rows 'threshold' must be between 0.5 and 10.0.",
                }
            )
    elif op in ("manual_clip", "clip_values"):
        low = p.get("lower")
        high = p.get("upper")
        if low is None and high is None:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "MISSING_PARAM",
                    "message": f"{op} requires at least one of 'lower' or 'upper'.",
                }
            )
        elif low is not None and high is not None and float(low) >= float(high):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": f"{op} requires 'lower' < 'upper'.",
                }
            )
    elif op == "one_hot_encode":
        max_cat = p.get("max_categories", 20)
        if not isinstance(max_cat, int) or max_cat < 2 or max_cat > MAX_ONEHOT_CARDINALITY:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": f"one_hot_encode 'max_categories' must be between 2 and {MAX_ONEHOT_CARDINALITY}.",
                }
            )
    elif op == "minmax_scale":
        rng = p.get("feature_range", [0.0, 1.0])
        if (
            not isinstance(rng, list)
            or len(rng) != 2
            or not all(isinstance(v, (int, float)) for v in rng)
            or float(rng[0]) >= float(rng[1])
        ):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "minmax_scale 'feature_range' must be [min, max] with min < max.",
                }
            )
    elif op == "numeric_binning":
        n_bins = p.get("n_bins", 5)
        strategy = p.get("strategy", "quantile")
        if not isinstance(n_bins, int) or n_bins < MIN_BINNING_BINS or n_bins > MAX_BINNING_BINS:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": f"numeric_binning 'n_bins' must be between {MIN_BINNING_BINS} and {MAX_BINNING_BINS}.",
                }
            )
        if strategy not in ("uniform", "quantile"):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "numeric_binning 'strategy' must be 'uniform' or 'quantile'.",
                }
            )
    elif op == "polynomial_features":
        degree = p.get("degree", 2)
        if not isinstance(degree, int) or degree < 2 or degree > MAX_POLY_DEGREE:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": f"polynomial_features 'degree' must be between 2 and {MAX_POLY_DEGREE}.",
                }
            )
        if len(step.columns) > MAX_POLY_COLUMNS:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "RESOURCE_LIMIT",
                    "message": f"polynomial_features supports at most {MAX_POLY_COLUMNS} columns per step.",
                }
            )
    elif op == "numeric_interactions":
        pairs = p.get("pairs", [])
        if not isinstance(pairs, list) or not pairs or len(pairs) > MAX_INTERACTION_PAIRS:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": f"numeric_interactions requires 1..{MAX_INTERACTION_PAIRS} column pairs.",
                }
            )
    elif op == "numeric_ratios":
        ratios = p.get("ratios", [])
        if not isinstance(ratios, list) or not ratios or len(ratios) > MAX_INTERACTION_PAIRS:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": f"numeric_ratios requires 1..{MAX_INTERACTION_PAIRS} ratio definitions.",
                }
            )
    elif op == "convert_type":
        target_type = p.get("target_type")
        if target_type not in ("numerical", "categorical", "boolean", "datetime", "text"):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "convert_type 'target_type' must be one of numerical, categorical, boolean, datetime, text.",
                }
            )
    elif op == "rename_columns":
        mapping = p.get("mapping")
        if not isinstance(mapping, dict) or not mapping:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "rename_columns requires a non-empty 'mapping' dict.",
                }
            )
        elif len(set(mapping.values())) != len(mapping.values()):
            errors.append(
                {
                    "step_id": step.id,
                    "code": "DUPLICATE_RENAME",
                    "message": "rename_columns produces duplicate output column names.",
                }
            )
    elif op == "rare_category_group":
        min_freq = p.get("min_frequency_pct", 5.0)
        if not isinstance(min_freq, (int, float)) or min_freq <= 0 or min_freq >= 100:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_PARAM",
                    "message": "rare_category_group 'min_frequency_pct' must be in (0, 100).",
                }
            )
    elif op == "ordinal_encode":
        if "categories" not in p:
            warnings.append(
                {
                    "step_id": step.id,
                    "code": "IMPLICIT_ORDINAL_ORDER",
                    "message": (
                        "Ordinal encoding without an explicit category order uses alphabetical "
                        "order, which may imply an unintended ranking for nominal categories."
                    ),
                }
            )


def validate_preprocessing_config(
    config: PreprocessingConfig,
    df: pd.DataFrame,
    *,
    dataset_checksum: str | None = None,
) -> dict[str, Any]:
    """Validate a declarative PreprocessingConfig against a concrete DataFrame."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    step_diagnostics: list[dict[str, Any]] = []

    if len(df.columns) == 0 or len(df) == 0:
        errors.append(
            {
                "step_id": None,
                "code": "EMPTY_DATASET",
                "message": "Dataset must contain at least one row and one column.",
            }
        )
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "effective_features": [],
            "step_diagnostics": [],
        }

    if dataset_checksum and config.dataset_checksum and config.dataset_checksum != dataset_checksum:
        warnings.append(
            {
                "step_id": None,
                "code": "CHECKSUM_MISMATCH",
                "message": (
                    "Configuration checksum differs from the current dataset checksum; "
                    "verify column compatibility before applying."
                ),
            }
        )

    available_cols = [str(c) for c in df.columns]
    col_types: dict[str, str] = {
        str(col): detect_detailed_column_type(df.iloc[:, idx])[0]
        for idx, col in enumerate(df.columns)
    }

    # Validate target column & selected/excluded feature conflicts.
    if config.target_column is not None:
        if config.target_column not in col_types:
            errors.append(
                {
                    "step_id": None,
                    "code": "TARGET_NOT_FOUND",
                    "message": f"Target column '{config.target_column}' does not exist in dataset.",
                }
            )
        if config.target_column in config.selected_features:
            errors.append(
                {
                    "step_id": None,
                    "code": "TARGET_IN_FEATURES",
                    "message": "Protected target column must not be listed in selected_features.",
                }
            )
        if config.target_column in config.excluded_features:
            errors.append(
                {
                    "step_id": None,
                    "code": "TARGET_EXCLUDED",
                    "message": "Protected target column cannot be placed in excluded_features.",
                }
            )

    overlap = set(config.selected_features) & set(config.excluded_features)
    if overlap:
        errors.append(
            {
                "step_id": None,
                "code": "FEATURE_CONFLICT",
                "message": f"Columns appear in both selected and excluded lists: {', '.join(sorted(overlap))}.",
            }
        )

    for col in config.selected_features:
        if col not in col_types:
            errors.append(
                {
                    "step_id": None,
                    "code": "COLUMN_NOT_FOUND",
                    "message": f"Selected feature '{col}' does not exist in dataset.",
                }
            )
    for col in config.excluded_features:
        if col not in col_types:
            errors.append(
                {
                    "step_id": None,
                    "code": "COLUMN_NOT_FOUND",
                    "message": f"Excluded feature '{col}' does not exist in dataset.",
                }
            )

    # Compute active feature set after top-level selection/exclusion.
    if config.selected_features:
        active_cols = [
            c for c in config.selected_features if c in col_types and c != config.target_column
        ]
    else:
        active_cols = [
            c
            for c in available_cols
            if c not in set(config.excluded_features) and c != config.target_column
        ]

    active_types = {c: col_types[c] for c in active_cols}
    last_stage = 0
    encoded_cols: set[str] = set()
    scaled_cols: set[str] = set()

    for step in config.steps:
        spec = OPERATION_CATALOG[step.operation]
        step_errors_start = len(errors)

        if not step.enabled:
            step_diagnostics.append(
                {
                    "step_id": step.id,
                    "operation": step.operation,
                    "enabled": False,
                    "status": "disabled",
                    "is_row_level": step.operation in ROW_LEVEL_OPERATIONS,
                    "is_learned": step.operation in LEARNED_OPERATIONS,
                    "inference_compatible": spec.inference_compatible,
                }
            )
            continue

        # 1. Stage dependency ordering check.
        stage = STEP_STAGE_ORDER[step.category]
        if stage < last_stage:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "INVALID_STEP_ORDER",
                    "message": (
                        f"Step '{step.id}' ({step.category}) cannot appear after a later-stage "
                        "transformation. Place column/row cleaning before engineering, encoding, "
                        "and scaling."
                    ),
                }
            )
        else:
            last_stage = stage

        # 2. Target column protection check.
        if config.target_column is not None and not spec.target_only:
            if config.target_column in step.columns:
                errors.append(
                    {
                        "step_id": step.id,
                        "code": "TARGET_PROTECTED",
                        "message": (
                            f"Step '{step.id}' ({step.operation}) cannot modify protected "
                            f"target column '{config.target_column}'."
                        ),
                    }
                )
            if step.operation == "rename_columns" and config.target_column in (
                step.params.get("mapping") or {}
            ):
                errors.append(
                    {
                        "step_id": step.id,
                        "code": "TARGET_PROTECTED",
                        "message": f"Cannot rename protected target column '{config.target_column}'.",
                    }
                )

        if spec.target_only and config.target_column is None:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "NO_TARGET_CONFIGURED",
                    "message": f"Step '{step.id}' ({step.operation}) requires a configured target_column.",
                }
            )

        # 3. Column presence & type compatibility.
        if spec.requires_columns and not step.columns:
            errors.append(
                {
                    "step_id": step.id,
                    "code": "COLUMNS_REQUIRED",
                    "message": f"Step '{step.id}' ({step.operation}) requires at least one column.",
                }
            )

        for col in step.columns:
            if col not in active_types:
                errors.append(
                    {
                        "step_id": step.id,
                        "code": "COLUMN_NOT_FOUND",
                        "message": f"Step '{step.id}' references unavailable column '{col}'.",
                    }
                )
                continue
            if spec.allowed_column_types and active_types[col] not in spec.allowed_column_types:
                errors.append(
                    {
                        "step_id": step.id,
                        "code": "INCOMPATIBLE_COLUMN_TYPE",
                        "message": (
                            f"Step '{step.id}' ({step.operation}) requires "
                            f"{'/'.join(spec.allowed_column_types)} columns, but '{col}' is "
                            f"inferred as '{active_types[col]}'."
                        ),
                    }
                )

        # 4. Validate step parameters.
        _validate_step_params(step, errors, warnings)

        # 5. Track conflicting encodings / scalings & schema evolution across steps.
        if step.operation in ("one_hot_encode", "ordinal_encode"):
            for col in step.columns:
                if col in encoded_cols:
                    errors.append(
                        {
                            "step_id": step.id,
                            "code": "CONFLICTING_ENCODING",
                            "message": f"Column '{col}' is encoded more than once.",
                        }
                    )
                encoded_cols.add(col)
                if step.operation == "ordinal_encode" and col in active_types:
                    active_types[col] = "numerical"
        elif step.operation in ("standard_scale", "minmax_scale", "robust_scale", "maxabs_scale"):
            for col in step.columns:
                if col in scaled_cols:
                    errors.append(
                        {
                            "step_id": step.id,
                            "code": "CONFLICTING_SCALING",
                            "message": f"Column '{col}' is scaled more than once.",
                        }
                    )
                scaled_cols.add(col)
        elif step.operation == "exclude_columns":
            for col in step.columns:
                active_types.pop(col, None)
        elif step.operation == "include_columns":
            keep = set(step.columns)
            active_types = {c: t for c, t in active_types.items() if c in keep}
        elif step.operation == "rename_columns":
            mapping = step.params.get("mapping") or {}
            for old, new in mapping.items():
                if old not in active_types:
                    errors.append(
                        {
                            "step_id": step.id,
                            "code": "COLUMN_NOT_FOUND",
                            "message": f"rename_columns references unavailable column '{old}'.",
                        }
                    )
                elif new in active_types and new != old:
                    errors.append(
                        {
                            "step_id": step.id,
                            "code": "DUPLICATE_RENAME",
                            "message": f"Renaming '{old}' to '{new}' collides with an existing column.",
                        }
                    )
                elif new == config.target_column:
                    errors.append(
                        {
                            "step_id": step.id,
                            "code": "TARGET_PROTECTED",
                            "message": f"Cannot rename '{old}' to protected target name '{new}'.",
                        }
                    )
                else:
                    active_types[new] = active_types.pop(old)
        elif step.operation == "convert_type":
            target_t = step.params.get("target_type")
            if target_t in ("numerical", "categorical", "boolean", "datetime", "text"):
                for col in step.columns:
                    if col in active_types:
                        active_types[col] = target_t

        step_diagnostics.append(
            {
                "step_id": step.id,
                "operation": step.operation,
                "enabled": True,
                "status": "error" if len(errors) > step_errors_start else "valid",
                "is_row_level": step.operation in ROW_LEVEL_OPERATIONS,
                "is_learned": step.operation in LEARNED_OPERATIONS,
                "inference_compatible": spec.inference_compatible,
            }
        )

    if not active_types:
        errors.append(
            {
                "step_id": None,
                "code": "NO_REMAINING_FEATURES",
                "message": "Configuration leaves zero active feature columns.",
            }
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "effective_features": list(active_types.keys()),
        "step_diagnostics": step_diagnostics,
    }
