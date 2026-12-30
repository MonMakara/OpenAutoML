"""Task-type recommendation engine for supervised tabular ML (always requires user confirmation)."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import extract_finite_numeric, get_column_series
from app.ml_engine.experiments.common import (
    MAX_CLASS_CARDINALITY_CLASSIFICATION,
    UNSUPPORTED_PROBLEM_TYPES,
    ExperimentCompatibilityError,
    ProblemType,
)


def _is_integer_like(arr: np.ndarray) -> bool:
    return arr.size > 0 and bool(np.all(np.equal(np.mod(arr, 1.0), 0.0)))


def recommend_problem_type(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Analyze a candidate target column and recommend a supervised ML problem type.

    Recommendations are advisory only and require explicit user confirmation.
    """
    if target_column not in df.columns:
        raise ExperimentCompatibilityError(
            f"Target column '{target_column}' does not exist in dataset."
        )

    series = get_column_series(df, target_column)
    detected_type, has_mixed = detect_detailed_column_type(series)
    row_count = int(len(series))
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    valid_count = int(len(non_null))
    unique_count = int(non_null.nunique())

    recommended: str | None = None
    valid_overrides: list[str] = []
    evidence: list[str] = []
    alternatives: list[str] = []
    warnings: list[str] = []

    if missing_count > 0:
        warnings.append(
            f"Target column contains {missing_count:,} missing value(s); missing targets are "
            "never silently imputed and must be explicitly excluded before splitting."
        )
    if has_mixed:
        warnings.append("Target column contains mixed scalar data types; verify target values.")

    if valid_count == 0:
        evidence.append("Target column contains zero non-null values.")
        warnings.append("Entirely missing target cannot be used for supervised modeling.")
    elif unique_count <= 1:
        evidence.append(f"Target column has only {unique_count} unique non-null value (constant).")
        warnings.append("Constant targets have zero variance and cannot be modeled.")
    elif detected_type == "boolean":
        recommended = ProblemType.BINARY_CLASSIFICATION.value
        valid_overrides = [ProblemType.BINARY_CLASSIFICATION.value]
        evidence.append(
            "Boolean target with 2 distinct states maps directly to binary classification."
        )
    elif detected_type == "datetime":
        recommended = None
        evidence.append("Datetime columns are not directly supported as supervised scalar targets.")
        warnings.append(
            "If you want to forecast a time series, note that OpenAutoML does not implement "
            "an autoregressive time-series forecasting engine."
        )
    elif detected_type == "numerical":
        finite, _, non_finite = extract_finite_numeric(series)
        if non_finite > 0:
            warnings.append(
                f"Target column contains {non_finite:,} non-finite value(s) (+inf/-inf) that must be addressed."
            )
        is_int = _is_integer_like(finite)
        unique_ratio = unique_count / valid_count if valid_count > 0 else 0.0

        if unique_count == 2:
            recommended = ProblemType.BINARY_CLASSIFICATION.value
            valid_overrides = [
                ProblemType.BINARY_CLASSIFICATION.value,
                ProblemType.REGRESSION.value,
            ]
            evidence.append(
                "Numerical column has exactly 2 unique values, typical of binary labels (e.g., 0/1)."
            )
            alternatives.append(
                "Override to Regression only if predicting a continuous numeric value between these two endpoints is meaningful."
            )
        elif is_int and 3 <= unique_count <= 10 and (valid_count >= 15 and unique_ratio <= 0.25):
            recommended = ProblemType.MULTICLASS_CLASSIFICATION.value
            valid_overrides = [
                ProblemType.MULTICLASS_CLASSIFICATION.value,
                ProblemType.REGRESSION.value,
            ]
            evidence.append(
                f"Integer-valued numerical column has {unique_count} distinct values across "
                f"{valid_count:,} valid rows, which may represent discrete classes or ratings."
            )
            alternatives.append(
                "If these integers represent ordered counts or ratings where numeric distance matters, "
                "you may override the problem type to Regression."
            )
        else:
            recommended = ProblemType.REGRESSION.value
            valid_overrides = [ProblemType.REGRESSION.value]
            if is_int and unique_count <= MAX_CLASS_CARDINALITY_CLASSIFICATION:
                valid_overrides.append(ProblemType.MULTICLASS_CLASSIFICATION.value)
                alternatives.append(
                    f"Integer column has {unique_count} distinct values; if these are discrete class "
                    "codes rather than quantities, you may override to Multiclass Classification."
                )
            evidence.append(
                f"Numerical target has {unique_count:,} distinct values across {valid_count:,} valid rows."
            )
    else:
        # Categorical, text, or unknown non-numeric target.
        unique_ratio = unique_count / valid_count if valid_count > 0 else 0.0
        if valid_count >= 15 and unique_ratio >= 0.9:
            recommended = None
            valid_overrides = []
            evidence.append(
                f"{unique_count:,} of {valid_count:,} values are unique ({round(unique_ratio * 100, 1)}%)."
            )
            warnings.append(
                "Target resembles a unique identifier or free text and is unsuitable for ordinary classification."
            )
        elif unique_count == 2:
            recommended = ProblemType.BINARY_CLASSIFICATION.value
            valid_overrides = [ProblemType.BINARY_CLASSIFICATION.value]
            evidence.append("Categorical target has exactly 2 distinct classes.")
        elif unique_count <= MAX_CLASS_CARDINALITY_CLASSIFICATION:
            recommended = ProblemType.MULTICLASS_CLASSIFICATION.value
            valid_overrides = [ProblemType.MULTICLASS_CLASSIFICATION.value]
            evidence.append(f"Categorical target has {unique_count} distinct classes.")
            if unique_count > 20:
                warnings.append(
                    f"Target has {unique_count} classes; ensure every class has enough examples for splitting."
                )
        else:
            recommended = None
            valid_overrides = []
            evidence.append(
                f"Categorical target has {unique_count:,} classes, exceeding supported limit ({MAX_CLASS_CARDINALITY_CLASSIFICATION})."
            )
            warnings.append(
                "Excessively high class cardinality makes ordinary classification unreliable."
            )

    return {
        "target_column": target_column,
        "dtype": str(series.dtype),
        "detected_type": detected_type,
        "row_count": row_count,
        "valid_count": valid_count,
        "missing_count": missing_count,
        "unique_count": unique_count,
        "recommended_problem_type": recommended,
        "valid_override_types": valid_overrides,
        "requires_user_confirmation": True,
        "supporting_evidence": evidence,
        "alternative_interpretations": alternatives,
        "warnings": warnings,
        "unsupported_problem_types": list(UNSUPPORTED_PROBLEM_TYPES),
    }
