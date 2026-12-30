"""Target variable selection, suitability validation, and explicit missing-target policies."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import round_or_none
from app.ml_engine.experiments.common import (
    MAX_CLASS_CARDINALITY_CLASSIFICATION,
    MIN_DATASET_ROWS_FOR_ML,
    ProblemType,
)

VALID_MISSING_TARGET_POLICIES = frozenset({"error", "drop_rows"})


def validate_target_column(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    *,
    missing_target_policy: str = "error",
    min_eligible_rows: int = MIN_DATASET_ROWS_FOR_ML,
) -> dict[str, Any]:
    """Validate target column suitability and compute eligible/excluded row indices.

    Never silently imputes target values. When `missing_target_policy == 'drop_rows'`,
    explicitly reports every excluded row index and reason.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    info: list[str] = []

    if missing_target_policy not in VALID_MISSING_TARGET_POLICIES:
        errors.append(
            {
                "code": "INVALID_MISSING_TARGET_POLICY",
                "message": "missing_target_policy must be 'error' or 'drop_rows'.",
            }
        )

    valid_problem_types = {p.value for p in ProblemType}
    if problem_type not in valid_problem_types:
        errors.append(
            {
                "code": "UNSUPPORTED_PROBLEM_TYPE",
                "message": f"Unsupported problem_type '{problem_type}'.",
            }
        )

    if target_column not in df.columns:
        errors.append(
            {
                "code": "TARGET_NOT_FOUND",
                "message": f"Target column '{target_column}' does not exist in dataset.",
            }
        )
        return {
            "valid": False,
            "target_column": target_column,
            "problem_type": problem_type,
            "errors": errors,
            "warnings": warnings,
            "info": info,
            "excluded_rows": [],
            "eligible_row_count": 0,
            "summary": {},
        }

    series = df[target_column]
    detected_type, has_mixed = detect_detailed_column_type(series)
    total_rows = int(len(df))
    missing_mask = series.isna()
    missing_positions = [int(pos) for pos in np.flatnonzero(missing_mask.to_numpy())]

    excluded_rows: list[dict[str, Any]] = []
    if missing_positions:
        if missing_target_policy == "error":
            errors.append(
                {
                    "code": "MISSING_TARGET_VALUES",
                    "message": (
                        f"Target column '{target_column}' has {len(missing_positions):,} missing "
                        "value(s). Target values are never silently imputed; set "
                        "missing_target_policy='drop_rows' to explicitly exclude unlabeled rows."
                    ),
                }
            )
        else:
            for pos in missing_positions:
                excluded_rows.append({"row_position": pos, "reason": "missing_target"})
            warnings.append(
                {
                    "code": "EXCLUDING_MISSING_TARGETS",
                    "message": (
                        f"{len(missing_positions):,} row(s) with missing target values will be "
                        "excluded prior to splitting."
                    ),
                }
            )

    if has_mixed:
        warnings.append(
            {
                "code": "MIXED_TARGET_TYPES",
                "message": "Target column contains mixed data types; review before training.",
            }
        )

    eligible_mask = ~missing_mask
    summary: dict[str, Any] = {
        "detected_type": detected_type,
        "total_rows": total_rows,
        "missing_target_count": len(missing_positions),
    }

    if problem_type == ProblemType.REGRESSION.value:
        non_null_series = series.loc[eligible_mask]
        coerced = pd.to_numeric(non_null_series, errors="coerce")
        unparseable = coerced.isna()
        if int(unparseable.sum()) > 0:
            errors.append(
                {
                    "code": "NON_NUMERIC_REGRESSION_TARGET",
                    "message": (
                        f"Regression requires a numerical target, but '{target_column}' has "
                        f"{int(unparseable.sum()):,} non-numeric value(s)."
                    ),
                }
            )
        else:
            finite_mask = np.isfinite(coerced.to_numpy(dtype=float))
            non_finite_positions = [
                int(pos)
                for pos, is_fin in zip(
                    np.flatnonzero(eligible_mask.to_numpy()), finite_mask, strict=True
                )
                if not is_fin
            ]
            if non_finite_positions:
                if missing_target_policy == "error":
                    errors.append(
                        {
                            "code": "NON_FINITE_REGRESSION_TARGET",
                            "message": (
                                f"Regression target '{target_column}' contains "
                                f"{len(non_finite_positions):,} non-finite (+/-inf) value(s)."
                            ),
                        }
                    )
                else:
                    for pos in non_finite_positions:
                        excluded_rows.append({"row_position": pos, "reason": "non_finite_target"})
                        eligible_mask.iloc[pos] = False

            fin_vals = coerced[np.isfinite(coerced.to_numpy(dtype=float))]
            if len(fin_vals) == 0:
                errors.append(
                    {
                        "code": "EMPTY_TARGET",
                        "message": "No valid finite target observations remain.",
                    }
                )
            elif int(fin_vals.nunique()) <= 1:
                errors.append(
                    {
                        "code": "CONSTANT_TARGET",
                        "message": "Regression target has zero variance (constant value).",
                    }
                )
            else:
                summary["regression"] = {
                    "valid_count": int(len(fin_vals)),
                    "min": round_or_none(fin_vals.min()),
                    "max": round_or_none(fin_vals.max()),
                    "mean": round_or_none(fin_vals.mean()),
                    "median": round_or_none(fin_vals.median()),
                    "std": round_or_none(fin_vals.std(ddof=1)) if len(fin_vals) >= 2 else None,
                }

    elif problem_type in (
        ProblemType.BINARY_CLASSIFICATION.value,
        ProblemType.MULTICLASS_CLASSIFICATION.value,
    ):
        if detected_type == "datetime":
            errors.append(
                {
                    "code": "INVALID_TARGET_TYPE",
                    "message": "Datetime column is not valid as a classification target.",
                }
            )
        valid_vals = series.loc[eligible_mask].astype(str)
        counts = valid_vals.value_counts()
        num_classes = int(len(counts))
        valid_total = int(len(valid_vals))

        if valid_total == 0:
            errors.append(
                {"code": "EMPTY_TARGET", "message": "Target column has zero non-null values."}
            )
        elif num_classes < 2:
            errors.append(
                {
                    "code": "CONSTANT_TARGET",
                    "message": "Classification requires at least 2 distinct target classes.",
                }
            )
        elif problem_type == ProblemType.BINARY_CLASSIFICATION.value and num_classes != 2:
            errors.append(
                {
                    "code": "BINARY_REQUIRES_TWO_CLASSES",
                    "message": (
                        f"Binary classification requires exactly 2 classes, but '{target_column}' "
                        f"has {num_classes} distinct classes."
                    ),
                }
            )
        elif problem_type == ProblemType.MULTICLASS_CLASSIFICATION.value and num_classes < 3:
            errors.append(
                {
                    "code": "MULTICLASS_REQUIRES_THREE_PLUS_CLASSES",
                    "message": (
                        f"Multiclass classification requires 3 or more classes, but '{target_column}' "
                        f"has {num_classes} classes. Select Binary Classification instead."
                    ),
                }
            )
        elif num_classes > MAX_CLASS_CARDINALITY_CLASSIFICATION:
            errors.append(
                {
                    "code": "EXCESSIVE_CLASS_CARDINALITY",
                    "message": (
                        f"Target has {num_classes} distinct classes, exceeding maximum supported "
                        f"classification cardinality ({MAX_CLASS_CARDINALITY_CLASSIFICATION})."
                    ),
                }
            )

        if valid_total >= 15 and num_classes / valid_total >= 0.9:
            errors.append(
                {
                    "code": "IDENTIFIER_LIKE_TARGET",
                    "message": "Target values are nearly unique per row and resemble an identifier.",
                }
            )

        if num_classes >= 2:
            min_class_count = int(counts.min())
            max_class_count = int(counts.max())
            if min_class_count < 2:
                warnings.append(
                    {
                        "code": "SINGLETON_CLASS",
                        "message": (
                            "At least one target class has fewer than 2 observations; "
                            "stratified splitting and Stratified K-Fold will not be feasible."
                        ),
                    }
                )
            imbalance_ratio = (
                round(max_class_count / min_class_count, 2) if min_class_count > 0 else None
            )
            if imbalance_ratio and imbalance_ratio >= 3.0:
                warnings.append(
                    {
                        "code": "CLASS_IMBALANCE_DETECTED",
                        "message": (
                            f"Class imbalance ratio is {imbalance_ratio}:1; consider stratified "
                            "splitting, class-aware metrics (F1/PR-AUC/Balanced Accuracy), and "
                            "explicit imbalance configuration."
                        ),
                    }
                )
            summary["classification"] = {
                "num_classes": num_classes,
                "class_counts": {str(k): int(v) for k, v in counts.items()},
                "class_proportions": {
                    str(k): round(int(v) / valid_total * 100.0, 2) for k, v in counts.items()
                },
                "majority_class": str(counts.index[0]),
                "minority_class": str(counts.index[-1]),
                "minority_class_count": min_class_count,
                "imbalance_ratio": imbalance_ratio,
            }

    eligible_count = int(eligible_mask.sum())
    if eligible_count < min_eligible_rows:
        errors.append(
            {
                "code": "INSUFFICIENT_OBSERVATIONS",
                "message": (
                    f"Only {eligible_count} eligible observation(s) remain; at least "
                    f"{min_eligible_rows} are required for reliable ML splitting."
                ),
            }
        )

    info.append(
        f"Target column '{target_column}' is protected from feature preprocessing and excluded from input features."
    )

    return {
        "valid": len(errors) == 0,
        "target_column": target_column,
        "problem_type": problem_type,
        "missing_target_policy": missing_target_policy,
        "eligible_row_count": eligible_count,
        "excluded_row_count": len(excluded_rows),
        "excluded_rows": excluded_rows,
        "summary": summary,
        "errors": errors,
        "warnings": warnings,
        "info": info,
    }
