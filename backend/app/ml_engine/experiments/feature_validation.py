"""Experiment input feature selection validation and leakage/quality warnings."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.preprocessing.column_management import detect_identifier_candidates
from app.ml_engine.preprocessing.config import PreprocessingConfig, validate_preprocessing_config


def _is_potential_target_duplicate(feature_series: pd.Series, target_series: pd.Series) -> bool:
    """Detect columns that exactly duplicate or nearly perfectly mirror the target."""
    paired = pd.DataFrame({"f": feature_series, "t": target_series}).dropna()
    if len(paired) < 5:
        return False
    # Exact string equality on non-null pairs.
    if (paired["f"].astype(str) == paired["t"].astype(str)).all():
        return True
    # Near-perfect linear correlation (|r| >= 0.999) for numeric feature & numeric target.
    if (
        pd.api.types.is_numeric_dtype(feature_series)
        and not pd.api.types.is_bool_dtype(feature_series)
        and pd.api.types.is_numeric_dtype(target_series)
        and not pd.api.types.is_bool_dtype(target_series)
    ):
        f_num = pd.to_numeric(paired["f"], errors="coerce")
        t_num = pd.to_numeric(paired["t"], errors="coerce")
        fin = np.isfinite(f_num) & np.isfinite(t_num)
        if int(fin.sum()) >= 5 and f_num[fin].nunique() > 1 and t_num[fin].nunique() > 1:
            corr = abs(float(f_num[fin].corr(t_num[fin])))
            if np.isfinite(corr) and corr >= 0.999:
                return True
    return False


def validate_feature_selection(
    df: pd.DataFrame,
    *,
    target_column: str,
    selected_features: list[str] | None = None,
    excluded_features: list[str] | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    include_split_columns_as_features: bool = False,
    preprocessing_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Validate manual input feature selection and produce transparent quality/leakage warnings.

    Never performs target-dependent statistical selection and never silently drops columns.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    info: list[str] = []

    all_cols = [str(c) for c in df.columns]
    all_col_set = set(all_cols)
    sel = list(selected_features or [])
    exc = list(excluded_features or [])

    if target_column not in all_col_set:
        errors.append(
            {
                "code": "TARGET_NOT_FOUND",
                "message": f"Target column '{target_column}' does not exist in dataset.",
            }
        )
        return {
            "valid": False,
            "effective_features": [],
            "excluded_features": exc,
            "feature_details": [],
            "errors": errors,
            "warnings": warnings,
            "info": info,
        }

    if target_column in sel:
        errors.append(
            {
                "code": "TARGET_IN_FEATURES",
                "message": f"Target column '{target_column}' must be excluded from input features.",
            }
        )

    overlap = set(sel) & set(exc)
    if overlap:
        errors.append(
            {
                "code": "FEATURE_SELECTION_CONFLICT",
                "message": f"Column(s) appear in both selected and excluded features: {', '.join(sorted(overlap))}.",
            }
        )

    for col in sel + exc:
        if col not in all_col_set:
            errors.append(
                {
                    "code": "COLUMN_NOT_FOUND",
                    "message": f"Referenced feature column '{col}' does not exist in dataset.",
                }
            )

    split_aux_cols = {c for c in (group_column, time_column) if c}
    if sel:
        effective = [c for c in dict.fromkeys(sel) if c in all_col_set and c != target_column]
    else:
        default_excluded = set(exc) | {target_column}
        if not include_split_columns_as_features:
            default_excluded |= split_aux_cols
        effective = [c for c in all_cols if c not in default_excluded]

    if not effective:
        errors.append(
            {
                "code": "NO_USABLE_FEATURES",
                "message": "At least one usable input feature must remain selected.",
            }
        )

    # Check split auxiliary columns included as input features.
    if group_column and group_column in effective:
        warnings.append(
            {
                "code": "GROUP_COLUMN_IN_FEATURES",
                "column": group_column,
                "message": (
                    f"Group splitting column '{group_column}' is included as an input feature. "
                    "Verify it will be meaningful for unseen groups at prediction time."
                ),
            }
        )
    if time_column and time_column in effective:
        info.append(
            f"Chronological splitting column '{time_column}' is also included as an input feature; "
            "ensure datetime feature extraction is configured in preprocessing."
        )

    id_candidate_names = {
        c["column"] for c in detect_identifier_candidates(df, target_column=target_column)
    }
    target_series = df[target_column]

    # Check which datetime columns are handled by preprocessing.
    extracted_dt_cols: set[str] = set()
    if preprocessing_config is not None:
        for step in preprocessing_config.steps:
            if step.enabled and step.operation == "extract_datetime_features":
                extracted_dt_cols.update(step.columns)

    feature_details: list[dict[str, Any]] = []
    n_rows = int(len(df))
    usable_count = 0

    for col in effective:
        series = df[col]
        detected_type, has_mixed = detect_detailed_column_type(series)
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        valid_count = int(len(non_null))
        unique_count = int(non_null.nunique())
        is_constant = valid_count > 0 and unique_count == 1
        is_all_missing = n_rows > 0 and missing_count == n_rows

        if not is_all_missing:
            usable_count += 1

        col_warnings: list[str] = []

        if is_all_missing:
            msg = f"Feature '{col}' is 100% missing and provides no training signal."
            col_warnings.append(msg)
            warnings.append({"code": "ALL_MISSING_FEATURE", "column": col, "message": msg})
        elif is_constant:
            msg = f"Feature '{col}' is constant (zero variance)."
            col_warnings.append(msg)
            warnings.append({"code": "CONSTANT_FEATURE", "column": col, "message": msg})

        if col in id_candidate_names:
            msg = (
                f"Feature '{col}' resembles a unique identifier; including it can cause "
                "overfitting and poor generalization."
            )
            col_warnings.append(msg)
            warnings.append({"code": "IDENTIFIER_LIKE_FEATURE", "column": col, "message": msg})

        if detected_type in ("categorical", "text") and valid_count >= 20:
            if unique_count > 50 or (unique_count / valid_count) >= 0.8:
                msg = (
                    f"Feature '{col}' has high cardinality ({unique_count:,} unique values); "
                    "verify encoding/grouping strategy."
                )
                col_warnings.append(msg)
                warnings.append({"code": "HIGH_CARDINALITY_FEATURE", "column": col, "message": msg})

        if detected_type == "datetime" and col not in extracted_dt_cols:
            msg = (
                f"Datetime feature '{col}' is not converted by a datetime feature extraction step "
                "in the current preprocessing configuration."
            )
            col_warnings.append(msg)
            warnings.append({"code": "RAW_DATETIME_FEATURE", "column": col, "message": msg})

        if has_mixed:
            msg = (
                f"Feature '{col}' contains mixed scalar types; verify conversion in preprocessing."
            )
            col_warnings.append(msg)
            warnings.append({"code": "MIXED_TYPE_FEATURE", "column": col, "message": msg})

        if _is_potential_target_duplicate(series, target_series):
            msg = (
                f"Potential target leakage: feature '{col}' duplicates or nearly mirrors "
                f"target column '{target_column}'. Verify whether '{col}' is available at prediction time."
            )
            col_warnings.append(msg)
            warnings.append({"code": "POTENTIAL_TARGET_LEAKAGE", "column": col, "message": msg})

        feature_details.append(
            {
                "name": col,
                "dtype": str(series.dtype),
                "detected_type": detected_type,
                "missing_count": missing_count,
                "missing_percentage": round((missing_count / n_rows) * 100.0, 2) if n_rows else 0.0,
                "unique_count": unique_count,
                "is_constant": is_constant,
                "is_all_missing": is_all_missing,
                "warnings": col_warnings,
            }
        )

    if effective and usable_count == 0:
        errors.append(
            {
                "code": "NO_USABLE_FEATURES",
                "message": "All selected input features are entirely missing.",
            }
        )

    # Check preprocessing compatibility if provided.
    if preprocessing_config is not None:
        if (
            preprocessing_config.target_column
            and preprocessing_config.target_column != target_column
        ):
            errors.append(
                {
                    "code": "PREPROCESSING_TARGET_MISMATCH",
                    "message": (
                        f"Preprocessing configuration protects target '{preprocessing_config.target_column}', "
                        f"which conflicts with experiment target '{target_column}'."
                    ),
                }
            )
        scoped_cfg = preprocessing_config.model_copy(
            update={
                "target_column": target_column,
                "selected_features": effective,
                "excluded_features": [],
            }
        )
        prep_val = validate_preprocessing_config(scoped_cfg, df)
        if not prep_val["valid"]:
            for err in prep_val["errors"]:
                errors.append(
                    {
                        "code": "PREPROCESSING_FEATURE_INCOMPATIBLE",
                        "message": f"Preprocessing incompatibility: {err['message']}",
                    }
                )

    info.append(
        "Confirm that every selected feature is actually known at prediction time and does not leak future or target outcomes."
    )

    return {
        "valid": len(errors) == 0,
        "effective_features": effective,
        "excluded_features": [c for c in all_cols if c != target_column and c not in effective],
        "feature_details": feature_details,
        "errors": errors,
        "warnings": warnings,
        "info": info,
    }
