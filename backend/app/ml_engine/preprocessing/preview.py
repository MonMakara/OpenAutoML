"""Ephemeral, bounded before-and-after exploratory preprocessing previews.

Any statistical parameters estimated during preview are discarded immediately after
building the JSON summary and are NEVER persisted or reused for model training.
"""

from datetime import date, datetime
from decimal import Decimal
import math
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.eda.common import deterministic_sample_df, round_or_none
from app.ml_engine.preprocessing.common import (
    MAX_PREVIEW_DISPLAY_ROWS,
    MAX_PREVIEW_ROWS_SAMPLE,
    ROW_LEVEL_OPERATIONS,
    PreprocessingConfigError,
)
from app.ml_engine.preprocessing.config import (
    OPERATION_CATALOG,
    PreprocessingConfig,
    validate_preprocessing_config,
)
from app.ml_engine.preprocessing.pipeline_builder import (
    build_preprocessing_pipeline,
    prepare_training_rows,
)

MAX_PREVIEW_DISPLAY_COLUMNS = 50


def _json_safe_cell(value: Any) -> Any:
    """Convert any pandas/NumPy/Python cell to strict RFC 8259 JSON-compatible scalar."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return round(fval, 4) if math.isfinite(fval) else None
    if isinstance(value, Decimal):
        fval = float(value)
        return round(fval, 4) if math.isfinite(fval) else None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        if pd.isna(value):
            return None
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _serialize_sample_rows(
    df: pd.DataFrame,
    *,
    max_rows: int,
    max_cols: int = MAX_PREVIEW_DISPLAY_COLUMNS,
) -> dict[str, Any]:
    cols = [str(c) for c in df.columns[:max_cols]]
    truncated_cols = len(df.columns) > len(cols)
    sub = df.iloc[:max_rows, : len(cols)]
    rows = [
        {col: _json_safe_cell(sub.iloc[r_idx, c_idx]) for c_idx, col in enumerate(cols)}
        for r_idx in range(len(sub))
    ]
    return {
        "columns": cols,
        "columns_truncated": truncated_cols,
        "total_columns": int(len(df.columns)),
        "row_count_shown": len(rows),
        "rows": rows,
    }


def _numerical_stats(series: pd.Series) -> dict[str, float | None]:
    num = pd.to_numeric(series, errors="coerce")
    fin = num[np.isfinite(num)]
    n = len(fin)
    if n == 0:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "skewness": None,
        }
    return {
        "min": round_or_none(fin.min()),
        "max": round_or_none(fin.max()),
        "mean": round_or_none(fin.mean()),
        "median": round_or_none(fin.median()),
        "std": round_or_none(fin.std(ddof=1)) if n >= 2 else None,
        "skewness": round_or_none(fin.skew()) if n >= 3 else None,
    }


def generate_preprocessing_preview(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    *,
    max_sample_rows: int = MAX_PREVIEW_ROWS_SAMPLE,
    display_rows: int = 10,
) -> dict[str, Any]:
    """Run an isolated before-and-after exploratory preview without mutating `df`."""
    if max_sample_rows < 1 or max_sample_rows > MAX_PREVIEW_ROWS_SAMPLE:
        raise PreprocessingConfigError(
            f"max_sample_rows must be between 1 and {MAX_PREVIEW_ROWS_SAMPLE}."
        )
    if display_rows < 1 or display_rows > MAX_PREVIEW_DISPLAY_ROWS:
        raise PreprocessingConfigError(
            f"display_rows must be between 1 and {MAX_PREVIEW_DISPLAY_ROWS}."
        )

    validation = validate_preprocessing_config(config, df)
    if not validation["valid"]:
        first_err = validation["errors"][0]["message"]
        raise PreprocessingConfigError(f"Configuration validation failed: {first_err}")

    sampled_df, sampling_meta = deterministic_sample_df(
        df,
        max_rows=max_sample_rows,
        reason="exploratory preprocessing preview cap",
    )

    orig_cols = [str(c) for c in sampled_df.columns]
    orig_missing = int(sampled_df.isna().sum().sum())
    orig_dups = int(sampled_df.duplicated().sum()) if len(sampled_df) > 0 else 0

    # Stage A: row-level preparation on exploratory preview copy only.
    X_prep, y_prep, row_history = prepare_training_rows(sampled_df, config)

    # Stage B & C: ephemeral fit_transform discarded immediately after preview.
    ephemeral_pipe = build_preprocessing_pipeline(config)
    X_transformed = ephemeral_pipe.fit_transform(X_prep, y_prep)

    # Re-attach protected target column at the end strictly for preview display clarity.
    if y_prep is not None and config.target_column:
        display_transformed = X_transformed.copy()
        display_transformed[config.target_column] = y_prep.values
    else:
        display_transformed = X_transformed

    proc_cols = [str(c) for c in X_transformed.columns]
    proc_missing = int(X_transformed.isna().sum().sum())
    proc_dups = int(display_transformed.duplicated().sum()) if len(display_transformed) > 0 else 0

    orig_feature_set = {c for c in orig_cols if c != config.target_column}
    proc_feature_set = set(proc_cols)
    generated_features = [c for c in proc_cols if c not in orig_feature_set]
    excluded_features = [
        c for c in orig_cols if c != config.target_column and c not in proc_feature_set
    ]

    # Compare numerical distribution stats for shared numerical columns (capped to 25).
    distribution_changes: list[dict[str, Any]] = []
    for col in proc_cols:
        if (
            col in orig_feature_set
            and pd.api.types.is_numeric_dtype(sampled_df[col])
            and pd.api.types.is_numeric_dtype(X_transformed[col])
        ):
            if pd.api.types.is_bool_dtype(sampled_df[col]) or pd.api.types.is_bool_dtype(
                X_transformed[col]
            ):
                continue
            distribution_changes.append(
                {
                    "column": col,
                    "before": _numerical_stats(sampled_df[col]),
                    "after": _numerical_stats(X_transformed[col]),
                }
            )
            if len(distribution_changes) >= 25:
                break

    # Build ordered transformation history (Stage A + Stage B/C).
    history: list[dict[str, Any]] = []
    row_hist_by_id = {entry["step_id"]: entry for entry in row_history}
    for step in config.steps:
        if not step.enabled:
            continue
        spec = OPERATION_CATALOG[step.operation]
        entry: dict[str, Any] = {
            "step_id": step.id,
            "name": step.name or spec.label,
            "category": step.category,
            "operation": step.operation,
            "columns": list(step.columns),
            "is_row_level": step.operation in ROW_LEVEL_OPERATIONS,
            "is_learned": spec.is_learned,
            "inference_compatible": spec.inference_compatible,
        }
        if step.id in row_hist_by_id:
            entry["impact"] = {
                "removed_row_count": row_hist_by_id[step.id].get("removed_row_count", 0),
                "remaining_row_count": row_hist_by_id[step.id].get("remaining_row_count"),
            }
        history.append(entry)

    all_warnings = [w["message"] for w in validation["warnings"]] + list(ephemeral_pipe.warnings_)

    return {
        "exploratory_preview_only": True,
        "exploratory_notice": (
            "This is an isolated exploratory preview. Original dataset files remain unchanged. "
            "Parameters estimated during preview are discarded immediately and are never reused "
            "for future model training (which fits fresh pipelines strictly on training splits)."
        ),
        "sampling": sampling_meta.to_dict(),
        "original_summary": {
            "row_count": int(len(sampled_df)),
            "full_dataset_row_count": int(len(df)),
            "column_count": len(orig_cols),
            "missing_cells": orig_missing,
            "duplicate_rows": orig_dups,
            "columns": orig_cols,
        },
        "processed_summary": {
            "row_count": int(len(X_transformed)),
            "column_count": len(proc_cols),
            "missing_cells": proc_missing,
            "duplicate_rows": proc_dups,
            "columns": proc_cols,
            "protected_target_column": config.target_column,
        },
        "generated_features": generated_features,
        "excluded_features": excluded_features,
        "feature_provenance": ephemeral_pipe.feature_provenance_,
        "numerical_distribution_changes": distribution_changes,
        "transformation_history": history,
        "inference_contract": ephemeral_pipe.get_inference_contract(),
        "warnings": all_warnings,
        "original_sample": _serialize_sample_rows(sampled_df, max_rows=display_rows),
        "processed_sample": _serialize_sample_rows(display_transformed, max_rows=display_rows),
    }
