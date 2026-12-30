"""Pearson and Spearman correlation matrix analysis for numerical columns (read-only)."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.dataset_analyzer import detect_detailed_column_type
from app.ml_engine.eda.common import (
    DEFAULT_MAX_CORRELATION_COLUMNS,
    MAX_CORRELATION_COLUMNS,
    EDACompatibilityError,
    EDAParameterError,
    SamplingMetadata,
    ensure_columns_exist,
    get_column_series,
    round_or_none,
)

VALID_CORRELATION_METHODS = frozenset({"pearson", "spearman"})
DEFAULT_CORRELATION_THRESHOLD = 0.7


def compute_correlation_analysis(
    df: pd.DataFrame,
    *,
    method: str = "pearson",
    columns: list[str] | None = None,
    threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    max_columns: int = DEFAULT_MAX_CORRELATION_COLUMNS,
) -> dict[str, Any]:
    """Compute correlation matrix, pairwise valid counts, heatmap cells, and high-correlation pairs."""
    if method not in VALID_CORRELATION_METHODS:
        allowed = ", ".join(sorted(VALID_CORRELATION_METHODS))
        raise EDAParameterError(f"Unsupported correlation method {method!r}. Allowed: {allowed}.")
    if not np.isfinite(threshold) or threshold < 0.1 or threshold > 0.99:
        raise EDAParameterError("threshold must be between 0.1 and 0.99.")
    if max_columns < 2 or max_columns > MAX_CORRELATION_COLUMNS:
        raise EDAParameterError(
            f"max_columns must be between 2 and {MAX_CORRELATION_COLUMNS}, got {max_columns}."
        )

    all_numerical: list[str] = []
    for idx, col in enumerate(df.columns):
        detected, _ = detect_detailed_column_type(df.iloc[:, idx])
        if detected == "numerical":
            all_numerical.append(str(col))

    if columns is not None:
        ensure_columns_exist(df, columns)
        # Preserve user order while deduplicating.
        deduped = list(dict.fromkeys(columns))
        non_numeric = [c for c in deduped if c not in set(all_numerical)]
        if non_numeric:
            raise EDACompatibilityError(
                f"Correlation analysis requires numerical columns; non-numerical selected: {', '.join(non_numeric)}."
            )
        if len(deduped) > max_columns:
            raise EDAParameterError(
                f"At most {max_columns} columns can be correlated at once, got {len(deduped)}."
            )
        selected = deduped
        omitted: list[str] = []
    else:
        selected = all_numerical[:max_columns]
        omitted = all_numerical[max_columns:]

    row_count = int(len(df))
    sampling = SamplingMetadata(sampled=False, original_count=row_count, analyzed_count=row_count)

    if len(selected) == 0:
        return {
            "method": method,
            "columns": [],
            "omitted_numerical_columns": [],
            "threshold": threshold,
            "matrix": {},
            "pairwise_counts": {},
            "heatmap_cells": [],
            "undefined_pairs": [],
            "high_correlations": [],
            "missing_value_handling": "Pairwise complete finite observations.",
            "note": "No numerical columns available for correlation analysis.",
            "sampling": sampling.to_dict(),
        }

    # Build clean finite-only numeric DataFrame (never mutating input df).
    numeric_cols: dict[str, pd.Series] = {}
    for col in selected:
        coerced = pd.to_numeric(get_column_series(df, col), errors="coerce").astype(float)
        numeric_cols[col] = coerced.where(np.isfinite(coerced), np.nan)
    num_df = pd.DataFrame(numeric_cols)

    corr_df = num_df.corr(method=method)

    matrix: dict[str, dict[str, float | None]] = {col: {} for col in selected}
    pairwise_counts: dict[str, dict[str, int]] = {col: {} for col in selected}
    heatmap_cells: list[dict[str, Any]] = []
    undefined_pairs: list[dict[str, Any]] = []
    high_correlations: list[dict[str, Any]] = []

    for i, col_a in enumerate(selected):
        s_a = num_df[col_a]
        for j, col_b in enumerate(selected):
            s_b = num_df[col_b]
            valid_mask = s_a.notna() & s_b.notna()
            valid_count = int(valid_mask.sum())
            pairwise_counts[col_a][col_b] = valid_count

            if col_a == col_b:
                val = 1.0 if valid_count >= 2 and s_a.dropna().nunique() > 1 else None
            else:
                raw = corr_df.loc[col_a, col_b]
                val = round_or_none(raw) if valid_count >= 2 else None

            matrix[col_a][col_b] = val
            heatmap_cells.append(
                {
                    "x": col_a,
                    "y": col_b,
                    "value": val,
                    "valid_count": valid_count,
                }
            )

            if j > i:
                if val is None:
                    if valid_count < 2:
                        reason = "Fewer than 2 finite paired observations."
                    else:
                        reason = "One or both columns have zero variance (constant values)."
                    undefined_pairs.append(
                        {
                            "column_a": col_a,
                            "column_b": col_b,
                            "valid_count": valid_count,
                            "reason": reason,
                        }
                    )
                elif abs(val) >= threshold:
                    high_correlations.append(
                        {
                            "column_a": col_a,
                            "column_b": col_b,
                            "correlation": val,
                            "abs_correlation": round(abs(val), 4),
                            "valid_count": valid_count,
                            "direction": "positive" if val > 0 else "negative",
                        }
                    )

    high_correlations.sort(key=lambda item: item["abs_correlation"], reverse=True)

    return {
        "method": method,
        "columns": selected,
        "omitted_numerical_columns": omitted,
        "threshold": threshold,
        "matrix": matrix,
        "pairwise_counts": pairwise_counts,
        "heatmap_cells": heatmap_cells,
        "undefined_pairs": undefined_pairs,
        "high_correlations": high_correlations,
        "missing_value_handling": (
            "Pairwise complete finite observations (missing and +/-Infinity values are "
            "excluded per column pair without modifying the dataset)."
        ),
        "note": (
            f"Pairs with |r| >= {threshold} are flagged as an exploratory heuristic only. "
            "High correlation does not imply causation and features are never removed automatically."
        ),
        "sampling": sampling.to_dict(),
    }
