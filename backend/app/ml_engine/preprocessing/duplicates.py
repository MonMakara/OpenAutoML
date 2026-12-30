"""Explicit, non-destructive duplicate detection and Stage A duplicate handling.

Train-test leakage guidance:
When duplicate rows represent accidental repeated records, deduplication should be
performed explicitly BEFORE splitting into train/validation/test sets (or splits
should group identical records together) so identical samples do not appear in both
training and evaluation partitions. Conversely, if duplicates represent legitimate
repeated events, preserve them intentionally.
"""

from typing import Any, Literal

import pandas as pd

from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
)

KeepOption = Literal["first", "last", False]

DUPLICATE_LEAKAGE_NOTE = (
    "Duplicate rows may represent legitimate repeated observations. If you choose to remove "
    "unintended duplicates, apply deduplication before train/test splitting in future modeling "
    "so identical records cannot leak between training and evaluation partitions."
)


def _validate_subset_and_keep(
    df: pd.DataFrame,
    subset: list[str] | None,
    keep: KeepOption,
) -> list[str] | None:
    if keep not in ("first", "last", False):
        raise PreprocessingConfigError("keep must be 'first', 'last', or False.")
    if subset is None or len(subset) == 0:
        return None
    missing = [c for c in subset if c not in df.columns]
    if missing:
        raise PreprocessingCompatibilityError(
            f"Duplicate subset column(s) not found: {', '.join(missing)}."
        )
    return list(dict.fromkeys(subset))


def analyze_duplicates(
    df: pd.DataFrame,
    *,
    subset: list[str] | None = None,
    keep: KeepOption = "first",
) -> dict[str, Any]:
    """Report duplicate impact without modifying the DataFrame."""
    validated_subset = _validate_subset_and_keep(df, subset, keep)
    original_rows = int(len(df))
    if original_rows == 0:
        return {
            "subset_columns": validated_subset,
            "keep": keep,
            "original_row_count": 0,
            "detected_duplicate_rows": 0,
            "expected_removed_rows": 0,
            "remaining_row_count": 0,
            "removed_percentage": 0.0,
            "note": DUPLICATE_LEAKAGE_NOTE,
        }

    # Count subsequent duplicates (standard definition) plus removal mask under `keep`.
    detected_subsequent = int(df.duplicated(subset=validated_subset, keep="first").sum())
    to_remove_mask = df.duplicated(subset=validated_subset, keep=keep)
    expected_removed = int(to_remove_mask.sum())
    remaining = original_rows - expected_removed

    return {
        "subset_columns": validated_subset,
        "keep": keep,
        "original_row_count": original_rows,
        "detected_duplicate_rows": detected_subsequent,
        "expected_removed_rows": expected_removed,
        "remaining_row_count": remaining,
        "removed_percentage": round((expected_removed / original_rows) * 100.0, 2),
        "note": DUPLICATE_LEAKAGE_NOTE,
    }


def apply_duplicate_handling(
    df: pd.DataFrame,
    *,
    operation: str = "preserve_duplicates",
    subset: list[str] | None = None,
    keep: KeepOption = "first",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply explicit duplicate handling (Stage A) returning `(new_df, report)`."""
    if operation == "preserve_duplicates":
        report = analyze_duplicates(df, subset=subset, keep=keep)
        return df.copy(), {
            **report,
            "operation": "preserve_duplicates",
            "expected_removed_rows": 0,
            "removed_row_count": 0,
            "remaining_row_count": report["original_row_count"],
            "removed_percentage": 0.0,
        }

    if operation != "drop_duplicates":
        raise PreprocessingConfigError(f"Unsupported duplicate operation '{operation}'.")

    validated_subset = _validate_subset_and_keep(df, subset, keep)
    report = analyze_duplicates(df, subset=validated_subset, keep=keep)
    cleaned = df.drop_duplicates(subset=validated_subset, keep=keep).copy()
    removed_actual = report["original_row_count"] - int(len(cleaned))
    return cleaned, {
        **report,
        "operation": "drop_duplicates",
        "removed_row_count": removed_actual,
        "remaining_row_count": int(len(cleaned)),
    }
