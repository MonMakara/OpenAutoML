"""Tests for duplicate detection and explicit Stage A duplicate handling."""

import pandas as pd
import pytest

from app.ml_engine.preprocessing.common import (
    PreprocessingCompatibilityError,
    PreprocessingConfigError,
)
from app.ml_engine.preprocessing.duplicates import analyze_duplicates, apply_duplicate_handling


def test_duplicate_detection_and_keep_strategies_preserve_original() -> None:
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3, 3],
            "val": ["a", "a", "b", "c", "d"],
        }
    )
    snapshot = df.copy(deep=True)

    # Complete-row duplicates: only row 0/1 match fully.
    full_first, rep_first = apply_duplicate_handling(df, operation="drop_duplicates", keep="first")
    assert rep_first["original_row_count"] == 5
    assert rep_first["detected_duplicate_rows"] == 1
    assert rep_first["removed_row_count"] == 1
    assert rep_first["remaining_row_count"] == 4
    assert full_first.index.tolist() == [0, 2, 3, 4]

    # Subset duplicates on "id" with keep="last" keeps indices 1, 2, 4.
    sub_last, rep_last = apply_duplicate_handling(
        df, operation="drop_duplicates", subset=["id"], keep="last"
    )
    assert rep_last["removed_row_count"] == 2
    assert sub_last.index.tolist() == [1, 2, 4]

    # keep=False drops ALL duplicate occurrences on subset "id" -> only row 2 remains.
    sub_none, rep_none = apply_duplicate_handling(
        df, operation="drop_duplicates", subset=["id"], keep=False
    )
    assert rep_none["removed_row_count"] == 4
    assert sub_none.index.tolist() == [2]

    # preserve_duplicates keeps every row.
    preserved, rep_keep = apply_duplicate_handling(df, operation="preserve_duplicates")
    assert len(preserved) == 5
    assert rep_keep["removed_row_count"] == 0

    pd.testing.assert_frame_equal(df, snapshot)


def test_duplicate_validation_errors() -> None:
    df = pd.DataFrame({"a": [1, 1]})
    with pytest.raises(PreprocessingCompatibilityError):
        analyze_duplicates(df, subset=["missing_col"])
    with pytest.raises(PreprocessingConfigError):
        analyze_duplicates(df, keep="invalid")  # type: ignore[arg-type]
