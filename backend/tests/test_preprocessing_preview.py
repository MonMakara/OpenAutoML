"""Tests for isolated before-and-after exploratory preprocessing previews."""

import json

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.preprocessing.preview import generate_preprocessing_preview


def test_preview_returns_strict_json_before_after_comparison_without_mutating_df() -> None:
    df = pd.DataFrame(
        {
            "age": [20.0, 30.0, np.nan, 40.0, 20.0],
            "city": ["Austin", "Denver", "Austin", None, "Austin"],
            "churn": ["no", "yes", "no", "no", "no"],
        }
    )
    snapshot = df.copy(deep=True)

    cfg = PreprocessingConfig(
        name="Preview Test",
        target_column="churn",
        steps=[
            PreprocessingStepConfig(id="s1", category="duplicates", operation="drop_duplicates"),
            PreprocessingStepConfig(
                id="s2", category="missing_values", operation="impute_median", columns=["age"]
            ),
            PreprocessingStepConfig(
                id="s3",
                category="missing_values",
                operation="impute_most_frequent",
                columns=["city"],
            ),
            PreprocessingStepConfig(
                id="s4", category="encoding", operation="one_hot_encode", columns=["city"]
            ),
            PreprocessingStepConfig(
                id="s5", category="scaling", operation="standard_scale", columns=["age"]
            ),
        ],
    )

    preview = generate_preprocessing_preview(df, cfg, display_rows=5)
    assert preview["exploratory_preview_only"] is True
    assert preview["original_summary"]["row_count"] == 5
    assert preview["processed_summary"]["row_count"] == 4  # 1 duplicate dropped
    assert preview["original_summary"]["missing_cells"] == 2
    assert preview["processed_summary"]["missing_cells"] == 0
    assert len(preview["generated_features"]) >= 2  # one-hot city columns
    assert "city" in preview["excluded_features"]  # replaced by one-hot cols
    assert len(preview["numerical_distribution_changes"]) == 1
    assert preview["numerical_distribution_changes"][0]["column"] == "age"
    assert len(preview["transformation_history"]) == 5

    # Strict RFC 8259 JSON serialization check (no NaN/Infinity).
    dumped = json.dumps(preview, allow_nan=False)
    assert dumped

    # Original DataFrame must remain untouched.
    pd.testing.assert_frame_equal(df, snapshot)
