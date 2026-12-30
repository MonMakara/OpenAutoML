"""Regression tests verifying strict pre-split vs post-split leakage boundaries."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.preparation_boundaries import (
    fit_preprocessing_on_training_partition,
    prepare_eligible_dataset,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig


def test_pre_split_eligibility_preserves_stable_row_ids_and_alignment() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "grp": ["g1", "g1", None, "g2", "g2", "g3", "g3", "g4", "g4", "g5", "g5", "g5"],
            "y": ["no", "yes", "no", "yes", None, "no", "yes", "no", "yes", "no", "yes", "no"],
        }
    )
    snap = df.copy(deep=True)

    view = prepare_eligible_dataset(
        df,
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x"],
        missing_target_policy="drop_rows",
        group_column="grp",
    )

    # Row 2 excluded for missing_group_value, Row 4 excluded for missing_target.
    assert view.excluded_rows == [
        {"row_position": 2, "reason": "missing_group_value"},
        {"row_position": 4, "reason": "missing_target"},
    ]
    assert len(view.eligible_row_ids) == 10
    assert list(view.X_eligible.index) == view.eligible_row_ids
    assert list(view.y_eligible.index) == view.eligible_row_ids
    assert view.groups_eligible is not None
    assert list(view.groups_eligible.index) == view.eligible_row_ids
    pd.testing.assert_frame_equal(df, snap)


def test_post_split_boundary_fits_only_on_train_and_never_drops_eval_rows() -> None:
    train_df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 10.0, np.nan],
            "y": [0, 1, 0, 0, 1],
        }
    )
    # Eval has a duplicate row AND an extreme shifted value + missing value.
    eval_df = pd.DataFrame(
        {
            "x": [9999.0, 9999.0, np.nan],
            "y": [1, 1, 0],
        }
    )
    prep_cfg = PreprocessingConfig(
        name="Boundary Test",
        target_column="y",
        steps=[
            PreprocessingStepConfig(id="s1", category="duplicates", operation="drop_duplicates"),
            PreprocessingStepConfig(
                id="s2", category="missing_values", operation="impute_mean", columns=["x"]
            ),
            PreprocessingStepConfig(
                id="s3", category="scaling", operation="standard_scale", columns=["x"]
            ),
        ],
    )

    X_tr, y_tr, X_ev, y_ev, _ = fit_preprocessing_on_training_partition(
        train_df, eval_df, prep_cfg, target_column="y"
    )
    # Training duplicate dropped (4 rows); eval duplicate NOT dropped (3 rows preserved).
    assert len(X_tr) == 4 and len(y_tr) == 4
    assert len(X_ev) == 3 and len(y_ev) == 3
    # Eval row 2 (NaN) was imputed with training mean (20.0) -> scaled to exactly 0.0!
    assert np.isclose(X_ev["x"].iloc[2], 0.0)
