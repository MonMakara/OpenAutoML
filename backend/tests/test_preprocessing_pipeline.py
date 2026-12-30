"""Tests for reusable pipeline builder, Stage A/B/C separation, and leakage prevention."""

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.preprocessing.pipeline_builder import (
    build_preprocessing_pipeline,
    prepare_training_rows,
)


def test_pipeline_separates_stage_a_rows_and_prevents_train_test_leakage() -> None:
    # Train has duplicate row, missing target, missing age, mean(age)=20, city in {A, B}.
    train_df = pd.DataFrame(
        {
            "age": [10.0, 20.0, 30.0, np.nan, 10.0, 25.0],
            "income": [100.0, 200.0, 300.0, 400.0, 100.0, 250.0],
            "city": ["A", "B", "A", "A", "A", "B"],
            "churn": ["no", "yes", "no", "yes", "no", None],
        }
    )
    # Test has wildly shifted distribution (age=500, missing age, unseen city "Z", extreme income).
    test_df = pd.DataFrame(
        {
            "age": [500.0, np.nan],
            "income": [99999.0, 200.0],
            "city": ["Z_unseen", "A"],
            "churn": ["yes", "no"],
        }
    )

    cfg = PreprocessingConfig(
        name="Full Leakage-Safe Pipeline",
        target_column="churn",
        steps=[
            PreprocessingStepConfig(id="s1", category="duplicates", operation="drop_duplicates"),
            PreprocessingStepConfig(
                id="s2", category="missing_values", operation="drop_missing_target"
            ),
            PreprocessingStepConfig(
                id="s3", category="missing_values", operation="impute_mean", columns=["age"]
            ),
            PreprocessingStepConfig(
                id="s4", category="encoding", operation="one_hot_encode", columns=["city"]
            ),
            PreprocessingStepConfig(
                id="s5", category="scaling", operation="standard_scale", columns=["age", "income"]
            ),
        ],
    )

    # Stage A runs ONLY on training data, keeping X_train and y_train strictly aligned.
    X_train, y_train, row_history = prepare_training_rows(train_df, cfg)
    assert len(X_train) == 4  # dropped 1 duplicate + 1 missing target
    assert y_train is not None and len(y_train) == len(X_train)
    assert list(X_train.index) == list(y_train.index)
    assert len(row_history) == 2

    # Stage B & C fit ONLY on X_train.
    pipe = build_preprocessing_pipeline(cfg)
    X_train_out = pipe.fit_transform(X_train, y_train)

    # Test data is NEVER row-dropped or refitted!
    X_test = test_df.drop(columns=["churn"])
    X_test_out = pipe.transform(X_test)
    assert len(X_test_out) == 2  # all test rows preserved
    assert list(X_test_out.columns) == list(X_train_out.columns) == pipe.get_feature_names_out()

    # Row 1 of test had missing age -> imputed with train mean (20.0) -> standard-scaled to exactly 0.0!
    assert np.isclose(X_test_out["age"].iloc[1], 0.0)

    # Unseen city "Z_unseen" produces all-zero one-hot columns without error.
    city_cols = [c for c in X_test_out.columns if c.startswith("city__")]
    assert X_test_out.loc[0, city_cols].sum() == 0.0

    # Inference contract clearly lists row-level vs inference-safe steps.
    contract = pipe.get_inference_contract()
    assert len(contract["stage_a_row_level_steps"]) == 2
    assert len(contract["stage_bc_inference_steps"]) == 3


def test_independent_cv_fold_pipelines_do_not_share_state() -> None:
    cfg = PreprocessingConfig(
        name="CV Isolation",
        steps=[
            PreprocessingStepConfig(
                id="s1", category="scaling", operation="standard_scale", columns=["x"]
            )
        ],
    )
    fold1 = pd.DataFrame({"x": [0.0, 10.0]})
    fold2 = pd.DataFrame({"x": [100.0, 200.0]})

    p1 = build_preprocessing_pipeline(cfg).fit(fold1)
    p2 = build_preprocessing_pipeline(cfg).fit(fold2)

    probe = pd.DataFrame({"x": [5.0]})
    assert np.isclose(p1.transform(probe)["x"].iloc[0], 0.0)  # fold1 mean = 5.0
    assert p2.transform(probe)["x"].iloc[0] < -2.0  # fold2 mean = 150.0
