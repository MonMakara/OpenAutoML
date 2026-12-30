"""Step 6 tests: Leakage-safe regression pipeline integration & imbalance rejection."""

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config
from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.factory import create_estimator
from app.ml_engine.training.regression.pipeline import RegressionTrainingPipeline


def test_regression_pipeline_prevents_leakage_handles_unseen_categories_and_rejects_imbalance() -> (
    None
):
    train_df = pd.DataFrame(
        {
            "sqft": [1000.0, 1200.0, 1400.0, 1600.0, 1000.0, np.nan, 1800.0, 2000.0],
            "hood": ["north", "south", "north", "south", "north", "north", "south", "north"],
        }
    )
    y_train = np.array([200.0, 240.0, 280.0, 320.0, 200.0, 260.0, 360.0, 400.0])

    val_normal = pd.DataFrame(
        {"sqft": [1500.0, np.nan, 1500.0], "hood": ["north", "unseen_zone", "north"]}
    )
    val_extreme = pd.DataFrame(
        {"sqft": [1e9, np.nan, 1e9], "hood": ["north", "unseen_zone", "north"]}
    )

    prep_cfg = PreprocessingConfig(
        name="Reg Prep",
        target_column="price",
        steps=[
            PreprocessingStepConfig(
                id="d1", category="duplicates", operation="drop_duplicates", columns=[], params={}
            ),
            PreprocessingStepConfig(
                id="m1",
                category="missing_values",
                operation="impute_median",
                columns=["sqft"],
                params={},
            ),
            PreprocessingStepConfig(
                id="e1",
                category="encoding",
                operation="one_hot_encode",
                columns=["hood"],
                params={"handle_unknown": "ignore"},
            ),
            PreprocessingStepConfig(
                id="s1", category="scaling", operation="standard_scale", columns=["sqft"], params={}
            ),
        ],
    )

    spec = DEFAULT_MODEL_REGISTRY.get("ridge_regressor")
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor"), problem_type="regression"
    )
    built = create_estimator(cand, problem_type="regression")

    # Reject class imbalance on regression explicitly.
    with pytest.raises(TrainingCompatibilityError, match="incompatible with regression"):
        RegressionTrainingPipeline(
            estimator=built.estimator,
            model_spec=spec,
            selected_features=["sqft", "hood"],
            target_column="price",
            imbalance_strategy="smote",
        )

    pipe = RegressionTrainingPipeline(
        estimator=built.estimator,
        model_spec=spec,
        selected_features=["sqft", "hood"],
        target_column="price",
        preprocessing_config=prep_cfg,
    ).fit(train_df, y_train)

    assert pipe.training_rows_before_prep_ == 8
    assert pipe.training_rows_after_prep_ == 7  # 1 duplicate row dropped on train ONLY.

    t1 = pipe.transform_features(val_normal)
    t2 = pipe.transform_features(val_extreme)
    assert t1.shape == (3, len(pipe.output_features_))
    assert np.allclose(t1[1], t2[1])
    preds = pipe.predict(val_normal)
    assert len(preds) == 3 and np.all(np.isfinite(preds))
