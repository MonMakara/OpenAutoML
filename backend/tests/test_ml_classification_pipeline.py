"""Step 5 tests: Leakage-safe classification training pipelines & sparse/dense safety."""

import numpy as np
import pandas as pd

from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.training.classification.factory import create_classification_estimator
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline
from app.ml_engine.training.configuration import CandidateModelConfig, validate_candidate_config


def test_classification_pipeline_fits_only_on_train_and_handles_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {
            "num": [10.0, 20.0, 30.0, 40.0, 10.0, np.nan, 50.0, 60.0],
            "cat": ["a", "b", "a", "b", "a", "a", "b", "a"],
        }
    )
    y_train = np.array([0, 1, 0, 1, 0, 0, 1, 0])

    val_normal = pd.DataFrame(
        {
            "num": [25.0, np.nan, 25.0],
            "cat": ["a", "brand_new_category", "a"],
        }
    )
    val_extreme = pd.DataFrame(
        {
            "num": [1e9, np.nan, 1e9],
            "cat": ["a", "brand_new_category", "a"],
        }
    )

    prep_cfg = PreprocessingConfig(
        name="Pipeline Prep",
        target_column="y",
        steps=[
            PreprocessingStepConfig(
                id="d1", category="duplicates", operation="drop_duplicates", columns=[], params={}
            ),
            PreprocessingStepConfig(
                id="m1",
                category="missing_values",
                operation="impute_median",
                columns=["num"],
                params={},
            ),
            PreprocessingStepConfig(
                id="e1",
                category="encoding",
                operation="one_hot_encode",
                columns=["cat"],
                params={"handle_unknown": "ignore"},
            ),
            PreprocessingStepConfig(
                id="s1", category="scaling", operation="standard_scale", columns=["num"], params={}
            ),
        ],
    )

    spec = DEFAULT_MODEL_REGISTRY.get("logistic_regression")
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="binary_classification",
    )
    built = create_classification_estimator(cand)

    pipe = ClassificationTrainingPipeline(
        estimator=built.estimator,
        model_spec=spec,
        selected_features=["num", "cat"],
        target_column="y",
        preprocessing_config=prep_cfg,
    ).fit(train_df, y_train)

    assert pipe.training_rows_before_prep_ == 8
    assert pipe.training_rows_after_prep_ == 7  # 1 duplicate row dropped on train ONLY.

    # Validation rows are NEVER dropped and missing values impute identically regardless of outliers.
    t_normal = pipe.transform_features(val_normal)
    t_extreme = pipe.transform_features(val_extreme)
    assert t_normal.shape == (3, len(pipe.output_features_))
    assert t_extreme.shape == (3, len(pipe.output_features_))
    assert np.allclose(t_normal[1], t_extreme[1])

    preds = pipe.predict(val_normal)
    probs = pipe.predict_proba(val_normal)
    assert len(preds) == 3
    assert probs is not None and probs.shape == (3, 2)


def test_classification_pipeline_dense_adapter_for_gaussian_nb_without_user_prep() -> None:
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0],
            "cat": ["red", "blue", "red", "green", "blue", "red", "green", "blue"],
        }
    )
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])

    spec = DEFAULT_MODEL_REGISTRY.get("gaussian_nb")
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="gaussian_nb"),
        problem_type="binary_classification",
    )
    pipe = ClassificationTrainingPipeline(
        estimator=create_classification_estimator(cand).estimator,
        model_spec=spec,
        selected_features=["num", "cat"],
        target_column="y",
        preprocessing_config=None,
    ).fit(df, y)

    assert pipe.output_is_sparse_ is False
    assert len(pipe.applied_adjustments_) >= 2  # Recorded median impute + onehot adapter.
    assert len(pipe.predict(df)) == 8
