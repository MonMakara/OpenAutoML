"""Step 3 tests: Validated regression model configurations & cross-task rejection."""

import pytest

from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    TrainingRunConfig,
    resolve_training_candidates,
    validate_candidate_config,
)
from app.ml_engine.training.exceptions import ModelDependencyError, TrainingConfigError


def test_validate_regression_hyperparameters_and_cross_task_guards() -> None:
    rf = validate_candidate_config(
        CandidateModelConfig(
            model_id="random_forest_regressor",
            hyperparameters={"n_estimators": 80, "max_depth": 10, "criterion": "squared_error"},
        ),
        problem_type="regression",
        default_random_state=13,
    )
    assert rf.hyperparameters["n_estimators"] == 80
    assert rf.hyperparameters["max_depth"] == 10
    assert rf.random_state == 13

    # Cross-task guards: classifier blocked on regression, regressor blocked on classification.
    with pytest.raises(TrainingConfigError, match="does not support problem type"):
        validate_candidate_config(
            CandidateModelConfig(model_id="logistic_regression"),
            problem_type="regression",
        )
    with pytest.raises(TrainingConfigError, match="does not support problem type"):
        validate_candidate_config(
            CandidateModelConfig(model_id="ridge_regressor"),
            problem_type="binary_classification",
        )

    # DummyRegressor constant strategy requires constant value.
    with pytest.raises(TrainingConfigError, match="constant"):
        validate_candidate_config(
            CandidateModelConfig(
                model_id="dummy_regressor", hyperparameters={"strategy": "constant"}
            ),
            problem_type="regression",
        )

    # Optional unavailable regressor rejected cleanly.
    with pytest.raises(ModelDependencyError, match="xgboost"):
        validate_candidate_config(
            CandidateModelConfig(model_id="xgb_regressor"),
            problem_type="regression",
        )


def test_resolve_regression_profiles_baselines_and_target_transform_guard() -> None:
    resolved = resolve_training_candidates(
        TrainingRunConfig(
            name="Reg Fast",
            profile="fast",
            include_baseline=True,
            target_transform=TargetTransformConfig(method="log1p"),
        ),
        problem_type="regression",
        max_candidate_models=6,
    )
    assert resolved[0].model_id == "dummy_regressor"
    assert resolved[0].hyperparameters["strategy"] == "mean"
    assert len(resolved) == 4

    # Classification must reject target_transform != none and regression baseline strategies.
    with pytest.raises(TrainingConfigError, match="regression experiments only"):
        resolve_training_candidates(
            TrainingRunConfig(target_transform=TargetTransformConfig(method="log1p")),
            problem_type="binary_classification",
        )
    with pytest.raises(TrainingConfigError, match="not valid for regression"):
        resolve_training_candidates(
            TrainingRunConfig(baseline_strategy="most_frequent"),
            problem_type="regression",
        )
