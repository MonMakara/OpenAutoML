"""Step 3 tests: Model configuration and hyperparameter validation."""

import pytest

from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TrainingRunConfig,
    resolve_training_candidates,
    validate_candidate_config,
)
from app.ml_engine.training.exceptions import (
    ModelDependencyError,
    ModelNotFoundError,
    TrainingConfigError,
)


def test_validate_candidate_merges_defaults_and_rejects_bad_params() -> None:
    resolved = validate_candidate_config(
        CandidateModelConfig(
            model_id="random_forest_classifier",
            hyperparameters={"n_estimators": 50, "max_depth": 6},
        ),
        problem_type="binary_classification",
        default_random_state=17,
    )
    assert resolved.hyperparameters["n_estimators"] == 50
    assert resolved.hyperparameters["max_depth"] == 6
    assert resolved.hyperparameters["min_samples_split"] == 2
    assert resolved.random_state == 17

    # Unsupported hyperparameter rejected.
    with pytest.raises(TrainingConfigError, match="Unsupported hyperparameter"):
        validate_candidate_config(
            CandidateModelConfig(
                model_id="logistic_regression",
                hyperparameters={"evil_kwarg": "os.system('id')"},
            ),
            problem_type="binary_classification",
        )

    # Out-of-range parameter rejected.
    with pytest.raises(TrainingConfigError, match="<="):
        validate_candidate_config(
            CandidateModelConfig(
                model_id="random_forest_classifier",
                hyperparameters={"n_estimators": 50_000},
            ),
            problem_type="binary_classification",
        )

    # Bool must not pass as int.
    with pytest.raises(TrainingConfigError, match="integer"):
        validate_candidate_config(
            CandidateModelConfig(
                model_id="knn_classifier",
                hyperparameters={"n_neighbors": True},
            ),
            problem_type="binary_classification",
        )

    # Unknown model rejected.
    with pytest.raises(ModelNotFoundError):
        validate_candidate_config(
            CandidateModelConfig(model_id="nonexistent_algo"),
            problem_type="binary_classification",
        )


def test_reject_import_path_and_unavailable_optional_model() -> None:
    with pytest.raises(ValueError, match="Invalid model identifier"):
        CandidateModelConfig(model_id="sklearn.ensemble.RandomForestClassifier")

    with pytest.raises(ModelDependencyError, match="xgboost"):
        validate_candidate_config(
            CandidateModelConfig(model_id="xgb_classifier"),
            problem_type="binary_classification",
        )


def test_resolve_profile_candidates_includes_baseline_and_enforces_cap() -> None:
    run_cfg = TrainingRunConfig(profile="fast", include_baseline=True)
    resolved = resolve_training_candidates(
        run_cfg,
        problem_type="binary_classification",
        max_candidate_models=5,
    )
    assert resolved[0].model_id == "dummy_classifier"
    assert resolved[0].is_baseline is True
    assert len(resolved) <= 5

    # Custom profile with empty candidates rejected.
    with pytest.raises(TrainingConfigError, match="Custom training profile"):
        resolve_training_candidates(
            TrainingRunConfig(profile="custom", candidates=[]),
            problem_type="binary_classification",
        )
