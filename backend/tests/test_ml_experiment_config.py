"""Tests for ML experiment configuration models and immutable snapshot isolation."""

from pydantic import ValidationError
import pytest

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    SplitConfig,
    build_immutable_snapshot,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig


def test_experiment_config_serialization_and_immutable_snapshot_isolation() -> None:
    prep_cfg = PreprocessingConfig(
        name="Prep v1",
        target_column="churn",
        steps=[
            PreprocessingStepConfig(
                id="s1", category="scaling", operation="standard_scale", columns=["age"]
            )
        ],
    )
    exp_cfg = ExperimentConfig(
        name="Churn Baseline",
        target_column="churn",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        split=SplitConfig(
            mode="train_validation_test", train_size=0.7, validation_size=0.15, test_size=0.15
        ),
    )

    snapshot = build_immutable_snapshot(
        experiment_id="exp-1",
        experiment_version=1,
        dataset_id="ds-1",
        dataset_checksum="a" * 64,
        experiment_config=exp_cfg,
        preprocessing_config_snapshot=prep_cfg,
    )
    assert len(snapshot.snapshot_sha256) == 64

    # Mutating original prep_cfg afterward must NOT alter the frozen snapshot.
    prep_cfg.name = "Prep v2 mutated"
    assert snapshot.preprocessing_config_snapshot is not None
    assert snapshot.preprocessing_config_snapshot.name == "Prep v1"

    # Snapshot object itself is frozen.
    with pytest.raises(ValidationError):
        snapshot.experiment_version = 99  # type: ignore[misc]

    # Round-trip JSON serialization.
    reloaded = ExperimentConfig.model_validate_json(exp_cfg.model_dump_json())
    assert reloaded == exp_cfg


def test_split_and_cv_config_validation_rejects_invalid_combinations() -> None:
    # Proportions not summing to 1.0
    with pytest.raises(ValidationError):
        SplitConfig(mode="train_test", train_size=0.7, test_size=0.2)

    # Chronological cannot shuffle
    with pytest.raises(ValidationError):
        SplitConfig(strategy="chronological", time_column="dt", shuffle=True)

    # Group strategy requires group_column
    with pytest.raises(ValidationError):
        SplitConfig(strategy="group", group_column=None)

    # Non-repeated CV cannot have n_repeats > 1
    with pytest.raises(ValidationError):
        CrossValidationConfig(strategy="kfold", n_repeats=3)

    # Time series CV cannot shuffle
    with pytest.raises(ValidationError):
        CrossValidationConfig(strategy="time_series_split", shuffle=True)
