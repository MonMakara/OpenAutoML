"""Tests for ML experiment architecture enums, bounds, and exceptions."""

from app.ml_engine.exceptions import DatasetError
from app.ml_engine.experiments import (
    EXPERIMENT_SCHEMA_VERSION,
    UNSUPPORTED_PROBLEM_TYPES,
    ExperimentCompatibilityError,
    ExperimentConfigError,
    ExperimentError,
    ExperimentStatus,
    ProblemType,
    SplitInfeasibleError,
)


def test_experiment_enums_and_honest_lifecycle_states() -> None:
    assert {p.value for p in ProblemType} == {
        "binary_classification",
        "multiclass_classification",
        "regression",
    }
    assert {s.value for s in ExperimentStatus} == {"draft", "invalid", "ready_for_training"}
    assert EXPERIMENT_SCHEMA_VERSION == "1.0"
    assert len(UNSUPPORTED_PROBLEM_TYPES) == 5
    assert issubclass(ExperimentError, DatasetError)
    assert issubclass(ExperimentConfigError, ExperimentError)
    assert issubclass(ExperimentCompatibilityError, ExperimentError)
    assert issubclass(SplitInfeasibleError, ExperimentError)
