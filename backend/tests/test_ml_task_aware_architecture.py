"""Step 1 tests: Task-aware supervised learning architecture helpers."""

import pytest

from app.ml_engine.training.common import (
    is_classification_problem,
    is_regression_problem,
    task_family_for_problem_type,
)


def test_task_family_dispatch_helpers() -> None:
    assert is_classification_problem("binary_classification") is True
    assert is_classification_problem("multiclass_classification") is True
    assert is_classification_problem("regression") is False
    assert is_regression_problem("regression") is True
    assert is_regression_problem("binary_classification") is False

    assert task_family_for_problem_type("binary_classification") == "classification"
    assert task_family_for_problem_type("multiclass_classification") == "classification"
    assert task_family_for_problem_type("regression") == "regression"

    with pytest.raises(ValueError, match="Unsupported supervised problem type"):
        task_family_for_problem_type("clustering")
