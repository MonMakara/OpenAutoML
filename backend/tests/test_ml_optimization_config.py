"""Step 3 tests: Optimization configuration schemas, cross-task guards, and grid budget caps."""

from pydantic import ValidationError
import pytest

from app.ml_engine.optimization.common import OptimizationMethod
from app.ml_engine.optimization.config import (
    OptimizationRunConfig,
    PortableOptimizationConfig,
    resolve_and_validate_optimization_config,
)
from app.ml_engine.optimization.exceptions import (
    BudgetExceededError,
    OptimizationConfigError,
)


def test_optimization_config_validates_classification_and_regression_cleanly() -> None:
    cls_cfg = OptimizationRunConfig(
        name="Tune Cls",
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["logistic_regression", "random_forest_classifier"],
        max_trials=20,
        max_trials_per_model=10,
    )
    spaces_cls = resolve_and_validate_optimization_config(
        cls_cfg, problem_type="binary_classification"
    )
    assert set(spaces_cls.keys()) == {"logistic_regression", "random_forest_classifier"}

    reg_cfg = OptimizationRunConfig(
        name="Tune Reg",
        method=OptimizationMethod.GRID_SEARCH,
        model_ids=["ridge_regressor"],
        baseline_strategy="median",
        target_transform={"method": "log1p"},
        max_grid_combinations=10,
    )
    spaces_reg = resolve_and_validate_optimization_config(reg_cfg, problem_type="regression")
    assert "ridge_regressor" in spaces_reg

    # Safe portable JSON round-trip
    portable = PortableOptimizationConfig(problem_type="regression", config=reg_cfg)
    reloaded = PortableOptimizationConfig.model_validate_json(portable.model_dump_json())
    assert reloaded.config.name == "Tune Reg"


def test_optimization_config_blocks_extra_fields_cross_task_and_excessive_grid() -> None:
    with pytest.raises(ValidationError):
        OptimizationRunConfig(name="Bad", exec_code="rm -rf /")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        OptimizationRunConfig(name="Bad ID", model_ids=["os.system"])

    # Cross-task mismatch
    bad_task = OptimizationRunConfig(
        name="Cross Task", model_ids=["ridge_regressor"], method=OptimizationMethod.RANDOM_SEARCH
    )
    with pytest.raises(OptimizationConfigError, match="cannot be used"):
        resolve_and_validate_optimization_config(bad_task, problem_type="binary_classification")

    # Target transform blocked on classification
    bad_tt = OptimizationRunConfig(
        name="Bad TT",
        model_ids=["logistic_regression"],
        target_transform={"method": "log1p"},
    )
    with pytest.raises(OptimizationConfigError, match="regression"):
        resolve_and_validate_optimization_config(bad_tt, problem_type="binary_classification")

    # Grid search exceeding max_grid_combinations rejected before execution
    huge_grid = OptimizationRunConfig(
        name="Too Big Grid",
        method=OptimizationMethod.GRID_SEARCH,
        model_ids=["random_forest_classifier"],
        max_grid_combinations=5,
    )
    with pytest.raises(BudgetExceededError, match="exceeding the configured max_grid_combinations"):
        resolve_and_validate_optimization_config(huge_grid, problem_type="binary_classification")
