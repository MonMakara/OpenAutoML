"""Step 1 tests: Hyperparameter optimization architecture, boundaries, and enums (AML-080)."""

import ast
from pathlib import Path

from app.ml_engine.optimization import (
    HARD_MAX_GRID_COMBINATIONS,
    HARD_MAX_TRIALS_TOTAL,
    SELECTION_BIAS_NOTE,
    TERMINAL_OPTIMIZATION_STATUSES,
    BudgetExceededError,
    OptimizationConfigError,
    OptimizationError,
    OptimizationMethod,
    OptimizationProfile,
    OptimizationRunStatus,
    OptunaUnavailableError,
    PruningStrategy,
    SearchSpaceError,
    TrialStatus,
)
from app.ml_engine.training.exceptions import TrainingError

OPT_PKG_DIR = Path(__file__).resolve().parent.parent / "app" / "ml_engine" / "optimization"
FORBIDDEN_IMPORTS = {
    "fastapi",
    "starlette",
    "sqlalchemy",
    "alembic",
    "pickle",
    "joblib",
    "subprocess",
    "shutil",
}


def test_optimization_package_stays_pure_and_framework_agnostic() -> None:
    py_files = sorted(OPT_PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 3
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS


def test_optimization_enums_limits_and_exception_hierarchy() -> None:
    assert OptimizationMethod.GRID_SEARCH.value == "grid_search"
    assert OptimizationMethod.RANDOM_SEARCH.value == "random_search"
    assert OptimizationMethod.OPTUNA_TPE.value == "optuna_tpe"
    assert OptimizationProfile.BALANCED.value == "balanced"
    assert PruningStrategy.MEDIAN.value == "median"
    assert TrialStatus.PRUNED.value == "pruned"
    assert OptimizationRunStatus.COMPLETED.value in TERMINAL_OPTIMIZATION_STATUSES
    assert OptimizationRunStatus.RUNNING.value not in TERMINAL_OPTIMIZATION_STATUSES
    assert HARD_MAX_TRIALS_TOTAL >= 100
    assert HARD_MAX_GRID_COMBINATIONS >= 100
    assert "selection bias" in SELECTION_BIAS_NOTE.lower()

    for exc_cls in (
        OptimizationError,
        SearchSpaceError,
        OptimizationConfigError,
        BudgetExceededError,
        OptunaUnavailableError,
    ):
        assert issubclass(exc_cls, TrainingError)
