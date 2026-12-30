"""Validated, strict Pydantic v2 schemas for hyperparameter optimization configurations."""

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml_engine.optimization.common import (
    DEFAULT_MAX_GRID_COMBINATIONS,
    DEFAULT_MAX_OPTIMIZATION_DURATION_SECONDS,
    DEFAULT_MAX_TRIALS_PER_MODEL,
    DEFAULT_MAX_TRIALS_TOTAL,
    HARD_MAX_GRID_COMBINATIONS,
    HARD_MAX_MODELS_PER_OPTIMIZATION,
    HARD_MAX_OPTIMIZATION_DURATION_SECONDS,
    HARD_MAX_TRIALS_PER_MODEL,
    HARD_MAX_TRIALS_TOTAL,
    HARD_MAX_WORKERS,
    OPTIMIZATION_SCHEMA_VERSION,
    OptimizationMethod,
    OptimizationProfile,
    PruningStrategy,
)
from app.ml_engine.optimization.exceptions import (
    BudgetExceededError,
    OptimizationConfigError,
)
from app.ml_engine.optimization.search_spaces import (
    ModelSearchSpace,
    apply_search_space_override,
    count_grid_combinations,
)
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.common import is_regression_problem, task_family_for_problem_type
from app.ml_engine.training.configuration import (
    BaselineStrategy,
    TargetTransformConfig,
)
from app.ml_engine.training.registry import ModelRegistry

_CLS_BASELINES = frozenset({"most_frequent", "prior", "stratified", "uniform"})
_REG_BASELINES = frozenset({"mean", "median", "quantile", "constant"})


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EarlyStoppingConfig(_StrictModel):
    """Leakage-safe estimator early stopping configuration (inner training split only)."""

    enabled: bool = False
    validation_fraction: float = Field(default=0.15, ge=0.05, le=0.30)
    n_iter_no_change: int = Field(default=10, ge=3, le=50)
    tol: float = Field(default=1e-4, ge=1e-7, le=0.1)


class PruningConfig(_StrictModel):
    """Optional intermediate-fold pruning configuration."""

    enabled: bool = False
    strategy: PruningStrategy = PruningStrategy.MEDIAN
    min_completed_trials: int = Field(default=5, ge=2, le=50)
    min_steps: int = Field(default=2, ge=1, le=10)
    percentile: float = Field(default=50.0, ge=10.0, le=90.0)


class RefitOptionsConfig(_StrictModel):
    """Development-only refit preferences for selected best trial."""

    auto_refit_best: bool = False
    include_validation_in_refit: bool = False


class OptimizationRunConfig(_StrictModel):
    """Authoritative, validated configuration for a hyperparameter optimization run."""

    schema_version: str = OPTIMIZATION_SCHEMA_VERSION
    name: str = Field(default="Hyperparameter Optimization Run", min_length=1, max_length=120)
    profile: OptimizationProfile = OptimizationProfile.BALANCED
    method: OptimizationMethod = OptimizationMethod.RANDOM_SEARCH
    model_ids: list[str] = Field(default_factory=list, max_length=HARD_MAX_MODELS_PER_OPTIMIZATION)
    search_spaces: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)
    include_default_reference: bool = True
    include_baseline: bool = True
    baseline_strategy: BaselineStrategy | None = None
    baseline_quantile: float = Field(default=0.5, ge=0.0, le=1.0)
    baseline_constant: float | None = None
    target_transform: TargetTransformConfig = Field(default_factory=TargetTransformConfig)
    max_trials: int = Field(default=DEFAULT_MAX_TRIALS_TOTAL, ge=1, le=HARD_MAX_TRIALS_TOTAL)
    max_trials_per_model: int = Field(
        default=DEFAULT_MAX_TRIALS_PER_MODEL, ge=1, le=HARD_MAX_TRIALS_PER_MODEL
    )
    max_grid_combinations: int = Field(
        default=DEFAULT_MAX_GRID_COMBINATIONS, ge=1, le=HARD_MAX_GRID_COMBINATIONS
    )
    max_duration_seconds: int = Field(
        default=DEFAULT_MAX_OPTIMIZATION_DURATION_SECONDS,
        ge=10,
        le=HARD_MAX_OPTIMIZATION_DURATION_SECONDS,
    )
    max_cpu_workers: int = Field(default=1, ge=1, le=HARD_MAX_WORKERS)
    random_state: int = Field(default=42, ge=0, le=2_147_483_647)
    pruning: PruningConfig = Field(default_factory=PruningConfig)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    refit: RefitOptionsConfig = Field(default_factory=RefitOptionsConfig)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Optimization run name cannot be empty.")
        return cleaned

    @field_validator("baseline_constant")
    @classmethod
    def _check_finite_constant(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("baseline_constant must be a finite number.")
        return value

    @field_validator("model_ids")
    @classmethod
    def _validate_model_ids(cls, values: list[str]) -> list[str]:
        deduped: list[str] = []
        for raw in values:
            cleaned = raw.strip()
            if not cleaned or any(ch in cleaned for ch in (".", "/", "\\", " ", ";", ":")):
                raise ValueError(f"Invalid model identifier '{raw}'.")
            if cleaned not in deduped:
                deduped.append(cleaned)
        return deduped


class PortableOptimizationConfig(_StrictModel):
    """Strict, safe JSON container for exporting/importing optimization settings."""

    schema_version: str = OPTIMIZATION_SCHEMA_VERSION
    problem_type: str = Field(..., min_length=1, max_length=32)
    config: OptimizationRunConfig


def resolve_and_validate_optimization_config(
    config: OptimizationRunConfig,
    *,
    problem_type: str,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, ModelSearchSpace]:
    """Validate optimization config against task family, model registry, and search budgets."""
    task_family = task_family_for_problem_type(problem_type)
    is_reg = is_regression_problem(problem_type)

    if not is_reg and config.target_transform.method != "none":
        raise OptimizationConfigError(
            "Target transformations are only supported for regression experiments."
        )

    if config.baseline_strategy is not None:
        allowed_bs = _REG_BASELINES if is_reg else _CLS_BASELINES
        if config.baseline_strategy not in allowed_bs:
            raise OptimizationConfigError(
                f"Baseline strategy '{config.baseline_strategy}' is not valid for {task_family}."
            )
        if is_reg and config.baseline_strategy == "constant" and config.baseline_constant is None:
            raise OptimizationConfigError(
                "Baseline strategy 'constant' requires a finite baseline_constant value."
            )

    if not config.model_ids:
        raise OptimizationConfigError(
            "At least one compatible non-baseline algorithm must be selected for optimization."
        )

    unknown_space_models = [m for m in config.search_spaces if m not in config.model_ids]
    if unknown_space_models:
        raise OptimizationConfigError(
            f"search_spaces contains unselected model(s): {', '.join(unknown_space_models)}."
        )

    resolved: dict[str, ModelSearchSpace] = {}
    total_grid_combos = 0
    for mid in config.model_ids:
        spec = registry.get(mid)
        if spec.task_family != task_family:
            raise OptimizationConfigError(
                f"Algorithm '{mid}' ({spec.task_family}) cannot be used with '{problem_type}'."
            )
        if problem_type not in spec.supported_problem_types:
            raise OptimizationConfigError(
                f"Algorithm '{mid}' does not support problem type '{problem_type}'."
            )
        space = apply_search_space_override(mid, config.search_spaces.get(mid), registry=registry)
        resolved[mid] = space
        if config.method == OptimizationMethod.GRID_SEARCH:
            combos = count_grid_combinations(space, max_cap=HARD_MAX_GRID_COMBINATIONS + 1)
            total_grid_combos += combos

    if config.method == OptimizationMethod.GRID_SEARCH:
        if total_grid_combos > config.max_grid_combinations:
            raise BudgetExceededError(
                f"Grid Search requires {total_grid_combos} valid parameter combinations across "
                f"selected models, exceeding the configured max_grid_combinations limit "
                f"({config.max_grid_combinations}). Narrow the search space or switch to "
                "Random Search / Optuna."
            )
        if total_grid_combos > HARD_MAX_GRID_COMBINATIONS:
            raise BudgetExceededError(
                f"Grid Search combination count ({total_grid_combos}) exceeds the hard system "
                f"cap ({HARD_MAX_GRID_COMBINATIONS})."
            )

    return resolved
