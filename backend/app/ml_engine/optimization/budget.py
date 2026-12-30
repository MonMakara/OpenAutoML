"""Execution-layer optimization resource budget enforcement and computational work estimation."""

from collections import defaultdict
import time
from typing import Any

from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.optimization.common import (
    HARD_MAX_FOLDS,
    HARD_MAX_GRID_COMBINATIONS,
    HARD_MAX_MODELS_PER_OPTIMIZATION,
    HARD_MAX_OPTIMIZATION_DURATION_SECONDS,
    HARD_MAX_TRIALS_PER_MODEL,
    HARD_MAX_TRIALS_TOTAL,
    HARD_MAX_WORKERS,
    OptimizationMethod,
    TrialStatus,
)
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.exceptions import BudgetExceededError
from app.ml_engine.optimization.search_spaces import ModelSearchSpace, count_grid_combinations

BUDGET_ACCOUNTING_NOTE = (
    "Hard limits (total trials, per-model trials, grid combinations, model count, worker count, "
    "fold count) are strictly enforced before and during execution. Completed, failed, and pruned "
    "search trials count toward the trial budget to prevent runaway failure loops. Duration "
    "budgets are soft cooperative limits checked between trials and folds unless the isolated "
    "worker subprocess is explicitly cancelled."
)


def compute_folds_per_trial(experiment_config: ExperimentConfig) -> int:
    """Compute exact number of model fits required per evaluated trial."""
    cv = experiment_config.cross_validation
    if not cv.enabled:
        return 1
    repeats = (
        int(cv.n_repeats) if cv.strategy in ("repeated_kfold", "repeated_stratified_kfold") else 1
    )
    return int(cv.n_splits) * repeats


def validate_hard_resource_limits(
    run_config: OptimizationRunConfig,
    *,
    experiment_config: ExperimentConfig,
    spaces: dict[str, ModelSearchSpace],
) -> None:
    """Strictly enforce hard execution-layer caps before any trial starts."""
    if len(run_config.model_ids) > HARD_MAX_MODELS_PER_OPTIMIZATION:
        raise BudgetExceededError(
            f"Selected {len(run_config.model_ids)} models, exceeding hard limit "
            f"({HARD_MAX_MODELS_PER_OPTIMIZATION})."
        )
    if run_config.max_trials > HARD_MAX_TRIALS_TOTAL:
        raise BudgetExceededError(
            f"Requested max_trials={run_config.max_trials} exceeds hard limit ({HARD_MAX_TRIALS_TOTAL})."
        )
    if run_config.max_trials_per_model > HARD_MAX_TRIALS_PER_MODEL:
        raise BudgetExceededError(
            f"Requested max_trials_per_model={run_config.max_trials_per_model} exceeds hard limit "
            f"({HARD_MAX_TRIALS_PER_MODEL})."
        )
    if run_config.max_cpu_workers > HARD_MAX_WORKERS:
        raise BudgetExceededError(
            f"Requested max_cpu_workers={run_config.max_cpu_workers} exceeds hard limit ({HARD_MAX_WORKERS})."
        )
    if run_config.max_duration_seconds > HARD_MAX_OPTIMIZATION_DURATION_SECONDS:
        raise BudgetExceededError(
            f"Requested max_duration_seconds={run_config.max_duration_seconds} exceeds hard limit "
            f"({HARD_MAX_OPTIMIZATION_DURATION_SECONDS}s)."
        )
    cv = experiment_config.cross_validation
    if cv.enabled and cv.n_splits > HARD_MAX_FOLDS:
        raise BudgetExceededError(
            f"Cross-validation n_splits={cv.n_splits} exceeds optimization hard fold cap ({HARD_MAX_FOLDS})."
        )
    if run_config.method == OptimizationMethod.GRID_SEARCH:
        total_combos = sum(
            count_grid_combinations(sp, max_cap=HARD_MAX_GRID_COMBINATIONS + 1)
            for sp in spaces.values()
        )
        cap = min(run_config.max_grid_combinations, HARD_MAX_GRID_COMBINATIONS)
        if total_combos > cap:
            raise BudgetExceededError(
                f"Grid Search requires {total_combos} combinations, exceeding limit ({cap})."
            )


def estimate_computational_work(
    run_config: OptimizationRunConfig,
    *,
    experiment_config: ExperimentConfig,
    spaces: dict[str, ModelSearchSpace],
) -> dict[str, Any]:
    """Estimate total model fits (`trials * folds + reference evaluations + optional refit`)."""
    folds_per_trial = compute_folds_per_trial(experiment_config)
    if run_config.method == OptimizationMethod.GRID_SEARCH:
        planned_search_trials = min(
            run_config.max_trials,
            sum(
                min(
                    count_grid_combinations(sp, max_cap=HARD_MAX_GRID_COMBINATIONS + 1),
                    run_config.max_trials_per_model,
                )
                for sp in spaces.values()
            ),
        )
    else:
        planned_search_trials = min(
            run_config.max_trials,
            len(spaces) * run_config.max_trials_per_model,
        )

    reference_trials = (1 if run_config.include_baseline else 0) + (
        len(spaces) if run_config.include_default_reference else 0
    )
    search_fits = planned_search_trials * folds_per_trial
    reference_fits = reference_trials * folds_per_trial
    refit_fits = 1 if run_config.refit.auto_refit_best else 0
    total_fits = search_fits + reference_fits + refit_fits

    warnings: list[str] = []
    if total_fits >= 250:
        warnings.append(
            f"Estimated workload is {total_fits} model fits ({planned_search_trials} search trials "
            f"× {folds_per_trial} fold(s) + {reference_fits} reference fits). Consider lowering "
            "trial count or using the Fast profile on CPU laptops."
        )

    return {
        "planned_search_trials": planned_search_trials,
        "reference_trials": reference_trials,
        "folds_per_trial": folds_per_trial,
        "estimated_search_fits": search_fits,
        "estimated_reference_fits": reference_fits,
        "estimated_refit_fits": refit_fits,
        "estimated_total_fits": total_fits,
        "hard_limits": {
            "max_trials": run_config.max_trials,
            "max_trials_per_model": run_config.max_trials_per_model,
            "max_grid_combinations": run_config.max_grid_combinations,
            "max_cpu_workers": run_config.max_cpu_workers,
        },
        "soft_limits": {
            "max_duration_seconds": run_config.max_duration_seconds,
        },
        "accounting_note": BUDGET_ACCOUNTING_NOTE,
        "warnings": warnings,
    }


class OptimizationBudgetTracker:
    """Tracks live trial consumption and enforces hard trial limits & soft duration limits."""

    def __init__(
        self,
        *,
        max_trials: int,
        max_trials_per_model: int,
        max_duration_seconds: float,
        initial_trials_executed: int = 0,
        initial_trials_by_model: dict[str, int] | None = None,
    ) -> None:
        self._max_trials = int(max_trials)
        self._max_per_model = int(max_trials_per_model)
        self._max_duration = float(max_duration_seconds)
        self._t0 = time.perf_counter()
        self.total_executed = int(initial_trials_executed)
        self.by_model: dict[str, int] = defaultdict(int, initial_trials_by_model or {})
        self.completed = 0
        self.failed = 0
        self.pruned = 0
        self.cancelled = 0
        self.stop_reason: str | None = None

    def elapsed_seconds(self) -> float:
        return round(time.perf_counter() - self._t0, 4)

    def is_duration_exceeded(self) -> bool:
        if self.elapsed_seconds() >= self._max_duration:
            self.stop_reason = (
                f"Soft duration budget ({self._max_duration:.0f}s) reached after "
                f"{self.elapsed_seconds():.1f}s."
            )
            return True
        return False

    def can_start_trial(self, model_id: str) -> tuple[bool, str | None]:
        if self.total_executed >= self._max_trials:
            self.stop_reason = f"Hard total trial budget ({self._max_trials}) reached."
            return False, self.stop_reason
        if self.by_model[model_id] >= self._max_per_model:
            return False, f"Per-model trial limit ({self._max_per_model}) reached for '{model_id}'."
        if self.is_duration_exceeded():
            return False, self.stop_reason
        return True, None

    def record_outcome(self, model_id: str, status: str, *, is_reference: bool = False) -> None:
        if is_reference:
            return
        if status == TrialStatus.CANCELLED.value:
            self.cancelled += 1
            return
        # Completed, failed, and pruned search trials all consume search budget cleanly.
        self.total_executed += 1
        self.by_model[model_id] += 1
        if status == TrialStatus.COMPLETED.value:
            self.completed += 1
        elif status == TrialStatus.PRUNED.value:
            self.pruned += 1
        elif status == TrialStatus.FAILED.value:
            self.failed += 1

    def remaining_trials(self) -> int:
        return max(0, self._max_trials - self.total_executed)

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_executed": self.total_executed,
            "remaining_trials": self.remaining_trials(),
            "completed": self.completed,
            "failed": self.failed,
            "pruned": self.pruned,
            "cancelled": self.cancelled,
            "elapsed_seconds": self.elapsed_seconds(),
            "max_trials": self._max_trials,
            "max_trials_per_model": self._max_per_model,
            "max_duration_seconds": self._max_duration,
            "stop_reason": self.stop_reason,
        }
