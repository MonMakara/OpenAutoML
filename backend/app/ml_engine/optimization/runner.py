"""End-to-end hyperparameter optimization runner orchestrating strategies, pruning, budgets & ranking."""

from collections.abc import Callable
import time
from typing import Any

import pandas as pd

from app.ml_engine.experiments.config import ExperimentConfig
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.optimization.budget import (
    OptimizationBudgetTracker,
    estimate_computational_work,
    validate_hard_resource_limits,
)
from app.ml_engine.optimization.common import (
    OptimizationMethod,
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.ml_engine.optimization.config import (
    OptimizationRunConfig,
    resolve_and_validate_optimization_config,
)
from app.ml_engine.optimization.grid_search import param_signature, plan_grid_search
from app.ml_engine.optimization.optuna_strategy import run_optuna_tpe_loop
from app.ml_engine.optimization.profiles import resolve_config_with_profile
from app.ml_engine.optimization.pruning import FoldStepPruner
from app.ml_engine.optimization.random_search import generate_random_search_trials
from app.ml_engine.optimization.ranking import rank_optimization_trials
from app.ml_engine.optimization.trial_executor import (
    execute_optimization_trial,
    prepare_optimization_context,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.common import is_regression_problem
from app.ml_engine.training.registry import ModelRegistry


def _baseline_model_and_params(
    run_config: OptimizationRunConfig, *, is_regression: bool
) -> tuple[str, dict[str, Any]]:
    if is_regression:
        strat = run_config.baseline_strategy or "mean"
        params: dict[str, Any] = {"strategy": strat}
        if strat == "quantile":
            params["quantile"] = run_config.baseline_quantile
        elif strat == "constant" and run_config.baseline_constant is not None:
            params["constant"] = run_config.baseline_constant
        return "dummy_regressor", params
    strat = run_config.baseline_strategy or "most_frequent"
    return "dummy_classifier", {"strategy": strat}


def execute_optimization_run(
    df: pd.DataFrame,
    *,
    experiment_config: ExperimentConfig,
    split_manifest: dict[str, Any],
    run_config: OptimizationRunConfig,
    preprocessing_config: PreprocessingConfig | None = None,
    existing_trials: list[dict[str, Any]] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    optuna_module: Any = None,
    registry: ModelRegistry = DEFAULT_MODEL_REGISTRY,
) -> dict[str, Any]:
    """Execute a complete, leakage-safe hyperparameter optimization run on permitted data only."""
    t0 = time.perf_counter()
    problem_type = experiment_config.problem_type.value
    is_reg = is_regression_problem(problem_type)
    primary_metric = experiment_config.metrics.primary_metric
    metric_spec = METRICS_REGISTRY.get(primary_metric)
    direction = metric_spec.direction if metric_spec is not None else "maximize"

    effective_cfg = resolve_config_with_profile(
        run_config, problem_type=problem_type, registry=registry
    )
    spaces = resolve_and_validate_optimization_config(
        effective_cfg, problem_type=problem_type, registry=registry
    )
    validate_hard_resource_limits(effective_cfg, experiment_config=experiment_config, spaces=spaces)
    work_estimate = estimate_computational_work(
        effective_cfg, experiment_config=experiment_config, spaces=spaces
    )
    context = prepare_optimization_context(
        df,
        experiment_config=experiment_config,
        split_manifest=split_manifest,
        preprocessing_config=preprocessing_config,
    )

    pruner = FoldStepPruner(
        effective_cfg.pruning,
        direction=direction,
        use_cv=context["use_cv"],
        cv_strategy=experiment_config.cross_validation.strategy if context["use_cv"] else None,
        total_folds=len(context["folds"]),
    )

    # Seed state from existing trials if resuming a prior interrupted/cancelled run.
    prior_trials = list(existing_trials or [])
    seen_signatures: set[str] = set()
    prior_search_by_model: dict[str, int] = {}
    prior_search_total = 0
    has_baseline_prior = False
    defaults_prior: set[str] = set()
    next_trial_number = 1

    for pt in prior_trials:
        next_trial_number = max(next_trial_number, int(pt.get("trial_number") or 0) + 1)
        mid = str(pt.get("model_id", ""))
        hp = pt.get("hyperparameters") or {}
        if pt.get("is_baseline"):
            has_baseline_prior = True
        elif pt.get("is_default_reference"):
            defaults_prior.add(mid)
            seen_signatures.add(param_signature(mid, hp))
        else:
            seen_signatures.add(param_signature(mid, hp))
            if pt.get("status") != TrialStatus.CANCELLED.value:
                prior_search_total += 1
                prior_search_by_model[mid] = prior_search_by_model.get(mid, 0) + 1
        if pt.get("status") == TrialStatus.COMPLETED.value and not pt.get("is_baseline"):
            pruner.record_completed_trial(
                pt.get("fold_results") or [], primary_metric=primary_metric
            )

    tracker = OptimizationBudgetTracker(
        max_trials=effective_cfg.max_trials,
        max_trials_per_model=effective_cfg.max_trials_per_model,
        max_duration_seconds=effective_cfg.max_duration_seconds,
        initial_trials_executed=prior_search_total,
        initial_trials_by_model=prior_search_by_model,
    )

    all_trials: list[dict[str, Any]] = list(prior_trials)
    new_trials: list[dict[str, Any]] = []
    run_warnings: list[str] = list(work_estimate.get("warnings") or [])
    if effective_cfg.pruning.enabled and not pruner.active and pruner.disabled_reason:
        run_warnings.append(pruner.disabled_reason)

    was_cancelled = False

    def _run_and_record(
        model_id: str,
        params: dict[str, Any],
        *,
        is_baseline: bool = False,
        is_default_ref: bool = False,
        extra_prune_cb: Callable[[int, float], bool] | None = None,
    ) -> dict[str, Any]:
        nonlocal next_trial_number, was_cancelled
        t_num = next_trial_number
        next_trial_number += 1

        if progress_callback is not None:
            progress_callback(
                {
                    "stage": (
                        OptimizationStage.BASELINE_EVALUATION.value
                        if (is_baseline or is_default_ref)
                        else OptimizationStage.OPTIMIZING.value
                    ),
                    "event": "trial_started",
                    "trial_number": t_num,
                    "model_id": model_id,
                    "current_fold": 0,
                    "total_folds": len(context["folds"]),
                    "budget": tracker.snapshot(),
                }
            )

        def _combined_prune(step_idx: int, running_mean: float) -> tuple[bool, str | None]:
            if is_baseline or is_default_ref:
                return False, None
            should, reason = pruner.should_prune(step_idx, running_mean)
            if should:
                return True, reason
            if extra_prune_cb is not None and extra_prune_cb(step_idx, running_mean):
                return (
                    True,
                    f"Pruned by Optuna pruner at fold {step_idx} (mean={running_mean:.4f}).",
                )
            return False, None

        def _on_fold(done_fold: int, tot_folds: int) -> None:
            if progress_callback is not None:
                progress_callback(
                    {
                        "stage": OptimizationStage.OPTIMIZING.value,
                        "event": "fold_completed",
                        "trial_number": t_num,
                        "model_id": model_id,
                        "current_fold": done_fold,
                        "total_folds": tot_folds,
                        "budget": tracker.snapshot(),
                    }
                )

        outcome = execute_optimization_trial(
            df,
            trial_number=t_num,
            model_id=model_id,
            hyperparameters=params,
            experiment_config=experiment_config,
            split_manifest=split_manifest,
            context=context,
            run_config=effective_cfg,
            is_baseline=is_baseline,
            is_default_reference=is_default_ref,
            cancel_check=cancel_check,
            step_prune_check=_combined_prune if (pruner.active or extra_prune_cb) else None,
            on_fold_complete=_on_fold,
            registry=registry,
        )

        if outcome["status"] == TrialStatus.CANCELLED.value:
            was_cancelled = True
        elif outcome["status"] == TrialStatus.COMPLETED.value and not is_baseline:
            pruner.record_completed_trial(
                outcome.get("fold_results") or [], primary_metric=primary_metric
            )

        tracker.record_outcome(
            model_id, outcome["status"], is_reference=(is_baseline or is_default_ref)
        )
        all_trials.append(outcome)
        new_trials.append(outcome)

        if progress_callback is not None:
            progress_callback(
                {
                    "stage": OptimizationStage.OPTIMIZING.value,
                    "event": "trial_completed",
                    "trial_number": t_num,
                    "model_id": model_id,
                    "trial_result": outcome,
                    "budget": tracker.snapshot(),
                }
            )
        return outcome

    # 1. Baseline evaluation (if enabled and not already recorded)
    if effective_cfg.include_baseline and not has_baseline_prior:
        if cancel_check is not None and cancel_check():
            was_cancelled = True
        else:
            b_mid, b_params = _baseline_model_and_params(effective_cfg, is_regression=is_reg)
            _run_and_record(b_mid, b_params, is_baseline=True)

    # 2. Default-parameter reference evaluations (apples-to-apples baseline per model)
    if effective_cfg.include_default_reference and not was_cancelled:
        for mid in spaces:
            if mid in defaults_prior:
                continue
            if cancel_check is not None and cancel_check():
                was_cancelled = True
                break
            if tracker.is_duration_exceeded():
                break
            def_params = registry.get(mid).default_hyperparameters()
            seen_signatures.add(param_signature(mid, def_params))
            _run_and_record(mid, def_params, is_default_ref=True)

    # 3. Search strategy execution
    if not was_cancelled and tracker.remaining_trials() > 0 and not tracker.is_duration_exceeded():
        if effective_cfg.method == OptimizationMethod.GRID_SEARCH:
            _, grid_iter = plan_grid_search(
                spaces,
                max_grid_combinations=effective_cfg.max_grid_combinations,
                max_trials_per_model=effective_cfg.max_trials_per_model,
                max_trials_total=effective_cfg.max_trials,
            )
            for mid, params in grid_iter:
                if cancel_check is not None and cancel_check():
                    was_cancelled = True
                    break
                sig = param_signature(mid, params)
                if sig in seen_signatures:
                    continue
                ok, _ = tracker.can_start_trial(mid)
                if not ok:
                    if tracker.remaining_trials() == 0 or tracker.is_duration_exceeded():
                        break
                    continue
                seen_signatures.add(sig)
                _run_and_record(mid, params)
                if was_cancelled:
                    break

        elif effective_cfg.method == OptimizationMethod.RANDOM_SEARCH:
            planned = generate_random_search_trials(
                spaces,
                max_trials=tracker.remaining_trials(),
                max_trials_per_model=effective_cfg.max_trials_per_model,
                random_state=effective_cfg.random_state + len(prior_trials),
                existing_signatures=seen_signatures,
            )
            for mid, params in planned:
                if cancel_check is not None and cancel_check():
                    was_cancelled = True
                    break
                ok, _ = tracker.can_start_trial(mid)
                if not ok:
                    if tracker.remaining_trials() == 0 or tracker.is_duration_exceeded():
                        break
                    continue
                seen_signatures.add(param_signature(mid, params))
                _run_and_record(mid, params)
                if was_cancelled:
                    break

        elif effective_cfg.method == OptimizationMethod.OPTUNA_TPE:

            def _optuna_eval(
                mid: str,
                params: dict[str, Any],
                prune_cb: Callable[[int, float], bool] | None,
            ) -> dict[str, Any]:
                ok, reason = tracker.can_start_trial(mid)
                if not ok:
                    return {
                        "status": TrialStatus.CANCELLED.value,
                        "primary_metric_value": None,
                        "error_message": reason,
                    }
                return _run_and_record(mid, params, extra_prune_cb=prune_cb)

            run_optuna_tpe_loop(
                spaces,
                direction=direction,
                max_trials=tracker.remaining_trials(),
                max_trials_per_model=effective_cfg.max_trials_per_model,
                random_state=effective_cfg.random_state + len(prior_trials),
                evaluate_fn=_optuna_eval,
                max_duration_seconds=max(
                    1.0, effective_cfg.max_duration_seconds - tracker.elapsed_seconds()
                ),
                cancel_check=cancel_check,
                pruning_enabled=effective_cfg.pruning.enabled and pruner.active,
                optuna_module=optuna_module,
            )

    if tracker.stop_reason and "Soft duration" in tracker.stop_reason:
        run_warnings.append(tracker.stop_reason)

    ranking = rank_optimization_trials(all_trials, primary_metric=primary_metric)

    n_completed_non_base = sum(
        1
        for tr in all_trials
        if tr.get("status") == TrialStatus.COMPLETED.value and not tr.get("is_baseline")
    )
    n_failed = sum(1 for tr in all_trials if tr.get("status") == TrialStatus.FAILED.value)
    n_pruned = sum(1 for tr in all_trials if tr.get("status") == TrialStatus.PRUNED.value)

    if was_cancelled:
        final_status = OptimizationRunStatus.CANCELLED.value
    elif n_completed_non_base > 0 and n_failed == 0:
        final_status = OptimizationRunStatus.COMPLETED.value
    elif n_completed_non_base > 0 and n_failed > 0:
        final_status = OptimizationRunStatus.PARTIALLY_COMPLETED.value
    else:
        final_status = OptimizationRunStatus.FAILED.value

    return {
        "status": final_status,
        "method": effective_cfg.method.value,
        "evaluation_source": context["evaluation_source"],
        "primary_metric": primary_metric,
        "direction": direction,
        "total_trials": len(all_trials),
        "completed_trials": sum(
            1 for tr in all_trials if tr.get("status") == TrialStatus.COMPLETED.value
        ),
        "failed_trials": n_failed,
        "pruned_trials": n_pruned,
        "work_estimate": work_estimate,
        "budget": tracker.snapshot(),
        "pruning_summary": pruner.summary(),
        "ranking": ranking,
        "trials": all_trials,
        "new_trials": new_trials,
        "warnings": run_warnings,
        "duration_seconds": round(time.perf_counter() - t0, 4),
    }
