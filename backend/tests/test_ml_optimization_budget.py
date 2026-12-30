"""Step 11 tests: Optimization budget manager, work estimation, hard vs soft limit enforcement."""

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
)
from app.ml_engine.optimization.budget import (
    OptimizationBudgetTracker,
    estimate_computational_work,
    validate_hard_resource_limits,
)
from app.ml_engine.optimization.common import OptimizationMethod, TrialStatus
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.search_spaces import get_model_search_space


def test_budget_work_estimation_and_hard_trial_enforcement() -> None:
    exp = ExperimentConfig(
        name="Budget Exp",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="repeated_kfold", n_splits=5, n_repeats=2
        ),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    spaces = {
        "ridge_regressor": get_model_search_space("ridge_regressor"),
        "lasso_regressor": get_model_search_space("lasso_regressor"),
    }
    cfg = OptimizationRunConfig(
        name="Budget Run",
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["ridge_regressor", "lasso_regressor"],
        max_trials=25,
        max_trials_per_model=15,
        include_baseline=True,
        include_default_reference=True,
        refit={"auto_refit_best": True},
    )
    validate_hard_resource_limits(cfg, experiment_config=exp, spaces=spaces)
    est = estimate_computational_work(cfg, experiment_config=exp, spaces=spaces)
    # 5 splits * 2 repeats = 10 folds per trial
    # 25 search trials * 10 = 250 search fits
    # 3 reference trials (1 baseline + 2 defaults) * 10 = 30 reference fits + 1 refit = 281
    assert est["folds_per_trial"] == 10
    assert est["estimated_search_fits"] == 250
    assert est["estimated_reference_fits"] == 30
    assert est["estimated_refit_fits"] == 1
    assert est["estimated_total_fits"] == 281
    assert len(est["warnings"]) >= 1

    # Tracker counts failed and pruned trials against budget to prevent runaway failure loops
    tracker = OptimizationBudgetTracker(
        max_trials=3, max_trials_per_model=2, max_duration_seconds=60.0
    )
    assert tracker.can_start_trial("ridge_regressor")[0] is True
    tracker.record_outcome("ridge_regressor", TrialStatus.COMPLETED.value)
    tracker.record_outcome("ridge_regressor", TrialStatus.FAILED.value)
    # Per-model limit (2) reached for ridge_regressor
    ok_ridge, reason_ridge = tracker.can_start_trial("ridge_regressor")
    assert ok_ridge is False and "Per-model" in (reason_ridge or "")

    # lasso_regressor can still take the 3rd total trial
    assert tracker.can_start_trial("lasso_regressor")[0] is True
    tracker.record_outcome("lasso_regressor", TrialStatus.PRUNED.value)
    assert tracker.remaining_trials() == 0
    ok_any, reason_any = tracker.can_start_trial("lasso_regressor")
    assert ok_any is False and "Hard total trial budget" in (reason_any or "")
