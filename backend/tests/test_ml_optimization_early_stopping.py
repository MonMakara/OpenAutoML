"""Step 9 tests: Leakage-safe estimator early stopping (inner split, group/time guard, iteration tracking)."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.optimization.config import EarlyStoppingConfig, OptimizationRunConfig
from app.ml_engine.optimization.early_stopping import resolve_early_stopping_plan
from app.ml_engine.optimization.trial_executor import (
    execute_optimization_trial,
    prepare_optimization_context,
)


def test_early_stopping_disables_for_incompatible_models_groups_and_chronological_splits() -> None:
    es_cfg = EarlyStoppingConfig(enabled=True, validation_fraction=0.15, n_iter_no_change=5)

    # Random split + HGB -> active with inner training split
    exp_ok = ExperimentConfig(
        name="ES OK",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    plan_ok = resolve_early_stopping_plan(
        "hist_gradient_boosting_regressor",
        es_cfg,
        experiment_config=exp_ok,
        train_fold_row_count=80,
    )
    assert plan_ok.active is True
    assert plan_ok.protocol == "inner_training_split"
    assert plan_ok.estimator_overrides["early_stopping"] is True

    # Unsupported model -> disabled gracefully
    plan_unsup = resolve_early_stopping_plan(
        "ridge_regressor", es_cfg, experiment_config=exp_ok, train_fold_row_count=80
    )
    assert plan_unsup.active is False

    # Group split -> disabled to prevent group leakage
    exp_grp = ExperimentConfig(
        name="ES Group",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        split=SplitConfig(strategy="group", group_column="grp"),
        cross_validation=CrossValidationConfig(enabled=True, strategy="group_kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    plan_grp = resolve_early_stopping_plan(
        "hist_gradient_boosting_regressor",
        es_cfg,
        experiment_config=exp_grp,
        train_fold_row_count=80,
    )
    assert plan_grp.active is False
    assert "group or chronological" in plan_grp.reason.lower()


def test_early_stopping_executes_inside_training_fold_and_records_stopping_iteration() -> None:
    rng = np.random.default_rng(42)
    n = 150
    x1 = rng.normal(0.0, 2.0, n)
    x2 = rng.uniform(-3.0, 3.0, n)
    y = 3.0 * x1 - 1.5 * x2 + 10.0 + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    manifest = {
        "train_indices": list(range(120)),
        "validation_indices": [],
        "test_indices": list(range(120, 150)),
    }
    exp = ExperimentConfig(
        name="ES Trial",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )
    ctx = prepare_optimization_context(df, experiment_config=exp, split_manifest=manifest)
    cfg = OptimizationRunConfig(
        name="ES Run",
        model_ids=["hist_gradient_boosting_regressor"],
        early_stopping=EarlyStoppingConfig(
            enabled=True, validation_fraction=0.15, n_iter_no_change=5, tol=1e-3
        ),
    )
    res = execute_optimization_trial(
        df,
        trial_number=1,
        model_id="hist_gradient_boosting_regressor",
        hyperparameters={"max_iter": 200, "learning_rate": 0.1},
        experiment_config=exp,
        split_manifest=manifest,
        context=ctx,
        run_config=cfg,
    )
    assert res["status"] == "completed"
    assert res["early_stopping_info"]["active"] is True
    assert res["early_stopping_info"]["protocol"] == "inner_training_split"
    assert res["early_stopping_info"]["stopping_iteration"] is not None
    assert res["early_stopping_info"]["stopping_iteration"] <= 200
