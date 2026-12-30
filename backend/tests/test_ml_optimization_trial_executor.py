"""Step 7 tests: Shared trial execution engine across classification & regression + failure safety."""

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
)
from app.ml_engine.optimization.common import TrialStatus
from app.ml_engine.optimization.config import OptimizationRunConfig
from app.ml_engine.optimization.trial_executor import (
    execute_optimization_trial,
    prepare_optimization_context,
)


def test_shared_trial_executor_runs_classification_regression_and_captures_invalid_trial() -> None:
    rng = np.random.default_rng(7)
    n = 75
    x1 = rng.normal(0.0, 1.5, n)
    x2 = rng.uniform(-2.0, 2.0, n)
    y_cls = (x1 + 0.5 * x2 > 0.0).astype(int)
    y_reg = 3.0 * x1 - 1.5 * x2 + 20.0 + rng.normal(0.0, 0.3, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y_cls": y_cls, "y_reg": y_reg})
    manifest = {
        "train_indices": list(range(60)),
        "validation_indices": [],
        "test_indices": list(range(60, 75)),
    }

    # Classification trial
    cls_exp = ExperimentConfig(
        name="Trial Cls",
        target_column="y_cls",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1"),
    )
    cls_ctx = prepare_optimization_context(df, experiment_config=cls_exp, split_manifest=manifest)
    cls_cfg = OptimizationRunConfig(name="Cls Opt", model_ids=["logistic_regression"])
    cls_trial = execute_optimization_trial(
        df,
        trial_number=1,
        model_id="logistic_regression",
        hyperparameters={"C": 2.0, "solver": "lbfgs"},
        experiment_config=cls_exp,
        split_manifest=manifest,
        context=cls_ctx,
        run_config=cls_cfg,
    )
    assert cls_trial["status"] == TrialStatus.COMPLETED.value
    assert cls_trial["eligible_for_ranking"] is True
    assert cls_trial["successful_folds"] == 3
    assert cls_trial["primary_metric_value"] is not None

    # Regression trial with log1p target transform
    reg_exp = ExperimentConfig(
        name="Trial Reg",
        target_column="y_reg",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=["r2"], averaging=None),
    )
    reg_ctx = prepare_optimization_context(df, experiment_config=reg_exp, split_manifest=manifest)
    reg_cfg = OptimizationRunConfig(
        name="Reg Opt",
        model_ids=["ridge_regressor"],
        target_transform={"method": "log1p"},
    )
    reg_trial = execute_optimization_trial(
        df,
        trial_number=2,
        model_id="ridge_regressor",
        hyperparameters={"alpha": 0.5},
        experiment_config=reg_exp,
        split_manifest=manifest,
        context=reg_ctx,
        run_config=reg_cfg,
    )
    assert reg_trial["status"] == TrialStatus.COMPLETED.value
    assert reg_trial["eligible_for_ranking"] is True
    assert reg_trial["aggregated_metrics"]["r2"]["mean"] > 0.85

    # Invalid hyperparameter produces structured FAILED trial rather than crashing
    bad_trial = execute_optimization_trial(
        df,
        trial_number=3,
        model_id="ridge_regressor",
        hyperparameters={"alpha": -99.0},
        experiment_config=reg_exp,
        split_manifest=manifest,
        context=reg_ctx,
        run_config=reg_cfg,
    )
    assert bad_trial["status"] == TrialStatus.FAILED.value
    assert bad_trial["eligible_for_ranking"] is False
    assert bad_trial["error_message"] is not None
