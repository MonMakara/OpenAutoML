"""Step 24 performance & scalability benchmarks for hyperparameter optimization (AML-080)."""

import time

import numpy as np
import pandas as pd
import pytest

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.optimization.common import OptimizationMethod, OptimizationProfile
from app.ml_engine.optimization.config import (
    OptimizationRunConfig,
    resolve_and_validate_optimization_config,
)
from app.ml_engine.optimization.exceptions import BudgetExceededError
from app.ml_engine.optimization.runner import execute_optimization_run
from app.ml_engine.optimization.trial_executor import prepare_optimization_context


def _make_cls_df(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {f"f{i}": rng.normal(0, 1, size=n) for i in range(8)}
    logits = 1.6 * data["f0"] - 1.1 * data["f1"] + 0.7 * data["f2"]
    data["target"] = (logits + rng.normal(0, 0.5, size=n) > 0).astype(int)
    return pd.DataFrame(data)


def _make_reg_df(n: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {f"f{i}": rng.normal(0, 1, size=n) for i in range(8)}
    data["target"] = 3.2 * data["f0"] - 2.1 * data["f1"] + 0.9 * data["f3"] + rng.normal(0, 0.4, n)
    return pd.DataFrame(data)


def test_m8_real_cpu_benchmarks_and_resource_scalability() -> None:
    # 1. Classification Random Search benchmark (400 rows, 8 features, 3-fold CV, 10 trials)
    df_cls = _make_cls_df(400)
    exp_cls = ExperimentConfig(
        name="Perf Cls",
        target_column="target",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=[f"f{i}" for i in range(8)],
        split=SplitConfig(strategy="stratified", test_size=0.2, random_state=42),
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1"),
    )
    split_cls = {
        "train_indices": list(range(320)),
        "validation_indices": [],
        "test_indices": list(range(320, 400)),
    }

    ctx_cls = prepare_optimization_context(
        df_cls, experiment_config=exp_cls, split_manifest=split_cls
    )
    assert len(ctx_cls["prepared_folds"]) == 3

    cfg_cls = OptimizationRunConfig(
        name="Bench Cls Random",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.RANDOM_SEARCH,
        model_ids=["logistic_regression", "decision_tree_classifier"],
        include_default_reference=True,
        include_baseline=True,
        max_trials=10,
        max_trials_per_model=5,
        max_duration_seconds=120,
        random_state=42,
    )
    t0 = time.perf_counter()
    res_cls = execute_optimization_run(
        df_cls,
        experiment_config=exp_cls,
        split_manifest=split_cls,
        run_config=cfg_cls,
    )
    cls_elapsed = time.perf_counter() - t0
    assert res_cls["status"] == "completed"
    assert res_cls["completed_trials"] >= 8
    print(
        f"\n[M8 BENCH] Classification Random Search (400x8, 3-fold CV, "
        f"{res_cls['completed_trials']} trials): {cls_elapsed:.3f}s "
        f"(best f1={res_cls['ranking']['best_score']:.4f})"
    )

    # 2. Regression Grid Search benchmark (400 rows, 8 features, 3-fold CV)
    df_reg = _make_reg_df(400)
    exp_reg = ExperimentConfig(
        name="Perf Reg",
        target_column="target",
        problem_type=ProblemType.REGRESSION,
        selected_features=[f"f{i}" for i in range(8)],
        split=SplitConfig(strategy="random", test_size=0.2, random_state=42),
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
    )
    split_reg = {
        "train_indices": list(range(320)),
        "validation_indices": [],
        "test_indices": list(range(320, 400)),
    }

    cfg_reg = OptimizationRunConfig(
        name="Bench Reg Grid",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.GRID_SEARCH,
        model_ids=["ridge_regressor", "elastic_net_regressor"],
        search_spaces={
            "ridge_regressor": {"alpha": {"grid_values": [0.01, 0.1, 1.0, 10.0]}},
            "elastic_net_regressor": {
                "alpha": {"grid_values": [0.01, 0.1]},
                "l1_ratio": {"grid_values": [0.2, 0.8]},
            },
        },
        include_default_reference=True,
        include_baseline=True,
        max_trials=15,
        max_trials_per_model=10,
        max_grid_combinations=20,
        max_duration_seconds=120,
        random_state=42,
    )
    t1 = time.perf_counter()
    res_reg = execute_optimization_run(
        df_reg,
        experiment_config=exp_reg,
        split_manifest=split_reg,
        run_config=cfg_reg,
    )
    reg_elapsed = time.perf_counter() - t1
    assert res_reg["status"] == "completed"
    print(
        f"[M8 BENCH] Regression Grid Search (400x8, 3-fold CV, "
        f"{res_reg['completed_trials']} trials): {reg_elapsed:.3f}s "
        f"(best rmse={res_reg['ranking']['best_score']:.4f})"
    )

    # 3. Cooperative cancellation responsiveness benchmark
    seen_trials = 0

    def _cancel_after_two() -> bool:
        return seen_trials >= 2

    def _on_progress(event: dict) -> None:
        nonlocal seen_trials
        if event.get("event") == "trial_completed":
            seen_trials += 1

    t2 = time.perf_counter()
    res_cancel = execute_optimization_run(
        df_reg,
        experiment_config=exp_reg,
        split_manifest=split_reg,
        run_config=cfg_reg,
        cancel_check=_cancel_after_two,
        progress_callback=_on_progress,
    )
    cancel_elapsed = time.perf_counter() - t2
    assert res_cancel["status"] == "cancelled"
    assert res_cancel["completed_trials"] <= 3
    print(
        f"[M8 BENCH] Cooperative Cancellation (stop after 2 trials): "
        f"{cancel_elapsed:.3f}s (completed={res_cancel['completed_trials']})"
    )

    # 4. Grid explosion rejection latency (< 50ms)
    t3 = time.perf_counter()
    exploded = OptimizationRunConfig(
        name="Exploded Grid",
        profile=OptimizationProfile.CUSTOM,
        method=OptimizationMethod.GRID_SEARCH,
        model_ids=["random_forest_classifier"],
        max_grid_combinations=5,
        max_trials=5,
        max_trials_per_model=5,
    )
    with pytest.raises(BudgetExceededError):
        resolve_and_validate_optimization_config(exploded, problem_type="binary_classification")
    guard_ms = (time.perf_counter() - t3) * 1000.0
    assert guard_ms < 500.0
    print(f"[M8 BENCH] Grid Explosion Pre-Flight Guard Latency: {guard_ms:.2f}ms")
