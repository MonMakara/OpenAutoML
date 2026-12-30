"""Step 22: Performance & resource benchmarks for regression training (AML-070)."""

import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    ResourceConfig,
)
from app.ml_engine.training.comparison import refit_selected_regression_candidate
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TrainingRunConfig,
    validate_candidate_config,
)
from app.ml_engine.training.regression.diagnostics import DEFAULT_MAX_DIAGNOSTIC_POINTS
from app.ml_engine.training.runner import execute_regression_training_run
from app.services.training_artifact_store import TrainingArtifactStore


def _make_synthetic_regression(
    n_rows: int, n_num: int, *, nonlinear: bool = False
) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(2027)
    data: dict[str, object] = {}
    signal = np.zeros(n_rows, dtype=float)
    for j in range(n_num):
        col = rng.normal(0.0, 1.0, size=n_rows)
        data[f"num_{j}"] = col
        if j < 3:
            signal += (j + 1) * 2.5 * col
    if nonlinear:
        signal += 1.5 * np.sin(data["num_0"]) + 0.8 * (data["num_1"] ** 2)
    cats = np.asarray([f"cat_{i % 6}" for i in range(n_rows)])
    data["cat_region"] = cats
    cat_effect = np.where(cats == "cat_0", 4.0, np.where(cats == "cat_1", -2.5, 0.0))
    data["target"] = 50.0 + signal + cat_effect + rng.normal(0.0, 1.2, size=n_rows)

    df = pd.DataFrame(data)
    split_cut = int(n_rows * 0.8)
    manifest = {
        "train_indices": list(range(0, split_cut)),
        "validation_indices": [],
        "test_indices": list(range(split_cut, n_rows)),
    }
    return df, manifest


def test_regression_training_benchmarks_small_and_moderate_with_bounded_diagnostics(
    tmp_path: Path,
) -> None:
    """Measure real CPU timings, artifact footprint, and bounded diagnostic point caps."""
    df_small, m_small = _make_synthetic_regression(500, n_num=6, nonlinear=False)
    exp_small = ExperimentConfig(
        name="Reg Bench Small",
        target_column="target",
        problem_type="regression",
        selected_features=[c for c in df_small.columns if c != "target"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
        resources=ResourceConfig(profile="fast", max_cpu_workers=2, max_candidate_models=5),
    )

    t0 = time.perf_counter()
    res_small = execute_regression_training_run(
        df_small,
        experiment_config=exp_small,
        split_manifest=m_small,
        run_config=TrainingRunConfig(
            name="Reg Bench Fast 500",
            profile="fast",
            include_baseline=True,
            baseline_strategy="mean",
        ),
    )
    small_ms = (time.perf_counter() - t0) * 1000.0
    assert res_small["status"] == "completed"

    df_mod, m_mod = _make_synthetic_regression(2000, n_num=10, nonlinear=True)
    exp_mod = ExperimentConfig(
        name="Reg Bench Moderate",
        target_column="target",
        problem_type="regression",
        selected_features=[c for c in df_mod.columns if c != "target"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(
            primary_metric="rmse", additional_metrics=["mae", "r2"], averaging=None
        ),
        resources=ResourceConfig(profile="balanced", max_cpu_workers=2, max_candidate_models=6),
    )

    t1 = time.perf_counter()
    res_mod = execute_regression_training_run(
        df_mod,
        experiment_config=exp_mod,
        split_manifest=m_mod,
        run_config=TrainingRunConfig(
            name="Reg Bench Balanced 2000",
            profile="balanced",
            include_baseline=True,
            baseline_strategy="mean",
        ),
    )
    mod_ms = (time.perf_counter() - t1) * 1000.0
    assert res_mod["status"] == "completed"

    # Verify diagnostic payloads stay strictly capped (<= 500 points) on 1,600 training rows
    for cand in res_mod["candidates"]:
        diag = cand["diagnostics"]
        assert diag["available"] is True
        assert diag["original_observation_count"] == 1600
        assert diag["displayed_observation_count"] == DEFAULT_MAX_DIAGNOSTIC_POINTS
        assert diag["sampled"] is True
        assert len(diag["actual_vs_predicted"]) == DEFAULT_MAX_DIAGNOSTIC_POINTS

    # Measure RandomForestRegressor refit + compressed joblib artifact footprint
    rf_cand = validate_candidate_config(
        CandidateModelConfig(
            model_id="random_forest_regressor", hyperparameters={"n_estimators": 100}
        ),
        problem_type="regression",
    )
    t2 = time.perf_counter()
    refit = refit_selected_regression_candidate(
        df_mod, experiment_config=exp_mod, split_manifest=m_mod, candidate=rf_cand
    )
    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        refit,
        training_run_id="reg_bench_run",
        candidate_id="reg_bench_cand",
        experiment_id="reg_bench_exp",
        dataset_id="reg_bench_ds",
        dataset_checksum="b" * 64,
        split_id="reg_bench_spl",
    )
    refit_ms = (time.perf_counter() - t2) * 1000.0

    print(
        f"[M7 BENCH] cpu_count={os.cpu_count()} python={platform.python_version()} | "
        f"small_500_fast_3fold={small_ms:.1f}ms ({res_small['completed_candidates']} models) | "
        f"mod_2000_balanced_3fold={mod_ms:.1f}ms ({res_mod['completed_candidates']} models) | "
        f"rf_refit_save={refit_ms:.1f}ms artifact_bytes={stored.size_bytes}"
    )
    assert stored.size_bytes < 5_000_000
    assert small_ms < 15_000.0
    assert mod_ms < 30_000.0
