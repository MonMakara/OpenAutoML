"""Step 22: Performance & resource benchmarks for classification training (AML-060)."""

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
from app.ml_engine.training.comparison import refit_selected_classification_candidate
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TrainingRunConfig,
    validate_candidate_config,
)
from app.ml_engine.training.runner import execute_classification_training_run
from app.services.training_artifact_store import ClassificationArtifactStore


def _make_synthetic_dataset(n_rows: int, n_num: int, n_classes: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(2026)
    data: dict[str, object] = {}
    signal = np.zeros(n_rows, dtype=float)
    for j in range(n_num):
        col = rng.normal(0.0, 1.0, size=n_rows)
        data[f"num_{j}"] = col
        if j < 3:
            signal += (j + 1) * 0.6 * col
    data["cat_region"] = [f"reg_{i % 6}" for i in range(n_rows)]
    if n_classes == 2:
        data["target"] = (signal > np.median(signal)).astype(int)
    else:
        qs = np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1])
        data["target"] = np.digitize(signal, qs)
    df = pd.DataFrame(data)
    split_cut = int(n_rows * 0.8)
    manifest = {
        "train_indices": list(range(0, split_cut)),
        "validation_indices": [],
        "test_indices": list(range(split_cut, n_rows)),
    }
    return df, manifest


def test_classification_training_benchmarks_small_and_moderate(tmp_path: Path) -> None:
    """Measure actual CPU timings and artifact sizes on small (500) and moderate (2,000) datasets."""
    df_small, m_small = _make_synthetic_dataset(500, n_num=6, n_classes=2)
    exp_small = ExperimentConfig(
        name="Bench Small",
        target_column="target",
        problem_type="binary_classification",
        selected_features=[c for c in df_small.columns if c != "target"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1"),
        resources=ResourceConfig(profile="fast", max_cpu_workers=2, max_candidate_models=5),
    )

    t0 = time.perf_counter()
    res_small = execute_classification_training_run(
        df_small,
        experiment_config=exp_small,
        split_manifest=m_small,
        run_config=TrainingRunConfig(name="Bench Fast 500", profile="fast", include_baseline=True),
    )
    small_ms = (time.perf_counter() - t0) * 1000.0
    assert res_small["status"] == "completed"

    df_mod, m_mod = _make_synthetic_dataset(2000, n_num=10, n_classes=3)
    exp_mod = ExperimentConfig(
        name="Bench Moderate",
        target_column="target",
        problem_type="multiclass_classification",
        selected_features=[c for c in df_mod.columns if c != "target"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1", averaging="macro"),
        resources=ResourceConfig(profile="balanced", max_cpu_workers=2, max_candidate_models=6),
    )

    t1 = time.perf_counter()
    res_mod = execute_classification_training_run(
        df_mod,
        experiment_config=exp_mod,
        split_manifest=m_mod,
        run_config=TrainingRunConfig(
            name="Bench Balanced 2000", profile="balanced", include_baseline=True
        ),
    )
    mod_ms = (time.perf_counter() - t1) * 1000.0
    assert res_mod["status"] == "completed"

    # Measure refit + compressed joblib artifact footprint on 2,000-row dataset.
    rf_cand = validate_candidate_config(
        CandidateModelConfig(
            model_id="random_forest_classifier", hyperparameters={"n_estimators": 100}
        ),
        problem_type="multiclass_classification",
    )
    t2 = time.perf_counter()
    refit = refit_selected_classification_candidate(
        df_mod, experiment_config=exp_mod, split_manifest=m_mod, candidate=rf_cand
    )
    store = ClassificationArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        refit,
        training_run_id="bench_run",
        candidate_id="bench_cand",
        experiment_id="bench_exp",
        dataset_id="bench_ds",
        dataset_checksum="a" * 64,
        split_id="bench_spl",
    )
    refit_ms = (time.perf_counter() - t2) * 1000.0

    print(
        f"[M6 BENCH] cpu_count={os.cpu_count()} python={platform.python_version()} | "
        f"small_500_fast_3fold={small_ms:.1f}ms ({res_small['completed_candidates']} models) | "
        f"mod_2000_balanced_3fold={mod_ms:.1f}ms ({res_mod['completed_candidates']} models) | "
        f"rf_refit_save={refit_ms:.1f}ms artifact_bytes={stored.size_bytes}"
    )
    assert stored.size_bytes < 5_000_000
    assert small_ms < 15_000.0
    assert mod_ms < 30_000.0
