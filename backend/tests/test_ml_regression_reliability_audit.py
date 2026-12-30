"""Step 24: Comprehensive ML reliability, leakage & numerical correctness audit (AML-070)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import (
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.training.comparison import rank_candidates, refit_selected_candidate
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TargetTransformConfig,
    TrainingRunConfig,
    validate_candidate_config,
)
from app.ml_engine.training.cross_validation import materialize_cv_folds
from app.ml_engine.training.exceptions import TrainingCompatibilityError
from app.ml_engine.training.regression.metrics import compute_regression_metrics
from app.ml_engine.training.runner import execute_training_run
from app.services.training_artifact_store import TrainingArtifactStore


def test_reliability_zero_test_leakage_original_units_and_df_immutability(tmp_path: Path) -> None:
    """Verify bit-for-bit test-set perturbation invariance, original units, and artifact parity."""
    rng = np.random.default_rng(314)
    n = 100
    x1 = rng.uniform(1.0, 6.0, n)
    x2 = rng.normal(2.0, 1.5, n)
    cat = rng.choice(["north", "south", "east"], size=n)
    # Introduce missing values in features to test training-only imputation
    x2[5] = np.nan
    x2[40] = np.nan
    y = np.exp(0.35 * x1 + 0.1 * np.nan_to_num(x2, nan=2.0)) + 15.0 + rng.normal(0.0, 0.5, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "price": y})
    df_orig = df.copy(deep=True)

    manifest = {
        "train_indices": list(range(0, 80)),
        "validation_indices": [],
        "test_indices": list(range(80, 100)),
    }
    exp = ExperimentConfig(
        name="Reliability Audit",
        target_column="price",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1", "x2", "cat"],
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=4),
        metrics=MetricsConfig(
            primary_metric="rmse",
            additional_metrics=["mae", "r2", "mape", "smape", "rmsle"],
            averaging=None,
        ),
    )
    run_cfg = TrainingRunConfig(
        name="Reliability Run",
        profile="custom",
        include_baseline=True,
        baseline_strategy="mean",
        target_transform=TargetTransformConfig(method="log1p"),
        candidates=[
            CandidateModelConfig(model_id="ridge_regressor", hyperparameters={"alpha": 1.0}),
            CandidateModelConfig(
                model_id="random_forest_regressor", hyperparameters={"n_estimators": 30}
            ),
        ],
    )

    res_clean = execute_training_run(
        df, experiment_config=exp, split_manifest=manifest, run_config=run_cfg
    )
    # Original DataFrame must remain completely unmutated
    pd.testing.assert_frame_equal(df, df_orig)

    # Heavily corrupt held-out test rows (features & target)
    df_corrupt = df.copy(deep=True)
    df_corrupt.loc[80:, "x1"] = 1e9
    df_corrupt.loc[80:, "x2"] = -1e9
    df_corrupt.loc[80:, "price"] = 1e9
    res_corrupt = execute_training_run(
        df_corrupt, experiment_config=exp, split_manifest=manifest, run_config=run_cfg
    )

    assert res_clean["status"] == "completed"
    for c1, c2 in zip(res_clean["candidates"], res_corrupt["candidates"], strict=True):
        assert c1["primary_metric_value"] == c2["primary_metric_value"]
        assert c1["aggregated_metrics"] == c2["aggregated_metrics"]

    ranked = rank_candidates(res_clean["candidates"], primary_metric="rmse")
    assert ranked["direction"] == "minimize"
    assert ranked["top_model_beats_baseline"] is True

    # Refit + artifact persistence round-trip produces bit-for-bit identical original-unit predictions
    cand = validate_candidate_config(
        CandidateModelConfig(model_id="ridge_regressor", hyperparameters={"alpha": 1.0}),
        problem_type="regression",
    )
    refit1 = refit_selected_candidate(
        df,
        experiment_config=exp,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log1p"),
    )
    refit2 = refit_selected_candidate(
        df_corrupt,
        experiment_config=exp,
        split_manifest=manifest,
        candidate=cand,
        target_transform=TargetTransformConfig(method="log1p"),
    )
    probe = pd.DataFrame({"x1": [2.0, 5.0], "x2": [1.0, np.nan], "cat": ["north", "unseen_zone"]})
    p1 = refit1.fitted_pipeline.predict(probe)
    p2 = refit2.fitted_pipeline.predict(probe)
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)
    # Predictions must be in original price scale (> 15.0), not log1p space (~3.0)
    assert float(p1[0]) > 15.0 and float(p1[1]) > float(p1[0])

    store = TrainingArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        refit1,
        training_run_id="rel_run",
        candidate_id="rel_cand",
        experiment_id="rel_exp",
        dataset_id="rel_ds",
        dataset_checksum="d" * 64,
        split_id="rel_spl",
    )
    bundle = store.load_verified_artifact(
        storage_key=stored.storage_key,
        expected_sha256=stored.sha256_checksum,
        expected_dataset_checksum="d" * 64,
    )
    p_reloaded = bundle["pipeline"].predict(probe)
    np.testing.assert_allclose(p1, p_reloaded, rtol=1e-12, atol=1e-12)


def test_reliability_imbalance_rejection_and_exact_metric_edge_cases() -> None:
    df = pd.DataFrame({"x1": np.arange(30, dtype=float), "y": np.linspace(1.0, 30.0, 30)})
    manifest = {
        "train_indices": list(range(24)),
        "validation_indices": [],
        "test_indices": list(range(24, 30)),
    }
    bad_exp = ExperimentConfig(
        name="Bad Imb Reg",
        target_column="y",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        imbalance={"strategy": "smote"},
        cross_validation=CrossValidationConfig(enabled=True, strategy="kfold", n_splits=3),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    with pytest.raises(TrainingCompatibilityError, match="imbalance"):
        execute_training_run(
            df,
            experiment_config=bad_exp,
            split_manifest=manifest,
            run_config=TrainingRunConfig(name="Fail Imb", profile="fast"),
        )

    # Exact metric edge cases: negative R2 visible, MAPE undefined at 0, MSLE undefined for negative
    y_true = np.array([-2.0, 0.0, 2.0, 4.0])
    y_pred = np.array([4.0, 4.0, -2.0, -2.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["values"]["r2"] is not None and m["values"]["r2"] < 0.0
    assert m["values"]["mape"] is None
    assert m["values"]["msle"] is None
    assert m["values"]["rmsle"] is None
    assert "mape" in m["unavailable"]
    assert "msle" in m["unavailable"]


def test_reliability_group_and_chronological_splits_plus_classification_compat() -> None:
    n = 60
    df = pd.DataFrame(
        {
            "x1": np.linspace(0.0, 10.0, n),
            "grp": [f"G{i // 6}" for i in range(n)],
            "dt": pd.date_range("2025-01-01", periods=n, freq="D"),
            "y_reg": np.linspace(5.0, 25.0, n),
            "y_cls": [i % 2 for i in range(n)],
        }
    )
    manifest = {
        "train_indices": list(range(48)),
        "validation_indices": [],
        "test_indices": list(range(48, 60)),
    }

    # Group K-Fold zero leakage
    exp_grp = ExperimentConfig(
        name="Grp Audit",
        target_column="y_reg",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        split=SplitConfig(strategy="group", group_column="grp"),
        cross_validation=CrossValidationConfig(enabled=True, strategy="group_kfold", n_splits=4),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    for f in materialize_cv_folds(df, exp_grp, manifest):
        assert set(df.iloc[list(f.train_row_ids)]["grp"]).isdisjoint(
            set(df.iloc[list(f.val_row_ids)]["grp"])
        )

    # TimeSeriesSplit strict chronological ordering
    exp_ts = ExperimentConfig(
        name="TS Audit",
        target_column="y_reg",
        problem_type=ProblemType.REGRESSION,
        selected_features=["x1"],
        split=SplitConfig(strategy="chronological", time_column="dt", shuffle=False),
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="time_series_split", n_splits=4, shuffle=False
        ),
        metrics=MetricsConfig(primary_metric="rmse", additional_metrics=[], averaging=None),
    )
    for f in materialize_cv_folds(df, exp_ts, manifest):
        assert df.iloc[list(f.train_row_ids)]["dt"].max() < df.iloc[list(f.val_row_ids)]["dt"].min()

    # Classification backward compatibility on the shared dispatcher
    exp_cls = ExperimentConfig(
        name="Cls Compat",
        target_column="y_cls",
        problem_type=ProblemType.BINARY_CLASSIFICATION,
        selected_features=["x1"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1"),
    )
    cls_res = execute_training_run(
        df,
        experiment_config=exp_cls,
        split_manifest=manifest,
        run_config=TrainingRunConfig(
            name="Cls Compat Run",
            profile="custom",
            include_baseline=True,
            candidates=[CandidateModelConfig(model_id="logistic_regression")],
        ),
    )
    assert cls_res["status"] == "completed"
    assert cls_res["completed_candidates"] == 2
