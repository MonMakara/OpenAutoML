"""Step 24: Comprehensive ML reliability and data-leakage audit for classification (AML-060)."""

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.storage import LocalStorageService
from app.ml_engine.experiments.config import (
    ClassImbalanceConfig,
    CrossValidationConfig,
    ExperimentConfig,
    MetricsConfig,
    SplitConfig,
)
from app.ml_engine.preprocessing.config import PreprocessingConfig, PreprocessingStepConfig
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.comparison import (
    rank_classification_candidates,
    refit_selected_classification_candidate,
)
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TrainingRunConfig,
    validate_candidate_config,
)
from app.ml_engine.training.cross_validation import (
    materialize_cv_folds,
    run_classification_cross_validation,
)
from app.ml_engine.training.runner import execute_classification_training_run
from app.services.training_artifact_store import ClassificationArtifactStore


def test_audit_distribution_shift_unseen_categories_and_zero_test_leakage() -> None:
    """Intentionally shifted validation/test distributions and unseen categories must never leak."""
    rng = np.random.default_rng(303)
    # Train (0..59): mean ~ 0, categories in {"A", "B"}
    # Val (60..79): shifted mean ~ 500, includes unseen category "UNSEEN_VAL"
    # Test (80..99): extreme values 1e9, unseen category "UNSEEN_TEST"
    df = pd.DataFrame(
        {
            "x_num": np.concatenate(
                [
                    rng.normal(0.0, 1.0, size=60),
                    rng.normal(500.0, 5.0, size=20),
                    np.full(20, 1e9),
                ]
            ),
            "x_cat": (["A", "B"] * 30) + (["A", "UNSEEN_VAL"] * 10) + (["UNSEEN_TEST"] * 20),
            "y": ["yes" if i % 2 == 0 else "no" for i in range(100)],
        }
    )
    df_copy = df.copy(deep=True)
    manifest = {
        "train_indices": list(range(0, 60)),
        "validation_indices": list(range(60, 80)),
        "test_indices": list(range(80, 100)),
    }
    prep_cfg = PreprocessingConfig(
        name="Shift Audit Prep",
        target_column="y",
        steps=[
            PreprocessingStepConfig(
                id="enc",
                category="encoding",
                operation="one_hot_encode",
                columns=["x_cat"],
                params={"handle_unknown": "ignore"},
            ),
            PreprocessingStepConfig(
                id="scl",
                category="scaling",
                operation="standard_scale",
                columns=["x_num"],
                params={},
            ),
        ],
    )
    exp_cfg = ExperimentConfig(
        name="Shift Audit",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x_num", "x_cat"],
        split=SplitConfig(
            mode="train_validation_test",
            strategy="random",
            train_size=0.6,
            validation_size=0.2,
            test_size=0.2,
        ),
        cross_validation=CrossValidationConfig(
            enabled=False, strategy="stratified_kfold", n_splits=3
        ),
        metrics=MetricsConfig(primary_metric="f1", averaging="binary", positive_label="yes"),
    )
    run_cfg = TrainingRunConfig(
        name="Shift Run",
        profile="custom",
        include_baseline=True,
        candidates=[CandidateModelConfig(model_id="logistic_regression")],
    )

    res1 = execute_classification_training_run(
        df,
        experiment_config=exp_cfg,
        split_manifest=manifest,
        run_config=run_cfg,
        preprocessing_config=prep_cfg,
    )

    # Perturb held-out test set dramatically — validation results must stay bit-for-bit identical.
    df_perturbed_test = df.copy(deep=True)
    df_perturbed_test.loc[80:, "x_num"] = -9e9
    df_perturbed_test.loc[80:, "y"] = "no"
    res2 = execute_classification_training_run(
        df_perturbed_test,
        experiment_config=exp_cfg,
        split_manifest=manifest,
        run_config=run_cfg,
        preprocessing_config=prep_cfg,
    )

    assert res1["status"] == "completed"
    assert res1["evaluation_source"] == "validation_partition"
    assert res1["candidates"][0]["is_baseline"] is True
    assert (
        res1["candidates"][1]["primary_metric_value"]
        == res2["candidates"][1]["primary_metric_value"]
    )
    pd.testing.assert_frame_equal(df, df_copy)


def test_audit_imbalanced_resampling_only_inside_training_folds() -> None:
    """Resampling (SMOTE) runs ONLY inside each CV training fold; validation folds keep natural counts."""
    rng = np.random.default_rng(404)
    n = 120
    # 85% majority (0), 15% minority (1) -> 102 vs 18
    y = np.array([1 if i % 7 == 0 else 0 for i in range(n)])
    X1 = rng.normal(0.0, 1.0, size=n) + y * 1.5
    X2 = rng.normal(0.0, 1.0, size=n) - y * 1.0
    df = pd.DataFrame({"f1": X1, "f2": X2, "y": y})
    manifest = {
        "train_indices": list(range(0, 96)),
        "validation_indices": [],
        "test_indices": list(range(96, 120)),
    }

    exp_cfg = ExperimentConfig(
        name="SMOTE Fold Audit",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["f1", "f2"],
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="stratified_kfold", n_splits=3, random_state=42
        ),
        metrics=MetricsConfig(primary_metric="pr_auc"),
        imbalance=ClassImbalanceConfig(strategy="smote", k_neighbors=3),
    )
    mgr = TargetLabelManager(problem_type="binary_classification").fit(df.iloc[:96]["y"])
    folds = materialize_cv_folds(df, exp_cfg, manifest, mgr)
    rf = validate_candidate_config(
        CandidateModelConfig(
            model_id="random_forest_classifier", hyperparameters={"n_estimators": 20}
        ),
        problem_type="binary_classification",
    )

    cv_res = run_classification_cross_validation(
        df, experiment_config=exp_cfg, folds=folds, candidate=rf, label_manager=mgr
    )
    assert cv_res["status"] == "completed"
    for fr in cv_res["fold_results"]:
        # Training fold was balanced by SMOTE
        rs = fr["resampling_summary"]
        assert rs["applied_resampling"] is True
        assert rs["training_only_verified"] is True
        assert rs["rows_after"] > rs["rows_before"]
        # Validation fold kept natural imbalanced support (majority >> minority)
        per_cls = fr["metrics"]["per_class"]
        assert per_cls["0"]["support"] > per_cls["1"]["support"] * 3
        assert per_cls["0"]["support"] + per_cls["1"]["support"] == fr["val_rows"]


def test_audit_temporal_cv_no_shuffle_svc_no_proba_honesty_and_artifact_repro(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(505)
    n = 80
    df = pd.DataFrame(
        {
            "ts": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
            "x1": rng.normal(0.0, 1.0, size=n),
            "x2": rng.normal(0.0, 1.0, size=n),
            "y": [int(i % 2) for i in range(n)],
        }
    )
    manifest = {
        "train_indices": list(range(0, 64)),
        "validation_indices": [],
        "test_indices": list(range(64, n)),
    }

    # 1. TimeSeriesSplit strictly ordered (no shuffle / no lookahead).
    exp_cfg = ExperimentConfig(
        name="Temporal Audit",
        target_column="y",
        problem_type="binary_classification",
        selected_features=["x1", "x2"],
        split=SplitConfig(strategy="chronological", shuffle=False, time_column="ts"),
        cross_validation=CrossValidationConfig(
            enabled=True, strategy="time_series_split", n_splits=3, shuffle=False, random_state=None
        ),
        metrics=MetricsConfig(primary_metric="log_loss"),
    )
    mgr = TargetLabelManager(problem_type="binary_classification").fit(df.iloc[:64]["y"])
    folds = materialize_cv_folds(df, exp_cfg, manifest, mgr)
    for f in folds:
        assert max(f.train_row_ids) < min(f.val_row_ids)

    # 2. SVC(probability=False) MUST report log_loss unavailable (ineligible for log_loss ranking).
    svc_no_prob = validate_candidate_config(
        CandidateModelConfig(model_id="svc", hyperparameters={"probability": False}),
        problem_type="binary_classification",
        primary_metric="log_loss",
    )
    lr = validate_candidate_config(
        CandidateModelConfig(model_id="logistic_regression"),
        problem_type="binary_classification",
        primary_metric="log_loss",
    )
    res_svc = run_classification_cross_validation(
        df, experiment_config=exp_cfg, folds=folds, candidate=svc_no_prob, label_manager=mgr
    )
    res_lr = run_classification_cross_validation(
        df, experiment_config=exp_cfg, folds=folds, candidate=lr, label_manager=mgr
    )
    assert res_svc["primary_metric_value"] is None
    assert res_svc["eligible_for_ranking"] is False
    assert res_lr["eligible_for_ranking"] is True

    ranked = rank_classification_candidates([res_svc, res_lr], primary_metric="log_loss")
    assert ranked["top_eligible_model_id"] == "logistic_regression"
    assert ranked["ineligible_count"] == 1

    # 3. Refitted artifact preserves preprocessing & reproduces predictions exactly.
    refit = refit_selected_classification_candidate(
        df, experiment_config=exp_cfg, split_manifest=manifest, candidate=lr
    )
    store = ClassificationArtifactStore(LocalStorageService(tmp_path / "storage"))
    stored = store.save_refit_artifact(
        refit,
        training_run_id="r1",
        candidate_id="c1",
        experiment_id="e1",
        dataset_id="d1",
        dataset_checksum="b" * 64,
        split_id="s1",
    )
    reloaded = store.load_verified_artifact(
        storage_key=stored.storage_key, expected_sha256=stored.sha256_checksum
    )
    X_te = df.iloc[64:70][["x1", "x2"]]
    assert np.array_equal(refit.fitted_pipeline.predict(X_te), reloaded["pipeline"].predict(X_te))
