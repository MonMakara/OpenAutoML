"""Step 32 ML reliability & statistical boundary audit tests (20 invariants — AML-090)."""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.database import DatabaseError, DatabaseManager
from app.core.migrations import upgrade_to_head
from app.core.storage import LocalStorageService
from app.ml_engine.evaluation.calibration import DevelopmentProbabilityCalibrator
from app.ml_engine.evaluation.classification_cm import compute_confusion_matrix_bundle
from app.ml_engine.evaluation.classification_report import compute_detailed_classification_report
from app.ml_engine.evaluation.common import (
    CalibrationMethod,
    EvaluationSourceType,
    EvaluationStatus,
)
from app.ml_engine.evaluation.comparison import ComparableModelEntry, compare_model_entries
from app.ml_engine.evaluation.exceptions import (
    ArtifactValidationError,
    EvaluationCompatibilityError,
    EvaluationSourceError,
)
from app.ml_engine.evaluation.held_out import (
    HeldOutEvaluationConfig,
    build_test_reuse_summary,
    execute_controlled_held_out_evaluation,
)
from app.ml_engine.evaluation.predictions import generate_trusted_predictions
from app.ml_engine.evaluation.regression_metrics import compute_comprehensive_regression_metrics
from app.ml_engine.evaluation.regression_residuals import compute_comprehensive_residual_diagnostics
from app.ml_engine.evaluation.reports import render_evaluation_report
from app.ml_engine.evaluation.roc_analysis import compute_roc_analysis
from app.ml_engine.evaluation.sources import (
    assert_source_allowed_for_purpose,
    resolve_partition_indices,
)
from app.ml_engine.evaluation.threshold_analysis import select_development_threshold
from app.ml_engine.evaluation.uncertainty import summarize_cv_fold_uncertainty
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.metrics import compute_classification_metrics
from app.ml_engine.training.exceptions import ArtifactIntegrityError
from app.ml_engine.training.regression.metrics import compute_regression_metrics
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.repositories.evaluation_repository import (
    ModelEvaluationCreateParams,
    SQLAlchemyEvaluationRepository,
)
from app.services.training_artifact_store import TrainingArtifactStore


def _make_cls_bundle_and_data() -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(101)
    n = 120
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    raw_y = np.where(1.2 * x1 - 0.8 * x2 + rng.normal(0.0, 0.3, size=n) > 0, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": raw_y})

    train_idx = list(range(0, 72))
    val_idx = list(range(72, 96))
    test_idx = list(range(96, 120))
    manifest = {
        "train_indices": train_idx,
        "validation_indices": val_idx,
        "test_indices": test_idx,
    }

    lm = TargetLabelManager(problem_type="binary_classification", positive_label="yes")
    lm.fit(df.iloc[train_idx]["target"])
    y_train = lm.transform(df.iloc[train_idx]["target"])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    pipe.fit(df.iloc[train_idx][["x1", "x2"]], y_train)

    bundle = {
        "pipeline": pipe,
        "label_manager": lm,
        "task_family": "classification",
        "metadata": {
            "task_family": "classification",
            "problem_type": "binary_classification",
            "dataset_checksum": "c" * 64,
            "input_features": ["x1", "x2"],
            "target_column": "target",
        },
    }
    return bundle, df, manifest


def test_invariants_01_to_05_dataset_untouched_checksum_artifact_zero_refit_disjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariants 1–5: dataset untouched, checksum verified, artifact verified, zero refit, disjoint."""
    bundle, df, manifest = _make_cls_bundle_and_data()

    # Invariant 1: Original dataset bytes/SHA-256 remain identical before and after evaluation
    csv_path = tmp_path / "original.csv"
    df.to_csv(csv_path, index=False)
    sha_before = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    df_copy = df.copy(deep=True)

    # Invariant 2: Dataset checksum mismatch is rejected
    with pytest.raises(ArtifactValidationError, match="checksum"):
        generate_trusted_predictions(
            bundle,
            df,
            manifest["test_indices"],
            target_column="target",
            problem_type="binary_classification",
            expected_dataset_checksum="d" * 64,
        )

    # Invariant 3: Artifact integrity verified before deserialization
    storage = LocalStorageService(base_dir=tmp_path / "storage")
    store = TrainingArtifactStore(storage=storage)
    saved = storage.save_stream(
        "models",
        io.BytesIO(b"corrupted-bytes"),
        extension=".joblib",
        max_file_size_bytes=1024 * 1024,
    )
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.load_verified_artifact(
            storage_key=saved.storage_key,
            expected_sha256="0" * 64,
        )

    # Invariant 4: Preprocessing & estimator `.fit()` are NEVER called during evaluation
    def _forbid_fit(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("fit() must never be invoked during evaluation")

    monkeypatch.setattr(StandardScaler, "fit", _forbid_fit)
    monkeypatch.setattr(LogisticRegression, "fit", _forbid_fit)

    res = execute_controlled_held_out_evaluation(
        bundle,
        df,
        dataset_id="ds_01",
        dataset_checksum="c" * 64,
        experiment_id="exp_01",
        experiment_snapshot_id=None,
        split_id="split_01",
        split_manifest=manifest,
        artifact_id="art_01",
        target_column="target",
        problem_type="binary_classification",
        config=HeldOutEvaluationConfig(confirmed_final_evaluation=True),
    )
    assert res["provenance"]["evaluation_source"] == "held_out_test"
    assert res["provenance"]["n_observations"] == len(manifest["test_indices"])
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == sha_before
    pd.testing.assert_frame_equal(df, df_copy)

    # Invariant 5: Overlapping train/test or val/test partitions are rejected to prevent leakage
    leaky_manifest = {
        "train_indices": [0, 1, 2, 10],
        "validation_indices": [3, 4],
        "test_indices": [10, 11, 12],
    }
    with pytest.raises(EvaluationCompatibilityError, match="overlapping"):
        resolve_partition_indices(leaky_manifest, EvaluationSourceType.HELD_OUT_TEST)


def test_invariants_06_to_10_held_out_boundaries_immutability_and_reuse_tracking(
    tmp_path: Path,
) -> None:
    """Invariants 6–10: tuning/threshold/calibration block test; immutable record; reuse tracked."""
    # Invariant 6: Hyperparameter tuning / model selection strictly excludes held-out test
    with pytest.raises(EvaluationSourceError):
        assert_source_allowed_for_purpose(EvaluationSourceType.HELD_OUT_TEST, purpose="tuning")
    with pytest.raises(EvaluationSourceError):
        assert_source_allowed_for_purpose(
            EvaluationSourceType.HELD_OUT_TEST, purpose="model_selection"
        )

    # Invariant 7: Threshold selection strictly excludes held-out test
    y_bin = np.array([0, 1] * 25)
    probs = np.column_stack([1.0 - np.linspace(0.1, 0.9, 50), np.linspace(0.1, 0.9, 50)])
    with pytest.raises(EvaluationSourceError):
        select_development_threshold(
            y_bin,
            classes=["no", "yes"],
            positive_index=1,
            evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
            y_proba=probs,
        )

    # Invariant 8: Calibration fitting strictly excludes held-out test
    cal = DevelopmentProbabilityCalibrator(method=CalibrationMethod.SIGMOID, n_classes=2)
    with pytest.raises(EvaluationSourceError):
        cal.fit(
            y_bin,
            evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
            y_proba=probs,
        )

    # Invariant 9: Completed held-out evaluation is immutable in persistence layer
    db_url = f"sqlite:///{tmp_path / 'inv9.db'}"
    upgrade_to_head(database_url=db_url)
    db = DatabaseManager(database_url=db_url)
    try:
        with db.session_scope() as session:
            ds = Dataset(
                display_name="Inv9 DS",
                original_filename="inv9.csv",
                storage_key="inv9.csv",
                file_format="csv",
                file_size_bytes=100,
                sha256_checksum="a" * 64,
                row_count=50,
                column_count=3,
                status="ready",
            )
            session.add(ds)
            session.flush()
            exp = Experiment(
                dataset_id=ds.id,
                dataset_checksum="a" * 64,
                name="Inv9 Exp",
                target_column="y",
                problem_type="binary_classification",
                status="ready_for_training",
                config_json="{}",
            )
            session.add(exp)
            session.flush()

            repo = SQLAlchemyEvaluationRepository(session)
            rec = repo.create(
                ModelEvaluationCreateParams(
                    experiment_id=exp.id,
                    snapshot_id=None,
                    dataset_id=ds.id,
                    dataset_checksum="a" * 64,
                    split_id="split_1",
                    training_run_id=None,
                    optimization_run_id=None,
                    candidate_or_trial_id=None,
                    artifact_id="art_1",
                    artifact_source="training",
                    model_id="logistic_regression",
                    display_name="Logistic Regression",
                    name="Final Test Eval",
                    problem_type="binary_classification",
                    evaluation_source=EvaluationSourceType.HELD_OUT_TEST.value,
                    primary_metric="f1",
                    idempotency_fingerprint="fp_inv9",
                    evaluation_config_json="{}",
                )
            )
            repo.update_fields(
                rec,
                status=EvaluationStatus.COMPLETED.value,
                primary_metric_value=0.88,
                is_immutable=True,
            )
            with pytest.raises((DatabaseError, ValueError), match="immutable"):
                repo.update_fields(rec, primary_metric_value=0.99)
    finally:
        db.dispose()

    # Invariant 10: Prior test usage tracked across different runs on same (dataset_id, split_id)
    reuse = build_test_reuse_summary(
        prior_evaluations=[
            {"evaluation_id": "ev_prior_1", "model_id": "logistic_regression"},
            {"evaluation_id": "ev_prior_2", "model_id": "random_forest_classifier"},
        ],
        split_id="split_1",
    )
    assert reuse["previously_evaluated"] is True
    assert reuse["prior_evaluation_count"] == 2
    assert "warning" in reuse and reuse["warning"]


def test_invariants_11_to_14_label_alignment_original_units_and_undefined_metrics() -> None:
    """Invariants 11–14: positive label, proba alignment, log1p original units, explicit None."""
    bundle, df, manifest = _make_cls_bundle_and_data()
    preds = generate_trusted_predictions(
        bundle,
        df,
        manifest["test_indices"],
        target_column="target",
        problem_type="binary_classification",
        expected_dataset_checksum="c" * 64,
    )

    # Invariant 11 & 12: Positive label preserved and proba columns aligned with classes
    lm: TargetLabelManager = bundle["label_manager"]
    assert preds.classes == list(lm.classes_)
    assert preds.positive_index == lm.positive_index_
    assert preds.classes[preds.positive_index] == "yes"
    assert preds.y_proba is not None
    assert preds.y_proba.shape == (len(preds.y_true), len(preds.classes))
    assert np.allclose(preds.y_proba.sum(axis=1), 1.0, atol=1e-6)

    cls_rep = compute_detailed_classification_report(
        preds.y_true,
        preds.y_pred,
        label_manager=lm,
        evaluation_source="held_out_test",
        y_proba=preds.y_proba,
    )
    assert cls_rep["positive_label"] == "yes"
    cm = compute_confusion_matrix_bundle(
        preds.y_true,
        preds.y_pred,
        classes=preds.classes,
        positive_index=preds.positive_index,
        evaluation_source="held_out_test",
    )
    assert cm["binary_breakdown"]["positive_class"] == "yes"

    # Invariant 13: Regression with log1p target transform produces predictions in original units
    rng = np.random.default_rng(55)
    x_reg = rng.uniform(1.0, 5.0, size=80)
    y_reg = np.exp(1.0 + 0.6 * x_reg) + rng.normal(0.0, 0.5, size=80)
    reg_df = pd.DataFrame({"x": x_reg, "price": y_reg})
    ttr = TransformedTargetRegressor(
        regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1
    )
    ttr.fit(reg_df.iloc[:60][["x"]], reg_df.iloc[:60]["price"])
    reg_bundle = {
        "pipeline": ttr,
        "task_family": "regression",
        "metadata": {
            "task_family": "regression",
            "problem_type": "regression",
            "dataset_checksum": "r" * 64,
            "input_features": ["x"],
            "target_column": "price",
            "target_transform": "log1p",
        },
    }
    reg_preds = generate_trusted_predictions(
        reg_bundle,
        reg_df,
        list(range(60, 80)),
        target_column="price",
        problem_type="regression",
        expected_dataset_checksum="r" * 64,
    )
    # Predictions must be in original scale (~5 to ~60), NOT log scale (~1.8 to ~4.1)
    assert float(np.mean(reg_preds.y_pred)) > 10.0
    reg_m = compute_comprehensive_regression_metrics(
        reg_preds.y_true, reg_preds.y_pred, evaluation_source="held_out_test"
    )
    assert reg_m["metrics"]["r2"]["value"] > 0.90

    # Invariant 14: Undefined metrics reported explicitly (None + reason)
    zero_reg = compute_comprehensive_regression_metrics(
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.array([0.1, 0.2, -0.1, 0.0]),
        evaluation_source="validation_partition",
    )
    assert zero_reg["metrics"]["mape"]["value"] is None
    assert zero_reg["metrics"]["mape"]["unavailable_reason"]
    assert zero_reg["metrics"]["r2"]["value"] is None
    assert zero_reg["metrics"]["r2"]["unavailable_reason"]

    no_proba_rep = compute_detailed_classification_report(
        preds.y_true,
        preds.y_pred,
        label_manager=lm,
        evaluation_source="validation_partition",
        y_proba=None,
    )
    assert no_proba_rep["metrics"]["log_loss"]["value"] is None
    assert no_proba_rep["metrics"]["log_loss"]["unavailable_reason"]

    single_cls_roc = compute_roc_analysis(
        np.zeros(10, dtype=int),
        classes=["no", "yes"],
        positive_index=1,
        y_proba=np.column_stack([np.full(10, 0.8), np.full(10, 0.2)]),
        evaluation_source="validation_partition",
    )
    assert single_cls_roc["available"] is False
    assert "single" in single_cls_roc["reason"].lower()


def test_invariants_15_to_20_comparison_uncertainty_sampling_reports_and_m6_m7_parity() -> None:
    """Invariants 15–20: exclusion, group separation, repeated-CV CIs, sampling, reports, parity."""
    # Invariants 15 & 16: Failed excluded from ranking; incompatible datasets/splits separated
    base_kwargs = dict(
        source_kind="training",
        run_id="run_1",
        run_name="Run 1",
        dataset_checksum="a" * 64,
        target_column="y",
        problem_type="binary_classification",
        evaluation_source="cross_validation",
        cv_strategy="stratified_kfold",
        cv_n_splits=5,
        averaging="binary",
        positive_label="1",
        n_observations=100,
        primary_metric="f1",
    )
    e_ok = ComparableModelEntry(
        entry_id="e1",
        model_id="logistic_regression",
        display_name="LogReg",
        label="LogReg",
        dataset_id="ds_A",
        split_id="split_A",
        metrics={"f1": 0.84},
        **base_kwargs,
    )
    e_failed = ComparableModelEntry(
        entry_id="e2",
        model_id="knn",
        display_name="KNN",
        label="KNN",
        dataset_id="ds_A",
        split_id="split_A",
        status="failed",
        eligible_for_ranking=False,
        ineligibility_reason="Fit error",
        metrics={"f1": None},
        **base_kwargs,
    )
    e_other_split = ComparableModelEntry(
        entry_id="e3",
        model_id="random_forest",
        display_name="RF",
        label="RF",
        dataset_id="ds_A",
        split_id="split_B",
        metrics={"f1": 0.91},
        **base_kwargs,
    )
    cmp_out = compare_model_entries([e_ok, e_failed, e_other_split])
    assert len(cmp_out["comparison_groups"]) == 2
    g_a = next(
        g
        for g in cmp_out["comparison_groups"]
        if g["comparability_context"]["split_id"] == "split_A"
    )
    assert len(g_a["ranked_candidates"]) == 1
    assert g_a["ranked_candidates"][0]["entry_id"] == "e1"
    assert len(g_a["excluded_candidates"]) == 1
    assert g_a["excluded_candidates"][0]["entry_id"] == "e2"

    # Invariant 17: Repeated CV dependence explicitly acknowledged; naive normal CIs omitted
    unc = summarize_cv_fold_uncertainty(
        [0.81, 0.83, 0.80, 0.82, 0.84, 0.79],
        metric_name="f1",
        is_repeated_cv=True,
        from_hyperparameter_optimization=True,
    )
    assert unc["confidence_interval"] is None
    assert unc["standard_error"] is None
    assert unc["is_repeated_cv"] is True
    assert any("repeated" in note.lower() for note in unc["notes"])

    # Invariant 18: Sampled scatter visualizations clearly labeled vs exact full-dataset stats
    rng = np.random.default_rng(18)
    y_true = rng.normal(50.0, 10.0, size=1200)
    y_pred = y_true + rng.normal(1.25, 2.0, size=1200)
    res_diag = compute_comprehensive_residual_diagnostics(
        y_true, y_pred, evaluation_source="validation_partition", max_scatter_points=200
    )
    assert res_diag["sampled_for_display"] is True
    assert res_diag["displayed_observations"] == 200
    assert res_diag["total_observations"] == 1200
    assert res_diag["summary_computed_on"] == "full_evaluation_partition"
    assert res_diag["residual_summary"]["mean"] == pytest.approx(
        float(np.mean(y_true - y_pred)), abs=1e-5
    )

    # Invariant 19: Reports preserve evaluation_source across all 4 formats
    rep_ctx = {
        "evaluation_id": "eval_inv19",
        "evaluation_name": "Invariant 19 Check",
        "experiment_id": "exp_1",
        "experiment_name": "Exp 1",
        "evaluation_source": "held_out_test",
        "status": "completed",
        "evaluated_at": "2026-12-31T00:00:00Z",
        "dataset_id": "ds_1",
        "dataset_name": "ds.csv",
        "dataset_checksum": "a" * 64,
        "n_observations": 50,
        "unique_observations": 50,
        "problem_type": "regression",
        "target_column": "y",
        "selected_features": ["x1"],
        "model_id": "ridge",
        "display_name": "Ridge",
        "artifact_id": "art_1",
        "artifact_source": "training",
        "primary_metric": "rmse",
        "primary_metric_value": 1.23,
        "metrics": {"rmse": {"value": 1.23, "direction": "minimize", "available": True}},
        "hyperparameters": {"alpha": 1.0},
        "warnings": [],
        "insights": [],
    }
    for fmt in ("json", "csv", "html", "markdown"):
        raw, _media, _fname = render_evaluation_report(rep_ctx, report_format=fmt)
        decoded = raw.decode("utf-8")
        assert "held_out_test" in decoded, f"evaluation_source missing from {fmt} report"
        if fmt == "json":
            parsed = json.loads(decoded)
            assert parsed["1_experiment_overview"]["evaluation_source"] == "held_out_test"

    # Invariant 20: Existing M6/M7 core metric engines match M9 wrappers exactly
    yt_c = np.array([0, 1, 1, 0, 1, 0])
    yp_c = np.array([0, 1, 0, 0, 1, 1])
    lm_c = TargetLabelManager(problem_type="binary_classification", positive_label="1")
    lm_c.fit(pd.Series(["0", "1"]))
    m6 = compute_classification_metrics(yt_c, yp_c, label_manager=lm_c)
    m9_c = compute_detailed_classification_report(
        yt_c, yp_c, label_manager=lm_c, evaluation_source="validation_partition"
    )
    assert m9_c["metrics"]["f1"]["value"] == pytest.approx(m6["values"]["f1"], abs=1e-6)
    assert m9_c["metrics"]["accuracy"]["value"] == pytest.approx(m6["values"]["accuracy"], abs=1e-6)

    yt_r = np.array([10.0, 20.0, 30.0, 40.0])
    yp_r = np.array([11.0, 19.0, 28.0, 43.0])
    m7 = compute_regression_metrics(yt_r, yp_r)
    m9_r = compute_comprehensive_regression_metrics(
        yt_r, yp_r, evaluation_source="validation_partition"
    )
    assert m9_r["metrics"]["rmse"]["value"] == pytest.approx(m7["values"]["rmse"], abs=1e-6)
    assert m9_r["metrics"]["r2"]["value"] == pytest.approx(m7["values"]["r2"], abs=1e-6)
