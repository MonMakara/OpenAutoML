"""Performance & scalability benchmarks for Milestone 9 evaluation engine (Step 30 / AML-090)."""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from app.ml_engine.evaluation.calibration import compute_calibration_analysis
from app.ml_engine.evaluation.classification_cm import compute_confusion_matrix_bundle
from app.ml_engine.evaluation.classification_errors import compute_classification_error_analysis
from app.ml_engine.evaluation.classification_report import compute_detailed_classification_report
from app.ml_engine.evaluation.common import (
    MAX_CURVE_POINTS,
    MAX_DIAGNOSTIC_SAMPLES,
    MAX_ERROR_EXAMPLES,
    MAX_REPORT_BYTES,
    EvaluationSourceType,
)
from app.ml_engine.evaluation.pr_analysis import compute_precision_recall_analysis
from app.ml_engine.evaluation.regression_advanced import compute_advanced_regression_diagnostics
from app.ml_engine.evaluation.regression_metrics import compute_comprehensive_regression_metrics
from app.ml_engine.evaluation.regression_residuals import compute_comprehensive_residual_diagnostics
from app.ml_engine.evaluation.reports import render_evaluation_report
from app.ml_engine.evaluation.roc_analysis import compute_roc_analysis
from app.ml_engine.evaluation.threshold_analysis import compute_threshold_analysis
from app.ml_engine.evaluation.uncertainty import compute_independent_bootstrap_ci
from app.ml_engine.training.classification.labels import TargetLabelManager


def test_vectorized_threshold_sweep_matches_naive_counts_exactly() -> None:
    """Verify O(N log N) prefix-sum threshold sweep matches brute-force boolean masks bit-for-bit."""
    rng = np.random.default_rng(7)
    # Include deliberate ties at 0.0, 0.5, 1.0
    scores = np.concatenate([rng.uniform(0.0, 1.0, size=400), np.array([0.0, 0.5, 0.5, 1.0])])
    y_true = rng.integers(0, 2, size=len(scores))
    proba = np.column_stack([1.0 - scores, scores])

    res = compute_threshold_analysis(
        y_true,
        classes=["neg", "pos"],
        positive_index=1,
        evaluation_source=EvaluationSourceType.VALIDATION_PARTITION,
        y_proba=proba,
        n_thresholds=51,
    )
    assert res["available"] is True
    for pt in res["points"]:
        thr = pt["threshold"]
        pred = scores >= thr
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum((~pred) & (y_true == 1)))
        tn = int(np.sum((~pred) & (y_true == 0)))
        assert pt["predicted_positive_count"] == tp + fp
        exp_prec = round(tp / (tp + fp), 6) if (tp + fp) > 0 else None
        exp_rec = round(tp / (tp + fn), 6) if (tp + fn) > 0 else None
        exp_spec = round(tn / (tn + fp), 6) if (tn + fp) > 0 else None
        assert pt["precision"] == exp_prec
        assert pt["recall"] == exp_rec
        assert pt["specificity"] == exp_spec


def test_benchmark_10k_binary_classification_evaluation_and_bounds() -> None:
    """Measure real CPU latency and payload bounds on 10,000-row binary classification."""
    rng = np.random.default_rng(42)
    n = 10_000
    p1 = np.clip(rng.beta(2.0, 3.0, size=n), 1e-4, 1.0 - 1e-4)
    y_true = (rng.uniform(size=n) < p1).astype(int)
    y_pred = (p1 >= 0.5).astype(int)
    y_proba = np.column_stack([1.0 - p1, p1])
    row_indices = np.arange(n, dtype=int)
    feat_df = pd.DataFrame(
        {
            "age": rng.integers(18, 80, size=n),
            "income": rng.normal(60_000, 15_000, size=n),
            "region": rng.choice(["north", "south", "east", "west"], size=n),
        }
    )

    lm = TargetLabelManager(problem_type="binary_classification", positive_label="1")
    lm.fit(pd.Series(["0", "1"]))

    t0 = time.perf_counter()
    report = compute_detailed_classification_report(
        y_true,
        y_pred,
        label_manager=lm,
        evaluation_source="validation_partition",
        y_proba=y_proba,
    )
    cm = compute_confusion_matrix_bundle(
        y_true,
        y_pred,
        classes=["0", "1"],
        positive_index=1,
        evaluation_source="validation_partition",
    )
    roc = compute_roc_analysis(
        y_true,
        classes=["0", "1"],
        positive_index=1,
        y_proba=y_proba,
        evaluation_source="validation_partition",
    )
    pr = compute_precision_recall_analysis(
        y_true,
        classes=["0", "1"],
        positive_index=1,
        y_proba=y_proba,
        evaluation_source="validation_partition",
    )
    cal = compute_calibration_analysis(
        y_true,
        classes=["0", "1"],
        positive_index=1,
        y_proba=y_proba,
        evaluation_source="validation_partition",
    )
    thr = compute_threshold_analysis(
        y_true,
        classes=["0", "1"],
        positive_index=1,
        evaluation_source=EvaluationSourceType.VALIDATION_PARTITION,
        y_proba=y_proba,
        n_thresholds=101,
    )
    errs = compute_classification_error_analysis(
        row_indices,
        y_true,
        y_pred,
        classes=["0", "1"],
        positive_index=1,
        y_proba=y_proba,
        feature_df=feat_df,
        evaluation_source="validation_partition",
    )
    boot = compute_independent_bootstrap_ci(
        y_true,
        y_pred,
        metric_name="accuracy",
        metric_fn=lambda yt, yp: float(accuracy_score(yt, yp)),
        evaluation_source=EvaluationSourceType.VALIDATION_PARTITION,
        split_strategy="stratified",
        n_bootstrap=200,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"\n[M9 BENCH] 10k binary classification full suite (incl. 200-sample bootstrap): "
        f"{elapsed_ms:.1f} ms | ROC pts={len(roc['curves'][0]['points'])} "
        f"(from {roc['curves'][0]['total_curve_points']}) | "
        f"PR pts={len(pr['curves'][0]['points'])} | "
        f"error examples={len(errs['examples'])}"
    )

    assert report["n_observations"] == n
    assert cm["total_observations"] == n
    assert len(roc["curves"][0]["points"]) <= MAX_CURVE_POINTS
    assert len(pr["curves"][0]["points"]) <= MAX_CURVE_POINTS
    assert cal["available"] is True
    assert len(thr["points"]) == 101
    assert len(errs["examples"]) <= MAX_ERROR_EXAMPLES
    assert boot["available"] is True
    assert elapsed_ms < 5000.0


def test_benchmark_10k_multiclass_10_class_evaluation() -> None:
    """Measure real CPU latency for 10,000-row 10-class multiclass OvR ROC/PR, CM & calibration."""
    rng = np.random.default_rng(123)
    n, k = 10_000, 10
    logits = rng.normal(0.0, 1.5, size=(n, k))
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    y_proba = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    y_true = np.array([rng.choice(k, p=row) for row in y_proba], dtype=int)
    y_pred = np.argmax(y_proba, axis=1)
    classes = [f"class_{i}" for i in range(k)]

    lm = TargetLabelManager(problem_type="multiclass_classification")
    lm.fit(pd.Series(classes))

    t0 = time.perf_counter()
    report = compute_detailed_classification_report(
        y_true,
        y_pred,
        label_manager=lm,
        evaluation_source="validation_partition",
        y_proba=y_proba,
    )
    cm = compute_confusion_matrix_bundle(
        y_true, y_pred, classes=classes, evaluation_source="validation_partition"
    )
    roc = compute_roc_analysis(
        y_true, classes=classes, y_proba=y_proba, evaluation_source="validation_partition"
    )
    pr = compute_precision_recall_analysis(
        y_true, classes=classes, y_proba=y_proba, evaluation_source="validation_partition"
    )
    cal = compute_calibration_analysis(
        y_true, classes=classes, y_proba=y_proba, evaluation_source="validation_partition"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"\n[M9 BENCH] 10k 10-class multiclass suite (report+CM+OvR ROC/PR+cal): "
        f"{elapsed_ms:.1f} ms | curves={len(roc['curves'])}"
    )

    assert report["n_observations"] == n
    assert len(cm["displayed_classes"]) == k
    assert len(roc["curves"]) == k
    assert all(len(c["points"]) <= MAX_CURVE_POINTS for c in roc["curves"])
    assert all(len(c["points"]) <= MAX_CURVE_POINTS for c in pr["curves"])
    assert cal["available"] is True
    assert elapsed_ms < 5000.0


def test_benchmark_10k_regression_evaluation_and_reports() -> None:
    """Measure real CPU latency for 10,000-row regression diagnostics & 4-format report rendering."""
    rng = np.random.default_rng(99)
    n = 10_000
    y_true = rng.normal(100.0, 25.0, size=n)
    y_pred = y_true + rng.normal(0.0, 4.5, size=n)
    row_indices = np.arange(n, dtype=int)
    feat_df = pd.DataFrame(
        {
            "area": rng.normal(1500, 300, size=n),
            "segment": rng.choice(["A", "B", "C", "D"], size=n),
        }
    )

    t0 = time.perf_counter()
    reg_metrics = compute_comprehensive_regression_metrics(
        y_true, y_pred, evaluation_source="validation_partition", target_column="price"
    )
    res_diag = compute_comprehensive_residual_diagnostics(
        y_true, y_pred, evaluation_source="validation_partition"
    )
    adv_diag = compute_advanced_regression_diagnostics(
        row_indices,
        y_true,
        y_pred,
        evaluation_source="validation_partition",
        feature_df=feat_df,
        group_feature="segment",
    )
    reg_ms = (time.perf_counter() - t0) * 1000.0

    report_ctx = {
        "evaluation_id": "eval_bench_001",
        "evaluation_name": "Benchmark Regression Evaluation",
        "experiment_id": "exp_bench",
        "experiment_name": "Housing Benchmark",
        "evaluation_source": "validation_partition",
        "status": "completed",
        "evaluated_at": "2026-12-31T00:00:00Z",
        "dataset_id": "ds_bench",
        "dataset_name": "housing_10k.csv",
        "dataset_checksum": "a" * 64,
        "n_observations": n,
        "unique_observations": n,
        "problem_type": "regression",
        "target_column": "price",
        "selected_features": ["area", "segment"],
        "model_id": "random_forest_regressor",
        "display_name": "Random Forest Regressor",
        "artifact_id": "art_bench",
        "artifact_source": "training_run",
        "metrics_detailed": reg_metrics["metrics"],
        "hyperparameters": {"n_estimators": 100},
        "warnings": [],
        "insights": [],
    }
    t1 = time.perf_counter()
    sizes: dict[str, int] = {}
    for fmt in ("json", "csv", "html", "markdown"):
        raw, _media, _fname = render_evaluation_report(report_ctx, report_format=fmt)
        assert len(raw) <= MAX_REPORT_BYTES
        sizes[fmt] = len(raw)
    report_ms = (time.perf_counter() - t1) * 1000.0

    print(
        f"\n[M9 BENCH] 10k regression full diagnostics: {reg_ms:.1f} ms "
        f"(scatter={res_diag['displayed_observations']}/{res_diag['total_observations']}) | "
        f"4-format report render: {report_ms:.1f} ms (bytes={sizes})"
    )

    assert res_diag["available"] is True
    assert res_diag["sampled_for_display"] is True
    assert res_diag["displayed_observations"] <= MAX_DIAGNOSTIC_SAMPLES
    assert adv_diag["available"] is True
    assert adv_diag["qq_plot"]["displayed_points"] <= 300
    assert reg_ms < 5000.0
    assert report_ms < 1000.0
