"""Deterministic, evidence-based evaluation insights without external AI APIs (Step 19)."""

from typing import Any

from app.ml_engine.evaluation.common import DIAGNOSTIC_NON_CAUSAL_NOTE


def generate_evaluation_insights(
    *,
    problem_type: str,
    evaluation_source: str,
    classification_report: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
    regression_metrics: dict[str, Any] | None = None,
    regression_advanced: dict[str, Any] | None = None,
    baseline_comparison: dict[str, Any] | None = None,
    generalization: dict[str, Any] | None = None,
    test_reuse_summary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic, measurement-backed evaluation observations and investigation steps."""
    insights: list[dict[str, Any]] = []

    # 1. Baseline comparison insight
    if baseline_comparison is not None:
        prim = baseline_comparison.get("primary_comparison") or {}
        pm = str(baseline_comparison.get("primary_metric") or "primary_metric")
        beats = baseline_comparison.get("beats_baseline_on_primary")
        if beats is True:
            insights.append(
                {
                    "id": "baseline_outperformed",
                    "severity": "info",
                    "title": f"Model improves over baseline on {pm}",
                    "supporting_metric": pm,
                    "supporting_value": prim.get("candidate_value"),
                    "evaluation_source": evaluation_source,
                    "explanation": (
                        f"Measured {pm} ({prim.get('candidate_value')}) outperforms the "
                        f"{baseline_comparison.get('baseline_name', 'baseline')} "
                        f"({prim.get('baseline_value')}) by {prim.get('absolute_improvement')}."
                    ),
                    "limitations": (
                        "Outperforming a simple baseline confirms predictive signal above trivial "
                        "heuristics, but does not certify real-world deployment safety or fairness."
                    ),
                    "suggested_investigation": (
                        "Inspect per-class or target-range error distributions and generalization "
                        "gaps before finalizing model selection."
                    ),
                }
            )
        elif beats is False:
            insights.append(
                {
                    "id": "baseline_not_beaten",
                    "severity": "warning",
                    "title": f"Model did not outperform baseline on {pm}",
                    "supporting_metric": pm,
                    "supporting_value": prim.get("candidate_value"),
                    "evaluation_source": evaluation_source,
                    "explanation": (
                        f"Measured {pm} ({prim.get('candidate_value')}) failed to beat the "
                        f"baseline ({prim.get('baseline_value')})."
                    ),
                    "limitations": DIAGNOSTIC_NON_CAUSAL_NOTE,
                    "suggested_investigation": (
                        "Review feature informativeness, preprocessing choices, class imbalance, "
                        "or hyperparameter ranges on development data."
                    ),
                }
            )

    # 2. Classification: High accuracy masking low minority-class recall
    if classification_report is not None:
        acc = (classification_report.get("metrics") or {}).get("accuracy", {}).get("value")
        per_cls = classification_report.get("per_class") or []
        valid_rec = [r for r in per_cls if r.get("recall") is not None and r.get("support", 0) > 0]
        if acc is not None and valid_rec:
            worst = min(valid_rec, key=lambda r: float(r["recall"]))
            if float(acc) >= 0.80 and float(worst["recall"]) < 0.50:
                insights.append(
                    {
                        "id": "accuracy_masks_low_class_recall",
                        "severity": "warning",
                        "title": (
                            f"High accuracy ({float(acc):.3f}) masks low recall on class "
                            f"'{worst['class_label']}'"
                        ),
                        "supporting_metric": f"recall[{worst['class_label']}]",
                        "supporting_value": worst["recall"],
                        "evaluation_source": evaluation_source,
                        "explanation": (
                            f"Overall accuracy is {float(acc):.3f}, but recall for class "
                            f"'{worst['class_label']}' (support={worst['support']}) is only "
                            f"{float(worst['recall']):.3f}."
                        ),
                        "limitations": (
                            "Observed class recall reflects this evaluation partition only and "
                            "does not establish why those observations were misclassified."
                        ),
                        "suggested_investigation": (
                            "Inspect the confusion matrix, Precision-Recall curve, class-imbalance "
                            "handling, or development-only threshold tuning."
                        ),
                    }
                )

    # 3. Probability calibration observation
    if calibration and calibration.get("available"):
        ece = calibration.get("expected_calibration_error")
        if ece is not None and float(ece) >= 0.10:
            insights.append(
                {
                    "id": "poor_probability_calibration",
                    "severity": "warning",
                    "title": f"Predicted probabilities show notable miscalibration (ECE={float(ece):.3f})",
                    "supporting_metric": "expected_calibration_error",
                    "supporting_value": ece,
                    "evaluation_source": evaluation_source,
                    "explanation": (
                        f"Empirical Expected Calibration Error is {float(ece):.3f} with Brier "
                        f"score {calibration.get('brier_score')}, indicating predicted probabilities "
                        "deviate noticeably from observed event frequencies."
                    ),
                    "limitations": (
                        "Binned ECE depends on bin count and sample size; reliability curves "
                        "are noisy on small partitions."
                    ),
                    "suggested_investigation": (
                        "Consider fitting sigmoid or isotonic calibration strictly on permitted "
                        "development data if reliable probabilities are needed."
                    ),
                }
            )

    # 4. Regression: negative R² or concentrated target-range errors
    if regression_metrics is not None:
        r2_val = (regression_metrics.get("metrics") or {}).get("r2", {}).get("value")
        if r2_val is not None and float(r2_val) < 0.0:
            insights.append(
                {
                    "id": "negative_r_squared",
                    "severity": "warning",
                    "title": f"Negative R-squared ({float(r2_val):.4f}) detected",
                    "supporting_metric": "r2",
                    "supporting_value": r2_val,
                    "evaluation_source": evaluation_source,
                    "explanation": (
                        f"R² = {float(r2_val):.4f} means prediction squared errors exceed those "
                        "of simply predicting the evaluation target mean."
                    ),
                    "limitations": (
                        "R² is sensitive to extreme outliers and small sample variance; inspect "
                        "MAE and Median AE alongside R²."
                    ),
                    "suggested_investigation": (
                        "Inspect largest prediction errors, target transformations, outlier "
                        "clipping, or alternative regression algorithms on development data."
                    ),
                }
            )

    if regression_advanced and regression_advanced.get("available"):
        ranges = regression_advanced.get("error_by_target_range") or []
        if len(ranges) >= 2:
            worst_r = max(ranges, key=lambda r: float(r["rmse"]))
            best_r = min(ranges, key=lambda r: float(r["rmse"]))
            if float(best_r["rmse"]) > 0 and float(worst_r["rmse"]) / float(best_r["rmse"]) >= 2.0:
                insights.append(
                    {
                        "id": "target_range_error_concentration",
                        "severity": "info",
                        "title": (
                            f"Regression errors are concentrated in target range "
                            f"{worst_r['range_label']}"
                        ),
                        "supporting_metric": "rmse_by_target_range",
                        "supporting_value": worst_r["rmse"],
                        "evaluation_source": evaluation_source,
                        "explanation": (
                            f"RMSE in target range {worst_r['range_label']} ({worst_r['rmse']:.4f}, "
                            f"n={worst_r['count']}) is more than twice the RMSE in "
                            f"{best_r['range_label']} ({best_r['rmse']:.4f})."
                        ),
                        "limitations": (
                            "Target-range stratification is descriptive and does not prove a "
                            "causal mechanism."
                        ),
                        "suggested_investigation": (
                            "Inspect Residual vs. Predicted plots, consider log/Yeo-Johnson target "
                            "transforms for skewed targets, or review outliers in that range."
                        ),
                    }
                )

    # 5. Generalization variability / overfitting warnings forwarded cleanly
    if generalization:
        for w in generalization.get("warnings") or []:
            if w.get("category") in {"high_cv_variability", "potential_overfitting"}:
                insights.append(
                    {
                        "id": f"generalization_{w['category']}",
                        "severity": w.get("severity", "warning"),
                        "title": w["category"].replace("_", " ").title(),
                        "supporting_metric": generalization.get("primary_metric"),
                        "supporting_value": (w.get("measurements") or {}).get("cv_std")
                        or (w.get("measurements") or {}).get("directional_gap"),
                        "evaluation_source": evaluation_source,
                        "explanation": w.get("message", ""),
                        "limitations": generalization.get("caveat", DIAGNOSTIC_NON_CAUSAL_NOTE),
                        "suggested_investigation": (
                            "Compare simpler regularized models or inspect fold stability before "
                            "locking a final model."
                        ),
                    }
                )

    # 6. Held-out test reuse disclosure
    if test_reuse_summary and test_reuse_summary.get("previously_evaluated"):
        insights.append(
            {
                "id": "held_out_test_reused",
                "severity": "warning",
                "title": "Held-out test partition has prior evaluation history",
                "supporting_metric": "prior_test_evaluations",
                "supporting_value": test_reuse_summary.get("prior_evaluation_count"),
                "evaluation_source": evaluation_source,
                "explanation": test_reuse_summary.get("warning") or "",
                "limitations": test_reuse_summary.get("governance_note") or "",
                "suggested_investigation": (
                    "Avoid iterative model adjustments driven by held-out test scores; collect "
                    "fresh unseen data if independent final validation is required."
                ),
            }
        )

    if not insights:
        insights.append(
            {
                "id": "evaluation_summary_recorded",
                "severity": "info",
                "title": f"{problem_type.replace('_', ' ').title()} evaluation completed",
                "supporting_metric": "evaluation_source",
                "supporting_value": evaluation_source,
                "evaluation_source": evaluation_source,
                "explanation": (
                    f"Metrics and diagnostics were recorded strictly from '{evaluation_source}'."
                ),
                "limitations": DIAGNOSTIC_NON_CAUSAL_NOTE,
                "suggested_investigation": (
                    "Review metric tables, diagnostic charts, and baseline comparisons before "
                    "making modeling decisions."
                ),
            }
        )

    return insights
