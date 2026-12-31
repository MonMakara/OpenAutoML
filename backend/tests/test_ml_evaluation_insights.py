"""Step 19 tests: Deterministic, evidence-based evaluation insights (AML-090)."""

from app.ml_engine.evaluation.insights import generate_evaluation_insights


def test_evidence_based_insights_cover_classification_regression_calibration_and_reuse() -> None:
    cls_insights = generate_evaluation_insights(
        problem_type="binary_classification",
        evaluation_source="validation_partition",
        classification_report={
            "metrics": {"accuracy": {"value": 0.91}},
            "per_class": [
                {"class_label": "majority", "recall": 0.98, "support": 90},
                {"class_label": "minority", "recall": 0.20, "support": 10},
            ],
        },
        calibration={"available": True, "expected_calibration_error": 0.18, "brier_score": 0.22},
        baseline_comparison={
            "primary_metric": "f1",
            "baseline_name": "DummyClassifier",
            "beats_baseline_on_primary": True,
            "primary_comparison": {
                "candidate_value": 0.72,
                "baseline_value": 0.40,
                "absolute_improvement": 0.32,
            },
        },
    )
    ids = {i["id"] for i in cls_insights}
    assert {
        "baseline_outperformed",
        "accuracy_masks_low_class_recall",
        "poor_probability_calibration",
    }.issubset(ids)
    for item in cls_insights:
        assert item["supporting_metric"]
        assert item["evaluation_source"] == "validation_partition"
        assert item["limitations"]
        assert item["suggested_investigation"]

    reg_insights = generate_evaluation_insights(
        problem_type="regression",
        evaluation_source="held_out_test",
        regression_metrics={"metrics": {"r2": {"value": -0.25}}},
        regression_advanced={
            "available": True,
            "error_by_target_range": [
                {"range_label": "[0, 10]", "count": 20, "rmse": 1.0},
                {"range_label": "[90, 100]", "count": 20, "rmse": 5.5},
            ],
        },
        test_reuse_summary={
            "previously_evaluated": True,
            "prior_evaluation_count": 2,
            "warning": "Evaluated twice previously.",
            "governance_note": "Not pristine.",
        },
    )
    reg_ids = {i["id"] for i in reg_insights}
    assert {
        "negative_r_squared",
        "target_range_error_concentration",
        "held_out_test_reused",
    }.issubset(reg_ids)
