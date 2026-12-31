"""Step 15 tests: Direction-aware generalization diagnostics & cautious warnings (AML-090)."""

from app.ml_engine.evaluation.generalization import compute_generalization_diagnostics


def test_generalization_diagnostics_direction_aware_gaps_and_warnings() -> None:
    # Classification (maximize f1): large train->CV drop + high CV std + class recall spread
    res_cls = compute_generalization_diagnostics(
        primary_metric="f1",
        training_score=0.98,
        cv_fold_scores=[0.60, 0.72, 0.84],
        held_out_test_score=0.70,
        baseline_dev_score=0.75,
        failed_folds=1,
        per_class_recalls={"majority": 0.92, "minority": 0.40},
    )
    assert res_cls["direction"] == "maximize"
    assert res_cls["gaps"]["train_to_development"] == round(0.98 - 0.72, 6)
    cats = {w["category"] for w in res_cls["warnings"]}
    assert {
        "potential_overfitting",
        "high_cv_variability",
        "below_baseline",
        "failed_folds",
        "unstable_class_performance",
    }.issubset(cats)

    # Regression (minimize rmse): train=1.0 -> CV=3.0 is a +2.0 degradation
    res_reg = compute_generalization_diagnostics(
        primary_metric="rmse",
        training_score=1.0,
        cv_fold_scores=[2.8, 3.0, 3.2],
        baseline_dev_score=5.0,
    )
    assert res_reg["direction"] == "minimize"
    assert res_reg["gaps"]["train_to_development"] == 2.0
    assert any(w["category"] == "potential_overfitting" for w in res_reg["warnings"])
    assert not any(w["category"] == "below_baseline" for w in res_reg["warnings"])
