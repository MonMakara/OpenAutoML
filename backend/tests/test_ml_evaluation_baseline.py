"""Step 17 tests: Baseline performance analysis & relative-percentage guards (AML-090)."""

from app.ml_engine.evaluation.baseline import compute_baseline_performance_analysis
from app.ml_engine.evaluation.common import EvaluationSourceType


def test_baseline_analysis_handles_positive_error_signed_r2_and_zero_baseline() -> None:
    res = compute_baseline_performance_analysis(
        candidate_metrics={"rmse": 2.0, "r2": 0.75, "mae": 1.5},
        baseline_metrics={"rmse": 4.0, "r2": 0.0, "mae": 0.0},
        primary_metric="rmse",
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        baseline_name="DummyRegressor (mean)",
        candidate_duration_seconds=0.5,
        baseline_duration_seconds=0.05,
    )
    assert res["beats_baseline_on_primary"] is True
    assert res["primary_comparison"]["absolute_improvement"] == 2.0
    assert res["primary_comparison"]["relative_improvement_pct"] == 50.0

    # R² is signed/interval -> relative percentage MUST be None with reason
    assert res["metrics"]["r2"]["absolute_improvement"] == 0.75
    assert res["metrics"]["r2"]["relative_improvement_pct"] is None
    assert res["metrics"]["r2"]["relative_improvement_unavailable_reason"] is not None

    # Zero baseline MAE -> relative percentage MUST be None
    assert res["metrics"]["mae"]["relative_improvement_pct"] is None
    assert res["duration_comparison"]["candidate_to_baseline_ratio"] == 10.0
    assert res["held_out_descriptive_note"] is not None
    assert "does not by itself establish" in res["deployment_caveat"]
