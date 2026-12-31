"""Step 13 tests: Comprehensive residual diagnostics & full-vs-sampled honesty (AML-090)."""

import numpy as np

from app.ml_engine.evaluation.regression_residuals import (
    compute_comprehensive_residual_diagnostics,
)


def test_residual_diagnostics_exact_full_stats_and_deterministic_sampling_disclosure() -> None:
    rng = np.random.default_rng(17)
    n = 1200
    yt = rng.normal(50.0, 10.0, size=n)
    yp = yt - rng.normal(0.0, 2.0, size=n)
    # Inject one extreme residual at index 1 (not necessarily on the stride sample)
    yp[1] = yt[1] - 100.0

    res = compute_comprehensive_residual_diagnostics(
        yt, yp, evaluation_source="held_out_test", max_scatter_points=200
    )
    assert res["available"] is True
    assert res["formula"] == "Residual = Actual - Predicted"
    assert res["summary_computed_on"] == "full_evaluation_partition"
    assert res["total_observations"] == 1200
    assert res["displayed_observations"] == 200
    assert res["sampled_for_display"] is True
    # Full-dataset max residual MUST reflect exact 100.0 even when scatter is sampled
    assert res["residual_summary"]["max"] == 100.0
    assert res["absolute_error_summary"]["max"] == 100.0
    assert res["residual_box_plot"]["outlier_count"] >= 1
    assert len(res["actual_vs_predicted"]) == 200
    assert len(res["residual_vs_predicted"]) == 200
    assert len(res["residual_histogram"]) >= 4
    assert len(res["absolute_error_histogram"]) >= 4
