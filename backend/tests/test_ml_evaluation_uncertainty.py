"""Step 16 tests: Statistically honest uncertainty summaries & paired comparisons (AML-090)."""

import numpy as np

from app.ml_engine.evaluation.common import EvaluationSourceType
from app.ml_engine.evaluation.uncertainty import (
    compare_paired_model_scores,
    compute_independent_bootstrap_ci,
    summarize_cv_fold_uncertainty,
)


def test_cv_fold_uncertainty_never_computes_naive_ci_and_bootstrap_enforces_assumptions() -> None:
    cv_sum = summarize_cv_fold_uncertainty(
        [0.80, 0.84, 0.82, 0.86, 0.83],
        metric_name="f1",
        is_repeated_cv=True,
        from_hyperparameter_optimization=True,
    )
    assert cv_sum["available"] is True
    assert cv_sum["confidence_interval"] is None
    assert cv_sum["standard_error"] is None
    assert "correlated" in cv_sum["naive_ci_omitted_reason"]
    assert any("selection" in n or "unbiased" in n for n in cv_sum["notes"])

    rng = np.random.default_rng(42)
    yt = rng.integers(0, 2, size=50)
    yp = yt.copy()
    yp[:8] = 1 - yp[:8]
    acc_fn = lambda a, b: float(np.mean(a == b))  # noqa: E731

    # Valid independent held-out partition -> bootstrap CI available
    ci = compute_independent_bootstrap_ci(
        yt,
        yp,
        metric_name="accuracy",
        metric_fn=acc_fn,
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        split_strategy="stratified",
        n_bootstrap=100,
    )
    assert ci["available"] is True
    assert ci["ci_lower"] <= ci["point_estimate"] <= ci["ci_upper"]

    # Chronological or group split -> bootstrap CI refused honestly
    ci_chron = compute_independent_bootstrap_ci(
        yt,
        yp,
        metric_name="accuracy",
        metric_fn=acc_fn,
        evaluation_source=EvaluationSourceType.HELD_OUT_TEST,
        split_strategy="chronological",
    )
    assert ci_chron["available"] is False

    # Small sample (n < 20) -> bootstrap CI refused
    ci_small = compute_independent_bootstrap_ci(
        yt[:10],
        yp[:10],
        metric_name="accuracy",
        metric_fn=acc_fn,
        evaluation_source=EvaluationSourceType.VALIDATION_PARTITION,
    )
    assert ci_small["available"] is False

    # Paired Wilcoxon available on independent observation-level errors, omitted on CV folds
    err_a = np.array([0.1] * 15)
    err_b = np.array([0.5] * 15)
    paired_obs = compare_paired_model_scores(
        err_a,
        err_b,
        name_a="Ridge",
        name_b="Dummy",
        metric_name="mae",
        direction="minimize",
        observation_level=True,
    )
    assert paired_obs["p_value"] is not None
    assert paired_obs["wins_a"] == 15

    paired_cv = compare_paired_model_scores(
        [0.85, 0.86, 0.84],
        [0.75, 0.76, 0.74],
        name_a="RF",
        name_b="LR",
        metric_name="f1",
        direction="maximize",
        observation_level=False,
    )
    assert paired_cv["p_value"] is None
    assert paired_cv["statistical_test_unavailable_reason"] is not None
