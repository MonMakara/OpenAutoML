"""Statistically honest uncertainty summaries and paired model comparisons (Step 16 / AML-090)."""

from collections.abc import Callable
import math
from typing import Any

import numpy as np
from scipy import stats

from app.ml_engine.evaluation.common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    MAX_BOOTSTRAP_SAMPLES,
    MIN_BOOTSTRAP_OBSERVATIONS,
    REPEATED_CV_DEPENDENCE_NOTE,
    EvaluationSourceType,
)

CV_DEPENDENCE_EXPLANATION = (
    "Cross-validation folds share overlapping training subsets, so fold scores are statistically "
    "dependent. Standard deviation (SD) summarizes empirical spread across folds and must not be "
    "converted into naive normal confidence intervals (mean ± 1.96 * SD / sqrt(k)), which "
    "underestimate true uncertainty. Optimization-selected scores may also carry selection bias."
)


def summarize_cv_fold_uncertainty(
    fold_scores: list[float],
    *,
    metric_name: str,
    is_repeated_cv: bool = False,
    from_hyperparameter_optimization: bool = False,
) -> dict[str, Any]:
    """Summarize cross-validation fold dispersion without fabricating invalid CIs."""
    vals = [float(v) for v in fold_scores if v is not None and math.isfinite(float(v))]
    n = len(vals)
    if n == 0:
        return {
            "available": False,
            "reason": "No finite fold scores available.",
            "metric_name": metric_name,
        }

    arr = np.asarray(vals, dtype=np.float64)
    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    sd = float(np.std(arr, ddof=1)) if n >= 2 else 0.0

    notes = [CV_DEPENDENCE_EXPLANATION]
    if is_repeated_cv:
        notes.append(REPEATED_CV_DEPENDENCE_NOTE)
    if from_hyperparameter_optimization:
        notes.append(
            "Because this model was selected via hyperparameter optimization, its CV score is "
            "not an unbiased estimate of generalization performance."
        )

    return {
        "available": True,
        "metric_name": metric_name,
        "fold_count": n,
        "is_repeated_cv": bool(is_repeated_cv),
        "mean": round(float(np.mean(arr)), 6),
        "standard_deviation": round(sd, 6),
        "standard_error": None,
        "confidence_interval": None,
        "naive_ci_omitted_reason": (
            "Omitted intentionally because CV fold scores are correlated across shared training data."
        ),
        "min": round(float(np.min(arr)), 6),
        "q1": round(float(q1), 6),
        "median": round(float(med), 6),
        "q3": round(float(q3), 6),
        "max": round(float(np.max(arr)), 6),
        "iqr": round(float(q3 - q1), 6),
        "notes": notes,
    }


def compute_independent_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    metric_name: str,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    evaluation_source: EvaluationSourceType | str,
    split_strategy: str = "random",
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute seeded percentile bootstrap CI strictly for independent non-grouped/non-time rows."""
    src = EvaluationSourceType(str(evaluation_source))
    if src not in (EvaluationSourceType.VALIDATION_PARTITION, EvaluationSourceType.HELD_OUT_TEST):
        return {
            "available": False,
            "metric_name": metric_name,
            "reason": (
                f"Bootstrap CIs are restricted to independent validation or held-out test "
                f"partitions (not '{src.value}')."
            ),
        }

    if split_strategy in {"group", "chronological"}:
        return {
            "available": False,
            "metric_name": metric_name,
            "reason": (
                f"Standard IID bootstrap is invalid under '{split_strategy}' splitting because "
                "observations are grouped or temporally correlated."
            ),
        }

    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    n = int(len(yt))
    if n < MIN_BOOTSTRAP_OBSERVATIONS:
        return {
            "available": False,
            "metric_name": metric_name,
            "reason": (
                f"Bootstrap CI requires at least {MIN_BOOTSTRAP_OBSERVATIONS} independent "
                f"observations (received {n})."
            ),
        }

    point_est = metric_fn(yt, yp)
    if point_est is None or not math.isfinite(float(point_est)):
        return {
            "available": False,
            "metric_name": metric_name,
            "reason": f"Point estimate for '{metric_name}' is undefined on this partition.",
        }

    b_count = max(50, min(int(n_bootstrap), MAX_BOOTSTRAP_SAMPLES))
    rng = np.random.default_rng(int(random_state))
    samples: list[float] = []
    for _ in range(b_count):
        idx = rng.integers(0, n, size=n)
        val = metric_fn(yt[idx], yp[idx])
        if val is not None and math.isfinite(float(val)):
            samples.append(float(val))

    if len(samples) < 30:
        return {
            "available": False,
            "metric_name": metric_name,
            "reason": "Too few valid bootstrap resamples produced a finite metric value.",
        }

    alpha = 1.0 - float(confidence_level)
    lo, hi = np.percentile(samples, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    boot_se = float(np.std(samples, ddof=1))

    return {
        "available": True,
        "metric_name": metric_name,
        "evaluation_source": src.value,
        "method": "nonparametric_percentile_bootstrap",
        "n_observations": n,
        "n_bootstrap_valid": len(samples),
        "confidence_level": float(confidence_level),
        "point_estimate": round(float(point_est), 6),
        "bootstrap_standard_error": round(boot_se, 6),
        "ci_lower": round(float(lo), 6),
        "ci_upper": round(float(hi), 6),
        "note": (
            "Percentile bootstrap interval assumes evaluated observations are approximately "
            "independent and identically distributed."
        ),
    }


def compare_paired_model_scores(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    *,
    name_a: str,
    name_b: str,
    metric_name: str,
    direction: str = "maximize",
    observation_level: bool = False,
    split_strategy: str = "random",
    is_repeated_cv: bool = False,
) -> dict[str, Any]:
    """Compare two compatible models on identical paired observations or CV folds."""
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if len(a) == 0 or len(a) != len(b):
        return {
            "available": False,
            "reason": "Paired comparison requires equal-length non-empty score vectors.",
        }

    maximize = direction == "maximize"
    diffs = (a - b) if maximize else (b - a)  # positive means Model A outperformed Model B
    wins_a = int(np.sum(diffs > 1e-12))
    wins_b = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins_a - wins_b)

    mean_diff = round(float(np.mean(diffs)), 6)
    std_diff = round(float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0, 6)

    p_value: float | None = None
    test_method: str | None = None
    test_unavailable_reason: str | None = None

    if not observation_level or is_repeated_cv or split_strategy in {"group", "chronological"}:
        test_unavailable_reason = (
            "Formal hypothesis test p-value is omitted because fold scores or grouped/chronological "
            "samples violate independence assumptions; inspect descriptive paired differences instead."
        )
    elif len(diffs) < 10:
        test_unavailable_reason = f"Paired Wilcoxon signed-rank test requires at least 10 paired observations (got {len(diffs)})."
    elif int(np.sum(np.abs(diffs) > 1e-12)) < 5:
        test_unavailable_reason = "Fewer than 5 non-zero paired differences for Wilcoxon test."
    else:
        stat_res = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        p_val_raw = float(stat_res.pvalue)
        if math.isfinite(p_val_raw):
            p_value = round(p_val_raw, 6)
            test_method = "wilcoxon_signed_rank_two_sided"

    return {
        "available": True,
        "metric_name": metric_name,
        "direction": direction,
        "model_a": name_a,
        "model_b": name_b,
        "paired_count": int(len(diffs)),
        "mean_directional_advantage_a": mean_diff,
        "std_directional_difference": std_diff,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "statistical_test": test_method,
        "p_value": p_value,
        "statistical_test_unavailable_reason": test_unavailable_reason,
    }
