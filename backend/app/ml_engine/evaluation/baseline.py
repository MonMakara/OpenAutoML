"""Statistically sound baseline performance comparison against Dummy estimators (Step 17)."""

import math
from typing import Any

from app.ml_engine.evaluation.common import EvaluationSourceType
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY

# Signed or interval-scale metrics where relative percentage change is mathematically misleading.
_RELATIVE_PCT_INAPPROPRIATE_METRICS = frozenset(
    {"r2", "explained_variance", "matthews_corrcoef", "cohen_kappa"}
)

BASELINE_DEPLOYMENT_CAVEAT = (
    "Demonstrating improvement over a simple DummyClassifier or DummyRegressor baseline confirms "
    "the model captures signal beyond trivial heuristics, but does not by itself establish "
    "fairness, robustness, or readiness for real-world deployment."
)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return round(fv, 6) if math.isfinite(fv) else None


def compare_metric_to_baseline(
    *,
    metric_id: str,
    candidate_value: float | None,
    baseline_value: float | None,
) -> dict[str, Any]:
    """Compare one metric value against its compatible baseline without misleading percentages."""
    spec = METRICS_REGISTRY.get(metric_id)
    direction = spec.direction if spec is not None else "maximize"
    maximize = direction == "maximize"

    cand = _clean_float(candidate_value)
    base = _clean_float(baseline_value)

    if cand is None or base is None:
        return {
            "metric_id": metric_id,
            "direction": direction,
            "candidate_value": cand,
            "baseline_value": base,
            "absolute_improvement": None,
            "relative_improvement_pct": None,
            "relative_improvement_unavailable_reason": (
                "Candidate or baseline metric value is unavailable."
            ),
            "beats_baseline": None,
        }

    abs_imp = round((cand - base) if maximize else (base - cand), 6)
    beats = cand > base if maximize else cand < base

    rel_pct: float | None = None
    rel_reason: str | None = None
    if metric_id in _RELATIVE_PCT_INAPPROPRIATE_METRICS:
        rel_reason = (
            f"Relative percentage improvement is intentionally omitted for '{metric_id}' because "
            "it is a signed/interval metric where zero does not denote absence of error."
        )
    elif base <= 1e-8:
        rel_reason = (
            "Relative percentage improvement is undefined or misleading when the baseline value "
            "is zero or negative."
        )
    else:
        rel_pct = round(100.0 * abs_imp / abs(base), 4)

    return {
        "metric_id": metric_id,
        "direction": direction,
        "candidate_value": cand,
        "baseline_value": base,
        "absolute_improvement": abs_imp,
        "relative_improvement_pct": rel_pct,
        "relative_improvement_unavailable_reason": rel_reason,
        "beats_baseline": beats,
    }


def compute_baseline_performance_analysis(
    candidate_metrics: dict[str, float | None],
    baseline_metrics: dict[str, float | None],
    *,
    primary_metric: str,
    evaluation_source: EvaluationSourceType | str,
    baseline_name: str = "Dummy Baseline",
    candidate_duration_seconds: float | None = None,
    baseline_duration_seconds: float | None = None,
) -> dict[str, Any]:
    """Compare candidate metrics and duration against a compatible baseline protocol."""
    src = EvaluationSourceType(str(evaluation_source))
    shared_keys = sorted(set(candidate_metrics.keys()) | set(baseline_metrics.keys()))
    per_metric = {
        mk: compare_metric_to_baseline(
            metric_id=mk,
            candidate_value=candidate_metrics.get(mk),
            baseline_value=baseline_metrics.get(mk),
        )
        for mk in shared_keys
    }

    primary_comp = per_metric.get(primary_metric) or compare_metric_to_baseline(
        metric_id=primary_metric,
        candidate_value=candidate_metrics.get(primary_metric),
        baseline_value=baseline_metrics.get(primary_metric),
    )

    cand_dur = _clean_float(candidate_duration_seconds)
    base_dur = _clean_float(baseline_duration_seconds)
    dur_ratio: float | None = None
    if cand_dur is not None and base_dur is not None and base_dur > 1e-6:
        dur_ratio = round(cand_dur / base_dur, 4)

    held_out_note = (
        "This held-out test baseline comparison is strictly descriptive and must not be used "
        "to select or revise models on the same held-out test partition."
        if src == EvaluationSourceType.HELD_OUT_TEST
        else None
    )

    return {
        "evaluation_source": src.value,
        "baseline_name": baseline_name,
        "primary_metric": primary_metric,
        "primary_comparison": primary_comp,
        "beats_baseline_on_primary": primary_comp["beats_baseline"],
        "metrics": per_metric,
        "duration_comparison": {
            "candidate_duration_seconds": cand_dur,
            "baseline_duration_seconds": base_dur,
            "candidate_to_baseline_ratio": dur_ratio,
        },
        "held_out_descriptive_note": held_out_note,
        "deployment_caveat": BASELINE_DEPLOYMENT_CAVEAT,
    }
