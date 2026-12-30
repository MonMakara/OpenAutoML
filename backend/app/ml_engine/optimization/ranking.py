"""Direction-aware trial ranking, default/baseline comparison, and bounded chart/importance payloads."""

from collections import defaultdict
import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.optimization.common import SELECTION_BIAS_NOTE, TrialStatus

MIN_TRIALS_FOR_IMPORTANCE = 6

IMPORTANCE_DISCLAIMER = (
    "Parameter importance is an exploratory association estimate (Spearman rank correlation for "
    "numerical parameters; between-group variance ratio eta-squared for categorical parameters) "
    "computed across completed trials. It reflects observed variation within this search space "
    "only and does NOT prove causal effects."
)

SIGNIFICANCE_NOTE = (
    "Differences between default and optimized mean validation scores are point estimates and "
    "do not establish statistical significance."
)


def _compute_param_importance_for_model(
    completed_trials: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute bounded non-causal hyperparameter importance only when >= 6 trials exist."""
    n = len(completed_trials)
    if n < MIN_TRIALS_FOR_IMPORTANCE:
        return {
            "available": False,
            "method": "spearman_and_eta_squared",
            "min_trials_required": MIN_TRIALS_FOR_IMPORTANCE,
            "completed_trials": n,
            "reason": (
                f"Requires at least {MIN_TRIALS_FOR_IMPORTANCE} completed trials for this model "
                f"(found {n})."
            ),
            "disclaimer": IMPORTANCE_DISCLAIMER,
            "importances": [],
        }

    scores = np.asarray([float(t["primary_metric_value"]) for t in completed_trials], dtype=float)
    if float(np.std(scores)) <= 1e-12:
        return {
            "available": False,
            "method": "spearman_and_eta_squared",
            "min_trials_required": MIN_TRIALS_FOR_IMPORTANCE,
            "completed_trials": n,
            "reason": "Validation scores had zero variance across completed trials.",
            "disclaimer": IMPORTANCE_DISCLAIMER,
            "importances": [],
        }

    all_param_names = sorted(
        {k for t in completed_trials for k in (t.get("hyperparameters") or {})}
    )
    raw_scores: list[tuple[str, float, str]] = []

    for pname in all_param_names:
        vals = [(t.get("hyperparameters") or {}).get(pname) for t in completed_trials]
        non_null_pairs = [(v, s) for v, s in zip(vals, scores, strict=True) if v is not None]
        if len(non_null_pairs) < 4:
            continue

        is_numeric = all(
            not isinstance(v, bool) and isinstance(v, (int, float)) for v, _ in non_null_pairs
        )
        if is_numeric:
            xs = np.asarray([float(v) for v, _ in non_null_pairs], dtype=float)
            ys = np.asarray([float(s) for _, s in non_null_pairs], dtype=float)
            if len(np.unique(xs)) < 2:
                continue
            rho, _ = spearmanr(xs, ys)
            if rho is not None and math.isfinite(float(rho)):
                raw_scores.append((pname, abs(float(rho)), "abs_spearman"))
        else:
            # Categorical/boolean/nullable: between-group variance ratio (eta-squared)
            groups: dict[str, list[float]] = defaultdict(list)
            for v, s in zip(vals, scores, strict=True):
                groups[str(v)].append(float(s))
            if len(groups) < 2:
                continue
            grand_mean = float(np.mean(scores))
            ss_total = float(np.sum((scores - grand_mean) ** 2))
            if ss_total <= 1e-12:
                continue
            ss_between = sum(
                len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups.values()
            )
            eta_sq = max(0.0, min(1.0, ss_between / ss_total))
            raw_scores.append((pname, float(eta_sq), "eta_squared"))

    if not raw_scores:
        return {
            "available": False,
            "method": "spearman_and_eta_squared",
            "min_trials_required": MIN_TRIALS_FOR_IMPORTANCE,
            "completed_trials": n,
            "reason": "No parameter had sufficient variation across completed trials.",
            "disclaimer": IMPORTANCE_DISCLAIMER,
            "importances": [],
        }

    total_raw = sum(val for _, val, _ in raw_scores) or 1.0
    entries = [
        {
            "parameter": pname,
            "importance": round(val / total_raw, 4),
            "raw_association": round(val, 4),
            "estimator_method": meth,
        }
        for pname, val, meth in sorted(raw_scores, key=lambda x: -x[1])
    ]
    return {
        "available": True,
        "method": "spearman_and_eta_squared",
        "min_trials_required": MIN_TRIALS_FOR_IMPORTANCE,
        "completed_trials": n,
        "reason": None,
        "disclaimer": IMPORTANCE_DISCLAIMER,
        "importances": entries,
    }


def rank_optimization_trials(
    trials: list[dict[str, Any]],
    *,
    primary_metric: str,
) -> dict[str, Any]:
    """Rank eligible optimization trials direction-aware and build chart/comparison payloads."""
    spec = METRICS_REGISTRY.get(primary_metric)
    direction = spec.direction if spec is not None else "maximize"
    maximize = direction == "maximize"

    eligible_indices: list[int] = []
    ineligible_indices: list[int] = []
    baseline_trial: dict[str, Any] | None = None
    default_by_model: dict[str, dict[str, Any]] = {}

    for idx, tr in enumerate(trials):
        val = tr.get("primary_metric_value")
        is_completed = (
            tr.get("status") == TrialStatus.COMPLETED.value
            and bool(tr.get("eligible_for_ranking", False))
            and val is not None
            and math.isfinite(float(val))
        )
        if tr.get("is_baseline") and is_completed:
            baseline_trial = tr
        if tr.get("is_default_reference") and is_completed and not tr.get("is_baseline"):
            default_by_model[tr["model_id"]] = tr

        if is_completed and not tr.get("is_baseline"):
            eligible_indices.append(idx)
        else:
            ineligible_indices.append(idx)

    def _sort_key(idx: int) -> tuple[float, float, float, int]:
        tr = trials[idx]
        score = float(tr["primary_metric_value"])
        dir_score = -score if maximize else score
        std_v = tr.get("primary_metric_std")
        std_key = float(std_v) if std_v is not None and math.isfinite(float(std_v)) else 0.0
        dur_key = float(tr.get("total_duration_seconds") or 0.0)
        num_key = int(tr.get("trial_number") or idx)
        return (dir_score, std_key, dur_key, num_key)

    ordered_eligible = sorted(eligible_indices, key=_sort_key)
    rank_by_idx: dict[int, int | None] = {idx: None for idx in ineligible_indices}
    for pos, idx in enumerate(ordered_eligible, start=1):
        rank_by_idx[idx] = pos

    ranked_trials: list[dict[str, Any]] = []
    for idx in [*ordered_eligible, *ineligible_indices]:
        item = dict(trials[idx])
        item["rank"] = rank_by_idx[idx]
        ranked_trials.append(item)

    best_overall = ranked_trials[0] if ordered_eligible else None
    best_by_model: dict[str, dict[str, Any]] = {}
    for tr in ranked_trials:
        if tr.get("rank") is not None and tr["model_id"] not in best_by_model:
            best_by_model[tr["model_id"]] = tr

    baseline_score = (
        float(baseline_trial["primary_metric_value"]) if baseline_trial is not None else None
    )

    model_comparison: list[dict[str, Any]] = []
    all_models = sorted({tr["model_id"] for tr in trials if not tr.get("is_baseline")})
    for mid in all_models:
        best_tr = best_by_model.get(mid)
        def_tr = default_by_model.get(mid)
        opt_score = float(best_tr["primary_metric_value"]) if best_tr else None
        def_score = float(def_tr["primary_metric_value"]) if def_tr else None
        improvement: float | None = None
        if opt_score is not None and def_score is not None:
            raw_delta = (opt_score - def_score) if maximize else (def_score - opt_score)
            improvement = round(raw_delta, 6)
        display_name = (best_tr or def_tr or next(t for t in trials if t["model_id"] == mid)).get(
            "display_name", mid
        )
        model_comparison.append(
            {
                "model_id": mid,
                "display_name": display_name,
                "best_trial_number": best_tr.get("trial_number") if best_tr else None,
                "default_score": def_score,
                "optimized_score": opt_score,
                "baseline_score": baseline_score,
                "improvement_over_default": improvement,
            }
        )

    # Chronological optimization history with genuine running best-so-far
    history: list[dict[str, Any]] = []
    best_so_far: float | None = None
    for tr in sorted(trials, key=lambda x: int(x.get("trial_number") or 0)):
        val = tr.get("primary_metric_value")
        is_valid = (
            tr.get("status") == TrialStatus.COMPLETED.value
            and val is not None
            and math.isfinite(float(val))
            and not tr.get("is_baseline")
        )
        if is_valid:
            fval = float(val)
            if best_so_far is None:
                best_so_far = fval
            elif (maximize and fval > best_so_far) or (not maximize and fval < best_so_far):
                best_so_far = fval
        history.append(
            {
                "trial_number": tr.get("trial_number"),
                "model_id": tr.get("model_id"),
                "display_name": tr.get("display_name"),
                "status": tr.get("status"),
                "score": float(val) if val is not None and math.isfinite(float(val)) else None,
                "best_so_far": best_so_far,
                "is_baseline": bool(tr.get("is_baseline")),
                "is_default_reference": bool(tr.get("is_default_reference")),
                "duration_seconds": float(tr.get("total_duration_seconds") or 0.0),
            }
        )

    # Duration summary per model
    dur_buckets: dict[str, list[float]] = defaultdict(list)
    names_by_model: dict[str, str] = {}
    for tr in trials:
        dur_buckets[tr["model_id"]].append(float(tr.get("total_duration_seconds") or 0.0))
        names_by_model[tr["model_id"]] = tr.get("display_name", tr["model_id"])

    duration_by_model = [
        {
            "model_id": mid,
            "display_name": names_by_model[mid],
            "trial_count": len(durs),
            "mean_duration_seconds": round(float(np.mean(durs)), 4),
            "total_duration_seconds": round(float(np.sum(durs)), 4),
        }
        for mid, durs in dur_buckets.items()
    ]

    # Parameter importance per non-baseline model (non-causal, >= 6 completed trials)
    importance_by_model: dict[str, dict[str, Any]] = {}
    for mid in all_models:
        m_completed = [
            tr
            for tr in trials
            if tr["model_id"] == mid
            and tr.get("status") == TrialStatus.COMPLETED.value
            and tr.get("primary_metric_value") is not None
            and not tr.get("is_baseline")
        ]
        importance_by_model[mid] = _compute_param_importance_for_model(m_completed)

    best_beats_baseline: bool | None = None
    if best_overall is not None and baseline_score is not None:
        top_v = float(best_overall["primary_metric_value"])
        best_beats_baseline = top_v > baseline_score if maximize else top_v < baseline_score

    return {
        "primary_metric": primary_metric,
        "direction": direction,
        "eligible_count": len(ordered_eligible),
        "ineligible_count": len(ineligible_indices),
        "best_trial_number": best_overall.get("trial_number") if best_overall else None,
        "best_model_id": best_overall.get("model_id") if best_overall else None,
        "best_display_name": best_overall.get("display_name") if best_overall else None,
        "best_score": best_overall.get("primary_metric_value") if best_overall else None,
        "best_hyperparameters": best_overall.get("hyperparameters") if best_overall else None,
        "baseline_score": baseline_score,
        "best_beats_baseline": best_beats_baseline,
        "model_comparison": model_comparison,
        "history": history,
        "duration_by_model": duration_by_model,
        "parameter_importance": importance_by_model,
        "selection_bias_note": SELECTION_BIAS_NOTE,
        "significance_note": SIGNIFICANCE_NOTE,
        "ranked_trials": ranked_trials,
    }
