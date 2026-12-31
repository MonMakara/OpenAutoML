"""Overfitting and generalization diagnostics across train, CV, validation, and test (Step 15)."""

import math
from typing import Any

import numpy as np

from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY

GENERALIZATION_CAVEAT = (
    "Generalization warnings report measured score gaps and fold variability as diagnostic "
    "signals—not definitive proof of overfitting or underfitting. Held-out test gaps are "
    "strictly descriptive and must not be used to revise model selection on the same split."
)


def _clean(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return round(fv, 6) if math.isfinite(fv) else None


def compute_generalization_diagnostics(
    *,
    primary_metric: str,
    training_score: float | None = None,
    cv_fold_scores: list[float] | None = None,
    cv_mean: float | None = None,
    cv_std: float | None = None,
    validation_score: float | None = None,
    held_out_test_score: float | None = None,
    baseline_dev_score: float | None = None,
    train_sample_count: int | None = None,
    dev_sample_count: int | None = None,
    test_sample_count: int | None = None,
    failed_folds: int = 0,
    per_class_recalls: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Compare performance across evaluation partitions with direction-aware gap analysis."""
    spec = METRICS_REGISTRY.get(primary_metric)
    direction = spec.direction if spec is not None else "maximize"
    maximize = direction == "maximize"

    folds_clean = [
        round(float(v), 6)
        for v in (cv_fold_scores or [])
        if v is not None and math.isfinite(float(v))
    ]
    eff_cv_mean = _clean(cv_mean)
    eff_cv_std = _clean(cv_std)
    if eff_cv_mean is None and folds_clean:
        eff_cv_mean = round(float(np.mean(folds_clean)), 6)
    if eff_cv_std is None and len(folds_clean) >= 2:
        eff_cv_std = round(float(np.std(folds_clean, ddof=1)), 6)

    tr_s = _clean(training_score)
    val_s = _clean(validation_score)
    test_s = _clean(held_out_test_score)
    base_s = _clean(baseline_dev_score)
    dev_ref = eff_cv_mean if eff_cv_mean is not None else val_s
    dev_ref_source = (
        "cross_validation"
        if eff_cv_mean is not None
        else ("validation_partition" if val_s is not None else None)
    )

    def _directional_drop(
        better_expected: float | None, worse_expected: float | None
    ) -> float | None:
        if better_expected is None or worse_expected is None:
            return None
        # Positive value means performance degraded from first score to second score.
        delta = (
            (better_expected - worse_expected) if maximize else (worse_expected - better_expected)
        )
        return round(float(delta), 6)

    train_dev_gap = _directional_drop(tr_s, dev_ref)
    dev_test_gap = _directional_drop(dev_ref, test_s)

    warnings: list[dict[str, Any]] = []

    if failed_folds > 0:
        warnings.append(
            {
                "category": "failed_folds",
                "severity": "warning",
                "message": (
                    f"{failed_folds} cross-validation fold(s) failed during evaluation; "
                    "aggregated development scores may be incomplete."
                ),
                "measurements": {"failed_folds": int(failed_folds)},
            }
        )

    if train_dev_gap is not None and tr_s is not None and dev_ref is not None:
        scale = max(abs(tr_s), abs(dev_ref), 1.0 if maximize else 1e-6)
        rel_gap = train_dev_gap / scale if scale > 0 else 0.0
        if (maximize and train_dev_gap >= 0.10) or (not maximize and rel_gap >= 0.25):
            warnings.append(
                {
                    "category": "potential_overfitting",
                    "severity": "warning",
                    "message": (
                        f"Measured {primary_metric} degraded by {train_dev_gap:.4f} from training "
                        f"({tr_s:.4f}) to {dev_ref_source} ({dev_ref:.4f}); this gap is consistent "
                        "with potential overfitting and warrants regularization or simpler models."
                    ),
                    "measurements": {
                        "training_score": tr_s,
                        "development_score": dev_ref,
                        "directional_gap": train_dev_gap,
                    },
                }
            )

    if eff_cv_std is not None and eff_cv_mean is not None:
        rel_std = eff_cv_std / max(abs(eff_cv_mean), 1.0 if maximize else 1e-6)
        if (maximize and eff_cv_std >= 0.08) or (not maximize and rel_std >= 0.25):
            warnings.append(
                {
                    "category": "high_cv_variability",
                    "severity": "warning",
                    "message": (
                        f"Cross-validation {primary_metric} shows noticeable fold variability "
                        f"(SD={eff_cv_std:.4f} around mean={eff_cv_mean:.4f})."
                    ),
                    "measurements": {
                        "cv_mean": eff_cv_mean,
                        "cv_std": eff_cv_std,
                        "fold_count": len(folds_clean),
                    },
                }
            )

    if base_s is not None and dev_ref is not None:
        beats_base = dev_ref > base_s if maximize else dev_ref < base_s
        if not beats_base:
            warnings.append(
                {
                    "category": "below_baseline",
                    "severity": "warning",
                    "message": (
                        f"Development {primary_metric} ({dev_ref:.4f}) does not improve over the "
                        f"simple baseline ({base_s:.4f}); inspect features, preprocessing, or "
                        "possible underfitting."
                    ),
                    "measurements": {
                        "development_score": dev_ref,
                        "baseline_score": base_s,
                    },
                }
            )

    if per_class_recalls:
        valid_recalls = {
            k: float(v) for k, v in per_class_recalls.items() if v is not None and math.isfinite(v)
        }
        if len(valid_recalls) >= 2:
            min_cls = min(valid_recalls, key=lambda k: valid_recalls[k])
            max_cls = max(valid_recalls, key=lambda k: valid_recalls[k])
            spread = valid_recalls[max_cls] - valid_recalls[min_cls]
            if spread >= 0.30:
                warnings.append(
                    {
                        "category": "unstable_class_performance",
                        "severity": "info",
                        "message": (
                            f"Per-class recall varies substantially between '{max_cls}' "
                            f"({valid_recalls[max_cls]:.3f}) and '{min_cls}' "
                            f"({valid_recalls[min_cls]:.3f})."
                        ),
                        "measurements": {
                            "highest_class": max_cls,
                            "highest_recall": round(valid_recalls[max_cls], 6),
                            "lowest_class": min_cls,
                            "lowest_recall": round(valid_recalls[min_cls], 6),
                        },
                    }
                )

    fold_summary = (
        {
            "fold_scores": folds_clean,
            "successful_folds": len(folds_clean),
            "failed_folds": int(failed_folds),
            "mean": eff_cv_mean,
            "std": eff_cv_std,
            "min": min(folds_clean),
            "max": max(folds_clean),
        }
        if folds_clean
        else None
    )

    return {
        "primary_metric": primary_metric,
        "direction": direction,
        "scores_by_source": {
            "training_diagnostics": tr_s,
            "cross_validation_mean": eff_cv_mean,
            "validation_partition": val_s,
            "held_out_test": test_s,
            "baseline_development": base_s,
        },
        "sample_counts": {
            "train": train_sample_count,
            "development": dev_sample_count,
            "held_out_test": test_sample_count,
        },
        "gaps": {
            "train_to_development": train_dev_gap,
            "development_to_held_out_test": dev_test_gap,
            "development_reference_source": dev_ref_source,
        },
        "fold_summary": fold_summary,
        "warnings": warnings,
        "caveat": GENERALIZATION_CAVEAT,
    }
