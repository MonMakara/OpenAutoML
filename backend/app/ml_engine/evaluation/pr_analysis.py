"""Binary & multiclass One-vs-Rest Precision-Recall analysis (Step 8 / AML-090)."""

import math
from typing import Any

import numpy as np
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import average_precision_score, precision_recall_curve

from app.ml_engine.evaluation.common import MAX_CURVE_POINTS

PR_CONVENTION_NOTE = (
    "Average Precision (AP) summarizes the precision-recall curve as a step-function weighted "
    "mean of precisions at each recall increment (recommended by scikit-learn). Trapezoidal "
    "PR-AUC linearly interpolates between points and can be slightly optimistic on coarse "
    "operating points; the two values are reported separately and are not interchangeable."
)

PR_IMBALANCE_GUIDANCE = (
    "Precision-Recall curves focus on the positive class without rewarding abundant true "
    "negatives, making them especially informative for imbalanced datasets compared with ROC "
    "curves. The horizontal baseline equals the empirical positive class prevalence."
)


def _downsample_pr(
    recall: np.ndarray,
    precision: np.ndarray,
    thresholds: np.ndarray,
    *,
    max_points: int = MAX_CURVE_POINTS,
) -> tuple[list[dict[str, float | None]], bool]:
    n = len(recall)
    cap = max(10, int(max_points))
    sampled = n > cap
    idx = np.unique(np.linspace(0, n - 1, cap, dtype=int)) if sampled else np.arange(n, dtype=int)

    points: list[dict[str, float | None]] = []
    for i in idx:
        t_val: float | None = None
        if i < len(thresholds) and math.isfinite(float(thresholds[i])):
            t_val = round(float(thresholds[i]), 6)
        points.append(
            {
                "recall": round(float(recall[i]), 6),
                "precision": round(float(precision[i]), 6),
                "threshold": t_val,
            }
        )
    return points, sampled


def compute_precision_recall_analysis(
    y_true: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None = None,
    y_proba: np.ndarray | None = None,
    decision_scores: np.ndarray | None = None,
    probability_source: str | None = None,
    evaluation_source: str = "cross_validation",
    max_curve_points: int = MAX_CURVE_POINTS,
) -> dict[str, Any]:
    """Compute binary or multiclass OvR Precision-Recall curves, AP, and trapezoidal PR-AUC."""
    yt = np.asarray(y_true, dtype=int).ravel()
    n_classes = len(classes)
    is_binary = n_classes == 2

    if len(yt) == 0:
        return {
            "available": False,
            "reason": "Evaluation partition contains zero observations.",
            "evaluation_source": evaluation_source,
        }

    score_matrix: np.ndarray | None = None
    score_source: str | None = None
    if y_proba is not None:
        arr = np.asarray(y_proba, dtype=np.float64)
        if arr.ndim == 2 and arr.shape == (len(yt), n_classes) and np.all(np.isfinite(arr)):
            score_matrix = arr
            score_source = probability_source or "predict_proba"
    if score_matrix is None and decision_scores is not None:
        d_arr = np.asarray(decision_scores, dtype=np.float64)
        if np.all(np.isfinite(d_arr)) and (
            (is_binary and d_arr.ndim == 1 and len(d_arr) == len(yt))
            or (d_arr.ndim == 2 and d_arr.shape == (len(yt), n_classes))
        ):
            score_matrix = d_arr
            score_source = "decision_function"

    if score_matrix is None:
        return {
            "available": False,
            "reason": (
                "Estimator does not expose valid probabilities or decision_function scores for "
                "Precision-Recall curve analysis."
            ),
            "evaluation_source": evaluation_source,
        }

    if is_binary:
        pos = positive_index if positive_index in (0, 1) else 1
        y_bin = (yt == pos).astype(int)
        pos_cnt = int(np.sum(y_bin))
        if pos_cnt == 0:
            return {
                "available": False,
                "reason": "Precision-Recall curve is undefined because positive class has 0 rows.",
                "evaluation_source": evaluation_source,
                "score_source": score_source,
            }
        scores = (
            (score_matrix if pos == 1 else -score_matrix)
            if score_matrix.ndim == 1
            else score_matrix[:, pos]
        )
        prec, rec, thr = precision_recall_curve(y_bin, scores)
        ap_val = round(float(average_precision_score(y_bin, scores)), 6)
        # precision_recall_curve returns recall in decreasing order; sort ascending for trapezoid
        trap_auc = round(float(sklearn_auc(rec[::-1], prec[::-1])), 6)
        prevalence = round(float(pos_cnt / len(yt)), 6)
        points, sampled = _downsample_pr(rec, prec, thr, max_points=max_curve_points)

        return {
            "available": True,
            "mode": "binary",
            "evaluation_source": evaluation_source,
            "score_source": score_source,
            "positive_class": classes[pos],
            "positive_index": pos,
            "average_precision": ap_val,
            "trapezoidal_pr_auc": trap_auc,
            "macro_average_precision": None,
            "weighted_average_precision": None,
            "prevalence_baseline": prevalence,
            "convention_note": PR_CONVENTION_NOTE,
            "imbalance_guidance": PR_IMBALANCE_GUIDANCE,
            "curves": [
                {
                    "class_label": classes[pos],
                    "class_index": pos,
                    "average_precision": ap_val,
                    "trapezoidal_pr_auc": trap_auc,
                    "prevalence": prevalence,
                    "support": pos_cnt,
                    "total_curve_points": int(len(rec)),
                    "displayed_curve_points": int(len(points)),
                    "downsampled_for_display": sampled,
                    "points": points,
                }
            ],
            "unavailable_classes": [],
            "warnings": [],
        }

    # Multiclass One-vs-Rest
    curves: list[dict[str, Any]] = []
    unavailable_classes: list[dict[str, str]] = []
    aps: list[float] = []
    weights: list[int] = []

    for ci, cls_lbl in enumerate(classes):
        y_ovr = (yt == ci).astype(int)
        pos_cnt = int(np.sum(y_ovr))
        if pos_cnt == 0:
            unavailable_classes.append(
                {
                    "class_label": cls_lbl,
                    "reason": "No positive observations in evaluation partition.",
                }
            )
            continue
        scores = score_matrix[:, ci]
        prec, rec, thr = precision_recall_curve(y_ovr, scores)
        ap_val = round(float(average_precision_score(y_ovr, scores)), 6)
        trap_auc = round(float(sklearn_auc(rec[::-1], prec[::-1])), 6)
        prevalence = round(float(pos_cnt / len(yt)), 6)
        points, sampled = _downsample_pr(rec, prec, thr, max_points=max_curve_points)
        aps.append(ap_val)
        weights.append(pos_cnt)
        curves.append(
            {
                "class_label": cls_lbl,
                "class_index": ci,
                "average_precision": ap_val,
                "trapezoidal_pr_auc": trap_auc,
                "prevalence": prevalence,
                "support": pos_cnt,
                "total_curve_points": int(len(rec)),
                "displayed_curve_points": int(len(points)),
                "downsampled_for_display": sampled,
                "points": points,
            }
        )

    if not curves:
        return {
            "available": False,
            "reason": "No class has positive observations for Precision-Recall analysis.",
            "evaluation_source": evaluation_source,
            "score_source": score_source,
        }

    macro_ap = round(float(np.mean(aps)), 6)
    weighted_ap = round(float(np.average(aps, weights=weights)), 6)
    return {
        "available": True,
        "mode": "multiclass_ovr",
        "evaluation_source": evaluation_source,
        "score_source": score_source,
        "positive_class": None,
        "positive_index": None,
        "average_precision": macro_ap,
        "trapezoidal_pr_auc": None,
        "macro_average_precision": macro_ap,
        "weighted_average_precision": weighted_ap,
        "prevalence_baseline": None,
        "convention_note": PR_CONVENTION_NOTE,
        "imbalance_guidance": PR_IMBALANCE_GUIDANCE,
        "curves": curves,
        "unavailable_classes": unavailable_classes,
        "warnings": [],
    }
