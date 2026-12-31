"""Binary & multiclass One-vs-Rest ROC curves and AUC analysis (Step 7 / AML-090)."""

import math
from typing import Any

import numpy as np
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import roc_curve

from app.ml_engine.evaluation.common import MAX_CURVE_POINTS


def _downsample_curve(
    xs: np.ndarray,
    ys: np.ndarray,
    thresholds: np.ndarray,
    *,
    max_points: int = MAX_CURVE_POINTS,
) -> tuple[list[dict[str, float | None]], bool]:
    n = len(xs)
    cap = max(10, int(max_points))
    sampled = n > cap
    if sampled:
        idx = np.unique(np.linspace(0, n - 1, cap, dtype=int))
    else:
        idx = np.arange(n, dtype=int)

    points: list[dict[str, float | None]] = []
    for i in idx:
        t_raw = float(thresholds[i]) if i < len(thresholds) else float("nan")
        t_val = round(t_raw, 6) if math.isfinite(t_raw) else None
        points.append(
            {
                "fpr": round(float(xs[i]), 6),
                "tpr": round(float(ys[i]), 6),
                "threshold": t_val,
            }
        )
    return points, sampled


def compute_roc_analysis(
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
    """Compute binary or multiclass OvR ROC curves and exact full-data ROC-AUC."""
    yt = np.asarray(y_true, dtype=int).ravel()
    n_classes = len(classes)
    is_binary = n_classes == 2

    if len(yt) == 0:
        return {
            "available": False,
            "reason": "Evaluation partition contains zero observations.",
            "evaluation_source": evaluation_source,
        }

    # Resolve score matrix + honest provenance
    score_matrix: np.ndarray | None = None
    score_source: str | None = None
    score_note: str | None = None

    if y_proba is not None:
        arr = np.asarray(y_proba, dtype=np.float64)
        if arr.ndim == 2 and arr.shape == (len(yt), n_classes) and np.all(np.isfinite(arr)):
            score_matrix = arr
            score_source = probability_source or "predict_proba"
            score_note = "Computed from class probability estimates."
    if score_matrix is None and decision_scores is not None:
        d_arr = np.asarray(decision_scores, dtype=np.float64)
        if np.all(np.isfinite(d_arr)):
            if is_binary and d_arr.ndim == 1 and len(d_arr) == len(yt):
                score_matrix = d_arr
                score_source = "decision_function"
                score_note = (
                    "Computed from raw estimator decision_function scores. Decision scores are "
                    "not calibrated probabilities."
                )
            elif d_arr.ndim == 2 and d_arr.shape == (len(yt), n_classes):
                score_matrix = d_arr
                score_source = "decision_function"
                score_note = (
                    "Computed from raw estimator decision_function scores. Decision scores are "
                    "not calibrated probabilities."
                )

    if score_matrix is None:
        return {
            "available": False,
            "reason": (
                "Estimator does not expose valid probability estimates or decision_function scores "
                "for ROC curve computation."
            ),
            "evaluation_source": evaluation_source,
        }

    random_ref = [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]

    if is_binary:
        pos = positive_index if positive_index in (0, 1) else 1
        y_bin = (yt == pos).astype(int)
        if len(set(y_bin.tolist())) < 2:
            return {
                "available": False,
                "reason": (
                    "ROC curve is undefined because the evaluation partition contains only a "
                    "single ground-truth class."
                ),
                "evaluation_source": evaluation_source,
                "score_source": score_source,
            }
        if score_matrix.ndim == 1:
            scores = score_matrix if pos == 1 else -score_matrix
        else:
            scores = score_matrix[:, pos]

        fpr, tpr, thresholds = roc_curve(y_bin, scores)
        exact_auc = round(float(sklearn_auc(fpr, tpr)), 6)
        points, sampled = _downsample_curve(fpr, tpr, thresholds, max_points=max_curve_points)

        return {
            "available": True,
            "mode": "binary",
            "evaluation_source": evaluation_source,
            "score_source": score_source,
            "score_note": score_note,
            "positive_class": classes[pos],
            "positive_index": pos,
            "auc": exact_auc,
            "macro_auc": None,
            "weighted_auc": None,
            "reference_line": random_ref,
            "curves": [
                {
                    "class_label": classes[pos],
                    "class_index": pos,
                    "auc": exact_auc,
                    "support": int(np.sum(y_bin)),
                    "total_curve_points": int(len(fpr)),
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
    valid_aucs: list[float] = []
    valid_weights: list[int] = []

    for ci, cls_lbl in enumerate(classes):
        y_ovr = (yt == ci).astype(int)
        pos_cnt = int(np.sum(y_ovr))
        if pos_cnt == 0 or pos_cnt == len(yt):
            unavailable_classes.append(
                {
                    "class_label": cls_lbl,
                    "reason": (
                        "No positive observations in evaluation partition."
                        if pos_cnt == 0
                        else "All observations belong to this class; no negative examples."
                    ),
                }
            )
            continue
        fpr, tpr, thresholds = roc_curve(y_ovr, score_matrix[:, ci])
        exact_auc = round(float(sklearn_auc(fpr, tpr)), 6)
        points, sampled = _downsample_curve(fpr, tpr, thresholds, max_points=max_curve_points)
        valid_aucs.append(exact_auc)
        valid_weights.append(pos_cnt)
        curves.append(
            {
                "class_label": cls_lbl,
                "class_index": ci,
                "auc": exact_auc,
                "support": pos_cnt,
                "total_curve_points": int(len(fpr)),
                "displayed_curve_points": int(len(points)),
                "downsampled_for_display": sampled,
                "points": points,
            }
        )

    if not curves:
        return {
            "available": False,
            "reason": "No class has both positive and negative observations for OvR ROC.",
            "evaluation_source": evaluation_source,
            "score_source": score_source,
            "unavailable_classes": unavailable_classes,
        }

    macro_auc = round(float(np.mean(valid_aucs)), 6)
    weighted_auc = round(float(np.average(valid_aucs, weights=valid_weights)), 6)
    warnings = (
        [f"{len(unavailable_classes)} class(es) omitted from OvR ROC due to zero/single support."]
        if unavailable_classes
        else []
    )
    return {
        "available": True,
        "mode": "multiclass_ovr",
        "evaluation_source": evaluation_source,
        "score_source": score_source,
        "score_note": score_note,
        "positive_class": None,
        "positive_index": None,
        "auc": macro_auc,
        "macro_auc": macro_auc,
        "weighted_auc": weighted_auc,
        "reference_line": random_ref,
        "curves": curves,
        "unavailable_classes": unavailable_classes,
        "warnings": warnings,
    }
