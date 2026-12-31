"""Development-only binary classification threshold trade-off and selection (Step 10 / AML-090)."""

from typing import Any

import numpy as np

from app.ml_engine.evaluation.common import (
    DEFAULT_THRESHOLD_GRID_POINTS,
    EvaluationSourceType,
    ThresholdObjective,
)
from app.ml_engine.evaluation.exceptions import EvaluationCompatibilityError
from app.ml_engine.evaluation.sources import assert_source_allowed_for_purpose

THRESHOLD_GOVERNANCE_NOTE = (
    "Decision thresholds must be selected strictly on permitted development data (cross-validation "
    "or validation partition) and frozen before final held-out test evaluation. Changing a "
    "threshold after viewing held-out test results invalidates independent test estimation."
)


def _metrics_from_counts(
    *, tp: int, fp: int, fn: int, tn: int, thr: float, total: int
) -> dict[str, Any]:
    n = max(total, 1)

    precision = round(tp / (tp + fp), 6) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 6) if (tp + fn) > 0 else None
    specificity = round(tn / (tn + fp), 6) if (tn + fp) > 0 else None
    fpr = round(fp / (tn + fp), 6) if (tn + fp) > 0 else None
    fnr = round(fn / (tp + fn), 6) if (tp + fn) > 0 else None

    if precision is not None and recall is not None and (precision + recall) > 0:
        f1: float | None = round(2.0 * precision * recall / (precision + recall), 6)
    elif precision is None or recall is None:
        f1 = None
    else:
        f1 = 0.0

    bal_acc = (
        round(0.5 * (recall + specificity), 6)
        if recall is not None and specificity is not None
        else None
    )
    youden = (
        round(recall + specificity - 1.0, 6)
        if recall is not None and specificity is not None
        else None
    )

    return {
        "threshold": round(float(thr), 6),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "balanced_accuracy": bal_acc,
        "youden_j": youden,
        "predicted_positive_count": int(tp + fp),
        "predicted_positive_rate": round(float((tp + fp) / n), 6),
    }


def _sweep_thresholds_vectorized(
    y_bin: np.ndarray, scores: np.ndarray, thresholds: np.ndarray
) -> list[dict[str, Any]]:
    """Compute exact threshold trade-offs in O(N log N + G log N) using prefix sums."""
    n = int(len(y_bin))
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_bin[order]

    pos_before = np.empty(n + 1, dtype=np.int64)
    pos_before[0] = 0
    np.cumsum(sorted_y, out=pos_before[1:])
    total_pos = int(pos_before[n])

    indices = np.searchsorted(sorted_scores, thresholds, side="left")
    out: list[dict[str, Any]] = []
    for thr_val, idx_val in zip(thresholds.tolist(), indices.tolist(), strict=True):
        idx = int(idx_val)
        fn = int(pos_before[idx])
        tp = total_pos - fn
        pred_pos_cnt = n - idx
        fp = pred_pos_cnt - tp
        tn = idx - fn
        out.append(_metrics_from_counts(tp=tp, fp=fp, fn=fn, tn=tn, thr=float(thr_val), total=n))
    return out


def _resolve_binary_scores(
    y_true: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None,
    y_proba: np.ndarray | None,
    decision_scores: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, int, str, float]:
    if len(classes) != 2:
        raise EvaluationCompatibilityError(
            "Threshold analysis is supported for binary classification only."
        )
    yt = np.asarray(y_true, dtype=int).ravel()
    pos = positive_index if positive_index in (0, 1) else 1
    y_bin = (yt == pos).astype(int)

    if y_proba is not None:
        arr = np.asarray(y_proba, dtype=np.float64)
        if arr.ndim == 2 and arr.shape == (len(yt), 2) and np.all(np.isfinite(arr)):
            return y_bin, arr[:, pos], pos, "probability", 0.5

    if decision_scores is not None:
        d = np.asarray(decision_scores, dtype=np.float64).ravel()
        if len(d) == len(yt) and np.all(np.isfinite(d)):
            oriented = d if pos == 1 else -d
            return y_bin, oriented, pos, "decision_score", 0.0

    raise EvaluationCompatibilityError(
        "Threshold analysis requires valid binary probability estimates or decision_function scores."
    )


def compute_threshold_analysis(
    y_true: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None = None,
    evaluation_source: EvaluationSourceType | str = EvaluationSourceType.CROSS_VALIDATION,
    y_proba: np.ndarray | None = None,
    decision_scores: np.ndarray | None = None,
    n_thresholds: int = DEFAULT_THRESHOLD_GRID_POINTS,
) -> dict[str, Any]:
    """Compute binary threshold trade-off curve; disables selection controls on held-out test."""
    src = EvaluationSourceType(str(evaluation_source))
    if len(classes) != 2:
        return {
            "available": False,
            "reason": "Threshold analysis applies to binary classification only.",
            "evaluation_source": src.value,
        }

    try:
        y_bin, scores, pos, score_type, default_thr = _resolve_binary_scores(
            y_true,
            classes=classes,
            positive_index=positive_index,
            y_proba=y_proba,
            decision_scores=decision_scores,
        )
    except EvaluationCompatibilityError as exc:
        return {
            "available": False,
            "reason": str(exc),
            "evaluation_source": src.value,
        }

    if len(set(y_bin.tolist())) < 2:
        return {
            "available": False,
            "reason": "Threshold trade-offs require both positive and negative ground-truth rows.",
            "evaluation_source": src.value,
        }

    count = max(11, min(int(n_thresholds), 201))
    if score_type == "probability":
        grid = np.linspace(0.0, 1.0, count)
    else:
        lo, hi = float(np.min(scores)), float(np.max(scores))
        if hi - lo <= 1e-12:
            grid = np.array([lo])
        else:
            grid = np.linspace(lo, hi, count)

    combined = np.append(grid, default_thr)
    all_points = _sweep_thresholds_vectorized(y_bin, scores, combined)
    points = all_points[:-1]
    default_point = all_points[-1]
    selection_allowed = src not in (
        EvaluationSourceType.HELD_OUT_TEST,
        EvaluationSourceType.TRAINING_DIAGNOSTICS,
    )

    warnings: list[str] = []
    if not selection_allowed:
        warnings.append(
            f"Threshold optimization is disabled on evaluation source '{src.value}' to prevent "
            "data leakage. Inspect trade-offs on development data only."
        )

    return {
        "available": True,
        "evaluation_source": src.value,
        "selection_allowed": selection_allowed,
        "positive_class": classes[pos],
        "positive_index": pos,
        "score_type": score_type,
        "default_threshold": default_thr,
        "default_operating_point": default_point,
        "points": points,
        "governance_note": THRESHOLD_GOVERNANCE_NOTE,
        "warnings": warnings,
    }


def select_development_threshold(
    y_true: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None = None,
    evaluation_source: EvaluationSourceType | str = EvaluationSourceType.CROSS_VALIDATION,
    objective: ThresholdObjective = ThresholdObjective.F1,
    min_recall: float = 0.80,
    y_proba: np.ndarray | None = None,
    decision_scores: np.ndarray | None = None,
    n_thresholds: int = DEFAULT_THRESHOLD_GRID_POINTS,
) -> dict[str, Any]:
    """Select an optimal binary threshold strictly on permitted development data (never test)."""
    src = assert_source_allowed_for_purpose(evaluation_source, purpose="threshold_selection")
    analysis = compute_threshold_analysis(
        y_true,
        classes=classes,
        positive_index=positive_index,
        evaluation_source=src,
        y_proba=y_proba,
        decision_scores=decision_scores,
        n_thresholds=n_thresholds,
    )
    if not analysis.get("available"):
        raise EvaluationCompatibilityError(
            analysis.get("reason") or "Threshold analysis unavailable."
        )

    points: list[dict[str, Any]] = analysis["points"]
    default_thr = float(analysis["default_threshold"])

    def _choose_best(candidates: list[dict[str, Any]], key_name: str) -> dict[str, Any]:
        valid = [p for p in candidates if p.get(key_name) is not None]
        if not valid:
            return analysis["default_operating_point"]
        # Deterministic tie-break: highest objective, then closest to default threshold
        return sorted(
            valid,
            key=lambda p: (-float(p[key_name]), abs(float(p["threshold"]) - default_thr)),
        )[0]

    if objective == ThresholdObjective.PRECISION_AT_RECALL:
        eligible = [p for p in points if p.get("recall") is not None and p["recall"] >= min_recall]
        best = _choose_best(eligible, "precision") if eligible else _choose_best(points, "recall")
        obj_label = f"precision_at_recall>={min_recall:.2f}"
    elif objective == ThresholdObjective.YOUDEN_J:
        best = _choose_best(points, "youden_j")
        obj_label = "youden_j"
    elif objective == ThresholdObjective.BALANCED_ACCURACY:
        best = _choose_best(points, "balanced_accuracy")
        obj_label = "balanced_accuracy"
    else:
        best = _choose_best(points, "f1")
        obj_label = "f1"

    return {
        "selected_threshold": best["threshold"],
        "score_type": analysis["score_type"],
        "objective": obj_label,
        "positive_class": analysis["positive_class"],
        "positive_index": analysis["positive_index"],
        "selected_on_source": src.value,
        "operating_point": best,
        "default_operating_point": analysis["default_operating_point"],
        "governance_note": THRESHOLD_GOVERNANCE_NOTE,
    }
