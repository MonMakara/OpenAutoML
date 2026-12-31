"""Binary & multiclass confusion matrices with raw and normalized views (Step 5 / AML-090)."""

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix

from app.ml_engine.evaluation.common import MAX_CONFUSION_CLASSES
from app.ml_engine.evaluation.exceptions import EvaluationCompatibilityError

NORMALIZATION_LABELS: dict[str, str] = {
    "raw": "Raw observation counts",
    "true": "Normalized by actual class (rows sum to 1.0 where actual support > 0)",
    "pred": "Normalized by predicted class (columns sum to 1.0 where predicted count > 0)",
    "all": "Normalized across all observations (all cells sum to 1.0)",
}


def _safe_divide_matrix(num: np.ndarray, denom: np.ndarray) -> list[list[float]]:
    out = np.zeros_like(num, dtype=np.float64)
    mask = denom > 0
    out[mask] = num[mask] / denom[mask]
    return [[round(float(v), 6) for v in row] for row in out]


def compute_confusion_matrix_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None = None,
    evaluation_source: str = "cross_validation",
    max_classes: int = MAX_CONFUSION_CLASSES,
) -> dict[str, Any]:
    """Compute raw and normalized confusion matrices with full class ordering and edge safety."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    if len(yt) == 0 or len(yt) != len(yp):
        raise EvaluationCompatibilityError(
            "Confusion matrix requires non-empty y_true and y_pred arrays of equal length."
        )
    if not classes:
        raise EvaluationCompatibilityError("At least one class label is required.")

    n_classes = len(classes)
    all_indices = list(range(n_classes))
    full_cm = confusion_matrix(yt, yp, labels=all_indices)

    row_sums = full_cm.sum(axis=1)
    col_sums = full_cm.sum(axis=0)
    total = int(full_cm.sum())

    missing_actual = [classes[i] for i in range(n_classes) if int(row_sums[i]) == 0]
    missing_predicted = [classes[i] for i in range(n_classes) if int(col_sums[i]) == 0]
    warnings: list[str] = []
    if missing_actual:
        warnings.append(
            "Evaluation partition has zero actual observations for class(es): "
            + ", ".join(missing_actual)
        )
    if missing_predicted:
        warnings.append(
            "Model produced zero predictions for class(es): " + ", ".join(missing_predicted)
        )

    # Display cardinality cap for high-cardinality multiclass heatmaps
    cap = max(2, int(max_classes))
    truncated = n_classes > cap
    if truncated:
        # Select top `cap` classes by combined support (actual + predicted), keeping deterministic order
        support = row_sums + col_sums
        top_idx = sorted(sorted(range(n_classes), key=lambda i: (-int(support[i]), i))[:cap])
        display_classes = [classes[i] for i in top_idx]
        disp_cm = full_cm[np.ix_(top_idx, top_idx)]
        warnings.append(
            f"Dataset has {n_classes} classes; matrix display is capped at top {cap} classes by "
            "support for readability. Full per-class metrics remain available in the report."
        )
    else:
        display_classes = list(classes)
        disp_cm = full_cm

    disp_row_sums = disp_cm.sum(axis=1, keepdims=True)
    disp_col_sums = disp_cm.sum(axis=0, keepdims=True)
    disp_total = max(int(disp_cm.sum()), 1)

    raw_matrix = [[int(v) for v in row] for row in disp_cm]
    norm_true = _safe_divide_matrix(disp_cm, np.broadcast_to(disp_row_sums, disp_cm.shape))
    norm_pred = _safe_divide_matrix(disp_cm, np.broadcast_to(disp_col_sums, disp_cm.shape))
    norm_all = [[round(float(v) / disp_total, 6) for v in row] for row in disp_cm]

    binary_breakdown: dict[str, Any] | None = None
    if n_classes == 2:
        pos = positive_index if positive_index in (0, 1) else 1
        neg = 1 - pos
        tp = int(full_cm[pos, pos])
        fn = int(full_cm[pos, neg])
        fp = int(full_cm[neg, pos])
        tn = int(full_cm[neg, neg])
        binary_breakdown = {
            "positive_class": classes[pos],
            "negative_class": classes[neg],
            "positive_index": pos,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tpr": round(tp / (tp + fn), 6) if (tp + fn) > 0 else None,
            "tnr": round(tn / (tn + fp), 6) if (tn + fp) > 0 else None,
            "fpr": round(fp / (tn + fp), 6) if (tn + fp) > 0 else None,
            "fnr": round(fn / (tp + fn), 6) if (tp + fn) > 0 else None,
        }

    return {
        "evaluation_source": evaluation_source,
        "total_observations": total,
        "total_classes": n_classes,
        "displayed_classes": display_classes,
        "truncated_for_display": truncated,
        "max_display_classes": cap,
        "matrices": {
            "raw": raw_matrix,
            "true": norm_true,
            "pred": norm_pred,
            "all": norm_all,
        },
        "normalization_labels": dict(NORMALIZATION_LABELS),
        "actual_support": {classes[i]: int(row_sums[i]) for i in range(n_classes)},
        "predicted_support": {classes[i]: int(col_sums[i]) for i in range(n_classes)},
        "missing_actual_classes": missing_actual,
        "missing_predicted_classes": missing_predicted,
        "binary_breakdown": binary_breakdown,
        "warnings": warnings,
    }
