"""Detailed classification evaluation reports extending existing classification metrics."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.metrics import compute_classification_metrics

_EXTRA_METRIC_DEFS: dict[str, tuple[str, str]] = {
    "accuracy": ("Proportion of correctly classified observations.", "maximize"),
    "balanced_accuracy": ("Arithmetic mean of recall obtained on each present class.", "maximize"),
    "precision": ("Ratio of true positives to all predicted positives.", "maximize"),
    "recall": ("Ratio of true positives to all actual positives (sensitivity).", "maximize"),
    "f1": ("Harmonic mean of precision and recall.", "maximize"),
    "specificity": ("True negative rate TN / (TN + FP) for binary classification.", "maximize"),
    "matthews_corrcoef": (
        "Balanced correlation coefficient in [-1, 1] accounting for all confusion cells.",
        "maximize",
    ),
    "cohen_kappa": (
        "Agreement between predictions and ground truth adjusted for chance agreement.",
        "maximize",
    ),
    "roc_auc": ("Area under the Receiver Operating Characteristic curve.", "maximize"),
    "pr_auc": ("Average precision summary across precision-recall thresholds.", "maximize"),
    "log_loss": (
        "Cross-entropy loss computed strictly from genuine class probabilities.",
        "minimize",
    ),
}


def _metric_definition_and_direction(metric_id: str) -> tuple[str, str]:
    spec = METRICS_REGISTRY.get(metric_id)
    if spec is not None:
        return spec.description, spec.direction
    return _EXTRA_METRIC_DEFS.get(metric_id, (f"Classification metric '{metric_id}'.", "maximize"))


def _safe_float(val: Any) -> float | None:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fv):
        return None
    return round(fv, 6)


def compute_detailed_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    label_manager: TargetLabelManager,
    evaluation_source: str,
    y_proba: np.ndarray | None = None,
    decision_scores: np.ndarray | None = None,
    averaging: str | None = None,
) -> dict[str, Any]:
    """Produce rich classification metric envelopes, per-class breakdown, and averages."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    n_obs = int(len(yt))
    classes = list(label_manager.classes_)
    n_classes = len(classes)
    is_binary = label_manager.problem_type == ProblemType.BINARY_CLASSIFICATION.value
    pos_idx = label_manager.positive_index_ if label_manager.positive_index_ is not None else 1

    eff_avg = ("binary" if is_binary else "macro") if averaging is None else averaging
    if not is_binary and eff_avg == "binary":
        eff_avg = "macro"

    base = compute_classification_metrics(
        yt,
        yp,
        label_manager=label_manager,
        y_proba=y_proba,
        decision_scores=decision_scores,
        averaging=eff_avg,
    )

    values: dict[str, float | None] = dict(base.get("values") or {})
    unavailable: dict[str, str] = dict(base.get("unavailable") or {})
    warnings: list[str] = list(base.get("warnings") or [])

    # Ensure Cohen's kappa is always computed with explicit single-class handling
    if "cohen_kappa" not in values:
        if len(set(yt.tolist())) < 2 and len(set(yp.tolist())) < 2:
            values["cohen_kappa"] = None
            unavailable["cohen_kappa"] = (
                "Undefined because both ground truth and predictions contain only one class."
            )
        else:
            values["cohen_kappa"] = _safe_float(cohen_kappa_score(yt, yp))

    # Build rich self-describing metric envelopes
    metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "matthews_corrcoef",
        "cohen_kappa",
        "roc_auc",
        "pr_auc",
        "log_loss",
    ]
    averaged_keys = {"precision", "recall", "f1", "roc_auc", "pr_auc"}
    metrics_detailed: dict[str, dict[str, Any]] = {}
    for mk in metric_keys:
        val = values.get(mk)
        defn, direction = _metric_definition_and_direction(mk)
        reason = unavailable.get(mk)
        metrics_detailed[mk] = {
            "metric_id": mk,
            "value": val,
            "definition": defn,
            "evaluation_source": evaluation_source,
            "averaging": eff_avg if mk in averaged_keys else None,
            "direction": direction,
            "available": val is not None,
            "unavailable_reason": reason,
        }

    # Per-class breakdown with explicit zero-division transparency (no silent 0.0 fabrication)
    cm = confusion_matrix(yt, yp, labels=list(range(n_classes)))
    total_cm = int(cm.sum())
    per_class: list[dict[str, Any]] = []
    for i, lbl in enumerate(classes):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        pred_cnt = int(cm[:, i].sum())
        fp = pred_cnt - tp
        fn = support - tp
        tn = total_cm - tp - fp - fn

        prec = round(tp / pred_cnt, 6) if pred_cnt > 0 else None
        prec_reason = None if pred_cnt > 0 else "Zero predicted observations for this class."

        rec = round(tp / support, 6) if support > 0 else None
        rec_reason = None if support > 0 else "Zero ground-truth observations for this class."

        if prec is not None and rec is not None and (prec + rec) > 0:
            f1_v: float | None = round(2.0 * prec * rec / (prec + rec), 6)
            f1_reason = None
        elif pred_cnt == 0 or support == 0:
            f1_v = None
            f1_reason = "Undefined because precision or recall has zero denominator."
        else:
            f1_v = 0.0
            f1_reason = None

        spec = round(tn / (tn + fp), 6) if (tn + fp) > 0 else None
        spec_reason = None if (tn + fp) > 0 else "No non-class negative observations available."

        per_class.append(
            {
                "class_index": i,
                "class_label": lbl,
                "is_positive_class": bool(is_binary and i == pos_idx),
                "support": support,
                "predicted_count": pred_cnt,
                "precision": prec,
                "precision_unavailable_reason": prec_reason,
                "recall": rec,
                "recall_unavailable_reason": rec_reason,
                "f1": f1_v,
                "f1_unavailable_reason": f1_reason,
                "specificity": spec,
                "specificity_unavailable_reason": spec_reason,
            }
        )

    # Averaging summary table (macro, micro, weighted, and binary where applicable)
    avg_modes = ["macro", "micro", "weighted"]
    if is_binary:
        avg_modes.insert(0, "binary")
    averages: dict[str, dict[str, Any]] = {}
    for mode in avg_modes:
        kw: dict[str, Any] = {"average": mode, "zero_division": np.nan}
        if mode == "binary":
            kw["pos_label"] = pos_idx
        p_val = _safe_float(precision_score(yt, yp, **kw))
        r_val = _safe_float(recall_score(yt, yp, **kw))
        f_val = _safe_float(f1_score(yt, yp, **kw))
        averages[mode] = {
            "averaging": mode,
            "precision": p_val,
            "recall": r_val,
            "f1": f_val,
            "support": n_obs,
            "zero_division_convention": "Undefined classes excluded (NaN -> null) rather than silently replaced with 0.",
        }

    return {
        "evaluation_source": evaluation_source,
        "problem_type": label_manager.problem_type,
        "n_observations": n_obs,
        "classes": classes,
        "positive_label": label_manager.positive_label_,
        "default_averaging": eff_avg,
        "metrics": metrics_detailed,
        "per_class": per_class,
        "averages": averages,
        "warnings": warnings,
    }
