"""Classification metric calculations with explicit unavailable-metric semantics."""

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.training.classification.labels import TargetLabelManager


def _clean_float(value: Any) -> float | None:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, 6)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    label_manager: TargetLabelManager,
    y_proba: np.ndarray | None = None,
    decision_scores: np.ndarray | None = None,
    averaging: str | None = None,
) -> dict[str, Any]:
    """Calculate classification metrics honestly without fabricating unavailable scores.

    Distinguishes class predictions (`y_pred`), probabilities (`y_proba`), and
    raw margins (`decision_scores`). Decision scores are NEVER used for `log_loss`.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n_classes = len(label_manager.classes_)
    all_labels = list(range(n_classes))
    is_binary = label_manager.problem_type == ProblemType.BINARY_CLASSIFICATION.value

    if averaging is None:
        eff_avg = "binary" if is_binary else "macro"
    else:
        eff_avg = averaging
    if not is_binary and eff_avg == "binary":
        eff_avg = "macro"

    values: dict[str, float | None] = {}
    unavailable: dict[str, str] = {}
    warnings: list[str] = []

    present_true = set(yt.tolist())
    present_pred = set(yp.tolist())
    missing_true = label_manager.missing_classes_in(yt)
    if missing_true:
        warnings.append(
            "Evaluation partition is missing ground-truth class(es): " + ", ".join(missing_true)
        )
    missing_pred = [
        lbl for idx, lbl in label_manager.index_to_label_.items() if idx not in present_pred
    ]
    if missing_pred:
        warnings.append(
            "Model never predicted class(es): "
            + ", ".join(missing_pred)
            + " (zero-division guarded)."
        )

    # 1. Label-based metrics
    values["accuracy"] = _clean_float(accuracy_score(yt, yp))

    if len(present_true) >= 1:
        values["balanced_accuracy"] = _clean_float(balanced_accuracy_score(yt, yp))
    else:
        values["balanced_accuracy"] = None
        unavailable["balanced_accuracy"] = "No ground-truth observations available."

    pr_kwargs: dict[str, Any] = {"average": eff_avg, "zero_division": 0}
    if eff_avg == "binary":
        pr_kwargs["pos_label"] = (
            label_manager.positive_index_ if label_manager.positive_index_ is not None else 1
        )

    values["precision"] = _clean_float(precision_score(yt, yp, **pr_kwargs))
    values["recall"] = _clean_float(recall_score(yt, yp, **pr_kwargs))
    values["f1"] = _clean_float(f1_score(yt, yp, **pr_kwargs))

    # Specificity (binary only: TN / (TN + FP))
    if is_binary:
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        if (tn + fp) > 0:
            values["specificity"] = _clean_float(tn / (tn + fp))
        else:
            values["specificity"] = None
            unavailable["specificity"] = "No negative-class ground-truth observations in partition."
    else:
        values["specificity"] = None
        unavailable["specificity"] = "Specificity is defined for binary classification only."

    # Matthews correlation coefficient & Cohen's kappa
    if len(present_true) < 2 and len(present_pred) < 2:
        values["matthews_corrcoef"] = None
        unavailable["matthews_corrcoef"] = (
            "Undefined when both ground-truth and predictions contain only a single class."
        )
        values["cohen_kappa"] = None
        unavailable["cohen_kappa"] = (
            "Undefined when both ground-truth and predictions contain only a single class."
        )
    else:
        mcc = _clean_float(matthews_corrcoef(yt, yp))
        values["matthews_corrcoef"] = mcc
        if mcc is None:
            unavailable["matthews_corrcoef"] = "MCC could not be computed cleanly."
        kappa = _clean_float(cohen_kappa_score(yt, yp, labels=all_labels))
        values["cohen_kappa"] = kappa
        if kappa is None:
            unavailable["cohen_kappa"] = "Cohen's kappa is undefined for this partition."

    # 2. Probability / score-based metrics (ROC-AUC, PR-AUC, Log Loss)
    has_proba = y_proba is not None
    has_decision = decision_scores is not None

    if is_binary:
        pos_idx = label_manager.positive_index_ if label_manager.positive_index_ is not None else 1
        if len(present_true) < 2:
            reason = "Requires both positive and negative classes in evaluation partition."
            values["roc_auc"] = None
            unavailable["roc_auc"] = reason
            values["pr_auc"] = None
            unavailable["pr_auc"] = reason
        else:
            cont_score: np.ndarray | None = None
            if (
                has_proba
                and y_proba is not None
                and y_proba.ndim == 2
                and y_proba.shape[1] > pos_idx
            ):
                cont_score = np.asarray(y_proba[:, pos_idx], dtype=float)
            elif has_decision and decision_scores is not None:
                ds = np.asarray(decision_scores, dtype=float)
                cont_score = ds if ds.ndim == 1 else ds[:, pos_idx]

            if cont_score is None:
                reason = "Estimator does not provide probabilities or decision scores."
                values["roc_auc"] = None
                unavailable["roc_auc"] = reason
                values["pr_auc"] = None
                unavailable["pr_auc"] = reason
            else:
                y_bin = (yt == pos_idx).astype(int)
                values["roc_auc"] = _clean_float(roc_auc_score(y_bin, cont_score))
                values["pr_auc"] = _clean_float(average_precision_score(y_bin, cont_score))
    else:
        # Multiclass ROC-AUC & PR-AUC require aligned class probabilities and all classes in y_true.
        if not has_proba or y_proba is None:
            reason = (
                "Multiclass probability metrics require predict_proba; raw decision scores "
                "are not calibrated probabilities."
            )
            values["roc_auc"] = None
            unavailable["roc_auc"] = reason
            values["pr_auc"] = None
            unavailable["pr_auc"] = reason
        elif len(present_true) < n_classes:
            reason = (
                "Multiclass ROC-AUC/PR-AUC unavailable because evaluation partition is missing "
                "one or more target classes."
            )
            values["roc_auc"] = None
            unavailable["roc_auc"] = reason
            values["pr_auc"] = None
            unavailable["pr_auc"] = reason
        else:
            try:
                values["roc_auc"] = _clean_float(
                    roc_auc_score(
                        yt, y_proba, multi_class="ovr", average="weighted", labels=all_labels
                    )
                )
            except ValueError as exc:
                values["roc_auc"] = None
                unavailable["roc_auc"] = str(exc)
            try:
                y_oh = label_binarize(yt, classes=all_labels)
                values["pr_auc"] = _clean_float(
                    average_precision_score(y_oh, y_proba, average="macro")
                )
            except ValueError as exc:
                values["pr_auc"] = None
                unavailable["pr_auc"] = str(exc)

    # Log Loss strictly requires genuine probabilities (NEVER decision_function margins).
    if has_proba and y_proba is not None:
        try:
            values["log_loss"] = _clean_float(log_loss(yt, y_proba, labels=all_labels))
        except ValueError as exc:
            values["log_loss"] = None
            unavailable["log_loss"] = str(exc)
    else:
        values["log_loss"] = None
        unavailable["log_loss"] = (
            "Log loss requires probability predictions (predict_proba); raw decision function "
            "margins are never treated as calibrated probabilities."
        )

    # 3. Per-class breakdown
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        yt, yp, labels=all_labels, average=None, zero_division=0
    )
    per_class: dict[str, dict[str, float | int | None]] = {}
    for idx, cls_label in enumerate(label_manager.classes_):
        per_class[cls_label] = {
            "precision": _clean_float(prec_c[idx]),
            "recall": _clean_float(rec_c[idx]),
            "f1": _clean_float(f1_c[idx]),
            "support": int(sup_c[idx]),
        }

    return {
        "values": values,
        "unavailable": unavailable,
        "per_class": per_class,
        "averaging": eff_avg,
        "positive_label": label_manager.positive_label_,
        "prediction_representation": {
            "has_probabilities": has_proba,
            "has_decision_scores": has_decision,
        },
        "warnings": warnings,
    }
