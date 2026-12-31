"""Bounded classification error and misclassification diagnostics (Step 11 / AML-090)."""

from collections import Counter
import math
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.evaluation.common import DIAGNOSTIC_NON_CAUSAL_NOTE, MAX_ERROR_EXAMPLES

_SENSITIVE_COL_TOKENS = (
    "password",
    "secret",
    "token",
    "ssn",
    "social_security",
    "credit_card",
    "card_number",
    "email",
    "phone",
    "mobile",
    "passport",
)
_MAX_PREVIEW_FEATURES = 6
_MAX_STR_LEN = 60


def _is_sensitive_column(col_name: str) -> bool:
    low = col_name.lower()
    return any(tok in low for tok in _SENSITIVE_COL_TOKENS)


def _sanitize_feature_value(col_name: str, val: Any) -> Any:
    if _is_sensitive_column(col_name):
        return "[redacted]"
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return round(fv, 4) if math.isfinite(fv) else None
    text = str(val)
    return text if len(text) <= _MAX_STR_LEN else f"{text[: _MAX_STR_LEN - 1]}…"


def compute_classification_error_analysis(
    row_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None = None,
    y_proba: np.ndarray | None = None,
    feature_df: pd.DataFrame | None = None,
    evaluation_source: str = "cross_validation",
    max_examples: int = MAX_ERROR_EXAMPLES,
) -> dict[str, Any]:
    """Summarize misclassifications, confused pairs, FP/FN counts & bounded safe examples."""
    rids = np.asarray(row_indices, dtype=int).ravel()
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    n = int(len(yt))

    if n == 0:
        return {
            "available": False,
            "reason": "No evaluation observations available for error analysis.",
            "evaluation_source": evaluation_source,
            "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
        }

    wrong_mask = yt != yp
    incorrect_count = int(np.sum(wrong_mask))
    correct_count = n - incorrect_count
    error_rate = round(incorrect_count / n, 6)

    pair_counts: Counter[tuple[int, int]] = Counter()
    for a, p in zip(yt[wrong_mask].tolist(), yp[wrong_mask].tolist(), strict=True):
        pair_counts[(a, p)] += 1

    most_confused = [
        {
            "actual_class": classes[a] if 0 <= a < len(classes) else str(a),
            "predicted_class": classes[p] if 0 <= p < len(classes) else str(p),
            "count": int(cnt),
            "share_of_errors": round(cnt / max(incorrect_count, 1), 6),
        }
        for (a, p), cnt in pair_counts.most_common(15)
    ]

    is_binary = len(classes) == 2
    pos = positive_index if positive_index in (0, 1) else 1
    neg = 1 - pos
    fp_count = int(np.sum((yt == neg) & (yp == pos))) if is_binary else None
    fn_count = int(np.sum((yt == pos) & (yp == neg))) if is_binary else None

    # Build bounded misclassified examples (most confident errors first when proba available)
    cap = max(1, min(int(max_examples), MAX_ERROR_EXAMPLES))
    wrong_positions = np.flatnonzero(wrong_mask)

    confidences: np.ndarray | None = None
    if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[0] == n:
        confidences = y_proba[np.arange(n), np.clip(yp, 0, y_proba.shape[1] - 1)]

    if confidences is not None and len(wrong_positions) > 0:
        order = np.argsort(-confidences[wrong_positions], kind="mergesort")
        ordered_wrong = wrong_positions[order]
    else:
        ordered_wrong = wrong_positions

    selected_pos = ordered_wrong[:cap]
    preview_cols = (
        list(feature_df.columns[:_MAX_PREVIEW_FEATURES]) if feature_df is not None else []
    )

    examples: list[dict[str, Any]] = []
    for pos_i in selected_pos.tolist():
        a_idx = int(yt[pos_i])
        p_idx = int(yp[pos_i])
        err_kind = "misclassification"
        if is_binary:
            err_kind = "false_positive" if (a_idx == neg and p_idx == pos) else "false_negative"
        conf_val = (
            round(float(confidences[pos_i]), 6)
            if confidences is not None and math.isfinite(float(confidences[pos_i]))
            else None
        )
        feat_snippet: dict[str, Any] = {}
        if feature_df is not None and pos_i < len(feature_df):
            row_obj = feature_df.iloc[pos_i]
            for col in preview_cols:
                feat_snippet[str(col)] = _sanitize_feature_value(str(col), row_obj[col])

        examples.append(
            {
                "row_index": int(rids[pos_i]),
                "actual_class": classes[a_idx] if 0 <= a_idx < len(classes) else str(a_idx),
                "predicted_class": classes[p_idx] if 0 <= p_idx < len(classes) else str(p_idx),
                "error_type": err_kind,
                "predicted_confidence": conf_val,
                "features": feat_snippet,
            }
        )

    return {
        "available": True,
        "evaluation_source": evaluation_source,
        "total_observations": n,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "error_rate": error_rate,
        "false_positives_count": fp_count,
        "false_negatives_count": fn_count,
        "most_confused_pairs": most_confused,
        "displayed_examples_count": len(examples),
        "examples_truncated": incorrect_count > len(examples),
        "max_examples_limit": cap,
        "examples": examples,
        "disclaimer": DIAGNOSTIC_NON_CAUSAL_NOTE,
    }
