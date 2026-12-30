"""Deterministic binary and multiclass target label encoding and probability alignment."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.training.exceptions import TrainingCompatibilityError


def _label_to_canonical_str(value: Any) -> str:
    """Convert scalar target label into a deterministic user-visible string key."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if fval.is_integer():
            return str(int(fval))
        return repr(fval)
    return str(value)


def _sort_key(raw: Any) -> tuple[int, Any]:
    if isinstance(raw, (bool, np.bool_)):
        return (0, int(bool(raw)))
    if isinstance(raw, (int, np.integer, float, np.floating)):
        return (1, float(raw))
    return (2, str(raw))


class TargetLabelManager:
    """Maintains deterministic mapping between user-visible class labels and 0..K-1 indices."""

    def __init__(
        self,
        *,
        problem_type: str,
        positive_label: str | int | float | bool | None = None,
    ) -> None:
        if problem_type not in (
            ProblemType.BINARY_CLASSIFICATION.value,
            ProblemType.MULTICLASS_CLASSIFICATION.value,
        ):
            raise TrainingCompatibilityError(
                f"TargetLabelManager supports classification only, got '{problem_type}'."
            )
        self.problem_type = problem_type
        self.requested_positive_label = positive_label

        self.classes_: list[str] = []
        self.label_to_index_: dict[str, int] = {}
        self.index_to_label_: dict[int, str] = {}
        self.positive_label_: str | None = None
        self.positive_index_: int | None = None

    def fit(self, y: pd.Series | np.ndarray | list[Any]) -> "TargetLabelManager":
        series = pd.Series(y)
        if series.isna().any():
            raise TrainingCompatibilityError(
                "Target labels contain missing values; exclude missing targets before training."
            )

        # Preserve unique labels without silently merging distinct values.
        seen_by_key: dict[str, Any] = {}
        for val in series.tolist():
            key = _label_to_canonical_str(val)
            seen_by_key.setdefault(key, val)

        ordered_keys = [k for k, _ in sorted(seen_by_key.items(), key=lambda kv: _sort_key(kv[1]))]
        n_classes = len(ordered_keys)

        if self.problem_type == ProblemType.BINARY_CLASSIFICATION.value and n_classes != 2:
            raise TrainingCompatibilityError(
                f"Binary classification requires exactly 2 distinct target classes, found {n_classes}."
            )
        if self.problem_type == ProblemType.MULTICLASS_CLASSIFICATION.value and n_classes < 3:
            raise TrainingCompatibilityError(
                f"Multiclass classification requires at least 3 distinct target classes, found {n_classes}."
            )

        if self.problem_type == ProblemType.BINARY_CLASSIFICATION.value:
            if self.requested_positive_label is not None:
                pos_key = _label_to_canonical_str(self.requested_positive_label)
                if pos_key not in seen_by_key:
                    raise TrainingCompatibilityError(
                        f"Configured positive_label '{self.requested_positive_label}' was not found "
                        f"among target classes: {ordered_keys}."
                    )
                neg_key = [k for k in ordered_keys if k != pos_key][0]
                ordered_keys = [neg_key, pos_key]
            self.positive_label_ = ordered_keys[1]
            self.positive_index_ = 1
        else:
            self.positive_label_ = None
            self.positive_index_ = None

        self.classes_ = list(ordered_keys)
        self.label_to_index_ = {lbl: idx for idx, lbl in enumerate(self.classes_)}
        self.index_to_label_ = {idx: lbl for idx, lbl in enumerate(self.classes_)}
        return self

    def transform(self, y: pd.Series | np.ndarray | list[Any]) -> np.ndarray:
        if not self.classes_:
            raise TrainingCompatibilityError(
                "TargetLabelManager must be fitted before transform()."
            )
        series = pd.Series(y)
        if series.isna().any():
            raise TrainingCompatibilityError(
                "Target partition contains missing values; cannot encode missing targets."
            )
        encoded = np.empty(len(series), dtype=int)
        for i, val in enumerate(series.tolist()):
            key = _label_to_canonical_str(val)
            idx = self.label_to_index_.get(key)
            if idx is None:
                raise TrainingCompatibilityError(
                    f"Encountered unseen target class '{key}' not present in known classes "
                    f"{self.classes_}."
                )
            encoded[i] = idx
        return encoded

    def inverse_transform(self, y_encoded: np.ndarray | list[int]) -> list[str]:
        out: list[str] = []
        for idx in np.asarray(y_encoded, dtype=int).tolist():
            lbl = self.index_to_label_.get(int(idx))
            if lbl is None:
                raise TrainingCompatibilityError(f"Unknown encoded class index: {idx}.")
            out.append(lbl)
        return out

    def missing_classes_in(self, y_encoded: np.ndarray) -> list[str]:
        present = set(np.asarray(y_encoded, dtype=int).tolist())
        return [lbl for idx, lbl in self.index_to_label_.items() if idx not in present]

    def align_probabilities(
        self,
        proba: np.ndarray,
        estimator_classes: np.ndarray | list[int],
    ) -> np.ndarray:
        """Align estimator probability columns deterministically to 0..K-1 class order."""
        arr = np.asarray(proba, dtype=float)
        n_rows = arr.shape[0]
        n_classes = len(self.classes_)
        est_cls = [int(c) for c in np.asarray(estimator_classes).tolist()]
        if arr.ndim == 2 and arr.shape[1] == n_classes and est_cls == list(range(n_classes)):
            return arr

        aligned = np.zeros((n_rows, n_classes), dtype=float)
        for col_idx, cls_id in enumerate(est_cls):
            if 0 <= cls_id < n_classes and col_idx < arr.shape[1]:
                aligned[:, cls_id] = arr[:, col_idx]
        return aligned

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_type": self.problem_type,
            "classes": list(self.classes_),
            "label_to_index": dict(self.label_to_index_),
            "positive_label": self.positive_label_,
            "positive_index": self.positive_index_,
        }
