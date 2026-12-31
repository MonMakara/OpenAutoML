"""Probability calibration diagnostics and development-only calibrator fitting (Step 9 / AML-090)."""

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from app.ml_engine.evaluation.common import (
    DEFAULT_CALIBRATION_BINS,
    MAX_CALIBRATION_BINS,
    MIN_CALIBRATION_BINS,
    CalibrationMethod,
    EvaluationSourceType,
)
from app.ml_engine.evaluation.exceptions import EvaluationCompatibilityError
from app.ml_engine.evaluation.sources import assert_source_allowed_for_purpose

CALIBRATION_CAVEAT = (
    "Supporting predict_proba does not guarantee that predicted probabilities are well-calibrated. "
    "Calibration quality must be measured empirically on out-of-sample data; fitting a calibrator "
    "is strictly restricted to permitted development data (never held-out test observations)."
)

BINARY_BRIER_CONVENTION = (
    "Binary Brier score = mean((p_pos - y_pos)^2) in [0, 1] (lower is better; 0.25 corresponds "
    "to constant 0.5 probability)."
)

MULTICLASS_BRIER_CONVENTION = (
    "Multiclass Brier score (Brier 1950) = mean(sum_k (p_{ik} - y_{ik})^2) in [0, 2] across "
    "one-hot encoded targets (lower is better)."
)


def _compute_ece(y_bin: np.ndarray, probs: np.ndarray, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(y_bin[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 6)


def _probability_histogram(probs: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    counts, edges = np.histogram(np.clip(probs, 0.0, 1.0), bins=n_bins, range=(0.0, 1.0))
    return [
        {
            "bin_start": round(float(edges[i]), 4),
            "bin_end": round(float(edges[i + 1]), 4),
            "label": f"{edges[i]:.1f}-{edges[i + 1]:.1f}",
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]


def compute_calibration_analysis(
    y_true: np.ndarray,
    *,
    classes: list[str],
    positive_index: int | None = None,
    y_proba: np.ndarray | None = None,
    probability_source: str | None = None,
    evaluation_source: str = "cross_validation",
    n_bins: int = DEFAULT_CALIBRATION_BINS,
) -> dict[str, Any]:
    """Evaluate empirical calibration strictly on genuine probability predictions."""
    yt = np.asarray(y_true, dtype=int).ravel()
    n_classes = len(classes)
    is_binary = n_classes == 2

    if len(yt) == 0:
        return {
            "available": False,
            "reason": "Evaluation partition contains zero observations.",
            "evaluation_source": evaluation_source,
            "caveat": CALIBRATION_CAVEAT,
        }

    if y_proba is None:
        return {
            "available": False,
            "reason": (
                "Calibration analysis requires genuine probability estimates (predict_proba or "
                "calibrated probabilities). Raw decision_function margins are not probabilities."
            ),
            "evaluation_source": evaluation_source,
            "caveat": CALIBRATION_CAVEAT,
        }

    probs = np.asarray(y_proba, dtype=np.float64)
    if probs.ndim != 2 or probs.shape != (len(yt), n_classes) or not np.all(np.isfinite(probs)):
        return {
            "available": False,
            "reason": "Probability matrix shape or values are invalid for calibration analysis.",
            "evaluation_source": evaluation_source,
            "caveat": CALIBRATION_CAVEAT,
        }

    bins = max(MIN_CALIBRATION_BINS, min(int(n_bins), MAX_CALIBRATION_BINS))
    probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    ll_val = round(float(log_loss(yt, probs_clipped, labels=list(range(n_classes)))), 6)

    if is_binary:
        pos = positive_index if positive_index in (0, 1) else 1
        y_bin = (yt == pos).astype(int)
        p_pos = np.clip(probs[:, pos], 0.0, 1.0)
        brier = round(float(brier_score_loss(y_bin, p_pos)), 6)
        ece = _compute_ece(y_bin, p_pos, bins)
        frac_pos, mean_pred = calibration_curve(y_bin, p_pos, n_bins=bins, strategy="uniform")
        curve_pts = [
            {
                "mean_predicted_probability": round(float(mp), 6),
                "fraction_of_positives": round(float(fp), 6),
            }
            for mp, fp in zip(mean_pred, frac_pos, strict=True)
        ]
        return {
            "available": True,
            "mode": "binary",
            "evaluation_source": evaluation_source,
            "probability_source": probability_source or "predict_proba",
            "positive_class": classes[pos],
            "n_bins": bins,
            "brier_score": brier,
            "brier_convention": BINARY_BRIER_CONVENTION,
            "log_loss": ll_val,
            "expected_calibration_error": ece,
            "perfect_reference": [
                {"mean_predicted_probability": 0.0, "fraction_of_positives": 0.0},
                {"mean_predicted_probability": 1.0, "fraction_of_positives": 1.0},
            ],
            "reliability_curves": [
                {
                    "class_label": classes[pos],
                    "class_index": pos,
                    "brier_score": brier,
                    "ece": ece,
                    "points": curve_pts,
                }
            ],
            "probability_histogram": _probability_histogram(p_pos, n_bins=10),
            "probability_summary": {
                "mean": round(float(np.mean(p_pos)), 6),
                "median": round(float(np.median(p_pos)), 6),
                "std": round(float(np.std(p_pos, ddof=1)) if len(p_pos) >= 2 else 0.0, 6),
                "min": round(float(np.min(p_pos)), 6),
                "max": round(float(np.max(p_pos)), 6),
            },
            "caveat": CALIBRATION_CAVEAT,
            "warnings": [],
        }

    # Multiclass One-vs-Rest calibration & Brier 1950 score
    y_onehot = np.eye(n_classes, dtype=np.float64)[yt]
    mc_brier = round(float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1))), 6)
    rel_curves: list[dict[str, Any]] = []
    eces: list[float] = []
    for ci, cls_lbl in enumerate(classes):
        y_ovr = (yt == ci).astype(int)
        if int(np.sum(y_ovr)) == 0:
            continue
        p_c = np.clip(probs[:, ci], 0.0, 1.0)
        cls_brier = round(float(brier_score_loss(y_ovr, p_c)), 6)
        cls_ece = _compute_ece(y_ovr, p_c, bins)
        eces.append(cls_ece)
        frac_pos, mean_pred = calibration_curve(y_ovr, p_c, n_bins=bins, strategy="uniform")
        rel_curves.append(
            {
                "class_label": cls_lbl,
                "class_index": ci,
                "brier_score": cls_brier,
                "ece": cls_ece,
                "points": [
                    {
                        "mean_predicted_probability": round(float(mp), 6),
                        "fraction_of_positives": round(float(fp), 6),
                    }
                    for mp, fp in zip(mean_pred, frac_pos, strict=True)
                ],
            }
        )

    max_conf = np.max(probs, axis=1)
    return {
        "available": True,
        "mode": "multiclass_ovr",
        "evaluation_source": evaluation_source,
        "probability_source": probability_source or "predict_proba",
        "positive_class": None,
        "n_bins": bins,
        "brier_score": mc_brier,
        "brier_convention": MULTICLASS_BRIER_CONVENTION,
        "log_loss": ll_val,
        "expected_calibration_error": round(float(np.mean(eces)), 6) if eces else None,
        "perfect_reference": [
            {"mean_predicted_probability": 0.0, "fraction_of_positives": 0.0},
            {"mean_predicted_probability": 1.0, "fraction_of_positives": 1.0},
        ],
        "reliability_curves": rel_curves,
        "probability_histogram": _probability_histogram(max_conf, n_bins=10),
        "probability_summary": {
            "mean": round(float(np.mean(max_conf)), 6),
            "median": round(float(np.median(max_conf)), 6),
            "std": round(float(np.std(max_conf, ddof=1)) if len(max_conf) >= 2 else 0.0, 6),
            "min": round(float(np.min(max_conf)), 6),
            "max": round(float(np.max(max_conf)), 6),
        },
        "caveat": CALIBRATION_CAVEAT,
        "warnings": [],
    }


class DevelopmentProbabilityCalibrator:
    """Development-only probability calibrator (Platt sigmoid or isotonic, binary/OvR)."""

    def __init__(self, *, method: CalibrationMethod, n_classes: int) -> None:
        self.method = method
        self.n_classes = int(n_classes)
        self._models: list[Any] = []
        self.fitted_source_: str | None = None
        self.fitted_rows_: int = 0

    def _extract_1d_scores(
        self,
        *,
        y_proba: np.ndarray | None,
        decision_scores: np.ndarray | None,
    ) -> np.ndarray:
        if y_proba is not None:
            arr = np.asarray(y_proba, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == self.n_classes:
                return arr
        if decision_scores is not None:
            d = np.asarray(decision_scores, dtype=np.float64)
            if self.n_classes == 2 and d.ndim == 1:
                return np.column_stack([-d, d])
            if d.ndim == 2 and d.shape[1] == self.n_classes:
                return d
        raise EvaluationCompatibilityError(
            "Calibrator requires valid probabilities or decision scores matching n_classes."
        )

    def fit(
        self,
        y_true: np.ndarray,
        *,
        evaluation_source: EvaluationSourceType | str,
        y_proba: np.ndarray | None = None,
        decision_scores: np.ndarray | None = None,
        split_strategy: str = "random",
    ) -> "DevelopmentProbabilityCalibrator":
        """Fit calibrator strictly on permitted out-of-sample development scores (never test)."""
        src = assert_source_allowed_for_purpose(evaluation_source, purpose="calibration_fitting")
        if self.method == CalibrationMethod.NONE:
            raise EvaluationCompatibilityError("Cannot fit calibrator with method='none'.")

        yt = np.asarray(y_true, dtype=int).ravel()
        if len(yt) < 20:
            raise EvaluationCompatibilityError(
                "Probability calibration fitting requires at least 20 development observations."
            )
        if split_strategy in {"group", "chronological"} and src not in (
            EvaluationSourceType.VALIDATION_PARTITION,
            EvaluationSourceType.OUT_OF_FOLD,
            EvaluationSourceType.CROSS_VALIDATION,
        ):
            raise EvaluationCompatibilityError(
                f"Calibration under '{split_strategy}' splitting requires group/time-respecting "
                "out-of-fold or independent validation scores."
            )

        score_mat = self._extract_1d_scores(y_proba=y_proba, decision_scores=decision_scores)
        models: list[Any] = []
        target_classes = [1] if self.n_classes == 2 else list(range(self.n_classes))

        for ci in target_classes:
            y_bin = (yt == ci).astype(int)
            if len(set(y_bin.tolist())) < 2:
                raise EvaluationCompatibilityError(
                    f"Cannot fit calibrator for class index {ci}: only one label present."
                )
            s_col = score_mat[:, ci]
            if self.method == CalibrationMethod.SIGMOID:
                cal = LogisticRegression(solver="lbfgs", max_iter=500)
                cal.fit(s_col.reshape(-1, 1), y_bin)
            else:
                cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                cal.fit(s_col, y_bin)
            models.append(cal)

        self._models = models
        self.fitted_source_ = src.value
        self.fitted_rows_ = int(len(yt))
        return self

    def transform_scores(
        self,
        *,
        y_proba: np.ndarray | None = None,
        decision_scores: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self._models:
            raise EvaluationCompatibilityError("Calibrator has not been fitted.")
        score_mat = self._extract_1d_scores(y_proba=y_proba, decision_scores=decision_scores)

        if self.n_classes == 2:
            s1 = score_mat[:, 1]
            m = self._models[0]
            if self.method == CalibrationMethod.SIGMOID:
                p1 = m.predict_proba(s1.reshape(-1, 1))[:, 1]
            else:
                p1 = np.clip(m.predict(s1), 0.0, 1.0)
            return np.column_stack([1.0 - p1, p1])

        raw = np.zeros((score_mat.shape[0], self.n_classes), dtype=np.float64)
        for ci, m in enumerate(self._models):
            sc = score_mat[:, ci]
            if self.method == CalibrationMethod.SIGMOID:
                raw[:, ci] = m.predict_proba(sc.reshape(-1, 1))[:, 1]
            else:
                raw[:, ci] = np.clip(m.predict(sc), 0.0, 1.0)
        row_sums = raw.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        return raw / row_sums
