"""Task-aware evaluation metric registry and configuration validator (no fake scoring)."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import MetricsConfig

_CLS = (ProblemType.BINARY_CLASSIFICATION.value, ProblemType.MULTICLASS_CLASSIFICATION.value)
_BIN = (ProblemType.BINARY_CLASSIFICATION.value,)
_REG = (ProblemType.REGRESSION.value,)


@dataclass(frozen=True)
class MetricSpec:
    id: str
    display_name: str
    description: str
    supported_problem_types: tuple[str, ...]
    direction: str  # "maximize" | "minimize"
    prediction_type: str  # "label" | "probability" | "continuous"
    supports_averaging: bool = False
    allowed_averaging: tuple[str, ...] = ()
    requires_positive_label_for_binary: bool = False
    target_constraints: str = "None"
    limitations: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["supported_problem_types"] = list(self.supported_problem_types)
        data["allowed_averaging"] = list(self.allowed_averaging)
        return data


METRICS_REGISTRY: dict[str, MetricSpec] = {
    # Classification metrics (10)
    "accuracy": MetricSpec(
        id="accuracy",
        display_name="Accuracy",
        description="Fraction of total predictions that match the true class label.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        limitations="Can be misleadingly high on imbalanced datasets by predicting only the majority class.",
    ),
    "balanced_accuracy": MetricSpec(
        id="balanced_accuracy",
        display_name="Balanced Accuracy",
        description="Average recall obtained on each class, weighting every class equally.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        limitations="Does not reflect probability calibration or asymmetric error costs.",
    ),
    "precision": MetricSpec(
        id="precision",
        display_name="Precision",
        description="Fraction of positive predictions that are actually positive.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        supports_averaging=True,
        allowed_averaging=("binary", "macro", "micro", "weighted"),
        requires_positive_label_for_binary=True,
        limitations="High precision alone can hide poor recall (many missed positives).",
    ),
    "recall": MetricSpec(
        id="recall",
        display_name="Recall (Sensitivity)",
        description="Fraction of actual positive instances correctly identified.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        supports_averaging=True,
        allowed_averaging=("binary", "macro", "micro", "weighted"),
        requires_positive_label_for_binary=True,
        limitations="High recall alone can hide a high false-positive rate.",
    ),
    "f1": MetricSpec(
        id="f1",
        display_name="F1-Score",
        description="Harmonic mean of precision and recall, balancing false positives and false negatives.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        supports_averaging=True,
        allowed_averaging=("binary", "macro", "micro", "weighted"),
        requires_positive_label_for_binary=True,
        limitations="Depends on the classification threshold and ignores true negatives.",
    ),
    "roc_auc": MetricSpec(
        id="roc_auc",
        display_name="ROC-AUC",
        description="Area under the Receiver Operating Characteristic curve across all probability thresholds.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="probability",
        target_constraints="Requires predicted probabilities/scores and at least two classes present in evaluation fold.",
        limitations="Requires models exposing probability/decision scores; can appear optimistic under severe class imbalance (prefer PR-AUC).",
    ),
    "average_precision": MetricSpec(
        id="average_precision",
        display_name="Average Precision (PR-AUC)",
        description="Area under the Precision-Recall curve; focuses directly on minority/positive-class performance.",
        supported_problem_types=_BIN,
        direction="maximize",
        prediction_type="probability",
        requires_positive_label_for_binary=True,
        target_constraints="Binary classification with probability/decision scores.",
        limitations="Currently configured for binary classification and requires probability scores.",
    ),
    "log_loss": MetricSpec(
        id="log_loss",
        display_name="Log Loss (Cross-Entropy)",
        description="Penalizes confident misclassifications using predicted class probabilities.",
        supported_problem_types=_CLS,
        direction="minimize",
        prediction_type="probability",
        target_constraints="Requires well-formed predicted class probabilities.",
        limitations="Highly sensitive to extreme overconfident errors; requires probability outputs.",
    ),
    "mcc": MetricSpec(
        id="mcc",
        display_name="Matthews Correlation Coefficient (MCC)",
        description="Balanced correlation measure using all four confusion matrix quadrants (-1 to +1).",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        limitations="Less intuitive for non-technical stakeholders than precision/recall.",
    ),
    "cohen_kappa": MetricSpec(
        id="cohen_kappa",
        display_name="Cohen's Kappa",
        description="Measures agreement between predictions and true labels adjusted for chance.",
        supported_problem_types=_CLS,
        direction="maximize",
        prediction_type="label",
        limitations="Can behave unintuitively under extreme prevalence skew.",
    ),
    # Regression metrics (7)
    "mae": MetricSpec(
        id="mae",
        display_name="Mean Absolute Error (MAE)",
        description="Average absolute difference between predicted and actual values in target units.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        limitations="Weights all errors linearly rather than heavily penalizing large outliers.",
    ),
    "mse": MetricSpec(
        id="mse",
        display_name="Mean Squared Error (MSE)",
        description="Average squared prediction error; penalizes larger errors quadratically.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        limitations="Reported in squared target units and sensitive to extreme target outliers.",
    ),
    "rmse": MetricSpec(
        id="rmse",
        display_name="Root Mean Squared Error (RMSE)",
        description="Square root of MSE; penalizes large errors while staying in original target units.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        limitations="Sensitive to extreme target outliers.",
    ),
    "r2": MetricSpec(
        id="r2",
        display_name="R-Squared (R²)",
        description="Proportion of target variance explained by the model relative to predicting the mean.",
        supported_problem_types=_REG,
        direction="maximize",
        prediction_type="continuous",
        limitations="Can be negative for poor models and does not directly express error size in target units.",
    ),
    "mape": MetricSpec(
        id="mape",
        display_name="Mean Absolute Percentage Error (MAPE)",
        description="Average absolute error expressed as a percentage of the true target value.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        target_constraints="Target values should be non-zero.",
        limitations="Becomes unstable or explosive when actual target values are zero or near zero.",
    ),
    "median_ae": MetricSpec(
        id="median_ae",
        display_name="Median Absolute Error",
        description="Median of absolute errors; strongly resistant to outlier predictions.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        limitations="May mask a small subset of very large errors.",
    ),
    "explained_variance": MetricSpec(
        id="explained_variance",
        display_name="Explained Variance Score",
        description="Measures dispersion of errors relative to target variance (ignores constant bias).",
        supported_problem_types=_REG,
        direction="maximize",
        prediction_type="continuous",
        limitations="Does not penalize a systematic constant prediction offset (unlike R²).",
    ),
    "smape": MetricSpec(
        id="smape",
        display_name="Symmetric MAPE (SMAPE)",
        description="Symmetric percentage error: 100 * mean(2 * |y - y_hat| / (|y| + |y_hat|)), bounded in [0, 200]%.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        limitations="Asymmetric penalties between over- and under-predictions near zero.",
    ),
    "msle": MetricSpec(
        id="msle",
        display_name="Mean Squared Logarithmic Error (MSLE)",
        description="Mean squared error between ln(1 + y) and ln(1 + y_hat); emphasizes relative ratio errors.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        target_constraints="Both actual and predicted targets must be non-negative (>= 0).",
        limitations="Undefined when actual targets or model predictions contain negative values.",
    ),
    "rmsle": MetricSpec(
        id="rmsle",
        display_name="Root Mean Squared Logarithmic Error (RMSLE)",
        description="Square root of MSLE; measures relative log-ratio error magnitude.",
        supported_problem_types=_REG,
        direction="minimize",
        prediction_type="continuous",
        target_constraints="Both actual and predicted targets must be non-negative (>= 0).",
        limitations="Undefined when actual targets or model predictions contain negative values.",
    ),
}


def list_metrics_for_problem_type(problem_type: str | None = None) -> list[dict[str, Any]]:
    """Return metric specs filtered by optional problem_type."""
    specs = list(METRICS_REGISTRY.values())
    if problem_type:
        specs = [s for s in specs if problem_type in s.supported_problem_types]
    return [s.to_dict() for s in specs]


def default_metrics_for_problem_type(problem_type: str) -> MetricsConfig:
    if problem_type == ProblemType.REGRESSION.value:
        return MetricsConfig(primary_metric="rmse", additional_metrics=["mae", "r2"])
    if problem_type == ProblemType.MULTICLASS_CLASSIFICATION.value:
        return MetricsConfig(
            primary_metric="f1",
            additional_metrics=["balanced_accuracy", "accuracy"],
            averaging="weighted",
        )
    return MetricsConfig(
        primary_metric="f1",
        additional_metrics=["roc_auc", "precision", "recall"],
        averaging="binary",
    )


def validate_metrics_config(
    metrics_config: MetricsConfig,
    *,
    problem_type: str,
    y_series: pd.Series | None = None,
    is_imbalanced: bool = False,
) -> dict[str, Any]:
    """Validate selected primary & additional metrics against problem type and target constraints."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    all_selected = [metrics_config.primary_metric] + list(metrics_config.additional_metrics)

    for metric_id in all_selected:
        spec = METRICS_REGISTRY.get(metric_id)
        if spec is None:
            errors.append(
                {
                    "code": "UNKNOWN_METRIC",
                    "metric": metric_id,
                    "message": f"Unknown evaluation metric '{metric_id}'.",
                }
            )
            continue
        if problem_type not in spec.supported_problem_types:
            errors.append(
                {
                    "code": "METRIC_INCOMPATIBLE_WITH_TASK",
                    "metric": metric_id,
                    "message": (
                        f"Metric '{spec.display_name}' ({metric_id}) is not compatible with "
                        f"problem type '{problem_type}'."
                    ),
                }
            )
        if spec.prediction_type == "probability":
            warnings.append(
                {
                    "code": "PROBABILITY_METRIC_CAPABILITY",
                    "metric": metric_id,
                    "message": (
                        f"'{spec.display_name}' requires candidate models that output predicted "
                        "probabilities or decision scores during future training."
                    ),
                }
            )

    # Validate averaging options.
    needs_avg = any(
        (METRICS_REGISTRY.get(m) and METRICS_REGISTRY[m].supports_averaging) for m in all_selected
    )
    if problem_type == ProblemType.REGRESSION.value and metrics_config.averaging is not None:
        errors.append(
            {
                "code": "AVERAGING_NOT_FOR_REGRESSION",
                "message": "Classification averaging method is not applicable to regression.",
            }
        )
    elif (
        problem_type == ProblemType.MULTICLASS_CLASSIFICATION.value
        and metrics_config.averaging == "binary"
    ):
        errors.append(
            {
                "code": "BINARY_AVERAGING_ON_MULTICLASS",
                "message": "averaging='binary' cannot be used for multiclass classification; choose macro, micro, or weighted.",
            }
        )
    elif (
        problem_type == ProblemType.MULTICLASS_CLASSIFICATION.value
        and needs_avg
        and metrics_config.averaging is None
    ):
        warnings.append(
            {
                "code": "DEFAULT_MULTICLASS_AVERAGING",
                "message": "Specify macro, micro, or weighted averaging explicitly for multiclass precision/recall/F1.",
            }
        )

    # Positive label validation for binary classification.
    if metrics_config.positive_label is not None:
        if problem_type != ProblemType.BINARY_CLASSIFICATION.value:
            errors.append(
                {
                    "code": "POSITIVE_LABEL_BINARY_ONLY",
                    "message": "positive_label is only valid for binary classification.",
                }
            )
        elif y_series is not None:
            valid_classes = {str(v) for v in y_series.dropna().unique().tolist()}
            if metrics_config.positive_label not in valid_classes:
                errors.append(
                    {
                        "code": "POSITIVE_LABEL_NOT_FOUND",
                        "message": (
                            f"positive_label '{metrics_config.positive_label}' does not match any "
                            f"target class ({', '.join(sorted(valid_classes))})."
                        ),
                    }
                )

    # Domain warnings: accuracy on imbalanced data, MAPE with zero/near-zero targets.
    if is_imbalanced and metrics_config.primary_metric == "accuracy":
        warnings.append(
            {
                "code": "ACCURACY_ON_IMBALANCED_TARGET",
                "message": (
                    "Accuracy can be misleading on imbalanced datasets; consider F1, "
                    "Balanced Accuracy, or Average Precision (PR-AUC) as primary metric."
                ),
            }
        )

    if "mape" in all_selected and y_series is not None:
        num = pd.to_numeric(y_series, errors="coerce").dropna().to_numpy(dtype=float)
        fin = num[np.isfinite(num)]
        if fin.size > 0 and np.any(np.abs(fin) < 1e-6):
            warnings.append(
                {
                    "code": "MAPE_ZERO_OR_NEAR_ZERO_TARGET",
                    "message": (
                        "Target contains zero or near-zero values; MAPE can explode or become "
                        "unstable. Consider MAE or RMSE instead."
                    ),
                }
            )

    return {
        "valid": len(errors) == 0,
        "primary_metric": metrics_config.primary_metric,
        "additional_metrics": metrics_config.additional_metrics,
        "errors": errors,
        "warnings": warnings,
    }
