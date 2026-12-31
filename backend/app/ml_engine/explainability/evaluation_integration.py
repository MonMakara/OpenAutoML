"""Pure Milestone 9 evaluation-context alignment & calibration/threshold disclosures."""

from typing import Any


def build_evaluation_alignment(
    *,
    evaluation_id: str,
    evaluation_source: str,
    primary_metric: str,
    primary_metric_value: float | None,
    threshold_config: dict[str, Any] | None,
    calibration_config: dict[str, Any] | None,
    output_space: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Return `(evaluation_context_dict, disclosure_warnings)` without hiding calibration or thresholds."""
    warnings: list[str] = []

    cal_method = str(
        (calibration_config or {}).get("calibration_method")
        or (calibration_config or {}).get("method")
        or "none"
    )
    calibration_active = cal_method != "none"
    calibration_disclosure: str | None = None
    if calibration_active:
        calibration_disclosure = (
            f"Evaluation '{evaluation_id}' applied post-hoc '{cal_method}' probability calibration. "
            "Explanations below reflect the fitted base estimator's output "
            f"({output_space or 'estimator output space'}), not the post-hoc calibrated probability curve."
        )
        warnings.append(calibration_disclosure)

    threshold_val = (threshold_config or {}).get("decision_threshold")
    if threshold_val is None:
        threshold_val = (threshold_config or {}).get("threshold")
    score_type = (threshold_config or {}).get("threshold_score_type") or (
        threshold_config or {}
    ).get("score_type")
    custom_threshold_active = threshold_val is not None and abs(float(threshold_val) - 0.5) > 1e-9
    threshold_disclosure: str | None = None
    if custom_threshold_active:
        threshold_disclosure = (
            f"Evaluation '{evaluation_id}' used a custom decision threshold ({threshold_val} on "
            f"{score_type or 'probability'}). Feature attributions explain the continuous model "
            "output, whereas the final predicted class decision depends on that threshold."
        )
        warnings.append(threshold_disclosure)

    if evaluation_source == "held_out_test":
        warnings.append(
            "Linked evaluation used the held-out test partition. Explanations remain restricted "
            "to development partitions (train/validation) to prevent held-out test leakage."
        )

    context = {
        "evaluation_id": evaluation_id,
        "evaluation_source": evaluation_source,
        "primary_metric": primary_metric,
        "primary_metric_value": primary_metric_value,
        "calibration_method": cal_method,
        "calibration_active": calibration_active,
        "calibration_disclosure": calibration_disclosure,
        "decision_threshold": threshold_val,
        "threshold_score_type": score_type,
        "custom_threshold_active": custom_threshold_active,
        "threshold_disclosure": threshold_disclosure,
    }
    return context, warnings
