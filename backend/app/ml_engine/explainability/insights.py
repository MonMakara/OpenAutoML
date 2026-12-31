"""Deterministic, evidence-based explanation insights (no causal or fairness claims)."""

from typing import Any

import numpy as np


def _make_insight(
    *,
    method: str,
    feature: str,
    output_space: str,
    measurement: dict[str, Any],
    summary: str,
    limitation: str,
) -> dict[str, Any]:
    return {
        "method": method,
        "feature": feature,
        "output_space": output_space,
        "measurement": measurement,
        "summary": summary,
        "limitation": limitation,
    }


def generate_explanation_insights(
    *,
    native_importance: dict[str, Any] | None = None,
    linear_coefficients: dict[str, Any] | None = None,
    permutation_importance: dict[str, Any] | None = None,
    shap_global: dict[str, Any] | None = None,
    local_explanation: dict[str, Any] | None = None,
    ice: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate structured, evidence-backed insights from computed XAI results."""
    insights: list[dict[str, Any]] = []

    if permutation_importance and permutation_importance.get("importances"):
        top = permutation_importance["importances"][0]
        metric = permutation_importance["metric"]
        insights.append(
            _make_insight(
                method="permutation_importance",
                feature=str(top["feature"]),
                output_space=f"metric_delta:{metric}",
                measurement={
                    "importance_mean": top["importance_mean"],
                    "importance_std": top["importance_std"],
                    "metric": metric,
                    "n_repeats": permutation_importance["n_repeats"],
                },
                summary=(
                    f"Shuffling '{top['feature']}' changed validation {metric} by "
                    f"{top['importance_mean']:.4f} (±{top['importance_std']:.4f}) across "
                    f"{permutation_importance['n_repeats']} repeats, ranking #1."
                ),
                limitation=(
                    "Correlated features can share or mask permutation importance; this measures "
                    "predictive reliance, not causality."
                ),
            )
        )

    if native_importance and native_importance.get("original_features"):
        top = native_importance["original_features"][0]
        insights.append(
            _make_insight(
                method="native_importance",
                feature=str(top["feature"]),
                output_space=str(native_importance.get("importance_definition", "model_native")),
                measurement={
                    "importance": round(float(top["importance"]), 6),
                    "normalized_importance": round(float(top["normalized_importance"]), 6),
                },
                summary=(
                    f"'{top['feature']}' accounts for "
                    f"{float(top['normalized_importance']) * 100:.1f}% of the model's "
                    f"native split/impurity importance."
                ),
                limitation=(
                    "Tree-based native importances can favor high-cardinality or continuous "
                    "features and do not establish causal effects."
                ),
            )
        )

    if linear_coefficients and linear_coefficients.get("coefficients"):
        top = linear_coefficients["coefficients"][0]
        direction = top["direction"]
        out_space = str(linear_coefficients["output_space"])
        insights.append(
            _make_insight(
                method="linear_coefficients",
                feature=str(top["feature"]),
                output_space=out_space,
                measurement={
                    "coefficient": top["coefficient"],
                    "abs_coefficient": top["abs_coefficient"],
                    "direction": direction,
                },
                summary=(
                    f"The fitted linear model assigns a {direction} coefficient "
                    f"({top['coefficient']:.4f}) to '{top['feature']}' in {out_space} space."
                ),
                limitation=(
                    "Coefficient magnitudes depend on feature scaling/encoding and can be "
                    "affected by multicollinearity."
                ),
            )
        )

    if shap_global and shap_global.get("original_importance"):
        top = shap_global["original_importance"][0]
        out_space = str(shap_global["output_space"])
        insights.append(
            _make_insight(
                method="shap",
                feature=str(top["feature"]),
                output_space=out_space,
                measurement={
                    "mean_abs_shap": top["mean_abs_shap"],
                    "explained_count": shap_global["explained_count"],
                },
                summary=(
                    f"Across {shap_global['explained_count']} explained observations, "
                    f"'{top['feature']}' has the largest mean absolute SHAP magnitude "
                    f"({top['mean_abs_shap']:.4f}) in {out_space} space."
                ),
                limitation=(
                    "SHAP attributions depend on the background reference sample and do not "
                    "imply causal relationships."
                ),
            )
        )

    if local_explanation and local_explanation.get("contributions"):
        pos = local_explanation.get("positive_contributions") or []
        neg = local_explanation.get("negative_contributions") or []
        out_space = str(local_explanation["output_space"])
        if pos:
            p0 = pos[0]
            insights.append(
                _make_insight(
                    method=str(local_explanation["method"]),
                    feature=str(p0["feature"]),
                    output_space=out_space,
                    measurement={"contribution": p0["contribution"]},
                    summary=(
                        f"For this observation, '{p0['feature']}' contributed +{p0['contribution']:.4f} "
                        f"toward the model output in {out_space} space."
                    ),
                    limitation=(
                        "Local contributions explain this model's output relative to the "
                        "background baseline only."
                    ),
                )
            )
        if neg:
            n0 = neg[0]
            insights.append(
                _make_insight(
                    method=str(local_explanation["method"]),
                    feature=str(n0["feature"]),
                    output_space=out_space,
                    measurement={"contribution": n0["contribution"]},
                    summary=(
                        f"For this observation, '{n0['feature']}' contributed {n0['contribution']:.4f} "
                        f"(pushing the output lower) in {out_space} space."
                    ),
                    limitation=(
                        "Local contributions explain this model's output relative to the "
                        "background baseline only."
                    ),
                )
            )

    if ice and ice.get("curves") and len(ice["curves"]) >= 2:
        mat = np.asarray([c["values"] for c in ice["curves"]], dtype=float)
        slopes = mat[:, -1] - mat[:, 0]
        spread = float(np.std(slopes))
        insights.append(
            _make_insight(
                method="ice",
                feature=str(ice["feature"]),
                output_space=str(ice["output_space"]),
                measurement={
                    "slope_std": round(spread, 6),
                    "sample_size": ice["sample_size"],
                },
                summary=(
                    f"Across {ice['sample_size']} sampled observations, varying '{ice['feature']}' "
                    f"produced endpoint prediction changes with standard deviation {spread:.4f} "
                    f"in {ice['output_space']} space."
                ),
                limitation=(
                    "ICE varies one feature at a time and may evaluate unrealistic combinations "
                    "when features are correlated."
                ),
            )
        )

    return insights
