"""Evidence-based prediction input scope & range warnings (Step 8 / AML-130).

These warnings highlight inputs that differ from observed training ranges or categories.
They are NOT proof of distribution shift, do NOT claim a prediction is wrong, do NOT
automatically reject valid extrapolated inputs, and NEVER compute arbitrary reliability %.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from app.inference.input_schema import PredictionInputSchema

INDIVIDUAL_PREDICTION_RELIABILITY_NOTE = (
    "Statistical model evaluation metrics summarize historical aggregate performance and do not "
    "guarantee the correctness or reliability of any individual prediction."
)
EXTREME_ZSCORE_THRESHOLD = 5.0


def evaluate_record_warnings(
    cleaned_values: dict[str, Any],
    schema: PredictionInputSchema,
    *,
    ignored_extra_fields: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate structured, non-blocking advisory warnings for one validated observation."""
    warnings: list[dict[str, Any]] = []

    if ignored_extra_fields:
        warnings.append(
            {
                "code": "IGNORED_EXTRA_COLUMNS",
                "field": None,
                "severity": "info",
                "message": (
                    f"Ignored {len(ignored_extra_fields)} extra column(s) not used by this model: "
                    f"{', '.join(ignored_extra_fields[:10])}."
                ),
            }
        )

    for spec in schema.original_input_features:
        val = cleaned_values.get(spec.name)
        is_missing = val is None
        if not is_missing:
            try:
                is_missing = bool(pd.isna(val))
            except (TypeError, ValueError):
                is_missing = False

        if is_missing:
            warnings.append(
                {
                    "code": "MISSING_INPUT_VALUE",
                    "field": spec.name,
                    "severity": "warning",
                    "message": (
                        f"Feature '{spec.name}' is missing; fitted pipeline handling "
                        f"({spec.missing_value_handling}) will be applied."
                    ),
                }
            )
            continue

        if spec.data_type == "numerical":
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(num):
                continue

            if spec.observed_min is not None and num < spec.observed_min:
                warnings.append(
                    {
                        "code": "BELOW_OBSERVED_TRAINING_RANGE",
                        "field": spec.name,
                        "severity": "warning",
                        "message": (
                            f"Feature '{spec.name}' value ({num:g}) is below the observed training "
                            f"minimum ({spec.observed_min:g}). Extrapolation is advisory only."
                        ),
                    }
                )
            elif spec.observed_max is not None and num > spec.observed_max:
                warnings.append(
                    {
                        "code": "ABOVE_OBSERVED_TRAINING_RANGE",
                        "field": spec.name,
                        "severity": "warning",
                        "message": (
                            f"Feature '{spec.name}' value ({num:g}) exceeds the observed training "
                            f"maximum ({spec.observed_max:g}). Extrapolation is advisory only."
                        ),
                    }
                )

            if (
                spec.observed_mean is not None
                and spec.observed_std is not None
                and spec.observed_std > 0
            ):
                z = abs(num - spec.observed_mean) / spec.observed_std
                if z > EXTREME_ZSCORE_THRESHOLD:
                    warnings.append(
                        {
                            "code": "EXTREME_NUMERICAL_VALUE",
                            "field": spec.name,
                            "severity": "warning",
                            "message": (
                                f"Feature '{spec.name}' value ({num:g}) is {z:.1f} observed "
                                "standard deviations from the training mean."
                            ),
                        }
                    )

        elif spec.data_type == "categorical" and spec.allowed_categories:
            text_val = str(val)
            if text_val not in spec.allowed_categories:
                warnings.append(
                    {
                        "code": "UNSEEN_CATEGORY",
                        "field": spec.name,
                        "severity": "warning",
                        "message": (
                            f"Feature '{spec.name}' value '{text_val}' was not seen during "
                            f"training (encoder policy: {spec.unknown_category_behavior})."
                        ),
                    }
                )

    return warnings
