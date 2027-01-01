"""Export prediction parity verification on synthetic & development probes (Step 19 / AML-130).

SECURITY NOTE:
`verify_python_bundle_parity` loads ONLY freshly serialized internal OpenAutoML export bytes
produced in the same export workflow and verified by SHA-256 — never external user uploads.
Held-out test partitions are NEVER accessed or exposed during export verification.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.inference.input_schema import PredictionInputSchema
from app.inference.model_resolver import ResolvedModelContext
from app.inference.predictor import predict_dataframe
from app.ml_engine.training.common import is_regression_problem


def build_parity_probe_dataframe(schema: PredictionInputSchema) -> pd.DataFrame:
    """Build deterministic synthetic probe rows covering nominal, boundary, missing & unseen cases."""
    base = schema.build_synthetic_example()
    rows: list[dict[str, Any]] = [dict(base)]

    # Probe 2: observed min / second category if available
    probe_low = dict(base)
    for spec in schema.original_input_features:
        if spec.data_type == "numerical" and spec.observed_min is not None:
            probe_low[spec.name] = float(spec.observed_min)
        elif spec.allowed_categories and len(spec.allowed_categories) > 1:
            probe_low[spec.name] = spec.allowed_categories[1]
    rows.append(probe_low)

    # Probe 3: observed max / unseen category
    probe_high = dict(base)
    for spec in schema.original_input_features:
        if spec.data_type == "numerical" and spec.observed_max is not None:
            probe_high[spec.name] = float(spec.observed_max)
        elif spec.data_type == "categorical" and spec.unknown_category_behavior == "ignore":
            probe_high[spec.name] = "__synthetic_unseen_category__"
    rows.append(probe_high)

    # Probe 4: missing values on nullable columns
    probe_null = dict(base)
    has_nullable = False
    for spec in schema.original_input_features:
        if spec.nullable:
            probe_null[spec.name] = np.nan if spec.data_type == "numerical" else None
            has_nullable = True
            break
    if has_nullable:
        rows.append(probe_null)

    return pd.DataFrame(rows, columns=schema.feature_names)


def verify_python_bundle_parity(
    *,
    original_bundle: dict[str, Any],
    exported_joblib_bytes: bytes,
    expected_sha256: str,
    ctx: ResolvedModelContext,
    schema: PredictionInputSchema,
    export_format: str,
    abs_tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Compare exported fitted pipeline predictions against original internal pipeline."""
    actual_sha = hashlib.sha256(exported_joblib_bytes).hexdigest()
    if actual_sha != expected_sha256:
        return {
            "export_format": export_format,
            "status": "failed",
            "tested_observations": 0,
            "abs_tolerance": abs_tolerance,
            "max_abs_diff": None,
            "label_mismatch_count": 0,
            "known_incompatibilities": ["Exported artifact bytes failed SHA-256 parity check."],
        }

    probe_df = build_parity_probe_dataframe(schema)
    ref_preds = predict_dataframe(probe_df, ctx=ctx, bundle=original_bundle, schema=schema)

    reloaded_bundle = joblib.load(io.BytesIO(exported_joblib_bytes))
    exp_preds = predict_dataframe(probe_df, ctx=ctx, bundle=reloaded_bundle, schema=schema)

    is_reg = is_regression_problem(ctx.problem_type)
    max_diff = 0.0
    label_mismatches = 0
    incompatibilities: list[str] = []

    for idx, (ref, exp) in enumerate(zip(ref_preds, exp_preds, strict=True)):
        if is_reg:
            diff = abs(float(ref["prediction"]) - float(exp["prediction"]))
            max_diff = max(max_diff, diff)
            if diff > abs_tolerance:
                incompatibilities.append(
                    f"Probe row {idx} regression delta ({diff:.3e}) exceeds tolerance ({abs_tolerance:.3e})."
                )
        else:
            if ref["prediction"] != exp["prediction"]:
                label_mismatches += 1
                incompatibilities.append(
                    f"Probe row {idx} predicted label mismatch: ref='{ref['prediction']}', "
                    f"exported='{exp['prediction']}'."
                )
            ref_p = ref.get("probabilities")
            exp_p = exp.get("probabilities")
            if isinstance(ref_p, dict) and isinstance(exp_p, dict):
                for cls_name, ref_val in ref_p.items():
                    diff = abs(float(ref_val) - float(exp_p.get(cls_name, 0.0)))
                    max_diff = max(max_diff, diff)
                    if diff > abs_tolerance:
                        incompatibilities.append(
                            f"Probe row {idx} class '{cls_name}' probability delta ({diff:.3e}) "
                            f"exceeds tolerance ({abs_tolerance:.3e})."
                        )

    passed = label_mismatches == 0 and len(incompatibilities) == 0
    return {
        "export_format": export_format,
        "status": "verified" if passed else "failed",
        "tested_observations": len(probe_df),
        "probe_source": "synthetic_schema_probes_no_held_out_data",
        "abs_tolerance": abs_tolerance,
        "max_abs_diff": round(max_diff, 10),
        "label_mismatch_count": label_mismatches,
        "known_incompatibilities": incompatibilities,
    }
