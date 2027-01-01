"""Generated beginner-friendly integration examples matching actual model schemas (Step 20)."""

from __future__ import annotations

import json
from typing import Any

from app.inference.export_registry import JOBLIB_SECURITY_WARNING
from app.inference.input_schema import PredictionInputSchema
from app.inference.model_resolver import ResolvedModelContext


def generate_integration_examples(
    *,
    ctx: ResolvedModelContext,
    schema: PredictionInputSchema,
    include_onnx: bool = False,
) -> dict[str, str]:
    """Generate schema-accurate Python, pandas, HTTP requests, curl, and optional ONNX examples.

    Strictly uses synthetic example payloads derived from aggregate schema metadata —
    NEVER includes private training rows or secret values.
    """
    sample = schema.build_synthetic_example()
    sample_json = json.dumps(sample, indent=2)
    version_id = ctx.model_version_id or "<MODEL_VERSION_ID>"
    features_repr = json.dumps(schema.feature_names)

    predict_py = f'''"""OpenAutoML Single Prediction Example (Trusted Python Pipeline).

{JOBLIB_SECURITY_WARNING}
"""

import json
from pathlib import Path
import joblib
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "model" / "fitted_pipeline.joblib"
SAMPLE_INPUT = {sample_json}

def main() -> None:
    # Load ONLY from a trusted OpenAutoML export you verified with checksums.json.
    bundle = joblib.load(ARTIFACT_PATH)
    pipeline = bundle["pipeline"]
    feature_order = {features_repr}

    df = pd.DataFrame([SAMPLE_INPUT], columns=feature_order)
    pred = pipeline.predict(df)
    if bundle.get("task_family") == "classification" and bundle.get("label_manager") is not None:
        pred_label = bundle["label_manager"].inverse_transform(pred)[0]
        print("Predicted class:", pred_label)
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(df)[0]
            classes = list(bundle["label_manager"].classes_)
            print("Probabilities:", json.dumps(dict(zip(classes, [round(float(p), 6) for p in proba])), indent=2))
    else:
        print("Predicted value ({ctx.target_column}):", float(pred[0]))

if __name__ == "__main__":
    main()
'''

    batch_py = f'''"""OpenAutoML Batch Prediction Example with pandas (Trusted Python Pipeline).

{JOBLIB_SECURITY_WARNING}
"""

from pathlib import Path
import joblib
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "model" / "fitted_pipeline.joblib"

def run_batch(input_csv: str, output_csv: str) -> None:
    bundle = joblib.load(ARTIFACT_PATH)
    pipeline = bundle["pipeline"]
    feature_order = {features_repr}

    df = pd.read_csv(input_csv)
    preds = pipeline.predict(df[feature_order])
    if bundle.get("task_family") == "classification" and bundle.get("label_manager") is not None:
        df["prediction"] = bundle["label_manager"].inverse_transform(preds)
    else:
        df["prediction"] = preds
    df.to_csv(output_csv, index=False)
    print(f"Wrote {{len(df)}} predictions to {{output_csv}}")

if __name__ == "__main__":
    # Replace with your local input CSV path matching: {features_repr}
    print("Expected columns:", {features_repr})
'''

    api_requests_py = f'''"""OpenAutoML Local HTTP API Example (Python requests).

Note: OpenAutoML runs as a trusted local single-user service on 127.0.0.1:8000.
"""

import json
import requests

API_URL = "http://127.0.0.1:8000/api/models/versions/{version_id}/predict"
PAYLOAD = {{
    "features": {sample_json}
}}

response = requests.post(API_URL, json=PAYLOAD, timeout=15)
response.raise_for_status()
print(json.dumps(response.json(), indent=2))
'''

    compact_payload = json.dumps({"features": sample})
    curl_sh = f"""#!/usr/bin/env bash
# OpenAutoML Local Inference API curl example (trusted local server only)
curl -sS -X POST "http://127.0.0.1:8000/api/models/versions/{version_id}/predict" \\
  -H "Content-Type: application/json" \\
  -d '{compact_payload}'
echo ""
"""

    examples: dict[str, str] = {
        "predict.py": predict_py,
        "batch_predict.py": batch_py,
        "sample_input.json": json.dumps({"features": sample}, indent=2) + "\n",
        "api_requests.py": api_requests_py,
        "curl_examples.sh": curl_sh,
    }

    if include_onnx:
        examples["onnx_predict.py"] = f'''"""OpenAutoML Optional ONNX Runtime Inference Example."""

from pathlib import Path
import numpy as np
import onnxruntime as ort

ONNX_PATH = Path(__file__).resolve().parent.parent / "model" / "model.onnx"
SAMPLE = {sample_json}

session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
inputs = {{
    inp.name: np.array([[SAMPLE[inp.name]]], dtype=np.float32 if "float" in inp.type else object)
    for inp in session.get_inputs()
}}
outputs = session.run(None, inputs)
print("ONNX raw outputs:", outputs)
'''

    return examples


def generate_package_readme(
    *,
    ctx: ResolvedModelContext,
    schema: PredictionInputSchema,
    export_format: str,
    dependency_versions: dict[str, Any],
) -> str:
    """Generate clear README.md instructions & security warnings inside exported packages."""
    deps_lines = "\n".join(f"- `{k}`: `{v}`" for k, v in sorted(dependency_versions.items()))
    feat_lines = "\n".join(
        f"- `{f.name}` (`{f.data_type}`, nullable=`{f.nullable}`)"
        for f in schema.original_input_features
    )
    return f"""# OpenAutoML Exported Model Package

- **Registered Model:** {ctx.registered_model_name or ctx.model_display_name}
- **Model Version:** {f"v{ctx.version_number}" if ctx.version_number else "N/A"} (`{ctx.model_version_id or ctx.artifact_id}`)
- **Algorithm:** {ctx.model_display_name} (`{ctx.model_id}`)
- **Problem Type:** `{ctx.problem_type}`
- **Target Column:** `{ctx.target_column}`
- **Export Format:** `{export_format}`
- **Artifact SHA-256:** `{ctx.artifact_checksum}`

## Security Warning

> {JOBLIB_SECURITY_WARNING}

## Required Original Input Features

{feat_lines}

## Recorded Runtime Versions

{deps_lines or "- Recorded in `environment.json`"}

## Quick Start

1. Create a virtual environment matching `requirements.txt`.
2. Verify file integrity against `checksums.json`.
3. Inspect `examples/sample_input.json` (synthetic metadata-derived example, no training data).
4. Run `python examples/predict.py` or call the local API via `examples/curl_examples.sh`.

## Compatibility & Limitations

- Statistical evaluation metrics summarize historical aggregate performance and do not guarantee individual prediction correctness.
- Cross-major-version `scikit-learn` or `numpy` upgrades may alter numerical behavior or prevent deserialization.
"""
