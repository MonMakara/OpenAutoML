"""Optional ONNX conversion with strict pipeline faithfulness & availability gating (Step 18)."""

from __future__ import annotations

import importlib
from typing import Any

from app.inference.exceptions import OnnxExportUnavailableError
from app.inference.export_registry import detect_onnx_dependencies, evaluate_onnx_compatibility
from app.inference.input_schema import PredictionInputSchema
from app.inference.model_resolver import ResolvedModelContext


def is_onnx_available() -> bool:
    """Return True only when onnx, skl2onnx, and onnxruntime are all importable."""
    return all(detect_onnx_dependencies().values())


def convert_pipeline_to_onnx(
    *,
    ctx: ResolvedModelContext,
    bundle: dict[str, Any],
    schema: PredictionInputSchema,
) -> tuple[bytes, dict[str, Any]]:
    """Convert a verified compatible pipeline into ONNX bytes without dropping preprocessing.

    Raises `OnnxExportUnavailableError` whenever optional dependencies are absent or the
    pipeline contains components that cannot be faithfully exported.
    """
    ok, blocking, limitations = evaluate_onnx_compatibility(ctx, bundle)
    if not ok:
        raise OnnxExportUnavailableError(
            "ONNX export is unavailable for this model: " + " ".join(blocking)
        )

    pipeline = bundle.get("pipeline")
    adapter = getattr(pipeline, "model_adapter_", None)
    estimator = getattr(pipeline, "estimator", None)
    if adapter is None or estimator is None:
        raise OnnxExportUnavailableError(
            "Fitted pipeline does not expose a standard adapter + estimator pair for ONNX conversion."
        )

    try:
        from sklearn.pipeline import Pipeline as SklearnPipeline

        skl2onnx = importlib.import_module("skl2onnx")
        data_types = importlib.import_module("skl2onnx.common.data_types")
    except Exception as exc:  # noqa: BLE001
        raise OnnxExportUnavailableError(
            f"Optional ONNX conversion libraries could not be imported: {exc}"
        ) from exc

    initial_types = []
    for spec in schema.original_input_features:
        if spec.data_type in {"numerical", "boolean"}:
            initial_types.append((spec.name, data_types.FloatTensorType([None, 1])))
        else:
            initial_types.append((spec.name, data_types.StringTensorType([None, 1])))

    sk_pipe = SklearnPipeline([("adapter", adapter), ("estimator", estimator)])
    try:
        onnx_model = skl2onnx.convert_sklearn(sk_pipe, initial_types=initial_types)
        onnx_bytes = onnx_model.SerializeToString()
    except Exception as exc:  # noqa: BLE001
        raise OnnxExportUnavailableError(
            f"ONNX conversion failed for '{ctx.model_id}' without dropping pipeline steps: {exc}"
        ) from exc

    metadata = {
        "opset_version": getattr(onnx_model, "opset_import", [{}])[0].version
        if getattr(onnx_model, "opset_import", None)
        else None,
        "input_names": [spec.name for spec in schema.original_input_features],
        "limitations": limitations,
    }
    return bytes(onnx_bytes), metadata
