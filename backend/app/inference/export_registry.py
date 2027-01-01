"""Model export capability registry across package, Python, optional ONNX & metadata formats (Step 15)."""

from __future__ import annotations

import importlib.util
from typing import Any

from app.inference.model_resolver import ResolvedModelContext

JOBLIB_SECURITY_WARNING = (
    "SECURITY WARNING: Python joblib/pickle model artifacts can execute arbitrary code when "
    "loaded. Load exported .joblib files ONLY from trusted OpenAutoML runs you control. "
    "A SHA-256 checksum verifies integrity against accidental corruption or modification, "
    "but NEVER makes an untrusted pickle/joblib file safe to deserialize."
)

ONNX_SUPPORTED_MODEL_IDS: frozenset[str] = frozenset(
    {
        "logistic_regression",
        "decision_tree_classifier",
        "random_forest_classifier",
        "gradient_boosting_classifier",
        "k_nearest_neighbors_classifier",
        "svc",
        "linear_regression",
        "ridge_regression",
        "lasso_regression",
        "elastic_net",
        "decision_tree_regressor",
        "random_forest_regressor",
        "gradient_boosting_regressor",
        "k_nearest_neighbors_regressor",
        "svr",
    }
)


def detect_onnx_dependencies() -> dict[str, bool]:
    """Check runtime availability of optional ONNX conversion and inference packages."""
    return {
        "onnx": importlib.util.find_spec("onnx") is not None,
        "skl2onnx": importlib.util.find_spec("skl2onnx") is not None,
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
    }


def evaluate_onnx_compatibility(
    ctx: ResolvedModelContext, bundle: dict[str, Any]
) -> tuple[bool, list[str], list[str]]:
    """Determine honestly whether the full inference pipeline can be faithfully exported to ONNX.

    Never silently strips custom preprocessing, target transforms, or post-hoc calibration.
    Returns `(available, blocking_reasons, limitations)`.
    """
    deps = detect_onnx_dependencies()
    missing_deps = [pkg for pkg, ok in deps.items() if not ok]
    blocking: list[str] = []
    limitations: list[str] = [
        "ONNX Runtime may exhibit minor floating-point differences (typically <= 1e-4) compared to scikit-learn.",
        "ONNX exports must still be treated as untrusted inputs if received from external sources.",
    ]

    if missing_deps:
        blocking.append(
            f"Optional ONNX dependencies are not installed: {', '.join(missing_deps)}. "
            "Install onnx, skl2onnx, and onnxruntime to enable ONNX export."
        )

    if ctx.model_id not in ONNX_SUPPORTED_MODEL_IDS:
        blocking.append(
            f"Model family '{ctx.model_id}' is not in the verified ONNX conversion allowlist."
        )

    pipeline = bundle.get("pipeline")
    meta = bundle.get("metadata") or {}
    if getattr(pipeline, "user_preprocessor_", None) is not None:
        blocking.append(
            "Pipeline includes custom OpenAutoML TabularPreprocessor steps that cannot be "
            "faithfully represented as a standalone ONNX graph without external preprocessing."
        )
    target_transform = str(meta.get("target_transform_method") or "none")
    if target_transform != "none":
        blocking.append(
            f"Regression pipeline uses target transformation '{target_transform}', which cannot "
            "be safely represented as an unverified standalone ONNX graph."
        )
    if bundle.get("calibrator") is not None or ctx.calibration_config is not None:
        blocking.append(
            "Model includes post-hoc probability calibration that is not embedded in standalone ONNX export."
        )
    if ctx.decision_threshold is not None:
        limitations.append(
            f"Custom binary decision threshold ({ctx.decision_threshold}) must be applied "
            "post-inference on ONNX class probabilities."
        )

    return len(blocking) == 0, blocking, limitations


def get_export_capabilities(ctx: ResolvedModelContext, bundle: dict[str, Any]) -> dict[str, Any]:
    """Return authoritative export format capabilities, requirements, security & limitations."""
    onnx_ok, onnx_blocking, onnx_limits = evaluate_onnx_compatibility(ctx, bundle)
    onnx_deps = detect_onnx_dependencies()
    meta = bundle.get("metadata") or {}
    target_transform = str(meta.get("target_transform_method") or "none")
    has_calibration = bundle.get("calibrator") is not None or ctx.calibration_config is not None

    formats = [
        {
            "format": "openautoml_package",
            "label": "OpenAutoML Portable Model Package (.zip)",
            "available": True,
            "unavailable_reasons": [],
            "includes_executable_artifact": True,
            "preserves_preprocessing": True,
            "preserves_calibration": has_calibration,
            "preserves_target_transform": True,
            "preserves_threshold_metadata": ctx.decision_threshold is not None,
            "dependency_requirements": [
                "python>=3.11",
                "scikit-learn",
                "pandas",
                "numpy",
                "joblib",
            ],
            "security_warnings": [JOBLIB_SECURITY_WARNING],
            "limitations": [
                "Requires a compatible Python/scikit-learn environment matching environment.json.",
                "Never contains raw training datasets, secrets, or local filesystem paths.",
            ],
        },
        {
            "format": "python_pipeline",
            "label": "Trusted Python Pipeline Bundle (.zip with fitted_pipeline.joblib)",
            "available": True,
            "unavailable_reasons": [],
            "includes_executable_artifact": True,
            "preserves_preprocessing": True,
            "preserves_calibration": has_calibration,
            "preserves_target_transform": True,
            "preserves_threshold_metadata": ctx.decision_threshold is not None,
            "dependency_requirements": [
                "python>=3.11",
                "scikit-learn",
                "pandas",
                "numpy",
                "joblib",
            ],
            "security_warnings": [JOBLIB_SECURITY_WARNING],
            "limitations": [
                "Exports the full fitted preprocessing + estimator bundle (never estimator-only).",
                "Cross-version scikit-learn deserialization may emit warnings or fail across major upgrades.",
            ],
        },
        {
            "format": "onnx",
            "label": "ONNX Runtime Graph (.onnx, optional)",
            "available": onnx_ok,
            "unavailable_reasons": onnx_blocking,
            "includes_executable_artifact": True,
            "preserves_preprocessing": onnx_ok,
            "preserves_calibration": False,
            "preserves_target_transform": target_transform == "none",
            "preserves_threshold_metadata": False,
            "dependency_requirements": ["onnx", "skl2onnx", "onnxruntime"],
            "dependency_status": onnx_deps,
            "security_warnings": [
                "ONNX files should still be integrity-checked and loaded only from trusted sources."
            ],
            "limitations": onnx_limits,
        },
        {
            "format": "metadata_only",
            "label": "Metadata & Model Card Export (.json, non-executable)",
            "available": True,
            "unavailable_reasons": [],
            "includes_executable_artifact": False,
            "preserves_preprocessing": False,
            "preserves_calibration": False,
            "preserves_target_transform": False,
            "preserves_threshold_metadata": ctx.decision_threshold is not None,
            "dependency_requirements": [],
            "security_warnings": [
                "Safe declarative JSON only; contains no executable pickle/joblib binaries."
            ],
            "limitations": [
                "Documents configuration, schemas, environment, and model card without fitted weights."
            ],
        },
    ]

    return {
        "model_version_id": ctx.model_version_id,
        "artifact_id": ctx.artifact_id,
        "model_id": ctx.model_id,
        "problem_type": ctx.problem_type,
        "formats": formats,
    }
