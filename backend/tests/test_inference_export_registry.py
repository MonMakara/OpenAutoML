"""Tests for model export capability registry, optional ONNX gating & generated examples (Steps 15, 18, 20)."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.inference.examples_gen import generate_integration_examples, generate_package_readme
from app.inference.exceptions import OnnxExportUnavailableError
from app.inference.export_registry import get_export_capabilities
from app.inference.input_schema import derive_prediction_input_schema
from app.inference.model_resolver import ResolvedModelContext
from app.inference.onnx_export import convert_pipeline_to_onnx, is_onnx_available
from app.ml_engine.training.classification.labels import TargetLabelManager
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.classification.pipeline import ClassificationTrainingPipeline


def test_export_registry_onnx_gating_and_syntactically_valid_examples() -> None:
    df = pd.DataFrame({"x1": [1.0, 2.0, 5.0, 6.0], "cat": ["a", "b", "a", "b"], "y": [0, 0, 1, 1]})
    lm = TargetLabelManager(problem_type="binary_classification").fit(df["y"])
    pipe = ClassificationTrainingPipeline(
        estimator=LogisticRegression(max_iter=200),
        model_spec=DEFAULT_MODEL_REGISTRY.get("logistic_regression"),
        selected_features=["x1", "cat"],
        target_column="y",
    )
    pipe.fit(df[["x1", "cat"]], lm.transform(df["y"]))

    ctx = ResolvedModelContext(
        model_version_id="mv-exp-1",
        registered_model_id="rm-1",
        registered_model_name="Demo Clf",
        version_number=1,
        lifecycle_state="validated",
        resolution_source="version_id",
        artifact_id="art-1",
        artifact_source="training",
        artifact_storage_key="a" * 32 + ".joblib",
        artifact_checksum="b" * 64,
        experiment_id="exp-1",
        dataset_id="ds-1",
        dataset_checksum="c" * 64,
        split_id="s-1",
        model_id="logistic_regression",
        model_display_name="Logistic Regression",
        problem_type="binary_classification",
        target_column="y",
        input_features=("x1", "cat"),
    )
    bundle = {
        "task_family": "classification",
        "pipeline": pipe,
        "label_manager": lm,
        "metadata": {
            "input_features": ["x1", "cat"],
            "output_features": list(pipe.output_features_),
        },
    }
    schema = derive_prediction_input_schema(ctx, bundle)

    caps = get_export_capabilities(ctx, bundle)
    by_fmt = {f["format"]: f for f in caps["formats"]}
    assert by_fmt["openautoml_package"]["available"] is True
    assert by_fmt["python_pipeline"]["available"] is True
    assert by_fmt["metadata_only"]["available"] is True
    assert by_fmt["metadata_only"]["includes_executable_artifact"] is False

    # Since onnx/skl2onnx/onnxruntime are optional and not installed, ONNX must be honestly unavailable
    if not is_onnx_available():
        assert by_fmt["onnx"]["available"] is False
        assert len(by_fmt["onnx"]["unavailable_reasons"]) >= 1
        with pytest.raises(OnnxExportUnavailableError):
            convert_pipeline_to_onnx(ctx=ctx, bundle=bundle, schema=schema)

    # Generated Python integration examples must compile cleanly & include security guidance
    examples = generate_integration_examples(ctx=ctx, schema=schema, include_onnx=False)
    for fname in ("predict.py", "batch_predict.py", "api_requests.py"):
        compile(examples[fname], fname, "exec")
    assert "onnx_predict.py" not in examples
    assert "SECURITY WARNING" in examples["predict.py"]

    readme = generate_package_readme(
        ctx=ctx,
        schema=schema,
        export_format="openautoml_package",
        dependency_versions={"scikit-learn": "1.6"},
    )
    assert "Demo Clf" in readme
    assert "NEVER makes an untrusted pickle/joblib file safe" in readme
