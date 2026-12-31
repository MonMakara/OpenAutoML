"""Trusted fitted model artifact context for Explainable AI (no refitting)."""

from dataclasses import dataclass, field
import platform
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
import sklearn

from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityDataError,
)
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.registry import ModelSpec


def _unwrap_estimator(estimator: Any) -> tuple[Any, bool]:
    """Unwrap TransformedTargetRegressor if present, returning `(inner_estimator, was_wrapped)`."""
    if hasattr(estimator, "regressor_") and hasattr(estimator, "transformer_"):
        return estimator.regressor_, True
    if hasattr(estimator, "regressor") and hasattr(estimator, "func"):
        return getattr(estimator, "regressor_", estimator.regressor), True
    return estimator, False


def _major_minor(version_str: str | None) -> str | None:
    if not version_str:
        return None
    parts = str(version_str).split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else str(version_str)


def _check_dependency_compatibility(recorded: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    current = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    for key, cur_ver in current.items():
        rec_ver = recorded.get(key)
        if rec_ver and _major_minor(str(rec_ver)) != _major_minor(cur_ver):
            warnings.append(
                f"Dependency '{key}' version changed since artifact creation "
                f"(recorded={rec_ver}, current={cur_ver})."
            )
    return warnings


@dataclass(frozen=True)
class ExplainedArtifactContext:
    """Validated, read-only view over a trusted OpenAutoML fitted pipeline bundle."""

    artifact_id: str | None
    training_run_id: str
    candidate_id: str
    experiment_id: str
    dataset_id: str
    dataset_checksum: str
    split_id: str
    task_family: str
    problem_type: str
    model_id: str
    display_name: str
    model_spec: ModelSpec
    fitted_pipeline: Any
    fitted_estimator: Any
    is_target_transformed: bool
    target_transform_method: str
    target_metadata: dict[str, Any]
    input_features: tuple[str, ...]
    post_user_features: tuple[str, ...]
    output_features: tuple[str, ...]
    label_manager: Any
    label_mapping: dict[str, Any]
    class_names: tuple[str, ...]
    dependency_versions: dict[str, Any]
    compatibility_warnings: tuple[str, ...] = field(default_factory=tuple)

    def transform_to_model_input(self, X: pd.DataFrame) -> tuple[Any, list[str]]:
        """Transform original feature DataFrame using fitted pipeline ONLY (never refits)."""
        if not isinstance(X, pd.DataFrame):
            raise ExplainabilityDataError("Explanation input must be a pandas DataFrame.")
        missing = [c for c in self.input_features if c not in X.columns]
        if missing:
            raise ExplainabilityCompatibilityError(
                f"Input data is missing required feature(s): {', '.join(missing)}."
            )
        X_in = X[list(self.input_features)].copy()
        X_trans = self.fitted_pipeline.transform_features(X_in)
        if sparse.issparse(X_trans):
            return X_trans, list(self.output_features)
        return np.asarray(X_trans), list(self.output_features)

    def predict_original(self, X: pd.DataFrame) -> np.ndarray:
        """Run fitted pipeline prediction in original output space (never refits)."""
        X_in = X[list(self.input_features)].copy()
        return np.asarray(self.fitted_pipeline.predict(X_in))

    def predict_proba_original(self, X: pd.DataFrame) -> np.ndarray | None:
        """Return class probabilities if supported by the fitted pipeline."""
        if self.task_family != "classification" or not self.model_spec.supports_predict_proba:
            return None
        if not hasattr(self.fitted_pipeline, "predict_proba"):
            return None
        X_in = X[list(self.input_features)].copy()
        res = self.fitted_pipeline.predict_proba(X_in)
        return np.asarray(res) if res is not None else None

    def decision_function_original(self, X: pd.DataFrame) -> np.ndarray | None:
        """Return decision scores if supported by the fitted pipeline."""
        if self.task_family != "classification" or not self.model_spec.supports_decision_function:
            return None
        if not hasattr(self.fitted_pipeline, "decision_function"):
            return None
        X_in = X[list(self.input_features)].copy()
        res = self.fitted_pipeline.decision_function(X_in)
        return np.asarray(res) if res is not None else None


def build_artifact_context(
    bundle: dict[str, Any],
    *,
    artifact_id: str | None = None,
    expected_dataset_id: str | None = None,
    expected_dataset_checksum: str | None = None,
    expected_experiment_id: str | None = None,
    expected_split_id: str | None = None,
) -> ExplainedArtifactContext:
    """Validate a verified `TrainingArtifactStore` bundle and build `ExplainedArtifactContext`."""
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
        raise ExplainabilityCompatibilityError("Invalid trusted artifact bundle structure.")

    meta = bundle["metadata"]
    if not isinstance(meta, dict):
        raise ExplainabilityCompatibilityError("Artifact metadata must be a dictionary.")

    dataset_id = str(meta.get("dataset_id") or "")
    dataset_checksum = str(meta.get("dataset_checksum") or "")
    experiment_id = str(meta.get("experiment_id") or "")
    split_id = str(meta.get("split_id") or "")

    if expected_dataset_id and dataset_id != expected_dataset_id:
        raise ExplainabilityCompatibilityError(
            "Artifact dataset_id does not match the requested dataset."
        )
    if expected_dataset_checksum and dataset_checksum != expected_dataset_checksum:
        raise ExplainabilityCompatibilityError(
            "Artifact dataset_checksum does not match the current dataset."
        )
    if expected_experiment_id and experiment_id != expected_experiment_id:
        raise ExplainabilityCompatibilityError(
            "Artifact experiment_id does not match the requested experiment."
        )
    if expected_split_id and split_id != expected_split_id:
        raise ExplainabilityCompatibilityError(
            "Artifact split_id does not match the experiment's locked split."
        )

    model_id = str(meta.get("model_id") or "")
    try:
        model_spec = DEFAULT_MODEL_REGISTRY.get(model_id)
    except Exception as exc:
        raise ExplainabilityCompatibilityError(
            f"Artifact references unknown or unsupported model '{model_id}'."
        ) from exc

    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "estimator") or not hasattr(pipeline, "transform_features"):
        raise ExplainabilityCompatibilityError(
            "Artifact pipeline does not implement the required fitted pipeline interface."
        )

    task_family = str(bundle.get("task_family") or meta.get("task_family") or "")
    if task_family not in {"classification", "regression"}:
        raise ExplainabilityCompatibilityError(f"Unsupported task_family '{task_family}'.")

    label_manager = bundle.get("label_manager")
    label_mapping = dict(meta.get("label_mapping") or {})
    class_names: tuple[str, ...] = ()
    if task_family == "classification":
        if label_manager is not None and hasattr(label_manager, "classes_"):
            class_names = tuple(str(c) for c in label_manager.classes_)
        elif "classes" in label_mapping:
            class_names = tuple(str(c) for c in label_mapping["classes"])
        problem_type = (
            "binary_classification" if len(class_names) <= 2 else "multiclass_classification"
        )
    else:
        problem_type = "regression"

    raw_estimator = pipeline.estimator
    inner_estimator, was_wrapped = _unwrap_estimator(raw_estimator)
    target_transform_method = str(meta.get("target_transform_method") or "none")
    is_target_transformed = was_wrapped or (
        task_family == "regression" and target_transform_method != "none"
    )

    input_features = tuple(
        str(c)
        for c in (meta.get("input_features") or getattr(pipeline, "input_features_", []) or ())
    )
    post_user_features = tuple(
        str(c) for c in (getattr(pipeline, "post_user_features_", []) or input_features)
    )
    output_features = tuple(
        str(c)
        for c in (meta.get("output_features") or getattr(pipeline, "output_features_", []) or ())
    )
    if not input_features or not output_features:
        raise ExplainabilityCompatibilityError(
            "Artifact pipeline is missing input or output feature schema metadata."
        )

    dep_versions = dict(meta.get("dependency_versions") or {})
    compat_warnings = tuple(_check_dependency_compatibility(dep_versions))

    return ExplainedArtifactContext(
        artifact_id=artifact_id,
        training_run_id=str(meta.get("training_run_id") or ""),
        candidate_id=str(meta.get("candidate_id") or ""),
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        dataset_checksum=dataset_checksum,
        split_id=split_id,
        task_family=task_family,
        problem_type=problem_type,
        model_id=model_id,
        display_name=str(meta.get("display_name") or model_spec.display_name),
        model_spec=model_spec,
        fitted_pipeline=pipeline,
        fitted_estimator=inner_estimator,
        is_target_transformed=is_target_transformed,
        target_transform_method=target_transform_method,
        target_metadata=dict(meta.get("target_metadata") or {}),
        input_features=input_features,
        post_user_features=post_user_features,
        output_features=output_features,
        label_manager=label_manager,
        label_mapping=label_mapping,
        class_names=class_names,
        dependency_versions=dep_versions,
        compatibility_warnings=compat_warnings,
    )
