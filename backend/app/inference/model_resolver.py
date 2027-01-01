"""Registered model resolution, SHA-256 verification, and bounded artifact caching (Step 2 / AML-130).

Archived Model Policy:
Archived registered models and archived model versions are rejected for inference by default
(`allow_archived=False`). Callers must pass `allow_archived=True` explicitly when inspecting
or replaying historical archived versions.

Alias Pinning Policy:
Mutable aliases such as `preferred` are resolved immediately to an immutable
`model_version_id`, `artifact_id`, and `artifact_checksum` before execution starts so active
batch jobs can never silently switch models mid-run.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import threading
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.inference.exceptions import (
    InferenceArtifactError,
    InferenceNotFoundError,
    ModelResolutionError,
)
from app.ml_engine.training.exceptions import ArtifactIntegrityError
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.lifecycle import ModelVersion, RegisteredModel
from app.models.optimization import OptimizationArtifact
from app.models.training import TrainingArtifact
from app.services.training_artifact_store import ClassificationArtifactStore


@dataclass(frozen=True)
class ResolvedModelContext:
    """Immutable resolved reference to a verified internal model artifact."""

    model_version_id: str | None
    registered_model_id: str | None
    registered_model_name: str | None
    version_number: int | None
    lifecycle_state: str | None
    resolution_source: str
    artifact_id: str
    artifact_source: str
    artifact_storage_key: str
    artifact_checksum: str
    experiment_id: str | None
    dataset_id: str | None
    dataset_checksum: str | None
    split_id: str | None
    model_id: str
    model_display_name: str
    problem_type: str
    target_column: str
    input_features: tuple[str, ...]
    decision_threshold: float | None = None
    threshold_score_type: str | None = None
    calibration_config: dict[str, Any] | None = None
    dependency_warnings: tuple[str, ...] = ()

    def to_public_dict(self) -> dict[str, Any]:
        """Return API-safe provenance metadata strictly omitting internal storage keys."""
        return {
            "model_version_id": self.model_version_id,
            "registered_model_id": self.registered_model_id,
            "registered_model_name": self.registered_model_name,
            "version_number": self.version_number,
            "lifecycle_state": self.lifecycle_state,
            "resolution_source": self.resolution_source,
            "artifact_id": self.artifact_id,
            "artifact_source": self.artifact_source,
            "artifact_checksum": self.artifact_checksum,
            "experiment_id": self.experiment_id,
            "dataset_id": self.dataset_id,
            "dataset_checksum": self.dataset_checksum,
            "split_id": self.split_id,
            "model_id": self.model_id,
            "model_display_name": self.model_display_name,
            "problem_type": self.problem_type,
            "target_column": self.target_column,
            "input_features": list(self.input_features),
            "decision_threshold": self.decision_threshold,
            "threshold_score_type": self.threshold_score_type,
            "calibration_config": self.calibration_config,
            "dependency_warnings": list(self.dependency_warnings),
        }


class BoundedArtifactModelCache:
    """Thread-safe bounded LRU cache keyed by immutable (source, artifact_id, sha256)."""

    def __init__(self, *, max_entries: int = 8) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: tuple[str, str, str]) -> dict[str, Any] | None:
        with self._lock:
            val = self._entries.get(key)
            if val is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return val

    def put(self, key: tuple[str, str, str], bundle: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = bundle
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def invalidate_artifact(self, artifact_id: str) -> int:
        removed = 0
        with self._lock:
            for k in [key for key in self._entries if key[1] == artifact_id]:
                del self._entries[k]
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._entries),
                "max_entries": self._max_entries,
                "hits": self._hits,
                "misses": self._misses,
            }


def _compute_storage_sha256(storage: StorageService, storage_key: str) -> str:
    try:
        if not storage.exists("models", storage_key):
            raise InferenceArtifactError(
                "Stored model artifact file is missing from local storage."
            )
        hasher = hashlib.sha256()
        with storage.open_file("models", storage_key) as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except InferenceArtifactError:
        raise
    except StorageError as exc:
        raise InferenceArtifactError("Stored model artifact could not be accessed safely.") from exc


def _check_dependency_warnings(metadata: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    deps = metadata.get("dependency_versions")
    if not isinstance(deps, dict):
        return warnings
    saved_sk = deps.get("scikit_learn") or deps.get("scikit-learn") or deps.get("sklearn")
    if saved_sk and str(saved_sk) != sklearn.__version__:
        warnings.append(
            f"Model was trained with scikit-learn {saved_sk}; running under {sklearn.__version__}."
        )
    saved_np = deps.get("numpy")
    if saved_np and str(saved_np) != np.__version__:
        warnings.append(f"Model was trained with NumPy {saved_np}; running under {np.__version__}.")
    saved_pd = deps.get("pandas")
    if saved_pd and str(saved_pd) != pd.__version__:
        warnings.append(
            f"Model was trained with pandas {saved_pd}; running under {pd.__version__}."
        )
    return warnings


def _extract_evaluation_postprocessing(
    session: Session, artifact_id: str, artifact_source: str
) -> tuple[float | None, str | None, dict[str, Any] | None]:
    """Read optional recorded threshold & calibration metadata from completed evaluation."""
    ev = session.scalar(
        select(ModelEvaluation)
        .where(
            ModelEvaluation.artifact_id == artifact_id,
            ModelEvaluation.artifact_source == artifact_source,
            ModelEvaluation.status == "completed",
        )
        .order_by(ModelEvaluation.created_at.desc(), ModelEvaluation.id.desc())
        .limit(1)
    )
    if ev is None:
        return None, None, None

    threshold: float | None = None
    score_type: str | None = None
    if ev.threshold_config_json:
        try:
            tcfg = json.loads(ev.threshold_config_json)
            if isinstance(tcfg, dict) and tcfg.get("selected_threshold") is not None:
                threshold = float(tcfg["selected_threshold"])
                score_type = str(tcfg.get("score_type") or "probability")
        except (ValueError, TypeError):
            pass

    cal_cfg: dict[str, Any] | None = None
    if ev.calibration_config_json:
        try:
            parsed = json.loads(ev.calibration_config_json)
            if isinstance(parsed, dict) and parsed.get("method") and parsed.get("method") != "none":
                cal_cfg = parsed
        except (ValueError, TypeError):
            pass

    return threshold, score_type, cal_cfg


class RegisteredModelResolver:
    """Resolves registered models, explicit versions, preferred aliases & internal artifacts."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        cache: BoundedArtifactModelCache | None = None,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._artifact_store = ClassificationArtifactStore(storage_service)
        self._cache = cache or BoundedArtifactModelCache(max_entries=8)

    @property
    def cache(self) -> BoundedArtifactModelCache:
        return self._cache

    def resolve_by_version_id(
        self, version_id: str, *, allow_archived: bool = False
    ) -> ResolvedModelContext:
        with self._db.session_scope() as session:
            mv = session.get(ModelVersion, version_id)
            if mv is None:
                raise InferenceNotFoundError(f"Model version '{version_id}' was not found.")
            reg = session.get(RegisteredModel, mv.registered_model_id)
            if reg is None:
                raise InferenceNotFoundError(
                    f"Parent registered model for version '{version_id}' was not found."
                )
            return self._resolve_model_version(
                session,
                reg=reg,
                mv=mv,
                resolution_source="version_id",
                allow_archived=allow_archived,
            )

    def resolve_by_registered_model(
        self,
        registered_model_id: str,
        *,
        version_number: int | None = None,
        allow_archived: bool = False,
    ) -> ResolvedModelContext:
        with self._db.session_scope() as session:
            reg = session.get(RegisteredModel, registered_model_id)
            if reg is None:
                raise InferenceNotFoundError(
                    f"Registered model '{registered_model_id}' was not found."
                )
            if reg.is_archived and not allow_archived:
                raise ModelResolutionError(
                    f"Registered model '{reg.name}' is archived. Pass allow_archived=True "
                    "explicitly to inspect or run archived models."
                )

            if version_number is not None:
                mv = session.scalar(
                    select(ModelVersion).where(
                        ModelVersion.registered_model_id == reg.id,
                        ModelVersion.version_number == int(version_number),
                    )
                )
                if mv is None:
                    raise InferenceNotFoundError(
                        f"Version v{version_number} was not found for model '{reg.name}'."
                    )
                source = "explicit_version_number"
            else:
                if not reg.preferred_version_id:
                    raise ModelResolutionError(
                        f"Registered model '{reg.name}' has no preferred version configured. "
                        "Specify an explicit model_version_id or set a preferred version."
                    )
                mv = session.get(ModelVersion, reg.preferred_version_id)
                if mv is None:
                    raise ModelResolutionError(
                        f"Preferred version pointer for model '{reg.name}' is missing."
                    )
                source = "preferred_alias"

            return self._resolve_model_version(
                session,
                reg=reg,
                mv=mv,
                resolution_source=source,
                allow_archived=allow_archived,
            )

    def resolve_by_artifact(self, artifact_source: str, artifact_id: str) -> ResolvedModelContext:
        if artifact_source not in {"training", "optimization"}:
            raise ModelResolutionError(
                f"Unsupported artifact_source '{artifact_source}'. Expected 'training' or 'optimization'."
            )
        with self._db.session_scope() as session:
            art = (
                session.get(TrainingArtifact, artifact_id)
                if artifact_source == "training"
                else session.get(OptimizationArtifact, artifact_id)
            )
            if art is None:
                raise InferenceNotFoundError(
                    f"{artifact_source.capitalize()} artifact '{artifact_id}' was not found."
                )
            actual_sha = _compute_storage_sha256(self._storage, art.storage_key)
            if actual_sha != art.sha256_checksum:
                raise InferenceArtifactError(
                    "Stored model artifact failed SHA-256 integrity verification."
                )
            meta = json.loads(art.metadata_json) if art.metadata_json else {}
            exp = session.get(Experiment, art.experiment_id)
            input_features = tuple(str(f) for f in (meta.get("input_features") or []))
            if not input_features:
                raise InferenceArtifactError(
                    "Artifact metadata does not specify required input_features."
                )
            threshold, score_type, cal_cfg = _extract_evaluation_postprocessing(
                session, art.id, artifact_source
            )
            return ResolvedModelContext(
                model_version_id=None,
                registered_model_id=None,
                registered_model_name=None,
                version_number=None,
                lifecycle_state=None,
                resolution_source="internal_artifact",
                artifact_id=art.id,
                artifact_source=artifact_source,
                artifact_storage_key=art.storage_key,
                artifact_checksum=art.sha256_checksum,
                experiment_id=art.experiment_id,
                dataset_id=art.dataset_id,
                dataset_checksum=art.dataset_checksum,
                split_id=art.split_id,
                model_id=art.model_id,
                model_display_name=str(meta.get("display_name") or art.model_id),
                problem_type=exp.problem_type if exp else str(meta.get("problem_type") or ""),
                target_column=exp.target_column if exp else str(meta.get("target_column") or ""),
                input_features=input_features,
                decision_threshold=threshold,
                threshold_score_type=score_type,
                calibration_config=cal_cfg,
                dependency_warnings=tuple(_check_dependency_warnings(meta)),
            )

    def load_bundle(
        self, ctx: ResolvedModelContext, *, verify_integrity: bool = True
    ) -> dict[str, Any]:
        """Load the verified fitted pipeline bundle via ClassificationArtifactStore."""
        cache_key = (ctx.artifact_source, ctx.artifact_id, ctx.artifact_checksum)
        if verify_integrity:
            actual_sha = _compute_storage_sha256(self._storage, ctx.artifact_storage_key)
            if actual_sha != ctx.artifact_checksum:
                self._cache.invalidate_artifact(ctx.artifact_id)
                raise InferenceArtifactError(
                    "Artifact checksum mismatch detected; refusing to load potentially tampered model."
                )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            bundle = self._artifact_store.load_verified_artifact(
                storage_key=ctx.artifact_storage_key,
                expected_sha256=ctx.artifact_checksum,
                expected_dataset_checksum=ctx.dataset_checksum,
            )
        except ArtifactIntegrityError as exc:
            raise InferenceArtifactError(str(exc)) from exc

        self._cache.put(cache_key, bundle)
        return bundle

    def _resolve_model_version(
        self,
        session: Session,
        *,
        reg: RegisteredModel,
        mv: ModelVersion,
        resolution_source: str,
        allow_archived: bool,
    ) -> ResolvedModelContext:
        if (reg.is_archived or mv.lifecycle_state == "archived") and not allow_archived:
            raise ModelResolutionError(
                f"Model '{reg.name}' v{mv.version_number} is archived. "
                "Archived versions are blocked for inference by default; pass allow_archived=True "
                "only for explicit historical replay."
            )

        art = (
            session.get(TrainingArtifact, mv.artifact_id)
            if mv.artifact_source == "training"
            else session.get(OptimizationArtifact, mv.artifact_id)
        )
        if art is None:
            raise InferenceArtifactError(
                f"Backing {mv.artifact_source} artifact for '{reg.name}' v{mv.version_number} "
                "is missing from the database."
            )
        if art.sha256_checksum != mv.artifact_checksum:
            raise InferenceArtifactError(
                "Registered model version checksum does not match database artifact checksum."
            )

        actual_sha = _compute_storage_sha256(self._storage, art.storage_key)
        if actual_sha != mv.artifact_checksum:
            raise InferenceArtifactError(
                f"Artifact for '{reg.name}' v{mv.version_number} failed SHA-256 integrity check."
            )

        meta = json.loads(art.metadata_json) if art.metadata_json else {}
        input_features = tuple(
            str(f)
            for f in (
                json.loads(mv.input_features_json)
                if mv.input_features_json
                else (meta.get("input_features") or [])
            )
        )
        if not input_features:
            raise InferenceArtifactError(
                f"Model version '{reg.name}' v{mv.version_number} has no recorded input feature schema."
            )

        threshold, score_type, cal_cfg = _extract_evaluation_postprocessing(
            session, mv.artifact_id, mv.artifact_source
        )
        return ResolvedModelContext(
            model_version_id=mv.id,
            registered_model_id=reg.id,
            registered_model_name=reg.name,
            version_number=mv.version_number,
            lifecycle_state=mv.lifecycle_state,
            resolution_source=resolution_source,
            artifact_id=mv.artifact_id,
            artifact_source=mv.artifact_source,
            artifact_storage_key=art.storage_key,
            artifact_checksum=mv.artifact_checksum,
            experiment_id=mv.experiment_id,
            dataset_id=mv.dataset_id,
            dataset_checksum=mv.dataset_checksum,
            split_id=mv.split_id,
            model_id=mv.model_id,
            model_display_name=mv.model_display_name,
            problem_type=mv.problem_type,
            target_column=mv.target_column,
            input_features=input_features,
            decision_threshold=threshold,
            threshold_score_type=score_type,
            calibration_config=cal_cfg,
            dependency_warnings=tuple(_check_dependency_warnings(meta)),
        )
