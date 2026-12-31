"""Centralized Model Registry & immutable ModelVersion management (Steps 8-10 / AML-120)."""

from enum import StrEnum
import hashlib
import json
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.lifecycle.exceptions import LifecycleNotFoundError, ModelRegistryError
from app.models.dataset import utc_now
from app.models.evaluation import ModelEvaluation
from app.models.experiment import Experiment
from app.models.explainability import ExplainabilityRun
from app.models.lifecycle import ModelLifecycleEvent, ModelVersion, RegisteredModel
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

MAX_MODEL_NAME_LEN = 140
MAX_TEXT_LEN = 4000


class ModelLifecycleState(StrEnum):
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    PREFERRED = "preferred"
    ARCHIVED = "archived"


MODEL_LIFECYCLE_DEFINITIONS: dict[str, str] = {
    ModelLifecycleState.CANDIDATE.value: (
        "Registered fitted model available for inspection and evaluation."
    ),
    ModelLifecycleState.VALIDATED.value: (
        "Registered model backed by verified recorded evaluation evidence."
    ),
    ModelLifecycleState.PREFERRED.value: (
        "Version explicitly selected by the user as their current preferred model. "
        "This organizational label does NOT constitute automatic approval for production deployment."
    ),
    ModelLifecycleState.ARCHIVED.value: (
        "Historical model version retained for provenance and no longer actively preferred."
    ),
}


def compute_input_schema_fingerprint(features: list[str]) -> str:
    canonical = json.dumps(sorted(str(f) for f in features), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _verify_file_sha256(
    storage: StorageService, storage_key: str, expected_sha256: str
) -> tuple[bool, str]:
    try:
        if not storage.exists("models", storage_key):
            return False, "Stored model artifact file is missing."
        hasher = hashlib.sha256()
        with storage.open_file("models", storage_key) as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        actual = hasher.hexdigest()
        if actual != expected_sha256:
            return False, "Stored model artifact SHA-256 checksum mismatch."
        return True, "Verified SHA-256 artifact integrity."
    except StorageError as exc:
        return False, f"Storage access error: {exc}"


class ModelRegistryService:
    """Organizes trusted fitted model artifacts into named models & immutable versions."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service

    def _resolve_artifact_provenance(
        self, session: Any, *, artifact_id: str, artifact_source: str
    ) -> dict[str, Any]:
        if artifact_source == "training":
            art = session.get(TrainingArtifact, artifact_id)
            if art is None:
                raise LifecycleNotFoundError(f"Training artifact '{artifact_id}' not found.")
            ok, msg = _verify_file_sha256(self._storage, art.storage_key, art.sha256_checksum)
            if not ok:
                raise ModelRegistryError(f"Cannot register artifact: {msg}")
            run = session.get(TrainingRun, art.training_run_id)
            cand = session.get(TrainingCandidate, art.candidate_id)
            exp = session.get(Experiment, art.experiment_id)
            meta = json.loads(art.metadata_json) if art.metadata_json else {}
            features = list(meta.get("selected_features") or meta.get("input_features") or [])
            if not features and exp is not None:
                ecfg = json.loads(exp.config_json) if exp.config_json else {}
                features = list(ecfg.get("selected_features") or [])
            return {
                "artifact_id": art.id,
                "artifact_source": "training",
                "artifact_checksum": art.sha256_checksum,
                "storage_key": art.storage_key,
                "model_id": art.model_id,
                "model_display_name": cand.display_name if cand else art.model_id,
                "problem_type": run.problem_type if run else (exp.problem_type if exp else ""),
                "target_column": exp.target_column if exp else str(meta.get("target_column", "")),
                "input_features": features,
                "dataset_id": art.dataset_id,
                "dataset_version_id": exp.dataset_version_id if exp else None,
                "dataset_checksum": art.dataset_checksum,
                "experiment_id": art.experiment_id,
                "snapshot_id": run.snapshot_id if run else None,
                "split_id": art.split_id,
                "training_run_id": art.training_run_id,
                "optimization_run_id": None,
                "candidate_or_trial_id": art.candidate_id,
                "hyperparameters": (
                    json.loads(cand.effective_hyperparameters_json or cand.hyperparameters_json)
                    if cand
                    else {}
                ),
            }
        if artifact_source == "optimization":
            oart = session.get(OptimizationArtifact, artifact_id)
            if oart is None:
                raise LifecycleNotFoundError(f"Optimization artifact '{artifact_id}' not found.")
            ok, msg = _verify_file_sha256(self._storage, oart.storage_key, oart.sha256_checksum)
            if not ok:
                raise ModelRegistryError(f"Cannot register artifact: {msg}")
            orun = session.get(OptimizationRun, oart.optimization_run_id)
            trial = session.get(OptimizationTrial, oart.trial_id)
            exp = session.get(Experiment, oart.experiment_id)
            meta = json.loads(oart.metadata_json) if oart.metadata_json else {}
            features = list(meta.get("selected_features") or meta.get("input_features") or [])
            if not features and exp is not None:
                ecfg = json.loads(exp.config_json) if exp.config_json else {}
                features = list(ecfg.get("selected_features") or [])
            return {
                "artifact_id": oart.id,
                "artifact_source": "optimization",
                "artifact_checksum": oart.sha256_checksum,
                "storage_key": oart.storage_key,
                "model_id": oart.model_id,
                "model_display_name": trial.display_name if trial else oart.model_id,
                "problem_type": orun.problem_type if orun else (exp.problem_type if exp else ""),
                "target_column": exp.target_column if exp else str(meta.get("target_column", "")),
                "input_features": features,
                "dataset_id": oart.dataset_id,
                "dataset_version_id": exp.dataset_version_id if exp else None,
                "dataset_checksum": oart.dataset_checksum,
                "experiment_id": oart.experiment_id,
                "snapshot_id": orun.snapshot_id if orun else None,
                "split_id": oart.split_id,
                "training_run_id": None,
                "optimization_run_id": oart.optimization_run_id,
                "candidate_or_trial_id": oart.trial_id,
                "hyperparameters": (
                    json.loads(trial.effective_hyperparameters_json or trial.hyperparameters_json)
                    if trial
                    else {}
                ),
            }
        raise ModelRegistryError(
            f"Unsupported artifact_source '{artifact_source}'. Allowed: 'training', 'optimization'."
        )

    def _version_to_dict(self, session: Any, mv: ModelVersion) -> dict[str, Any]:
        eval_ids = json.loads(mv.evaluation_refs_json) if mv.evaluation_refs_json else []
        xai_ids = json.loads(mv.explainability_refs_json) if mv.explainability_refs_json else []
        # Include any newly completed evaluations / XAI runs for this artifact dynamically
        live_evals = list(
            session.scalars(
                select(ModelEvaluation)
                .where(
                    ModelEvaluation.artifact_id == mv.artifact_id,
                    ModelEvaluation.status == "completed",
                )
                .order_by(ModelEvaluation.created_at.desc())
            ).all()
        )
        live_xai = list(
            session.scalars(
                select(ExplainabilityRun.id).where(
                    ExplainabilityRun.artifact_id == mv.artifact_id,
                    ExplainabilityRun.status == "completed",
                )
            ).all()
        )
        merged_eval_ids = list(dict.fromkeys([*eval_ids, *(e.id for e in live_evals)]))
        merged_xai_ids = list(dict.fromkeys([*xai_ids, *live_xai]))
        primary_eval = live_evals[0] if live_evals else None
        return {
            "id": mv.id,
            "registered_model_id": mv.registered_model_id,
            "version_number": mv.version_number,
            "artifact_id": mv.artifact_id,
            "artifact_source": mv.artifact_source,
            "artifact_checksum": mv.artifact_checksum,
            "model_id": mv.model_id,
            "model_display_name": mv.model_display_name,
            "problem_type": mv.problem_type,
            "target_column": mv.target_column,
            "input_features": json.loads(mv.input_features_json) if mv.input_features_json else [],
            "dataset_id": mv.dataset_id,
            "dataset_version_id": mv.dataset_version_id,
            "dataset_checksum": mv.dataset_checksum,
            "experiment_id": mv.experiment_id,
            "snapshot_id": mv.snapshot_id,
            "split_id": mv.split_id,
            "training_run_id": mv.training_run_id,
            "optimization_run_id": mv.optimization_run_id,
            "candidate_or_trial_id": mv.candidate_or_trial_id,
            "environment_snapshot_id": mv.environment_snapshot_id,
            "hyperparameters": json.loads(mv.hyperparameters_json)
            if mv.hyperparameters_json
            else {},
            "evaluation_ids": merged_eval_ids,
            "explainability_ids": merged_xai_ids,
            "latest_evaluation_summary": (
                {
                    "evaluation_id": primary_eval.id,
                    "evaluation_source": primary_eval.evaluation_source,
                    "primary_metric": primary_eval.primary_metric,
                    "primary_metric_value": primary_eval.primary_metric_value,
                }
                if primary_eval is not None
                else None
            ),
            "lifecycle_state": mv.lifecycle_state,
            "lifecycle_notice": (
                "Lifecycle states organize local models and do NOT imply automated production "
                "deployment approval."
            ),
            "intended_use": mv.intended_use,
            "user_limitations": mv.user_limitations,
            "description": mv.description,
            "created_at": mv.created_at.isoformat(),
            "updated_at": mv.updated_at.isoformat(),
        }

    def _model_to_dict(self, session: Any, reg: RegisteredModel) -> dict[str, Any]:
        repo = SQLAlchemyLifecycleRepository(session)
        versions = repo.list_model_versions(reg.id)
        latest = self._version_to_dict(session, versions[0]) if versions else None
        preferred = None
        if reg.preferred_version_id:
            for v in versions:
                if v.id == reg.preferred_version_id:
                    preferred = self._version_to_dict(session, v)
                    break
        return {
            "id": reg.id,
            "name": reg.name,
            "description": reg.description,
            "problem_type": reg.problem_type,
            "target_column": reg.target_column,
            "input_schema_fingerprint": reg.input_schema_fingerprint,
            "preferred_version_id": reg.preferred_version_id,
            "preferred_version": preferred,
            "latest_version": latest,
            "version_count": len(versions),
            "is_archived": bool(reg.is_archived),
            "archived_at": reg.archived_at.isoformat() if reg.archived_at else None,
            "tags": repo.list_tags("registered_model", reg.id),
            "created_at": reg.created_at.isoformat(),
            "updated_at": reg.updated_at.isoformat(),
        }

    def create_registered_model(
        self,
        *,
        name: str,
        problem_type: str,
        target_column: str,
        description: str = "",
        initial_artifact_id: str | None = None,
        initial_artifact_source: str = "training",
        version_description: str = "",
        intended_use: str = "",
        user_limitations: str = "",
    ) -> dict[str, Any]:
        cleaned_name = " ".join(str(name).strip().split())
        if not cleaned_name or len(cleaned_name) > MAX_MODEL_NAME_LEN:
            raise ModelRegistryError(f"Model name must be 1..{MAX_MODEL_NAME_LEN} characters.")
        if problem_type not in {
            "binary_classification",
            "multiclass_classification",
            "regression",
        }:
            raise ModelRegistryError(f"Unsupported problem_type '{problem_type}'.")
        if not str(target_column).strip():
            raise ModelRegistryError("target_column is required.")

        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            if repo.get_registered_model_by_name(cleaned_name) is not None:
                raise ModelRegistryError(
                    f"A registered model named '{cleaned_name}' already exists."
                )
            reg = repo.create_registered_model(
                RegisteredModel(
                    name=cleaned_name,
                    description=description.strip()[:MAX_TEXT_LEN],
                    problem_type=problem_type,
                    target_column=target_column.strip(),
                )
            )
            reg_id = reg.id

        if initial_artifact_id:
            self.register_version(
                reg_id,
                artifact_id=initial_artifact_id,
                artifact_source=initial_artifact_source,
                description=version_description,
                intended_use=intended_use,
                user_limitations=user_limitations,
            )

        return self.get_registered_model(reg_id)

    def register_version(
        self,
        registered_model_id: str,
        *,
        artifact_id: str,
        artifact_source: str = "training",
        description: str = "",
        intended_use: str = "",
        user_limitations: str = "",
        environment_snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Register an existing trusted artifact as a new immutable ModelVersion (no binary copy)."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            reg = repo.get_registered_model(registered_model_id)
            if reg is None:
                raise LifecycleNotFoundError(f"Registered model '{registered_model_id}' not found.")
            if reg.is_archived:
                raise ModelRegistryError("Cannot add versions to an archived registered model.")

            prov = self._resolve_artifact_provenance(
                session, artifact_id=artifact_id, artifact_source=artifact_source
            )
            # Enforce task & target compatibility
            if prov["problem_type"] != reg.problem_type:
                raise ModelRegistryError(
                    f"Incompatible problem type: artifact is '{prov['problem_type']}', "
                    f"registered model expects '{reg.problem_type}'."
                )
            if prov["target_column"] and prov["target_column"] != reg.target_column:
                raise ModelRegistryError(
                    f"Incompatible target column: artifact predicts '{prov['target_column']}', "
                    f"registered model expects '{reg.target_column}'."
                )
            feat_fp = compute_input_schema_fingerprint(prov["input_features"])
            if reg.input_schema_fingerprint and prov["input_features"]:
                if reg.input_schema_fingerprint != feat_fp:
                    raise ModelRegistryError(
                        "Incompatible input feature schema: artifact input features do not match "
                        "existing versions in this registered model."
                    )
            elif not reg.input_schema_fingerprint and prov["input_features"]:
                reg.input_schema_fingerprint = feat_fp

            eval_ids = list(
                session.scalars(
                    select(ModelEvaluation.id).where(
                        ModelEvaluation.artifact_id == artifact_id,
                        ModelEvaluation.status == "completed",
                    )
                ).all()
            )
            xai_ids = list(
                session.scalars(
                    select(ExplainabilityRun.id).where(
                        ExplainabilityRun.artifact_id == artifact_id,
                        ExplainabilityRun.status == "completed",
                    )
                ).all()
            )
            ver_num = repo.next_model_version_number(registered_model_id)
            mv = repo.create_model_version(
                ModelVersion(
                    registered_model_id=registered_model_id,
                    version_number=ver_num,
                    artifact_id=prov["artifact_id"],
                    artifact_source=prov["artifact_source"],
                    artifact_checksum=prov["artifact_checksum"],
                    model_id=prov["model_id"],
                    model_display_name=prov["model_display_name"],
                    problem_type=prov["problem_type"],
                    target_column=prov["target_column"] or reg.target_column,
                    input_features_json=json.dumps(prov["input_features"]),
                    dataset_id=prov["dataset_id"],
                    dataset_version_id=prov["dataset_version_id"],
                    dataset_checksum=prov["dataset_checksum"],
                    experiment_id=prov["experiment_id"],
                    snapshot_id=prov["snapshot_id"],
                    split_id=prov["split_id"],
                    training_run_id=prov["training_run_id"],
                    optimization_run_id=prov["optimization_run_id"],
                    candidate_or_trial_id=prov["candidate_or_trial_id"],
                    environment_snapshot_id=environment_snapshot_id,
                    hyperparameters_json=json.dumps(prov["hyperparameters"], allow_nan=False),
                    evaluation_refs_json=json.dumps(eval_ids),
                    explainability_refs_json=json.dumps(xai_ids),
                    lifecycle_state=ModelLifecycleState.CANDIDATE.value,
                    intended_use=intended_use.strip()[:MAX_TEXT_LEN],
                    user_limitations=user_limitations.strip()[:MAX_TEXT_LEN],
                    description=description.strip()[:MAX_TEXT_LEN],
                )
            )
            repo.add_lifecycle_event(
                ModelLifecycleEvent(
                    registered_model_id=registered_model_id,
                    model_version_id=mv.id,
                    from_state=None,
                    to_state=ModelLifecycleState.CANDIDATE.value,
                    reason="Initial model version registration.",
                )
            )
            if prov["experiment_id"]:
                repo.add_activity_event(
                    experiment_id=prov["experiment_id"],
                    event_type="model_registered",
                    actor_type="user",
                    related_entity_type="model_version",
                    related_entity_id=mv.id,
                    summary=f"Registered '{reg.name}' v{ver_num} ({prov['model_display_name']}).",
                )
            reg.updated_at = utc_now()
            return self._version_to_dict(session, mv)

    def transition_version_lifecycle(
        self,
        version_id: str,
        *,
        target_state: str,
        reason: str = "",
        evidence_evaluation_id: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly transition a ModelVersion lifecycle state with evidence enforcement."""
        try:
            nxt = ModelLifecycleState(target_state)
        except ValueError as exc:
            raise ModelRegistryError(f"Unsupported lifecycle state '{target_state}'.") from exc

        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            mv = repo.get_model_version(version_id)
            if mv is None:
                raise LifecycleNotFoundError(f"Model version '{version_id}' not found.")
            reg = repo.get_registered_model(mv.registered_model_id)
            if reg is None:
                raise LifecycleNotFoundError("Parent registered model not found.")

            # Validated state requires genuine recorded completed evaluation evidence
            verified_eval_id = evidence_evaluation_id
            if nxt == ModelLifecycleState.VALIDATED:
                if verified_eval_id:
                    ev = session.get(ModelEvaluation, verified_eval_id)
                    if ev is None or ev.artifact_id != mv.artifact_id or ev.status != "completed":
                        raise ModelRegistryError(
                            "Validation requires a completed ModelEvaluation record matching this "
                            "model version's artifact."
                        )
                else:
                    ev = session.scalar(
                        select(ModelEvaluation)
                        .where(
                            ModelEvaluation.artifact_id == mv.artifact_id,
                            ModelEvaluation.status == "completed",
                        )
                        .limit(1)
                    )
                    if ev is None:
                        raise ModelRegistryError(
                            "Cannot mark model version as 'validated' without recorded completed "
                            "evaluation evidence."
                        )
                    verified_eval_id = ev.id

            prev_state = mv.lifecycle_state
            if nxt == ModelLifecycleState.PREFERRED:
                if reg.is_archived:
                    raise ModelRegistryError("Cannot set preferred version on an archived model.")
                # Demote any previous preferred version cleanly
                for sibling in repo.list_model_versions(reg.id):
                    if (
                        sibling.id != mv.id
                        and sibling.lifecycle_state == ModelLifecycleState.PREFERRED.value
                    ):
                        sibling.lifecycle_state = ModelLifecycleState.VALIDATED.value
                        sibling.updated_at = utc_now()
                        repo.add_lifecycle_event(
                            ModelLifecycleEvent(
                                registered_model_id=reg.id,
                                model_version_id=sibling.id,
                                from_state=ModelLifecycleState.PREFERRED.value,
                                to_state=ModelLifecycleState.VALIDATED.value,
                                reason=f"Replaced as preferred by v{mv.version_number}.",
                            )
                        )
                reg.preferred_version_id = mv.id
            elif (
                prev_state == ModelLifecycleState.PREFERRED.value
                and reg.preferred_version_id == mv.id
            ):
                reg.preferred_version_id = None

            mv.lifecycle_state = nxt.value
            mv.updated_at = utc_now()
            reg.updated_at = utc_now()
            repo.add_lifecycle_event(
                ModelLifecycleEvent(
                    registered_model_id=reg.id,
                    model_version_id=mv.id,
                    from_state=prev_state,
                    to_state=nxt.value,
                    reason=reason.strip()[:500] or f"Transitioned to {nxt.value}.",
                    evidence_evaluation_id=verified_eval_id,
                )
            )
            return self._version_to_dict(session, mv)

    def update_registered_model(
        self,
        registered_model_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        is_archived: bool | None = None,
        preferred_version_id: str | None = None,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            reg = repo.get_registered_model(registered_model_id)
            if reg is None:
                raise LifecycleNotFoundError(f"Registered model '{registered_model_id}' not found.")
            if name is not None:
                cleaned = " ".join(name.strip().split())
                if not cleaned or len(cleaned) > MAX_MODEL_NAME_LEN:
                    raise ModelRegistryError(
                        f"Model name must be 1..{MAX_MODEL_NAME_LEN} characters."
                    )
                other = repo.get_registered_model_by_name(cleaned)
                if other is not None and other.id != reg.id:
                    raise ModelRegistryError(f"Model name '{cleaned}' is already in use.")
                reg.name = cleaned
            if description is not None:
                reg.description = description.strip()[:MAX_TEXT_LEN]
            if is_archived is not None:
                reg.is_archived = bool(is_archived)
                reg.archived_at = utc_now() if reg.is_archived else None
            reg.updated_at = utc_now()
            result = self._model_to_dict(session, reg)

        if preferred_version_id is not None:
            self.transition_version_lifecycle(
                preferred_version_id,
                target_state=ModelLifecycleState.PREFERRED.value,
                reason="Selected as preferred model version.",
            )
            return self.get_registered_model(registered_model_id)
        return result

    def update_version_user_notes(
        self,
        version_id: str,
        *,
        intended_use: str | None = None,
        user_limitations: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Update mutable user-authored documentation fields ONLY (never provenance/checksums)."""
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            mv = repo.get_model_version(version_id)
            if mv is None:
                raise LifecycleNotFoundError(f"Model version '{version_id}' not found.")
            if intended_use is not None:
                mv.intended_use = intended_use.strip()[:MAX_TEXT_LEN]
            if user_limitations is not None:
                mv.user_limitations = user_limitations.strip()[:MAX_TEXT_LEN]
            if description is not None:
                mv.description = description.strip()[:MAX_TEXT_LEN]
            mv.updated_at = utc_now()
            return self._version_to_dict(session, mv)

    def verify_version_integrity(self, version_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            mv = SQLAlchemyLifecycleRepository(session).get_model_version(version_id)
            if mv is None:
                raise LifecycleNotFoundError(f"Model version '{version_id}' not found.")
            if mv.artifact_source == "training":
                art = session.get(TrainingArtifact, mv.artifact_id)
            else:
                art = session.get(OptimizationArtifact, mv.artifact_id)
            if art is None:
                return {
                    "version_id": mv.id,
                    "artifact_id": mv.artifact_id,
                    "verified": False,
                    "message": "Referenced artifact record is missing from database.",
                }
            ok, msg = _verify_file_sha256(self._storage, art.storage_key, mv.artifact_checksum)
            return {
                "version_id": mv.id,
                "artifact_id": mv.artifact_id,
                "artifact_checksum": mv.artifact_checksum,
                "verified": ok,
                "message": msg,
            }

    def list_registered_models(
        self,
        *,
        problem_type: str | None = None,
        include_archived: bool = False,
        search: str | None = None,
        tag: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            items, total = repo.list_registered_models(
                problem_type=problem_type,
                include_archived=include_archived,
                search=search,
                tag=tag,
                limit=limit,
                offset=offset,
            )
            return {
                "items": [self._model_to_dict(session, m) for m in items],
                "total": total,
                "limit": max(1, min(int(limit), 100)),
                "offset": max(0, int(offset)),
                "lifecycle_definitions": dict(MODEL_LIFECYCLE_DEFINITIONS),
            }

    def get_registered_model(self, registered_model_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            reg = repo.get_registered_model(registered_model_id)
            if reg is None:
                raise LifecycleNotFoundError(f"Registered model '{registered_model_id}' not found.")
            data = self._model_to_dict(session, reg)
            data["versions"] = [
                self._version_to_dict(session, v) for v in repo.list_model_versions(reg.id)
            ]
            return data

    def get_model_version(self, version_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            mv = repo.get_model_version(version_id)
            if mv is None:
                raise LifecycleNotFoundError(f"Model version '{version_id}' not found.")
            data = self._version_to_dict(session, mv)
            data["lifecycle_history"] = [
                {
                    "id": e.id,
                    "from_state": e.from_state,
                    "to_state": e.to_state,
                    "reason": e.reason,
                    "evidence_evaluation_id": e.evidence_evaluation_id,
                    "created_at": e.created_at.isoformat(),
                }
                for e in repo.list_lifecycle_events(mv.id)
            ]
            return data
