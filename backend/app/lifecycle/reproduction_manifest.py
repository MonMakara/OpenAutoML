"""Versioned, deterministic, portable reproduction manifests (Step 14 / AML-120)."""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.core.database import DatabaseManager
from app.lifecycle.environment import EnvironmentSnapshotService
from app.lifecycle.exceptions import LifecycleNotFoundError, ReproductionError
from app.models.dataset import utc_now
from app.models.experiment import DatasetSplit, Experiment
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun

MANIFEST_SCHEMA_VERSION = "1.0"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReproductionManifest(_StrictModel):
    """Portable declarative manifest capturing everything required to reproduce an ML run."""

    manifest_schema_version: str = Field(default=MANIFEST_SCHEMA_VERSION)
    generated_at: str
    reference_run_type: Literal["training", "optimization"]
    reference_run_id: str
    experiment_id: str
    experiment_name: str
    snapshot_id: str | None = None
    dataset_id: str
    dataset_version_id: str | None = None
    dataset_checksum: str
    problem_type: Literal["binary_classification", "multiclass_classification", "regression"]
    target_column: str
    selected_features: list[str] = Field(default_factory=list)
    preprocessing_config: dict[str, Any] | None = None
    split_id: str
    split_manifest_sha256: str | None = None
    split_config: dict[str, Any] = Field(default_factory=dict)
    cross_validation: dict[str, Any] = Field(default_factory=dict)
    imbalance_config: dict[str, Any] = Field(default_factory=dict)
    target_transform: dict[str, Any] | None = None
    metrics_config: dict[str, Any] = Field(default_factory=dict)
    random_state: int | None = None
    run_config: dict[str, Any] = Field(default_factory=dict)
    model_algorithm: str | None = None
    model_hyperparameters: dict[str, Any] = Field(default_factory=dict)
    environment_snapshot: dict[str, Any] | None = None
    expected_reference_results: dict[str, Any] = Field(default_factory=dict)
    artifact_references: list[dict[str, Any]] = Field(default_factory=list)
    manifest_sha256: str = ""


def compute_manifest_sha256(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over immutable manifest fields (excluding generated_at & manifest_sha256)."""
    immutable = {k: v for k, v in payload.items() if k not in {"manifest_sha256", "generated_at"}}
    canonical = json.dumps(immutable, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_manifest_integrity(payload: dict[str, Any]) -> tuple[bool, str]:
    """Validate manifest schema and verify deterministic SHA-256 integrity hash."""
    try:
        parsed = ReproductionManifest.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        return False, f"Invalid reproduction manifest schema: {exc}"
    if parsed.manifest_schema_version != MANIFEST_SCHEMA_VERSION:
        return (
            False,
            f"Unsupported manifest_schema_version '{parsed.manifest_schema_version}'.",
        )
    expected = compute_manifest_sha256(parsed.model_dump())
    if not parsed.manifest_sha256 or parsed.manifest_sha256 != expected:
        return False, "Reproduction manifest SHA-256 integrity mismatch."
    return True, "Reproduction manifest integrity verified."


class ReproductionManifestBuilder:
    """Builds validated, deterministic reproduction manifests from persisted runs."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager
        self._env_svc = EnvironmentSnapshotService(db_manager)

    def build_for_training_run(
        self, training_run_id: str, *, candidate_id: str | None = None
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            run = session.get(TrainingRun, training_run_id)
            if run is None:
                raise LifecycleNotFoundError(f"Training run '{training_run_id}' not found.")
            exp = session.get(Experiment, run.experiment_id)
            split = session.get(DatasetSplit, run.split_id)
            cands = list(
                session.scalars(
                    select(TrainingCandidate)
                    .where(TrainingCandidate.training_run_id == run.id)
                    .order_by(TrainingCandidate.execution_order.asc())
                ).all()
            )
            arts = list(
                session.scalars(
                    select(TrainingArtifact).where(TrainingArtifact.training_run_id == run.id)
                ).all()
            )

            snap_data = json.loads(run.snapshot_json) if run.snapshot_json else {}
            exp_cfg = snap_data.get("experiment_config") or (
                json.loads(exp.config_json) if exp and exp.config_json else {}
            )
            run_cfg = json.loads(run.run_config_json) if run.run_config_json else {}

            target_cand = None
            if candidate_id:
                matched = [c for c in cands if c.id == candidate_id]
                if not matched:
                    raise LifecycleNotFoundError(
                        f"Candidate '{candidate_id}' not found in training run '{training_run_id}'."
                    )
                target_cand = matched[0]
            elif cands:
                ranked = [c for c in cands if c.rank == 1]
                target_cand = ranked[0] if ranked else cands[0]

            expected_candidates = [
                {
                    "candidate_id": c.id,
                    "model_id": c.model_id,
                    "status": c.status,
                    "primary_metric_name": c.primary_metric_name,
                    "primary_metric_value": c.primary_metric_value,
                    "primary_metric_std": c.primary_metric_std,
                    "rank": c.rank,
                    "fold_results": json.loads(c.fold_results_json) if c.fold_results_json else [],
                }
                for c in cands
            ]
            art_refs = [
                {
                    "artifact_id": a.id,
                    "artifact_source": "training",
                    "model_id": a.model_id,
                    "sha256_checksum": a.sha256_checksum,
                    "refit_row_count": a.refit_row_count,
                }
                for a in arts
            ]
            env_snap = self._env_svc.get_latest_for_entity("training", run.id)

            raw = {
                "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
                "generated_at": utc_now().isoformat(),
                "reference_run_type": "training",
                "reference_run_id": run.id,
                "experiment_id": run.experiment_id,
                "experiment_name": exp.name if exp else run.name,
                "snapshot_id": run.snapshot_id,
                "dataset_id": run.dataset_id,
                "dataset_version_id": exp.dataset_version_id if exp else None,
                "dataset_checksum": run.dataset_checksum,
                "problem_type": run.problem_type,
                "target_column": exp.target_column
                if exp
                else str(exp_cfg.get("target_column", "")),
                "selected_features": list(exp_cfg.get("selected_features") or []),
                "preprocessing_config": snap_data.get("preprocessing_config"),
                "split_id": run.split_id,
                "split_manifest_sha256": split.manifest_sha256 if split else None,
                "split_config": exp_cfg.get("split") or {},
                "cross_validation": exp_cfg.get("cross_validation") or {},
                "imbalance_config": exp_cfg.get("imbalance") or {},
                "target_transform": run_cfg.get("target_transform"),
                "metrics_config": exp_cfg.get("metrics") or {"primary_metric": run.primary_metric},
                "random_state": (
                    split.random_state
                    if split is not None
                    else (exp_cfg.get("split") or {}).get("random_state")
                ),
                "run_config": run_cfg,
                "model_algorithm": target_cand.model_id if target_cand else None,
                "model_hyperparameters": (
                    json.loads(
                        target_cand.effective_hyperparameters_json
                        or target_cand.hyperparameters_json
                    )
                    if target_cand
                    else {}
                ),
                "environment_snapshot": env_snap,
                "expected_reference_results": {
                    "primary_metric": run.primary_metric,
                    "status": run.status,
                    "candidates": expected_candidates,
                },
                "artifact_references": art_refs,
                "manifest_sha256": "",
            }
            raw["manifest_sha256"] = compute_manifest_sha256(raw)
            return ReproductionManifest.model_validate(raw).model_dump()

    def build_for_optimization_run(
        self, optimization_run_id: str, *, trial_id: str | None = None
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            run = session.get(OptimizationRun, optimization_run_id)
            if run is None:
                raise LifecycleNotFoundError(f"Optimization run '{optimization_run_id}' not found.")
            exp = session.get(Experiment, run.experiment_id)
            split = session.get(DatasetSplit, run.split_id)
            trials = list(
                session.scalars(
                    select(OptimizationTrial)
                    .where(OptimizationTrial.optimization_run_id == run.id)
                    .order_by(OptimizationTrial.trial_number.asc())
                ).all()
            )
            arts = list(
                session.scalars(
                    select(OptimizationArtifact).where(
                        OptimizationArtifact.optimization_run_id == run.id
                    )
                ).all()
            )

            snap_data = json.loads(run.snapshot_json) if run.snapshot_json else {}
            exp_cfg = snap_data.get("experiment_config") or (
                json.loads(exp.config_json) if exp and exp.config_json else {}
            )
            run_cfg = json.loads(run.run_config_json) if run.run_config_json else {}

            target_trial = None
            if trial_id:
                matched = [t for t in trials if t.id == trial_id]
                if not matched:
                    raise LifecycleNotFoundError(
                        f"Trial '{trial_id}' not found in optimization run '{optimization_run_id}'."
                    )
                target_trial = matched[0]
            elif run.best_trial_id:
                matched = [t for t in trials if t.id == run.best_trial_id]
                target_trial = matched[0] if matched else None
            elif trials:
                target_trial = trials[0]

            env_snap = self._env_svc.get_latest_for_entity("optimization", run.id)
            raw = {
                "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
                "generated_at": utc_now().isoformat(),
                "reference_run_type": "optimization",
                "reference_run_id": run.id,
                "experiment_id": run.experiment_id,
                "experiment_name": exp.name if exp else run.name,
                "snapshot_id": run.snapshot_id,
                "dataset_id": run.dataset_id,
                "dataset_version_id": exp.dataset_version_id if exp else None,
                "dataset_checksum": run.dataset_checksum,
                "problem_type": run.problem_type,
                "target_column": exp.target_column
                if exp
                else str(exp_cfg.get("target_column", "")),
                "selected_features": list(exp_cfg.get("selected_features") or []),
                "preprocessing_config": snap_data.get("preprocessing_config"),
                "split_id": run.split_id,
                "split_manifest_sha256": split.manifest_sha256 if split else None,
                "split_config": exp_cfg.get("split") or {},
                "cross_validation": exp_cfg.get("cross_validation") or {},
                "imbalance_config": exp_cfg.get("imbalance") or {},
                "target_transform": run_cfg.get("target_transform"),
                "metrics_config": exp_cfg.get("metrics") or {"primary_metric": run.primary_metric},
                "random_state": (
                    split.random_state
                    if split is not None
                    else (exp_cfg.get("split") or {}).get("random_state")
                ),
                "run_config": run_cfg,
                "model_algorithm": target_trial.model_id if target_trial else None,
                "model_hyperparameters": (
                    json.loads(
                        target_trial.effective_hyperparameters_json
                        or target_trial.hyperparameters_json
                    )
                    if target_trial
                    else {}
                ),
                "environment_snapshot": env_snap,
                "expected_reference_results": {
                    "primary_metric": run.primary_metric,
                    "direction": run.direction,
                    "method": run.method,
                    "status": run.status,
                    "best_score": run.best_score,
                    "completed_trials": run.completed_trials,
                },
                "artifact_references": [
                    {
                        "artifact_id": a.id,
                        "artifact_source": "optimization",
                        "model_id": a.model_id,
                        "sha256_checksum": a.sha256_checksum,
                    }
                    for a in arts
                ],
                "manifest_sha256": "",
            }
            raw["manifest_sha256"] = compute_manifest_sha256(raw)
            return ReproductionManifest.model_validate(raw).model_dump()

    def build_manifest(
        self,
        *,
        reference_run_type: str,
        reference_run_id: str,
        candidate_or_trial_id: str | None = None,
    ) -> dict[str, Any]:
        if reference_run_type == "training":
            return self.build_for_training_run(reference_run_id, candidate_id=candidate_or_trial_id)
        if reference_run_type == "optimization":
            return self.build_for_optimization_run(reference_run_id, trial_id=candidate_or_trial_id)
        raise ReproductionError(
            f"Unsupported reference_run_type '{reference_run_type}'. Use 'training' or 'optimization'."
        )
