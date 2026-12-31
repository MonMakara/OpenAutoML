"""Controlled experiment reproduction engine routed through M11 UnifiedJobRuntime (Step 15 / AML-120)."""

import hashlib
import json
from typing import Any

from sqlalchemy import select

from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.lifecycle.environment import (
    EnvironmentSnapshotService,
    collect_runtime_environment,
    compare_environment_payloads,
)
from app.lifecycle.exceptions import LifecycleNotFoundError, ReproductionError
from app.lifecycle.reproduction_manifest import ReproductionManifestBuilder
from app.lifecycle.reproduction_verification import ReproductionVerificationService
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
import app.ml_engine.training.regression.models  # noqa: F401 — registers regression algorithms
from app.models.dataset import Dataset
from app.models.experiment import DatasetSplit
from app.models.lifecycle import DatasetVersion, ReproductionRun
from app.models.training import TrainingCandidate
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository
from app.repositories.optimization_repository import (
    OptimizationRunCreateParams,
    SQLAlchemyOptimizationRepository,
)
from app.repositories.training_repository import (
    SQLAlchemyTrainingRepository,
    TrainingCandidateCreateParams,
    TrainingRunCreateParams,
)

VALID_REPRODUCTION_MODES: frozenset[str] = frozenset(
    {
        "reproduce_configuration",
        "reproduce_split",
        "reproduce_selected_model",
        "reproduce_optimization_search",
    }
)


def _file_sha256(storage: StorageService, category: str, storage_key: str) -> str | None:
    try:
        if not storage.exists(category, storage_key):
            return None
        hasher = hashlib.sha256()
        with storage.open_file(category, storage_key) as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except StorageError:
        return None


class ExperimentReproductionService:
    """Preflights, executes, tracks, and verifies controlled experiment reruns via M11 workers."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        training_executor: Any = None,
        optimization_executor: Any = None,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._training_executor = training_executor
        self._optimization_executor = optimization_executor
        self._manifest_builder = ReproductionManifestBuilder(db_manager)
        self._env_svc = EnvironmentSnapshotService(db_manager)
        self._verifier = ReproductionVerificationService(db_manager)

    def preflight_check(
        self,
        *,
        reference_run_type: str,
        reference_run_id: str,
        mode: str = "reproduce_configuration",
        candidate_or_trial_id: str | None = None,
    ) -> dict[str, Any]:
        """Run all 8 pre-reproduction integrity & compatibility checks before queuing work."""
        if mode not in VALID_REPRODUCTION_MODES:
            raise ReproductionError(f"Unsupported reproduction mode '{mode}'.")
        manifest = self._manifest_builder.build_manifest(
            reference_run_type=reference_run_type,
            reference_run_id=reference_run_id,
            candidate_or_trial_id=candidate_or_trial_id,
        )

        blocking: list[str] = []
        warnings: list[str] = []
        checks: dict[str, Any] = {}

        with self._db.session_scope() as session:
            # 1 & 2. Dataset availability & SHA-256 checksum
            ds = session.get(Dataset, manifest["dataset_id"])
            ds_ver = (
                session.get(DatasetVersion, manifest["dataset_version_id"])
                if manifest.get("dataset_version_id")
                else None
            )
            storage_key = (
                ds_ver.storage_key if ds_ver is not None else (ds.storage_key if ds else None)
            )
            actual_ds_sha = (
                _file_sha256(self._storage, "datasets", storage_key) if storage_key else None
            )
            if actual_ds_sha is None:
                blocking.append("Source dataset file is missing or deleted.")
                checks["dataset"] = {"ok": False, "reason": "missing_dataset_file"}
            elif actual_ds_sha != manifest["dataset_checksum"]:
                blocking.append(
                    "Source dataset SHA-256 checksum does not match the reference run checksum."
                )
                checks["dataset"] = {"ok": False, "reason": "dataset_checksum_mismatch"}
            else:
                checks["dataset"] = {"ok": True, "checksum": actual_ds_sha}

            # 3 & 4. Split manifest availability & integrity
            split = session.get(DatasetSplit, manifest["split_id"])
            if split is None:
                blocking.append("Referenced dataset split manifest record no longer exists.")
                checks["split_manifest"] = {"ok": False, "reason": "split_record_missing"}
            else:
                actual_split_sha = _file_sha256(
                    self._storage, "reports", split.manifest_storage_key
                )
                if actual_split_sha is None or actual_split_sha != split.manifest_sha256:
                    blocking.append("Stored dataset split manifest file is missing or tampered.")
                    checks["split_manifest"] = {"ok": False, "reason": "split_manifest_corrupted"}
                else:
                    checks["split_manifest"] = {"ok": True, "split_id": split.id}

            # 5 & 7. Model algorithm & optional dependency availability (never auto-install!)
            algos_to_check: list[str] = []
            if manifest.get("model_algorithm"):
                algos_to_check.append(str(manifest["model_algorithm"]))
            if reference_run_type == "training":
                cands = list(
                    session.scalars(
                        select(TrainingCandidate.model_id).where(
                            TrainingCandidate.training_run_id == reference_run_id
                        )
                    ).all()
                )
                algos_to_check.extend(cands)
            missing_algos: list[str] = []
            for mid in sorted(set(algos_to_check)):
                spec = DEFAULT_MODEL_REGISTRY.get(mid)
                if spec is None or not spec.is_available:
                    missing_algos.append(mid)
            if missing_algos:
                blocking.append(
                    f"Required model algorithm(s) unavailable in local environment: {', '.join(missing_algos)}."
                )
                checks["algorithms"] = {"ok": False, "missing": missing_algos}
            else:
                checks["algorithms"] = {"ok": True, "checked": sorted(set(algos_to_check))}

            # 6. Environment snapshot comparison
            cur_env = collect_runtime_environment(random_state=manifest.get("random_state"))
            env_cmp = compare_environment_payloads(manifest.get("environment_snapshot"), cur_env)
            checks["environment"] = env_cmp
            if env_cmp.get("missing_packages"):
                warnings.append(
                    f"Optional package(s) missing compared to reference environment: "
                    f"{', '.join(env_cmp['missing_packages'])}."
                )
            elif env_cmp.get("comparable") and not env_cmp.get("identical"):
                warnings.append("Execution environment differs from reference snapshot.")

            # Optimization adaptive sampler disclosure
            if reference_run_type == "optimization":
                run_cfg = manifest.get("run_config") or {}
                if (
                    run_cfg.get("method") == "optuna_tpe"
                    and cur_env["packages"].get("optuna") is None
                ):
                    blocking.append(
                        "Optional dependency 'optuna' is not installed for optuna_tpe reproduction."
                    )
                elif run_cfg.get("method") == "optuna_tpe":
                    warnings.append(
                        "Adaptive Optuna TPE search may explore slightly different trial trajectories across runs."
                    )

        return {
            "ready": len(blocking) == 0,
            "mode": mode,
            "reference_run_type": reference_run_type,
            "reference_run_id": reference_run_id,
            "blocking_issues": blocking,
            "warnings": warnings,
            "checks": checks,
            "held_out_policy": (
                "Controlled reproduction NEVER automatically triggers held-out test evaluation."
            ),
            "manifest": manifest,
        }

    def start_reproduction(
        self,
        *,
        reference_run_type: str,
        reference_run_id: str,
        mode: str = "reproduce_configuration",
        candidate_or_trial_id: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Create a new ReproductionRun and dispatch via M11 UnifiedJobRuntime without touching reference."""
        pre = self.preflight_check(
            reference_run_type=reference_run_type,
            reference_run_id=reference_run_id,
            mode=mode,
            candidate_or_trial_id=candidate_or_trial_id,
        )
        manifest = pre["manifest"]

        if not pre["ready"]:
            v_status = (
                "missing_source_data"
                if not pre["checks"]["dataset"]["ok"] or not pre["checks"]["split_manifest"]["ok"]
                else "incompatible_dependencies"
            )
            with self._db.session_scope() as session:
                repo = SQLAlchemyLifecycleRepository(session)
                rec = repo.create_reproduction(
                    ReproductionRun(
                        reference_run_type=reference_run_type,
                        reference_run_id=reference_run_id,
                        reference_experiment_id=manifest["experiment_id"],
                        mode=mode,
                        status="blocked",
                        verification_status=v_status,
                        manifest_sha256=manifest["manifest_sha256"],
                        manifest_json=json.dumps(manifest, allow_nan=False),
                        preflight_json=json.dumps(
                            {k: v for k, v in pre.items() if k != "manifest"}, allow_nan=False
                        ),
                        error_message="; ".join(pre["blocking_issues"]),
                    )
                )
                return self._repro_to_dict(rec)

        reproduced_run_id: str
        bg_job_id: str | None = None

        if reference_run_type == "training":
            if self._training_executor is None:
                raise ReproductionError("Training job executor is unavailable for reproduction.")
            with self._db.session_scope() as session:
                t_repo = SQLAlchemyTrainingRepository(session)
                ref = t_repo.get_run(reference_run_id)
                if ref is None:
                    raise LifecycleNotFoundError(f"Training run '{reference_run_id}' not found.")
                ref_cands = t_repo.list_candidates(reference_run_id)
                if mode == "reproduce_selected_model" and candidate_or_trial_id:
                    ref_cands = [c for c in ref_cands if c.id == candidate_or_trial_id]
                    if not ref_cands:
                        raise LifecycleNotFoundError(
                            f"Candidate '{candidate_or_trial_id}' not found."
                        )
                new_run = t_repo.create_run(
                    TrainingRunCreateParams(
                        experiment_id=ref.experiment_id,
                        snapshot_id=ref.snapshot_id,
                        dataset_id=ref.dataset_id,
                        dataset_checksum=ref.dataset_checksum,
                        split_id=ref.split_id,
                        name=(name or f"Reproduction of {ref.name}")[:120],
                        problem_type=ref.problem_type,
                        profile=ref.profile,
                        primary_metric=ref.primary_metric,
                        total_candidates=len(ref_cands),
                        total_folds=ref.total_folds,
                        run_config_json=ref.run_config_json,
                        snapshot_json=ref.snapshot_json,
                    )
                )
                for idx, cand in enumerate(ref_cands):
                    t_repo.create_candidate(
                        TrainingCandidateCreateParams(
                            training_run_id=new_run.id,
                            execution_order=idx,
                            model_id=cand.model_id,
                            display_name=cand.display_name,
                            label=cand.label,
                            is_baseline=cand.is_baseline,
                            primary_metric_name=cand.primary_metric_name,
                            hyperparameters_json=cand.hyperparameters_json,
                        )
                    )
                reproduced_run_id = new_run.id

            self._training_executor.submit_run(reproduced_run_id)
            bg_job_id = self._training_executor.get_job_id_for_run(reproduced_run_id)
        else:
            if self._optimization_executor is None:
                raise ReproductionError(
                    "Optimization job executor is unavailable for reproduction."
                )
            with self._db.session_scope() as session:
                o_repo = SQLAlchemyOptimizationRepository(session)
                ref_opt = o_repo.get_run(reference_run_id)
                if ref_opt is None:
                    raise LifecycleNotFoundError(
                        f"Optimization run '{reference_run_id}' not found."
                    )
                new_opt = o_repo.create_run(
                    OptimizationRunCreateParams(
                        experiment_id=ref_opt.experiment_id,
                        snapshot_id=ref_opt.snapshot_id,
                        dataset_id=ref_opt.dataset_id,
                        dataset_checksum=ref_opt.dataset_checksum,
                        split_id=ref_opt.split_id,
                        name=(name or f"Reproduction of {ref_opt.name}")[:120],
                        problem_type=ref_opt.problem_type,
                        profile=ref_opt.profile,
                        method=ref_opt.method,
                        primary_metric=ref_opt.primary_metric,
                        direction=ref_opt.direction,
                        max_trials=ref_opt.max_trials,
                        total_folds=ref_opt.total_folds,
                        run_config_json=ref_opt.run_config_json,
                        snapshot_json=ref_opt.snapshot_json,
                    )
                )
                reproduced_run_id = new_opt.id

            self._optimization_executor.submit_run(reproduced_run_id)
            bg_job_id = self._optimization_executor.get_job_id_for_run(reproduced_run_id)

        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            rec = repo.create_reproduction(
                ReproductionRun(
                    reference_run_type=reference_run_type,
                    reference_run_id=reference_run_id,
                    reference_experiment_id=manifest["experiment_id"],
                    mode=mode,
                    reproduced_run_id=reproduced_run_id,
                    background_job_id=bg_job_id,
                    status="running",
                    verification_status="pending",
                    manifest_sha256=manifest["manifest_sha256"],
                    manifest_json=json.dumps(manifest, allow_nan=False),
                    preflight_json=json.dumps(
                        {k: v for k, v in pre.items() if k != "manifest"}, allow_nan=False
                    ),
                )
            )
            repro_id = rec.id
            repo.add_activity_event(
                experiment_id=manifest["experiment_id"],
                event_type="reproduction_requested",
                actor_type="user",
                related_entity_type="reproduction_run",
                related_entity_id=repro_id,
                summary=f"Started controlled reproduction ({mode}) of {reference_run_type} run.",
            )

        env_snap = self._env_svc.capture_and_persist(
            entity_type="reproduction",
            entity_id=repro_id,
            random_state=manifest.get("random_state"),
        )
        with self._db.session_scope() as session:
            rec = SQLAlchemyLifecycleRepository(session).get_reproduction(repro_id)
            if rec is None:
                raise LifecycleNotFoundError(f"Reproduction run '{repro_id}' not found.")
            rec.environment_snapshot_id = env_snap["id"]
            return self._repro_to_dict(rec)

    @staticmethod
    def _repro_to_dict(rec: ReproductionRun) -> dict[str, Any]:
        return {
            "id": rec.id,
            "reference_run_type": rec.reference_run_type,
            "reference_run_id": rec.reference_run_id,
            "reference_experiment_id": rec.reference_experiment_id,
            "mode": rec.mode,
            "reproduced_run_id": rec.reproduced_run_id,
            "background_job_id": rec.background_job_id,
            "status": rec.status,
            "verification_status": rec.verification_status,
            "manifest_sha256": rec.manifest_sha256,
            "manifest": json.loads(rec.manifest_json) if rec.manifest_json else {},
            "preflight": json.loads(rec.preflight_json) if rec.preflight_json else {},
            "comparison": json.loads(rec.comparison_json) if rec.comparison_json else None,
            "environment_snapshot_id": rec.environment_snapshot_id,
            "error_message": rec.error_message,
            "created_at": rec.created_at.isoformat(),
            "completed_at": rec.completed_at.isoformat() if rec.completed_at else None,
        }

    def get_reproduction(self, reproduction_id: str, *, auto_verify: bool = True) -> dict[str, Any]:
        if auto_verify:
            with self._db.session_scope() as session:
                rec = SQLAlchemyLifecycleRepository(session).get_reproduction(reproduction_id)
                if rec is None:
                    raise LifecycleNotFoundError(f"Reproduction run '{reproduction_id}' not found.")
                should_verify = rec.status == "running" and rec.reproduced_run_id is not None
            if should_verify:
                self._verifier.verify_reproduction(reproduction_id)

        with self._db.session_scope() as session:
            rec = SQLAlchemyLifecycleRepository(session).get_reproduction(reproduction_id)
            if rec is None:
                raise LifecycleNotFoundError(f"Reproduction run '{reproduction_id}' not found.")
            return self._repro_to_dict(rec)

    def list_reproductions(
        self,
        *,
        experiment_id: str | None = None,
        reference_run_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            items, total = SQLAlchemyLifecycleRepository(session).list_reproductions(
                experiment_id=experiment_id,
                reference_run_id=reference_run_id,
                limit=limit,
                offset=offset,
            )
            return {
                "items": [self._repro_to_dict(r) for r in items],
                "total": total,
                "limit": max(1, min(int(limit), 100)),
                "offset": max(0, int(offset)),
            }
