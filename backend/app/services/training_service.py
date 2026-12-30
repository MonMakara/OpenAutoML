"""Application service orchestrating supervised training runs, status, results, and refit."""

import json
from typing import Any
from uuid import UUID

from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentSnapshotPayload
from app.ml_engine.experiments.experiment_validation import validate_experiment_readiness
from app.ml_engine.training.classification.baseline import (
    BASELINE_EXPLANATION,
    BASELINE_STRATEGIES_CATALOG,
)
from app.ml_engine.training.classification.models import DEFAULT_MODEL_REGISTRY
from app.ml_engine.training.common import (
    TERMINAL_RUN_STATUSES,
    CandidateStatus,
    TrainingRunStatus,
    is_regression_problem,
)
from app.ml_engine.training.comparison import refit_selected_candidate
from app.ml_engine.training.configuration import (
    CandidateModelConfig,
    TrainingRunConfig,
    resolve_training_candidates,
    validate_candidate_config,
)
from app.ml_engine.training.exceptions import TrainingError
from app.ml_engine.training.regression.baseline import (
    REGRESSION_BASELINE_EXPLANATION,
    REGRESSION_BASELINE_STRATEGIES_CATALOG,
)
from app.ml_engine.training.regression.target_transforms import TARGET_TRANSFORMS_CATALOG
from app.ml_engine.training.runner import (
    REGRESSION_TRAINING_PROFILES_CATALOG,
    TRAINING_PROFILES_CATALOG,
)
from app.models.dataset import utc_now
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.experiment_repository import SQLAlchemyExperimentRepository
from app.repositories.training_repository import (
    DEFAULT_RUN_LIST_LIMIT,
    SQLAlchemyTrainingRepository,
    TrainingArtifactCreateParams,
    TrainingCandidateCreateParams,
    TrainingRunCreateParams,
)
from app.schemas.common import PaginationMeta
from app.schemas.training import (
    TrainingArtifactResponse,
    TrainingCancelResponse,
    TrainingCandidateDetailResponse,
    TrainingCandidateSummaryResponse,
    TrainingRefitRequest,
    TrainingRunDetailResponse,
    TrainingRunListResponse,
    TrainingRunResultsResponse,
    TrainingRunStatusResponse,
    TrainingRunSubmitRequest,
    TrainingRunSummaryResponse,
)
from app.services.dataset_access import DatasetAccessService, validate_dataset_id
from app.services.exceptions import DatasetValidationError, ServiceError
from app.services.experiment_service import ExperimentService
from app.services.split_manifest_store import SplitManifestStore
from app.services.training_artifact_store import ClassificationArtifactStore
from app.services.training_executor import TrainingJobManager


class TrainingRunNotFoundError(ServiceError):
    def __init__(self, message: str = "Training run not found.") -> None:
        super().__init__(message, code="TRAINING_RUN_NOT_FOUND", status_code=404)


class TrainingCandidateNotFoundError(ServiceError):
    def __init__(self, message: str = "Training candidate not found.") -> None:
        super().__init__(message, code="TRAINING_CANDIDATE_NOT_FOUND", status_code=404)


def _validate_uuid(value: str, label: str) -> str:
    try:
        return str(UUID(str(value).strip()))
    except (ValueError, AttributeError) as exc:
        raise DatasetValidationError(f"Invalid {label} identifier format.") from exc


def _parse_json_safe(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _to_candidate_summary(rec: TrainingCandidate) -> TrainingCandidateSummaryResponse:
    metrics_blob = _parse_json_safe(rec.metrics_json, {})
    return TrainingCandidateSummaryResponse(
        id=rec.id,
        training_run_id=rec.training_run_id,
        execution_order=rec.execution_order,
        model_id=rec.model_id,
        display_name=rec.display_name,
        label=rec.label,
        is_baseline=rec.is_baseline,
        status=rec.status,
        evaluation_source=rec.evaluation_source,
        primary_metric_name=rec.primary_metric_name,
        primary_metric_value=rec.primary_metric_value,
        primary_metric_std=rec.primary_metric_std,
        rank=rec.rank,
        eligible_for_ranking=rec.eligible_for_ranking,
        ineligibility_reason=rec.ineligibility_reason,
        total_folds=rec.total_folds,
        successful_folds=rec.successful_folds,
        failed_folds=rec.failed_folds,
        fit_duration_seconds=rec.fit_duration_seconds,
        validation_duration_seconds=rec.validation_duration_seconds,
        total_duration_seconds=rec.total_duration_seconds,
        warnings=_parse_json_safe(rec.warnings_json, []),
        error_code=rec.error_code,
        error_message=rec.error_message,
        aggregated_metrics=metrics_blob.get("aggregated") or {},
    )


def _to_candidate_detail(rec: TrainingCandidate) -> TrainingCandidateDetailResponse:
    summary = _to_candidate_summary(rec)
    metrics_blob = _parse_json_safe(rec.metrics_json, {})
    return TrainingCandidateDetailResponse(
        **summary.model_dump(),
        hyperparameters=_parse_json_safe(rec.hyperparameters_json, {}),
        effective_hyperparameters=_parse_json_safe(rec.effective_hyperparameters_json, {}),
        applied_adjustments=_parse_json_safe(rec.applied_adjustments_json, []),
        validation_metrics=metrics_blob.get("validation"),
        label_mapping=metrics_blob.get("label_mapping"),
        target_metadata=metrics_blob.get("target_metadata"),
        target_transform_method=metrics_blob.get("target_transform_method"),
        diagnostics=metrics_blob.get("diagnostics"),
        fold_results=_parse_json_safe(rec.fold_results_json, []),
    )


def _to_artifact_response(rec: TrainingArtifact) -> TrainingArtifactResponse:
    return TrainingArtifactResponse(
        id=rec.id,
        training_run_id=rec.training_run_id,
        candidate_id=rec.candidate_id,
        experiment_id=rec.experiment_id,
        dataset_id=rec.dataset_id,
        dataset_checksum=rec.dataset_checksum,
        split_id=rec.split_id,
        model_id=rec.model_id,
        sha256_checksum=rec.sha256_checksum,
        size_bytes=rec.size_bytes,
        refit_partitions_used=_parse_json_safe(rec.refit_partitions_json, []),
        refit_row_count=rec.refit_row_count,
        held_out_test_row_count=rec.held_out_test_row_count,
        metadata=_parse_json_safe(rec.metadata_json, {}),
        created_at=rec.created_at.isoformat(),
    )


def _to_run_summary(
    rec: TrainingRun,
    *,
    experiment_name: str | None,
    dataset_display_name: str | None,
    top_score: float | None = None,
) -> TrainingRunSummaryResponse:
    comp = _parse_json_safe(rec.comparison_json, None)
    return TrainingRunSummaryResponse(
        id=rec.id,
        experiment_id=rec.experiment_id,
        experiment_name=experiment_name,
        snapshot_id=rec.snapshot_id,
        dataset_id=rec.dataset_id,
        dataset_display_name=dataset_display_name,
        dataset_checksum=rec.dataset_checksum,
        split_id=rec.split_id,
        name=rec.name,
        problem_type=rec.problem_type,
        profile=rec.profile,
        primary_metric=rec.primary_metric,
        evaluation_source=rec.evaluation_source,
        status=rec.status,
        current_stage=rec.current_stage,
        total_candidates=rec.total_candidates,
        completed_candidates=rec.completed_candidates,
        failed_candidates=rec.failed_candidates,
        selected_candidate_id=rec.selected_candidate_id,
        top_eligible_model_id=comp.get("top_eligible_model_id") if isinstance(comp, dict) else None,
        top_eligible_label=comp.get("top_eligible_label") if isinstance(comp, dict) else None,
        top_eligible_score=top_score,
        duration_seconds=rec.duration_seconds,
        started_at=rec.started_at.isoformat() if rec.started_at else None,
        completed_at=rec.completed_at.isoformat() if rec.completed_at else None,
        created_at=rec.created_at.isoformat(),
        updated_at=rec.updated_at.isoformat(),
    )


class ClassificationTrainingService:
    """Orchestrates validated classification training submission, monitoring, results, and refit."""

    def __init__(
        self,
        *,
        access_service: DatasetAccessService,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        job_manager: TrainingJobManager,
    ) -> None:
        self._access = access_service
        self._db = db_manager
        self._storage = storage_service
        self._jobs = job_manager
        self._exp_service = ExperimentService(
            access_service=access_service,
            db_manager=db_manager,
            storage_service=storage_service,
        )
        self._split_store = SplitManifestStore(storage_service)
        self._artifact_store = ClassificationArtifactStore(storage_service)

    def get_classification_models_catalog(self) -> dict[str, Any]:
        models = [
            spec.to_dict()
            for spec in DEFAULT_MODEL_REGISTRY.list_models(task_family="classification")
        ]
        profiles = []
        for prof in TRAINING_PROFILES_CATALOG:
            pid = prof["id"]
            model_ids = (
                DEFAULT_MODEL_REGISTRY.list_profile_model_ids(
                    pid, task_family="classification", available_only=True, include_baseline=False
                )
                if pid != "custom"
                else []
            )
            profiles.append({**prof, "model_ids": model_ids})
        return {
            "models": models,
            "profiles": profiles,
            "baseline_strategies": list(BASELINE_STRATEGIES_CATALOG),
            "baseline_explanation": BASELINE_EXPLANATION,
        }

    def get_regression_models_catalog(self) -> dict[str, Any]:
        models = [
            spec.to_dict() for spec in DEFAULT_MODEL_REGISTRY.list_models(task_family="regression")
        ]
        profiles = []
        for prof in REGRESSION_TRAINING_PROFILES_CATALOG:
            pid = prof["id"]
            model_ids = (
                DEFAULT_MODEL_REGISTRY.list_profile_model_ids(
                    pid, task_family="regression", available_only=True, include_baseline=False
                )
                if pid != "custom"
                else []
            )
            profiles.append({**prof, "model_ids": model_ids})
        return {
            "models": models,
            "profiles": profiles,
            "baseline_strategies": list(REGRESSION_BASELINE_STRATEGIES_CATALOG),
            "baseline_explanation": REGRESSION_BASELINE_EXPLANATION,
            "target_transforms": list(TARGET_TRANSFORMS_CATALOG),
        }

    def submit_training_run(self, request: TrainingRunSubmitRequest) -> TrainingRunDetailResponse:
        exp_id = _validate_uuid(request.experiment_id, "experiment")
        exp_resp = self._exp_service.get_experiment(exp_id)

        if exp_resp.problem_type not in (
            ProblemType.BINARY_CLASSIFICATION.value,
            ProblemType.MULTICLASS_CLASSIFICATION.value,
            ProblemType.REGRESSION.value,
        ):
            raise DatasetValidationError(
                f"Unsupported experiment problem type '{exp_resp.problem_type}' for supervised training."
            )

        is_reg = is_regression_problem(exp_resp.problem_type)
        if is_reg:
            if exp_resp.config.imbalance.strategy != "none":
                raise DatasetValidationError(
                    f"Class imbalance strategy '{exp_resp.config.imbalance.strategy}' is not "
                    "valid for regression experiments; set imbalance strategy to 'none'."
                )
            if (
                exp_resp.config.cross_validation.enabled
                and exp_resp.config.cross_validation.strategy
                in ("stratified_kfold", "repeated_stratified_kfold", "stratified_group_kfold")
            ):
                raise DatasetValidationError(
                    f"Stratified CV strategy '{exp_resp.config.cross_validation.strategy}' is not "
                    "supported for regression experiments."
                )
        elif request.config.target_transform.method != "none":
            raise DatasetValidationError(
                "Target transformations are only supported for regression experiments."
            )

        ds_rec, df = self._access.load_ready_dataframe(exp_resp.dataset_id)

        # Verify experiment readiness strictly before launching background training.
        readiness = validate_experiment_readiness(
            df,
            exp_resp.config,
            dataset_checksum=ds_rec.sha256_checksum,
            preprocessing_config=exp_resp.config.preprocessing_config_snapshot,
        )
        if not readiness["ready_for_training"]:
            first_err = (
                readiness["errors"][0]["message"]
                if readiness["errors"]
                else "Experiment is not ready."
            )
            raise DatasetValidationError(f"Experiment failed training-readiness check: {first_err}")

        # Ensure a reproducible split manifest exists and matches the current dataset checksum.
        if exp_resp.latest_split_id:
            try:
                split_resp = self._exp_service.get_latest_split(exp_id)
            except ServiceError:
                split_resp = self._exp_service.generate_split(exp_id)
        else:
            split_resp = self._exp_service.generate_split(exp_id)

        if not exp_resp.config.cross_validation.enabled and split_resp.validation_count == 0:
            raise DatasetValidationError(
                "Cross-validation is disabled and the split has no validation partition. "
                "Enable CV or use a 3-way split so held-out test data is never used for selection."
            )

        # Validate & resolve candidate models against the authoritative registry.
        try:
            resolved_candidates = resolve_training_candidates(
                request.config,
                problem_type=exp_resp.problem_type,
                default_random_state=exp_resp.config.random_state,
                max_candidate_models=exp_resp.config.resources.max_candidate_models,
                primary_metric=exp_resp.config.metrics.primary_metric,
            )
        except TrainingError as exc:
            raise DatasetValidationError(str(exc)) from exc

        # Freeze an immutable experiment snapshot for this run so later edits cannot mutate it.
        snap_resp = self._exp_service.create_snapshot(exp_id)
        total_folds = (
            exp_resp.config.cross_validation.n_splits
            * (
                exp_resp.config.cross_validation.n_repeats
                if exp_resp.config.cross_validation.strategy
                in ("repeated_kfold", "repeated_stratified_kfold")
                else 1
            )
            if exp_resp.config.cross_validation.enabled
            else 0
        )

        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            run_rec = repo.create_run(
                TrainingRunCreateParams(
                    experiment_id=exp_id,
                    snapshot_id=snap_resp.id,
                    dataset_id=ds_rec.id,
                    dataset_checksum=ds_rec.sha256_checksum,
                    split_id=split_resp.split_id,
                    name=request.config.name,
                    problem_type=exp_resp.problem_type,
                    profile=request.config.profile.value,
                    primary_metric=exp_resp.config.metrics.primary_metric,
                    total_candidates=len(resolved_candidates),
                    total_folds=total_folds,
                    run_config_json=request.config.model_dump_json(),
                    snapshot_json=json.dumps(snap_resp.snapshot, allow_nan=False),
                )
            )
            for idx, cand in enumerate(resolved_candidates):
                repo.create_candidate(
                    TrainingCandidateCreateParams(
                        training_run_id=run_rec.id,
                        execution_order=idx,
                        model_id=cand.model_id,
                        display_name=cand.display_name,
                        label=cand.label,
                        is_baseline=cand.is_baseline,
                        primary_metric_name=exp_resp.config.metrics.primary_metric,
                        hyperparameters_json=json.dumps(cand.hyperparameters, allow_nan=False),
                    )
                )
            run_id = run_rec.id

        # Launch isolated subprocess worker (rollback run to failed if concurrency/spawn blocks).
        try:
            pid = self._jobs.submit_run(run_id)
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                r = repo.get_run(run_id)
                if r is not None:
                    repo.update_run_fields(r, worker_pid=pid)
        except ServiceError:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                r = repo.get_run(run_id)
                if r is not None:
                    repo.update_run_fields(
                        r,
                        status=TrainingRunStatus.FAILED.value,
                        error_message="Unable to start run due to active concurrency limit.",
                        completed_at=utc_now(),
                    )
            raise

        return self.get_training_run(run_id)

    def _enrich_names(
        self, session: Any, experiment_id: str, dataset_id: str
    ) -> tuple[str | None, str | None]:
        exp_rec = SQLAlchemyExperimentRepository(session).get_by_id(experiment_id)
        ds_rec = SQLAlchemyDatasetRepository(session).get_by_id(dataset_id)
        return (
            exp_rec.name if exp_rec is not None else None,
            ds_rec.display_name if ds_rec is not None else None,
        )

    def list_training_runs(
        self,
        *,
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        status: str | None = None,
        limit: int = DEFAULT_RUN_LIST_LIMIT,
        offset: int = 0,
    ) -> TrainingRunListResponse:
        norm_exp = _validate_uuid(experiment_id, "experiment") if experiment_id else None
        norm_ds = validate_dataset_id(dataset_id) if dataset_id else None

        norm_pt: str | None = None
        if problem_type:
            allowed_pts = {p.value for p in ProblemType}
            if problem_type not in allowed_pts:
                raise DatasetValidationError(
                    f"Invalid problem_type filter '{problem_type}'. Must be one of: "
                    f"{', '.join(sorted(allowed_pts))}."
                )
            norm_pt = problem_type

        norm_status: str | None = None
        if status:
            allowed_statuses = {s.value for s in TrainingRunStatus}
            if status not in allowed_statuses:
                raise DatasetValidationError(
                    f"Invalid status filter '{status}'. Must be one of: "
                    f"{', '.join(sorted(allowed_statuses))}."
                )
            norm_status = status

        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            rows, total = repo.list_runs(
                experiment_id=norm_exp,
                dataset_id=norm_ds,
                problem_type=norm_pt,
                status=norm_status,
                limit=limit,
                offset=offset,
            )
            items: list[TrainingRunSummaryResponse] = []
            for r in rows:
                exp_name, ds_name = self._enrich_names(session, r.experiment_id, r.dataset_id)
                cands = repo.list_candidates(r.id)
                top_cand = next(
                    (c for c in cands if c.rank == 1 and not c.is_baseline),
                    next((c for c in cands if c.rank == 1), None),
                )
                items.append(
                    _to_run_summary(
                        r,
                        experiment_name=exp_name,
                        dataset_display_name=ds_name,
                        top_score=top_cand.primary_metric_value if top_cand else None,
                    )
                )
            return TrainingRunListResponse(
                items=items,
                pagination=PaginationMeta(
                    total=total,
                    limit=limit,
                    offset=offset,
                    has_more=(offset + len(items)) < total,
                ),
            )

    def get_training_run(self, run_id: str) -> TrainingRunDetailResponse:
        norm_id = _validate_uuid(run_id, "training run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise TrainingRunNotFoundError()
            exp_name, ds_name = self._enrich_names(session, rec.experiment_id, rec.dataset_id)
            cands = repo.list_candidates(norm_id)
            arts = repo.list_artifacts(norm_id)
            top_cand = next(
                (c for c in cands if c.rank == 1 and not c.is_baseline),
                next((c for c in cands if c.rank == 1), None),
            )
            base = _to_run_summary(
                rec,
                experiment_name=exp_name,
                dataset_display_name=ds_name,
                top_score=top_cand.primary_metric_value if top_cand else None,
            )
            return TrainingRunDetailResponse(
                **base.model_dump(),
                current_model_id=rec.current_model_id,
                current_model_label=rec.current_model_label,
                current_fold=rec.current_fold,
                total_folds=rec.total_folds,
                cancel_requested=rec.cancel_requested,
                run_config=_parse_json_safe(rec.run_config_json, {}),
                comparison=_parse_json_safe(rec.comparison_json, None),
                warnings=_parse_json_safe(rec.warnings_json, []),
                error_message=rec.error_message,
                candidates=[_to_candidate_summary(c) for c in cands],
                artifacts=[_to_artifact_response(a) for a in arts],
            )

    def get_training_status(self, run_id: str) -> TrainingRunStatusResponse:
        norm_id = _validate_uuid(run_id, "training run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise TrainingRunNotFoundError()
            cands = repo.list_candidates(norm_id)
            elapsed: float | None = None
            if rec.duration_seconds is not None:
                elapsed = rec.duration_seconds
            elif rec.started_at is not None:
                elapsed = round(max(0.0, (utc_now() - rec.started_at).total_seconds()), 2)

            return TrainingRunStatusResponse(
                id=rec.id,
                experiment_id=rec.experiment_id,
                name=rec.name,
                problem_type=rec.problem_type,
                status=rec.status,
                current_stage=rec.current_stage,
                current_model_id=rec.current_model_id,
                current_model_label=rec.current_model_label,
                current_fold=rec.current_fold,
                total_folds=rec.total_folds,
                total_candidates=rec.total_candidates,
                completed_candidates=rec.completed_candidates,
                failed_candidates=rec.failed_candidates,
                cancel_requested=rec.cancel_requested,
                elapsed_seconds=elapsed,
                duration_seconds=rec.duration_seconds,
                warnings=_parse_json_safe(rec.warnings_json, []),
                error_message=rec.error_message,
                started_at=rec.started_at.isoformat() if rec.started_at else None,
                completed_at=rec.completed_at.isoformat() if rec.completed_at else None,
                candidates=[_to_candidate_summary(c) for c in cands],
            )

    def get_training_results(self, run_id: str) -> TrainingRunResultsResponse:
        norm_id = _validate_uuid(run_id, "training run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise TrainingRunNotFoundError()
            cands = repo.list_candidates(norm_id)
            arts = repo.list_artifacts(norm_id)
            return TrainingRunResultsResponse(
                id=rec.id,
                experiment_id=rec.experiment_id,
                dataset_id=rec.dataset_id,
                split_id=rec.split_id,
                name=rec.name,
                problem_type=rec.problem_type,
                status=rec.status,
                primary_metric=rec.primary_metric,
                evaluation_source=rec.evaluation_source,
                comparison=_parse_json_safe(rec.comparison_json, None),
                warnings=_parse_json_safe(rec.warnings_json, []),
                selected_candidate_id=rec.selected_candidate_id,
                candidates=[_to_candidate_detail(c) for c in cands],
                artifacts=[_to_artifact_response(a) for a in arts],
            )

    def list_candidates(self, run_id: str) -> list[TrainingCandidateSummaryResponse]:
        norm_id = _validate_uuid(run_id, "training run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            if repo.get_run(norm_id) is None:
                raise TrainingRunNotFoundError()
            return [_to_candidate_summary(c) for c in repo.list_candidates(norm_id)]

    def get_candidate(self, run_id: str, candidate_id: str) -> TrainingCandidateDetailResponse:
        norm_run = _validate_uuid(run_id, "training run")
        norm_cand = _validate_uuid(candidate_id, "candidate")
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            if repo.get_run(norm_run) is None:
                raise TrainingRunNotFoundError()
            rec = repo.get_candidate(norm_run, norm_cand)
            if rec is None:
                raise TrainingCandidateNotFoundError()
            return _to_candidate_detail(rec)

    def cancel_training_run(self, run_id: str) -> TrainingCancelResponse:
        norm_id = _validate_uuid(run_id, "training run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise TrainingRunNotFoundError()
            if rec.status in TERMINAL_RUN_STATUSES:
                return TrainingCancelResponse(
                    id=rec.id,
                    status=rec.status,
                    cancel_requested=rec.cancel_requested,
                    message=f"Training run is already in terminal state '{rec.status}'.",
                )
        new_status = self._jobs.request_cancel(norm_id)
        return TrainingCancelResponse(
            id=norm_id,
            status=new_status,
            cancel_requested=True,
            message=(
                "Training run has been cancelled."
                if new_status == TrainingRunStatus.CANCELLED.value
                else "Cancellation requested; worker is stopping safely."
            ),
        )

    def refit_candidate(
        self, run_id: str, request: TrainingRefitRequest
    ) -> TrainingArtifactResponse:
        norm_run = _validate_uuid(run_id, "training run")
        norm_cand = _validate_uuid(request.candidate_id, "candidate")

        with self._db.session_scope() as session:
            repo = SQLAlchemyTrainingRepository(session)
            run_rec = repo.get_run(norm_run)
            if run_rec is None:
                raise TrainingRunNotFoundError()
            if run_rec.status not in (
                TrainingRunStatus.COMPLETED.value,
                TrainingRunStatus.PARTIALLY_COMPLETED.value,
            ):
                raise DatasetValidationError(
                    f"Cannot refit candidate while training run status is '{run_rec.status}'."
                )
            cand_rec = repo.get_candidate(norm_run, norm_cand)
            if cand_rec is None:
                raise TrainingCandidateNotFoundError()
            if cand_rec.status != CandidateStatus.COMPLETED.value:
                raise DatasetValidationError(
                    f"Candidate '{cand_rec.label}' has status '{cand_rec.status}' and cannot be refitted."
                )

            snapshot = ExperimentSnapshotPayload.model_validate_json(run_rec.snapshot_json)
            run_cfg = TrainingRunConfig.model_validate_json(run_rec.run_config_json)
            dataset_id = run_rec.dataset_id
            experiment_id = run_rec.experiment_id
            split_id = run_rec.split_id
            cand_model_id = cand_rec.model_id
            cand_label = cand_rec.label
            cand_hparams = _parse_json_safe(cand_rec.hyperparameters_json, {})

            exp_repo = SQLAlchemyExperimentRepository(session)
            splits = exp_repo.list_splits(experiment_id)
            split_rec = next((s for s in splits if s.id == split_id), None)
            if split_rec is None:
                raise DatasetValidationError("Associated dataset split manifest was not found.")
            split_key = split_rec.manifest_storage_key
            split_sha = split_rec.manifest_sha256

        ds_rec, df = self._access.load_ready_dataframe(dataset_id)
        try:
            split_manifest = self._split_store.load_verified(
                storage_key=split_key,
                expected_dataset_checksum=ds_rec.sha256_checksum,
                expected_manifest_sha256=split_sha,
            )
            resolved_cand = validate_candidate_config(
                CandidateModelConfig(
                    model_id=cand_model_id,
                    label=cand_label,
                    hyperparameters=cand_hparams,
                    random_state=(
                        run_cfg.random_state
                        if run_cfg.random_state is not None
                        else snapshot.experiment_config.random_state
                    ),
                ),
                problem_type=snapshot.experiment_config.problem_type.value,
                default_random_state=snapshot.experiment_config.random_state,
                primary_metric=snapshot.experiment_config.metrics.primary_metric,
            )
            refit_res = refit_selected_candidate(
                df,
                experiment_config=snapshot.experiment_config,
                split_manifest=split_manifest,
                candidate=resolved_cand,
                preprocessing_config=snapshot.preprocessing_config_snapshot,
                target_transform=run_cfg.target_transform,
                include_validation_in_refit=request.include_validation_in_refit,
            )
            stored = self._artifact_store.save_refit_artifact(
                refit_res,
                training_run_id=norm_run,
                candidate_id=norm_cand,
                experiment_id=experiment_id,
                dataset_id=dataset_id,
                dataset_checksum=ds_rec.sha256_checksum,
                split_id=split_id,
            )
        except TrainingError as exc:
            raise DatasetValidationError(str(exc)) from exc

        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyTrainingRepository(session)
                art_rec = repo.create_artifact(
                    TrainingArtifactCreateParams(
                        training_run_id=norm_run,
                        candidate_id=norm_cand,
                        experiment_id=experiment_id,
                        dataset_id=dataset_id,
                        dataset_checksum=ds_rec.sha256_checksum,
                        split_id=split_id,
                        model_id=cand_model_id,
                        storage_key=stored.storage_key,
                        sha256_checksum=stored.sha256_checksum,
                        size_bytes=stored.size_bytes,
                        refit_partitions_json=json.dumps(refit_res.refit_partitions_used),
                        refit_row_count=refit_res.refit_row_count,
                        held_out_test_row_count=refit_res.held_out_test_row_count,
                        metadata_json=json.dumps(stored.metadata, allow_nan=False),
                    )
                )
                run_rec = repo.get_run(norm_run)
                if run_rec is not None:
                    repo.update_run_fields(run_rec, selected_candidate_id=norm_cand)
                return _to_artifact_response(art_rec)
        except Exception:
            self._artifact_store.delete_artifact(stored.storage_key)
            raise
