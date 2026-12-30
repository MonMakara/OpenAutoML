"""Application service orchestrating hyperparameter optimization runs, monitoring, refit & export."""

import csv
import io
import json
from typing import Any
from uuid import UUID

from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.ml_engine.experiments.common import ProblemType
from app.ml_engine.experiments.config import ExperimentSnapshotPayload
from app.ml_engine.experiments.experiment_validation import validate_experiment_readiness
from app.ml_engine.experiments.metrics_registry import METRICS_REGISTRY
from app.ml_engine.optimization.budget import (
    estimate_computational_work,
    validate_hard_resource_limits,
)
from app.ml_engine.optimization.common import (
    HARD_MAX_GRID_COMBINATIONS,
    HARD_MAX_MODELS_PER_OPTIMIZATION,
    HARD_MAX_OPTIMIZATION_DURATION_SECONDS,
    HARD_MAX_TRIALS_PER_MODEL,
    HARD_MAX_TRIALS_TOTAL,
    HARD_MAX_WORKERS,
    NESTED_CV_NOTE,
    OPTIMIZATION_SCHEMA_VERSION,
    SELECTION_BIAS_NOTE,
    TERMINAL_OPTIMIZATION_STATUSES,
    OptimizationMethod,
    OptimizationRunStatus,
    OptimizationStage,
    TrialStatus,
)
from app.ml_engine.optimization.config import (
    OptimizationRunConfig,
    resolve_and_validate_optimization_config,
)
from app.ml_engine.optimization.exceptions import OptimizationError
from app.ml_engine.optimization.optuna_strategy import (
    get_optuna_status,
    is_optuna_available,
    list_optimization_methods,
)
from app.ml_engine.optimization.profiles import (
    list_optimization_profiles,
    resolve_config_with_profile,
)
from app.ml_engine.optimization.ranking import rank_optimization_trials
from app.ml_engine.optimization.refit import refit_optimized_trial
from app.ml_engine.optimization.search_spaces import get_model_search_space
from app.ml_engine.training.exceptions import TrainingError
from app.models.dataset import utc_now
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial
from app.repositories.dataset_repository import SQLAlchemyDatasetRepository
from app.repositories.experiment_repository import SQLAlchemyExperimentRepository
from app.repositories.optimization_repository import (
    DEFAULT_OPT_LIST_LIMIT,
    DEFAULT_TRIAL_LIST_LIMIT,
    OptimizationArtifactCreateParams,
    OptimizationRunCreateParams,
    SQLAlchemyOptimizationRepository,
)
from app.schemas.common import PaginationMeta
from app.schemas.optimization import (
    OptimizationArtifactResponse,
    OptimizationCancelResponse,
    OptimizationImportValidateRequest,
    OptimizationRefitRequest,
    OptimizationResumeResponse,
    OptimizationRunDetailResponse,
    OptimizationRunListResponse,
    OptimizationRunResultsResponse,
    OptimizationRunStatusResponse,
    OptimizationRunSubmitRequest,
    OptimizationRunSummaryResponse,
    OptimizationTrialDetailResponse,
    OptimizationTrialListResponse,
    OptimizationTrialSummaryResponse,
)
from app.services.dataset_access import DatasetAccessService, validate_dataset_id
from app.services.exceptions import DatasetValidationError, ServiceError
from app.services.experiment_service import ExperimentService
from app.services.optimization_executor import OptimizationJobManager
from app.services.split_manifest_store import SplitManifestStore
from app.services.training_artifact_store import TrainingArtifactStore

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class OptimizationRunNotFoundError(ServiceError):
    def __init__(self, message: str = "Optimization run not found.") -> None:
        super().__init__(message, code="OPTIMIZATION_RUN_NOT_FOUND", status_code=404)


class OptimizationTrialNotFoundError(ServiceError):
    def __init__(self, message: str = "Optimization trial not found.") -> None:
        super().__init__(message, code="OPTIMIZATION_TRIAL_NOT_FOUND", status_code=404)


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


def _neutralize_csv_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return f"'{text}"
    return text


def _to_trial_summary(rec: OptimizationTrial) -> OptimizationTrialSummaryResponse:
    metrics_blob = _parse_json_safe(rec.metrics_json, {})
    return OptimizationTrialSummaryResponse(
        id=rec.id,
        optimization_run_id=rec.optimization_run_id,
        trial_number=rec.trial_number,
        model_id=rec.model_id,
        display_name=rec.display_name,
        is_baseline=rec.is_baseline,
        is_default_reference=rec.is_default_reference,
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
        hyperparameters=_parse_json_safe(rec.hyperparameters_json, {}),
        pruning_reason=rec.pruning_reason,
        error_code=rec.error_code,
        error_message=rec.error_message,
        fit_duration_seconds=rec.fit_duration_seconds,
        validation_duration_seconds=rec.validation_duration_seconds,
        total_duration_seconds=rec.total_duration_seconds,
        aggregated_metrics=metrics_blob.get("aggregated") or {},
    )


def _to_trial_detail(rec: OptimizationTrial) -> OptimizationTrialDetailResponse:
    base = _to_trial_summary(rec)
    return OptimizationTrialDetailResponse(
        **base.model_dump(),
        effective_hyperparameters=_parse_json_safe(rec.effective_hyperparameters_json, {}),
        applied_adjustments=_parse_json_safe(rec.applied_adjustments_json, []),
        warnings=_parse_json_safe(rec.warnings_json, []),
        early_stopping_info=_parse_json_safe(rec.early_stopping_json, None),
        fold_results=_parse_json_safe(rec.fold_results_json, []),
    )


def _to_artifact_response(rec: OptimizationArtifact) -> OptimizationArtifactResponse:
    return OptimizationArtifactResponse(
        id=rec.id,
        optimization_run_id=rec.optimization_run_id,
        trial_id=rec.trial_id,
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
    rec: OptimizationRun,
    *,
    experiment_name: str | None,
    dataset_display_name: str | None,
) -> OptimizationRunSummaryResponse:
    return OptimizationRunSummaryResponse(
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
        method=rec.method,
        primary_metric=rec.primary_metric,
        direction=rec.direction,
        evaluation_source=rec.evaluation_source,
        status=rec.status,
        current_stage=rec.current_stage,
        max_trials=rec.max_trials,
        completed_trials=rec.completed_trials,
        failed_trials=rec.failed_trials,
        pruned_trials=rec.pruned_trials,
        best_trial_id=rec.best_trial_id,
        best_score=rec.best_score,
        selected_trial_id=rec.selected_trial_id,
        resumed_count=rec.resumed_count,
        resume_note=rec.resume_note,
        duration_seconds=rec.duration_seconds,
        started_at=rec.started_at.isoformat() if rec.started_at else None,
        completed_at=rec.completed_at.isoformat() if rec.completed_at else None,
        created_at=rec.created_at.isoformat(),
        updated_at=rec.updated_at.isoformat(),
    )


class OptimizationService:
    """Orchestrates validated hyperparameter optimization runs, monitoring, refit & portability."""

    def __init__(
        self,
        *,
        access_service: DatasetAccessService,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        job_manager: OptimizationJobManager,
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
        self._artifact_store = TrainingArtifactStore(storage_service)

    def get_optimization_methods_catalog(self) -> dict[str, Any]:
        return {
            "methods": list_optimization_methods(),
            "optuna_status": get_optuna_status(),
            "profiles": {
                "classification": list_optimization_profiles(task_family="classification"),
                "regression": list_optimization_profiles(task_family="regression"),
            },
            "hard_limits": {
                "max_trials": HARD_MAX_TRIALS_TOTAL,
                "max_trials_per_model": HARD_MAX_TRIALS_PER_MODEL,
                "max_grid_combinations": HARD_MAX_GRID_COMBINATIONS,
                "max_duration_seconds": HARD_MAX_OPTIMIZATION_DURATION_SECONDS,
                "max_models": HARD_MAX_MODELS_PER_OPTIMIZATION,
                "max_cpu_workers": HARD_MAX_WORKERS,
            },
            "selection_bias_note": SELECTION_BIAS_NOTE,
            "nested_cv_note": NESTED_CV_NOTE,
        }

    def get_model_search_space_payload(self, model_id: str) -> dict[str, Any]:
        cleaned = model_id.strip()
        if not cleaned or any(ch in cleaned for ch in (".", "/", "\\", " ", ";", ":")):
            raise DatasetValidationError("Invalid model identifier format.")
        try:
            space = get_model_search_space(cleaned, require_available=False)
        except (OptimizationError, TrainingError) as exc:
            raise DatasetValidationError(str(exc)) from exc
        return space.to_dict()

    def submit_optimization_run(
        self, request: OptimizationRunSubmitRequest
    ) -> OptimizationRunDetailResponse:
        exp_id = _validate_uuid(request.experiment_id, "experiment")
        exp_resp = self._exp_service.get_experiment(exp_id)
        if exp_resp.problem_type not in (
            ProblemType.BINARY_CLASSIFICATION.value,
            ProblemType.MULTICLASS_CLASSIFICATION.value,
            ProblemType.REGRESSION.value,
        ):
            raise DatasetValidationError(
                f"Unsupported problem type '{exp_resp.problem_type}' for optimization."
            )

        if request.config.method == OptimizationMethod.OPTUNA_TPE and not is_optuna_available():
            raise DatasetValidationError(
                "Optuna optimization requested, but optional dependency 'optuna' is not installed "
                "in this environment. Select 'random_search' or 'grid_search' instead."
            )

        ds_rec, df = self._access.load_ready_dataframe(exp_resp.dataset_id)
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
            raise DatasetValidationError(f"Experiment failed readiness check: {first_err}")

        if exp_resp.latest_split_id:
            try:
                split_resp = self._exp_service.get_latest_split(exp_id)
            except ServiceError:
                split_resp = self._exp_service.generate_split(exp_id)
        else:
            split_resp = self._exp_service.generate_split(exp_id)

        if not exp_resp.config.cross_validation.enabled and split_resp.validation_count == 0:
            raise DatasetValidationError(
                "Cross-validation is disabled and split has no validation partition. "
                "Held-out test data is never used for hyperparameter optimization."
            )

        try:
            eff_cfg = resolve_config_with_profile(
                request.config, problem_type=exp_resp.problem_type
            )
            spaces = resolve_and_validate_optimization_config(
                eff_cfg, problem_type=exp_resp.problem_type
            )
            validate_hard_resource_limits(eff_cfg, experiment_config=exp_resp.config, spaces=spaces)
            work_est = estimate_computational_work(
                eff_cfg, experiment_config=exp_resp.config, spaces=spaces
            )
        except (OptimizationError, TrainingError) as exc:
            raise DatasetValidationError(str(exc)) from exc

        snap_resp = self._exp_service.create_snapshot(exp_id)
        primary_metric = exp_resp.config.metrics.primary_metric
        metric_spec = METRICS_REGISTRY.get(primary_metric)
        direction = metric_spec.direction if metric_spec is not None else "maximize"
        total_folds = work_est["folds_per_trial"] if exp_resp.config.cross_validation.enabled else 0

        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            run_rec = repo.create_run(
                OptimizationRunCreateParams(
                    experiment_id=exp_id,
                    snapshot_id=snap_resp.id,
                    dataset_id=ds_rec.id,
                    dataset_checksum=ds_rec.sha256_checksum,
                    split_id=split_resp.split_id,
                    name=eff_cfg.name,
                    problem_type=exp_resp.problem_type,
                    profile=eff_cfg.profile.value,
                    method=eff_cfg.method.value,
                    primary_metric=primary_metric,
                    direction=direction,
                    max_trials=eff_cfg.max_trials,
                    total_folds=total_folds,
                    run_config_json=eff_cfg.model_dump_json(),
                    snapshot_json=json.dumps(snap_resp.snapshot, allow_nan=False),
                    work_estimate_json=json.dumps(work_est, allow_nan=False),
                )
            )
            run_id = run_rec.id

        try:
            pid = self._jobs.submit_run(run_id)
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                r = repo.get_run(run_id)
                if r is not None:
                    repo.update_run_fields(r, worker_pid=pid)
        except ServiceError:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                r = repo.get_run(run_id)
                if r is not None:
                    repo.update_run_fields(
                        r,
                        status=OptimizationRunStatus.FAILED.value,
                        current_stage=OptimizationStage.FAILED.value,
                        error_message="Unable to start optimization due to active concurrency limit.",
                        completed_at=utc_now(),
                    )
            raise

        return self.get_optimization_run(run_id)

    def _enrich_names(
        self, session: Any, experiment_id: str, dataset_id: str
    ) -> tuple[str | None, str | None]:
        exp_rec = SQLAlchemyExperimentRepository(session).get_by_id(experiment_id)
        ds_rec = SQLAlchemyDatasetRepository(session).get_by_id(dataset_id)
        return (
            exp_rec.name if exp_rec is not None else None,
            ds_rec.display_name if ds_rec is not None else None,
        )

    def list_optimization_runs(
        self,
        *,
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        status: str | None = None,
        method: str | None = None,
        limit: int = DEFAULT_OPT_LIST_LIMIT,
        offset: int = 0,
    ) -> OptimizationRunListResponse:
        norm_exp = _validate_uuid(experiment_id, "experiment") if experiment_id else None
        norm_ds = validate_dataset_id(dataset_id) if dataset_id else None

        if problem_type and problem_type not in {p.value for p in ProblemType}:
            raise DatasetValidationError(f"Invalid problem_type filter '{problem_type}'.")
        if status and status not in {s.value for s in OptimizationRunStatus}:
            raise DatasetValidationError(f"Invalid status filter '{status}'.")
        if method and method not in {m.value for m in OptimizationMethod}:
            raise DatasetValidationError(f"Invalid method filter '{method}'.")

        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rows, total = repo.list_runs(
                experiment_id=norm_exp,
                dataset_id=norm_ds,
                problem_type=problem_type,
                status=status,
                method=method,
                limit=limit,
                offset=offset,
            )
            items = [
                _to_run_summary(
                    r,
                    experiment_name=names[0],
                    dataset_display_name=names[1],
                )
                for r in rows
                for names in [self._enrich_names(session, r.experiment_id, r.dataset_id)]
            ]
            return OptimizationRunListResponse(
                items=items,
                pagination=PaginationMeta(
                    total=total,
                    limit=limit,
                    offset=offset,
                    has_more=(offset + len(items)) < total,
                ),
            )

    def get_optimization_run(self, run_id: str) -> OptimizationRunDetailResponse:
        norm_id = _validate_uuid(run_id, "optimization run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise OptimizationRunNotFoundError()
            exp_name, ds_name = self._enrich_names(session, rec.experiment_id, rec.dataset_id)
            arts = repo.list_artifacts(norm_id)
            base = _to_run_summary(rec, experiment_name=exp_name, dataset_display_name=ds_name)
            return OptimizationRunDetailResponse(
                **base.model_dump(),
                current_model_id=rec.current_model_id,
                current_trial_number=rec.current_trial_number,
                current_fold=rec.current_fold,
                total_folds=rec.total_folds,
                cancel_requested=rec.cancel_requested,
                run_config=_parse_json_safe(rec.run_config_json, {}),
                work_estimate=_parse_json_safe(rec.work_estimate_json, None),
                ranking_summary=_parse_json_safe(rec.ranking_json, None),
                warnings=_parse_json_safe(rec.warnings_json, []),
                error_message=rec.error_message,
                artifacts=[_to_artifact_response(a) for a in arts],
            )

    def get_optimization_status(self, run_id: str) -> OptimizationRunStatusResponse:
        norm_id = _validate_uuid(run_id, "optimization run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise OptimizationRunNotFoundError()
            trials, _ = repo.list_trials(norm_id)
            executed_search = sum(
                1
                for tr in trials
                if not tr.is_baseline
                and not tr.is_default_reference
                and tr.status
                in (TrialStatus.COMPLETED.value, TrialStatus.FAILED.value, TrialStatus.PRUNED.value)
            )
            elapsed: float | None = None
            if rec.duration_seconds is not None and rec.status in TERMINAL_OPTIMIZATION_STATUSES:
                elapsed = rec.duration_seconds
            elif rec.started_at is not None:
                elapsed = round(max(0.0, (utc_now() - rec.started_at).total_seconds()), 2)

            return OptimizationRunStatusResponse(
                id=rec.id,
                experiment_id=rec.experiment_id,
                name=rec.name,
                problem_type=rec.problem_type,
                method=rec.method,
                primary_metric=rec.primary_metric,
                direction=rec.direction,
                status=rec.status,
                current_stage=rec.current_stage,
                current_model_id=rec.current_model_id,
                current_trial_number=rec.current_trial_number,
                current_fold=rec.current_fold,
                total_folds=rec.total_folds,
                max_trials=rec.max_trials,
                completed_trials=rec.completed_trials,
                failed_trials=rec.failed_trials,
                pruned_trials=rec.pruned_trials,
                remaining_trial_budget=max(0, rec.max_trials - executed_search),
                best_trial_id=rec.best_trial_id,
                best_score=rec.best_score,
                resumed_count=rec.resumed_count,
                resume_note=rec.resume_note,
                cancel_requested=rec.cancel_requested,
                elapsed_seconds=elapsed,
                duration_seconds=rec.duration_seconds,
                warnings=_parse_json_safe(rec.warnings_json, []),
                error_message=rec.error_message,
                started_at=rec.started_at.isoformat() if rec.started_at else None,
                completed_at=rec.completed_at.isoformat() if rec.completed_at else None,
            )

    def list_trials(
        self,
        run_id: str,
        *,
        model_id: str | None = None,
        status: str | None = None,
        limit: int = DEFAULT_TRIAL_LIST_LIMIT,
        offset: int = 0,
    ) -> OptimizationTrialListResponse:
        norm_id = _validate_uuid(run_id, "optimization run")
        if status and status not in {s.value for s in TrialStatus}:
            raise DatasetValidationError(f"Invalid trial status filter '{status}'.")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            if repo.get_run(norm_id) is None:
                raise OptimizationRunNotFoundError()
            rows, total = repo.list_trials(
                norm_id, model_id=model_id, status=status, limit=limit, offset=offset
            )
            items = [_to_trial_summary(r) for r in rows]
            return OptimizationTrialListResponse(
                items=items,
                pagination=PaginationMeta(
                    total=total,
                    limit=limit,
                    offset=offset,
                    has_more=(offset + len(items)) < total,
                ),
            )

    def get_trial(self, run_id: str, trial_id: str) -> OptimizationTrialDetailResponse:
        norm_run = _validate_uuid(run_id, "optimization run")
        norm_trial = _validate_uuid(trial_id, "trial")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            if repo.get_run(norm_run) is None:
                raise OptimizationRunNotFoundError()
            rec = repo.get_trial(norm_run, norm_trial)
            if rec is None:
                raise OptimizationTrialNotFoundError()
            return _to_trial_detail(rec)

    def get_optimization_results(self, run_id: str) -> OptimizationRunResultsResponse:
        norm_id = _validate_uuid(run_id, "optimization run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise OptimizationRunNotFoundError()
            trials, _ = repo.list_trials(norm_id)
            arts = repo.list_artifacts(norm_id)
            ranking = _parse_json_safe(rec.ranking_json, None)
            if ranking is None:
                trial_dicts = [_to_trial_detail(t).model_dump() for t in trials]
                computed = rank_optimization_trials(trial_dicts, primary_metric=rec.primary_metric)
                ranking = {k: v for k, v in computed.items() if k != "ranked_trials"}

            return OptimizationRunResultsResponse(
                id=rec.id,
                experiment_id=rec.experiment_id,
                dataset_id=rec.dataset_id,
                split_id=rec.split_id,
                name=rec.name,
                problem_type=rec.problem_type,
                method=rec.method,
                status=rec.status,
                primary_metric=rec.primary_metric,
                direction=rec.direction,
                evaluation_source=rec.evaluation_source,
                best_trial_id=rec.best_trial_id,
                best_score=rec.best_score,
                selected_trial_id=rec.selected_trial_id,
                resumed_count=rec.resumed_count,
                resume_note=rec.resume_note,
                ranking=ranking,
                warnings=_parse_json_safe(rec.warnings_json, []),
                trials=[_to_trial_detail(t) for t in trials],
                artifacts=[_to_artifact_response(a) for a in arts],
            )

    def cancel_optimization_run(self, run_id: str) -> OptimizationCancelResponse:
        norm_id = _validate_uuid(run_id, "optimization run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise OptimizationRunNotFoundError()
            if rec.status in TERMINAL_OPTIMIZATION_STATUSES:
                return OptimizationCancelResponse(
                    id=rec.id,
                    status=rec.status,
                    cancel_requested=rec.cancel_requested,
                    message=f"Optimization run is already in terminal state '{rec.status}'.",
                )
        new_status = self._jobs.request_cancel(norm_id)
        return OptimizationCancelResponse(
            id=norm_id,
            status=new_status,
            cancel_requested=True,
            message=(
                "Optimization run has been cancelled."
                if new_status == OptimizationRunStatus.CANCELLED.value
                else "Cancellation requested; worker is stopping safely."
            ),
        )

    def resume_optimization_run(self, run_id: str) -> OptimizationResumeResponse:
        """Continue remaining trials for an interrupted or cancelled optimization run."""
        norm_id = _validate_uuid(run_id, "optimization run")
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            rec = repo.get_run(norm_id)
            if rec is None:
                raise OptimizationRunNotFoundError()
            if rec.status not in (
                OptimizationRunStatus.INTERRUPTED.value,
                OptimizationRunStatus.CANCELLED.value,
            ):
                raise DatasetValidationError(
                    f"Only 'interrupted' or 'cancelled' optimization runs can be resumed "
                    f"(current status: '{rec.status}')."
                )
            trials, _ = repo.list_trials(norm_id)
            executed_search = sum(
                1
                for tr in trials
                if not tr.is_baseline
                and not tr.is_default_reference
                and tr.status
                in (TrialStatus.COMPLETED.value, TrialStatus.FAILED.value, TrialStatus.PRUNED.value)
            )
            if executed_search >= rec.max_trials:
                raise DatasetValidationError(
                    "Configured trial budget is already exhausted; start a new optimization run."
                )

            next_resume_count = int(rec.resumed_count) + 1
            note = (
                f"Continuation #{next_resume_count} preserving {executed_search} prior search "
                f"trial(s) (method='{rec.method}'). Completed trial records are retained; "
                "random/adaptive search state continues from an updated seed rather than "
                "guaranteeing an identical uninterrupted search trajectory."
            )
            repo.update_run_fields(
                rec,
                status=OptimizationRunStatus.PENDING.value,
                current_stage=OptimizationStage.QUEUED.value,
                cancel_requested=False,
                resumed_count=next_resume_count,
                resume_note=note,
                error_message=None,
            )

        pid = self._jobs.submit_run(norm_id)
        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            r = repo.get_run(norm_id)
            if r is not None:
                repo.update_run_fields(r, worker_pid=pid)

        return OptimizationResumeResponse(
            id=norm_id,
            status=OptimizationRunStatus.PENDING.value,
            resumed_count=next_resume_count,
            resume_note=note,
            message="Optimization continuation submitted.",
        )

    def refit_trial(
        self, run_id: str, request: OptimizationRefitRequest
    ) -> OptimizationArtifactResponse:
        norm_run = _validate_uuid(run_id, "optimization run")
        norm_trial = _validate_uuid(request.trial_id, "trial")

        with self._db.session_scope() as session:
            repo = SQLAlchemyOptimizationRepository(session)
            run_rec = repo.get_run(norm_run)
            if run_rec is None:
                raise OptimizationRunNotFoundError()
            if run_rec.status not in (
                OptimizationRunStatus.COMPLETED.value,
                OptimizationRunStatus.PARTIALLY_COMPLETED.value,
                OptimizationRunStatus.CANCELLED.value,
                OptimizationRunStatus.INTERRUPTED.value,
            ):
                raise DatasetValidationError(
                    f"Cannot refit trial while optimization run status is '{run_rec.status}'."
                )
            trial_rec = repo.get_trial(norm_run, norm_trial)
            if trial_rec is None:
                raise OptimizationTrialNotFoundError()
            if (
                trial_rec.status != TrialStatus.COMPLETED.value
                or not trial_rec.eligible_for_ranking
            ):
                raise DatasetValidationError(
                    f"Trial #{trial_rec.trial_number} has status '{trial_rec.status}' and is not "
                    "eligible for refitting."
                )

            snapshot = ExperimentSnapshotPayload.model_validate_json(run_rec.snapshot_json)
            run_cfg = OptimizationRunConfig.model_validate_json(run_rec.run_config_json)
            dataset_id = run_rec.dataset_id
            experiment_id = run_rec.experiment_id
            split_id = run_rec.split_id
            opt_method = run_rec.method
            model_id = trial_rec.model_id
            trial_num = trial_rec.trial_number
            hparams = _parse_json_safe(trial_rec.hyperparameters_json, {})

            exp_repo = SQLAlchemyExperimentRepository(session)
            split_rec = next(
                (s for s in exp_repo.list_splits(experiment_id) if s.id == split_id), None
            )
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
            refit_res = refit_optimized_trial(
                df,
                experiment_config=snapshot.experiment_config,
                split_manifest=split_manifest,
                model_id=model_id,
                hyperparameters=hparams,
                random_state=run_cfg.random_state,
                preprocessing_config=snapshot.preprocessing_config_snapshot,
                target_transform=run_cfg.target_transform,
                include_validation_in_refit=request.include_validation_in_refit,
            )
            stored = self._artifact_store.save_refit_artifact(
                refit_res,
                training_run_id=norm_run,
                candidate_id=norm_trial,
                experiment_id=experiment_id,
                dataset_id=dataset_id,
                dataset_checksum=ds_rec.sha256_checksum,
                split_id=split_id,
                extra_metadata={
                    "source": "hyperparameter_optimization",
                    "optimization_run_id": norm_run,
                    "optimization_trial_id": norm_trial,
                    "trial_number": trial_num,
                    "optimization_method": opt_method,
                    "selected_hyperparameters": hparams,
                },
            )
        except (OptimizationError, TrainingError) as exc:
            raise DatasetValidationError(str(exc)) from exc

        try:
            with self._db.session_scope() as session:
                repo = SQLAlchemyOptimizationRepository(session)
                art_rec = repo.create_artifact(
                    OptimizationArtifactCreateParams(
                        optimization_run_id=norm_run,
                        trial_id=norm_trial,
                        experiment_id=experiment_id,
                        dataset_id=dataset_id,
                        dataset_checksum=ds_rec.sha256_checksum,
                        split_id=split_id,
                        model_id=model_id,
                        storage_key=stored.storage_key,
                        sha256_checksum=stored.sha256_checksum,
                        size_bytes=stored.size_bytes,
                        refit_partitions_json=json.dumps(refit_res.refit_partitions_used),
                        refit_row_count=refit_res.refit_row_count,
                        held_out_test_row_count=refit_res.held_out_test_row_count,
                        metadata_json=json.dumps(stored.metadata, allow_nan=False),
                    )
                )
                r = repo.get_run(norm_run)
                if r is not None:
                    repo.update_run_fields(r, selected_trial_id=norm_trial)
                return _to_artifact_response(art_rec)
        except Exception:
            self._artifact_store.delete_artifact(stored.storage_key)
            raise

    def export_optimization_run(
        self, run_id: str, *, export_format: str = "json"
    ) -> tuple[bytes, str, str]:
        """Export optimization summary & hyperparameters as strict JSON or formula-safe CSV."""
        fmt = export_format.strip().lower()
        if fmt not in ("json", "csv"):
            raise DatasetValidationError("Export format must be 'json' or 'csv'.")

        detail = self.get_optimization_run(run_id)
        results = self.get_optimization_results(run_id)

        if fmt == "json":
            best_trial = next(
                (t for t in results.trials if t.id == results.best_trial_id),
                None,
            )
            payload = {
                "schema_version": OPTIMIZATION_SCHEMA_VERSION,
                "optimization_run_id": detail.id,
                "name": detail.name,
                "problem_type": detail.problem_type,
                "method": detail.method,
                "primary_metric": detail.primary_metric,
                "direction": detail.direction,
                "status": detail.status,
                "dataset_checksum": detail.dataset_checksum,
                "split_id": detail.split_id,
                "portable_config": {
                    "schema_version": OPTIMIZATION_SCHEMA_VERSION,
                    "problem_type": detail.problem_type,
                    "config": detail.run_config,
                },
                "best_trial": (
                    {
                        "trial_number": best_trial.trial_number,
                        "model_id": best_trial.model_id,
                        "display_name": best_trial.display_name,
                        "primary_metric_value": best_trial.primary_metric_value,
                        "hyperparameters": best_trial.hyperparameters,
                    }
                    if best_trial is not None
                    else None
                ),
                "selection_bias_note": SELECTION_BIAS_NOTE,
            }
            content = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
            return content, "application/json", f"optimization_{detail.id[:8]}.json"

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "run_name",
                "trial_number",
                "rank",
                "model_id",
                "display_name",
                "is_baseline",
                "is_default_reference",
                "status",
                "primary_metric_name",
                "primary_metric_value",
                "primary_metric_std",
                "duration_seconds",
                "hyperparameters_json",
                "pruning_reason",
                "error_message",
            ]
        )
        for tr in results.trials:
            writer.writerow(
                [
                    _neutralize_csv_cell(detail.name),
                    _neutralize_csv_cell(tr.trial_number),
                    _neutralize_csv_cell(tr.rank),
                    _neutralize_csv_cell(tr.model_id),
                    _neutralize_csv_cell(tr.display_name),
                    _neutralize_csv_cell(tr.is_baseline),
                    _neutralize_csv_cell(tr.is_default_reference),
                    _neutralize_csv_cell(tr.status),
                    _neutralize_csv_cell(tr.primary_metric_name),
                    _neutralize_csv_cell(tr.primary_metric_value),
                    _neutralize_csv_cell(tr.primary_metric_std),
                    _neutralize_csv_cell(tr.total_duration_seconds),
                    _neutralize_csv_cell(json.dumps(tr.hyperparameters, sort_keys=True)),
                    _neutralize_csv_cell(tr.pruning_reason),
                    _neutralize_csv_cell(tr.error_message),
                ]
            )
        return (
            buf.getvalue().encode("utf-8"),
            "text/csv; charset=utf-8",
            f"optimization_{detail.id[:8]}.csv",
        )

    def validate_portable_config_import(
        self, payload: OptimizationImportValidateRequest
    ) -> dict[str, Any]:
        """Safely validate an imported JSON optimization configuration without execution."""
        if payload.problem_type not in {p.value for p in ProblemType}:
            raise DatasetValidationError(f"Unsupported problem_type '{payload.problem_type}'.")
        try:
            eff_cfg = resolve_config_with_profile(payload.config, problem_type=payload.problem_type)
            spaces = resolve_and_validate_optimization_config(
                eff_cfg, problem_type=payload.problem_type
            )
        except (OptimizationError, TrainingError) as exc:
            raise DatasetValidationError(str(exc)) from exc

        return {
            "valid": True,
            "problem_type": payload.problem_type,
            "config": eff_cfg.model_dump(),
            "models": [sp.to_dict() for sp in spaces.values()],
        }
