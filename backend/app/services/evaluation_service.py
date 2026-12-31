"""Application service orchestrating model evaluation, diagnostics, comparison & reports."""

import json
import math
from typing import Any
from uuid import UUID

from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.ml_engine.evaluation.common import (
    EVALUATION_SCHEMA_VERSION,
    EvaluationSourceType,
    EvaluationStatus,
)
from app.ml_engine.evaluation.comparison import ComparableModelEntry, compare_model_entries
from app.ml_engine.evaluation.exceptions import EvaluationError
from app.ml_engine.evaluation.held_out import (
    build_test_reuse_summary,
    compute_evaluation_fingerprint,
)
from app.ml_engine.evaluation.reports import render_evaluation_report
from app.ml_engine.training.common import is_regression_problem
from app.models.dataset import Dataset
from app.models.evaluation import ModelEvaluation
from app.models.experiment import DatasetSplit, Experiment
from app.models.optimization import OptimizationArtifact, OptimizationRun, OptimizationTrial
from app.models.training import TrainingArtifact, TrainingCandidate, TrainingRun
from app.repositories.evaluation_repository import (
    DEFAULT_EVAL_LIST_LIMIT,
    ModelEvaluationCreateParams,
    SQLAlchemyEvaluationRepository,
)
from app.schemas.common import PaginationMeta
from app.schemas.evaluation import (
    EvaluationCancelResponse,
    EvaluationCompareRequest,
    EvaluationDetailResponse,
    EvaluationListResponse,
    EvaluationStatusResponse,
    EvaluationSubmitRequest,
    EvaluationSummaryResponse,
)
from app.services.evaluation_executor import EvaluationJobManager
from app.services.exceptions import DatasetValidationError, ServiceError


class EvaluationNotFoundError(ServiceError):
    def __init__(self, message: str = "Model evaluation not found.") -> None:
        super().__init__(message, code="EVALUATION_NOT_FOUND", status_code=404)


class EvaluationArtifactNotFoundError(ServiceError):
    def __init__(self, message: str = "Refitted model artifact not found.") -> None:
        super().__init__(message, code="EVALUATION_ARTIFACT_NOT_FOUND", status_code=404)


class EvaluationNotReadyError(ServiceError):
    def __init__(self, message: str = "Model evaluation has not completed yet.") -> None:
        super().__init__(message, code="EVALUATION_NOT_READY", status_code=409)


def _validate_uuid(value: str, label: str) -> str:
    try:
        return str(UUID(str(value).strip()))
    except (ValueError, AttributeError) as exc:
        raise DatasetValidationError(f"Invalid {label} identifier format.") from exc


def _parse_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _to_summary(
    rec: ModelEvaluation,
    *,
    experiment_name: str | None = None,
    dataset_name: str | None = None,
    reused_existing: bool = False,
) -> EvaluationSummaryResponse:
    return EvaluationSummaryResponse(
        id=rec.id,
        experiment_id=rec.experiment_id,
        experiment_name=experiment_name,
        snapshot_id=rec.snapshot_id,
        dataset_id=rec.dataset_id,
        dataset_name=dataset_name,
        dataset_checksum=rec.dataset_checksum,
        split_id=rec.split_id,
        training_run_id=rec.training_run_id,
        optimization_run_id=rec.optimization_run_id,
        candidate_or_trial_id=rec.candidate_or_trial_id,
        artifact_id=rec.artifact_id,
        artifact_source=rec.artifact_source,
        model_id=rec.model_id,
        display_name=rec.display_name,
        name=rec.name,
        problem_type=rec.problem_type,
        evaluation_source=rec.evaluation_source,
        primary_metric=rec.primary_metric,
        primary_metric_value=rec.primary_metric_value,
        status=rec.status,
        is_immutable=bool(rec.is_immutable),
        evaluation_config_version=rec.evaluation_config_version,
        n_observations=rec.n_observations,
        unique_observations=rec.unique_observations,
        duration_seconds=rec.duration_seconds,
        started_at=rec.started_at.isoformat() if rec.started_at else None,
        completed_at=rec.completed_at.isoformat() if rec.completed_at else None,
        created_at=rec.created_at.isoformat(),
        updated_at=rec.updated_at.isoformat(),
        reused_existing=reused_existing,
    )


def _to_detail(
    rec: ModelEvaluation,
    *,
    experiment_name: str | None = None,
    dataset_name: str | None = None,
    reused_existing: bool = False,
) -> EvaluationDetailResponse:
    base = _to_summary(
        rec,
        experiment_name=experiment_name,
        dataset_name=dataset_name,
        reused_existing=reused_existing,
    )
    return EvaluationDetailResponse(
        **base.model_dump(),
        evaluation_config=_parse_json(rec.evaluation_config_json, {}),
        threshold_config=_parse_json(rec.threshold_config_json, None),
        calibration_config=_parse_json(rec.calibration_config_json, None),
        metrics_summary=_parse_json(rec.metrics_summary_json, None),
        diagnostics_summary=_parse_json(rec.diagnostics_summary_json, None),
        insights=_parse_json(rec.insights_json, []),
        test_reuse_summary=_parse_json(rec.test_reuse_json, None),
        software_versions=_parse_json(rec.software_versions_json, {}),
        warnings=_parse_json(rec.warnings_json, []),
        error_message=rec.error_message,
    )


class EvaluationService:
    """Coordinates model evaluations, diagnostic sub-views, multi-run comparisons & reports."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        job_manager: EvaluationJobManager,
    ) -> None:
        self._db = db_manager
        self._storage = storage_service
        self._jobs = job_manager

    def _load_diagnostics_blob(self, rec: ModelEvaluation) -> dict[str, Any]:
        if rec.status != EvaluationStatus.COMPLETED.value:
            raise EvaluationNotReadyError(
                f"Evaluation '{rec.id}' is currently '{rec.status}' and diagnostics are not ready."
            )
        if not rec.diagnostics_storage_key:
            return {}
        try:
            with self._storage.open_file("reports", rec.diagnostics_storage_key) as fh:
                return json.loads(fh.read().decode("utf-8"))
        except (StorageError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ServiceError(
                "Persisted evaluation diagnostics artifact could not be read.",
                code="EVALUATION_DIAGNOSTICS_UNAVAILABLE",
                status_code=500,
            ) from exc

    def get_test_usage(self, *, dataset_id: str, split_id: str) -> dict[str, Any]:
        """Return prior held-out test evaluations for a (dataset_id, split_id) across all runs."""
        ds_id = _validate_uuid(dataset_id, "dataset")
        sp_id = _validate_uuid(split_id, "split")
        with self._db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            priors = repo.list_held_out_for_split(dataset_id=ds_id, split_id=sp_id)
            items = [
                {
                    "evaluation_id": p.id,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "display_name": p.display_name,
                    "training_run_id": p.training_run_id,
                    "optimization_run_id": p.optimization_run_id,
                    "primary_metric": p.primary_metric,
                    "primary_metric_value": p.primary_metric_value,
                    "evaluated_at": p.completed_at.isoformat() if p.completed_at else None,
                }
                for p in priors
            ]
        return build_test_reuse_summary(items, split_id=sp_id)

    def submit_evaluation(
        self, req: EvaluationSubmitRequest
    ) -> tuple[EvaluationDetailResponse, bool]:
        """Validate, deduplicate idempotently, persist, and launch a background evaluation."""
        art_id = _validate_uuid(req.artifact_id, "artifact")
        if req.decision_threshold is not None and not math.isfinite(req.decision_threshold):
            raise DatasetValidationError("decision_threshold must be a finite number.")

        if (
            req.evaluation_source == EvaluationSourceType.HELD_OUT_TEST
            and not req.confirmed_final_evaluation
        ):
            raise DatasetValidationError(
                "Final held-out test evaluation requires explicit confirmation "
                "(confirmed_final_evaluation=true)."
            )

        with self._db.session_scope() as session:
            if req.artifact_source == "optimization":
                art = session.get(OptimizationArtifact, art_id)
                if art is None:
                    raise EvaluationArtifactNotFoundError()
                run = session.get(OptimizationRun, art.optimization_run_id)
                trial = session.get(OptimizationTrial, art.trial_id)
                training_run_id = None
                optimization_run_id = art.optimization_run_id
                cand_or_trial_id = art.trial_id
                display_name = trial.display_name if trial else art.model_id
                snapshot_id = run.snapshot_id if run else None
                primary_metric = run.primary_metric if run else "f1"
                problem_type = run.problem_type if run else "binary_classification"
            else:
                art = session.get(TrainingArtifact, art_id)
                if art is None:
                    raise EvaluationArtifactNotFoundError()
                run = session.get(TrainingRun, art.training_run_id)
                cand = session.get(TrainingCandidate, art.candidate_id)
                training_run_id = art.training_run_id
                optimization_run_id = None
                cand_or_trial_id = art.candidate_id
                display_name = cand.display_name if cand else art.model_id
                snapshot_id = run.snapshot_id if run else None
                primary_metric = run.primary_metric if run else "f1"
                problem_type = run.problem_type if run else "binary_classification"

            exp = session.get(Experiment, art.experiment_id)
            ds = session.get(Dataset, art.dataset_id)
            split_rec = session.get(DatasetSplit, art.split_id)
            if exp is None or ds is None or split_rec is None:
                raise DatasetValidationError(
                    "Associated dataset, experiment, or split manifest no longer exists."
                )

            if (
                req.evaluation_source == EvaluationSourceType.VALIDATION_PARTITION
                and split_rec.validation_count == 0
            ):
                raise DatasetValidationError(
                    "Selected split does not have an independent validation partition."
                )

            if is_regression_problem(problem_type) and req.decision_threshold is not None:
                raise DatasetValidationError(
                    "decision_threshold is not applicable to regression models."
                )

            eval_config_dict = {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "confirmed_final_evaluation": bool(req.confirmed_final_evaluation),
                "averaging": req.averaging,
                "include_bootstrap_ci": bool(req.include_bootstrap_ci),
                "bootstrap_samples": int(req.bootstrap_samples),
                "random_state": int(req.random_state),
                "decision_threshold": req.decision_threshold,
                "threshold_score_type": req.threshold_score_type,
                "calibration_method": req.calibration_method.value,
            }
            fingerprint = compute_evaluation_fingerprint(
                dataset_id=art.dataset_id,
                dataset_checksum=art.dataset_checksum,
                split_id=art.split_id,
                artifact_id=art.id,
                evaluation_source=req.evaluation_source,
                evaluation_config=eval_config_dict,
            )

            repo = SQLAlchemyEvaluationRepository(session)
            existing = repo.find_completed_by_fingerprint(fingerprint)
            if existing is not None:
                return (
                    _to_detail(
                        existing,
                        experiment_name=exp.name,
                        dataset_name=ds.display_name,
                        reused_existing=True,
                    ),
                    True,
                )

            thr_cfg = (
                {
                    "decision_threshold": req.decision_threshold,
                    "threshold_score_type": req.threshold_score_type,
                }
                if req.decision_threshold is not None
                else None
            )
            cal_cfg = {"method": req.calibration_method.value}
            eval_name = (
                req.name.strip()
                if req.name and req.name.strip()
                else f"{display_name} ({req.evaluation_source.value.replace('_', ' ')})"
            )

            rec = repo.create(
                ModelEvaluationCreateParams(
                    experiment_id=art.experiment_id,
                    snapshot_id=snapshot_id,
                    dataset_id=art.dataset_id,
                    dataset_checksum=art.dataset_checksum,
                    split_id=art.split_id,
                    training_run_id=training_run_id,
                    optimization_run_id=optimization_run_id,
                    candidate_or_trial_id=cand_or_trial_id,
                    artifact_id=art.id,
                    artifact_source=req.artifact_source,
                    model_id=art.model_id,
                    display_name=display_name,
                    name=eval_name[:140],
                    problem_type=problem_type,
                    evaluation_source=req.evaluation_source.value,
                    primary_metric=primary_metric,
                    idempotency_fingerprint=fingerprint,
                    evaluation_config_json=json.dumps(eval_config_dict, allow_nan=False),
                    threshold_config_json=(
                        json.dumps(thr_cfg, allow_nan=False) if thr_cfg else None
                    ),
                    calibration_config_json=json.dumps(cal_cfg, allow_nan=False),
                )
            )
            detail = _to_detail(
                rec,
                experiment_name=exp.name,
                dataset_name=ds.display_name,
                reused_existing=False,
            )
            eval_id = rec.id

        # Submit background subprocess outside transaction
        self._jobs.submit(eval_id)
        return detail, False

    def list_evaluations(
        self,
        *,
        experiment_id: str | None = None,
        dataset_id: str | None = None,
        problem_type: str | None = None,
        evaluation_source: str | None = None,
        status: str | None = None,
        limit: int = DEFAULT_EVAL_LIST_LIMIT,
        offset: int = 0,
    ) -> EvaluationListResponse:
        exp_id = _validate_uuid(experiment_id, "experiment") if experiment_id else None
        ds_id = _validate_uuid(dataset_id, "dataset") if dataset_id else None
        with self._db.session_scope() as session:
            repo = SQLAlchemyEvaluationRepository(session)
            items, total = repo.list_evaluations(
                experiment_id=exp_id,
                dataset_id=ds_id,
                problem_type=problem_type,
                evaluation_source=evaluation_source,
                status=status,
                limit=limit,
                offset=offset,
            )
            exp_names: dict[str, str] = {}
            ds_names: dict[str, str] = {}
            out: list[EvaluationSummaryResponse] = []
            for rec in items:
                if rec.experiment_id not in exp_names:
                    e = session.get(Experiment, rec.experiment_id)
                    exp_names[rec.experiment_id] = e.name if e else ""
                if rec.dataset_id not in ds_names:
                    d = session.get(Dataset, rec.dataset_id)
                    ds_names[rec.dataset_id] = d.display_name if d else ""
                out.append(
                    _to_summary(
                        rec,
                        experiment_name=exp_names.get(rec.experiment_id) or None,
                        dataset_name=ds_names.get(rec.dataset_id) or None,
                    )
                )
        return EvaluationListResponse(
            items=out,
            pagination=PaginationMeta(
                total=total,
                limit=limit,
                offset=offset,
                has_more=(offset + len(out)) < total,
            ),
        )

    def get_evaluation(self, evaluation_id: str) -> EvaluationDetailResponse:
        eid = _validate_uuid(evaluation_id, "evaluation")
        with self._db.session_scope() as session:
            rec = SQLAlchemyEvaluationRepository(session).get(eid)
            if rec is None:
                raise EvaluationNotFoundError()
            exp = session.get(Experiment, rec.experiment_id)
            ds = session.get(Dataset, rec.dataset_id)
            return _to_detail(
                rec,
                experiment_name=exp.name if exp else None,
                dataset_name=ds.display_name if ds else None,
            )

    def get_status(self, evaluation_id: str) -> EvaluationStatusResponse:
        eid = _validate_uuid(evaluation_id, "evaluation")
        with self._db.session_scope() as session:
            rec = SQLAlchemyEvaluationRepository(session).get(eid)
            if rec is None:
                raise EvaluationNotFoundError()
            return EvaluationStatusResponse(
                id=rec.id,
                experiment_id=rec.experiment_id,
                name=rec.name,
                problem_type=rec.problem_type,
                evaluation_source=rec.evaluation_source,
                status=rec.status,
                is_immutable=bool(rec.is_immutable),
                primary_metric=rec.primary_metric,
                primary_metric_value=rec.primary_metric_value,
                n_observations=rec.n_observations,
                cancel_requested=bool(rec.cancel_requested),
                duration_seconds=rec.duration_seconds,
                warnings=_parse_json(rec.warnings_json, []),
                error_message=rec.error_message,
                started_at=rec.started_at.isoformat() if rec.started_at else None,
                completed_at=rec.completed_at.isoformat() if rec.completed_at else None,
            )

    def get_metrics(self, evaluation_id: str) -> dict[str, Any]:
        eid = _validate_uuid(evaluation_id, "evaluation")
        with self._db.session_scope() as session:
            rec = SQLAlchemyEvaluationRepository(session).get(eid)
            if rec is None:
                raise EvaluationNotFoundError()
            if rec.status != EvaluationStatus.COMPLETED.value:
                raise EvaluationNotReadyError()
            return _parse_json(rec.metrics_summary_json, {})

    def get_diagnostics(
        self,
        evaluation_id: str,
        *,
        section: str | None = None,
        require_task_family: str | None = None,
    ) -> dict[str, Any]:
        eid = _validate_uuid(evaluation_id, "evaluation")
        with self._db.session_scope() as session:
            rec = SQLAlchemyEvaluationRepository(session).get(eid)
            if rec is None:
                raise EvaluationNotFoundError()
            is_reg = is_regression_problem(rec.problem_type)
            if require_task_family == "classification" and is_reg:
                raise DatasetValidationError(
                    f"Diagnostic '{section}' is only available for classification evaluations."
                )
            if require_task_family == "regression" and not is_reg:
                raise DatasetValidationError(
                    f"Diagnostic '{section}' is only available for regression evaluations."
                )
            blob = self._load_diagnostics_blob(rec)

        if section is None:
            return blob
        if section == "residuals":
            return {
                "evaluation_source": blob.get("evaluation_source"),
                "residuals": blob.get("residuals"),
                "advanced_residuals": blob.get("advanced_residuals"),
            }
        return blob.get(section) or {
            "available": False,
            "reason": f"Section '{section}' not found.",
        }

    def cancel_evaluation(self, evaluation_id: str) -> EvaluationCancelResponse:
        eid = _validate_uuid(evaluation_id, "evaluation")
        with self._db.session_scope() as session:
            rec = SQLAlchemyEvaluationRepository(session).get(eid)
            if rec is None:
                raise EvaluationNotFoundError()
        new_status = self._jobs.request_cancel(eid)
        return EvaluationCancelResponse(
            id=eid,
            status=new_status,
            cancel_requested=True,
            message=f"Evaluation status is now '{new_status}'.",
        )

    def compare_models(self, req: EvaluationCompareRequest) -> dict[str, Any]:
        """Compare candidates across training runs, optimization runs, and persisted evaluations."""
        entries: list[ComparableModelEntry] = []

        with self._db.session_scope() as session:
            for raw_id in req.training_run_ids:
                rid = _validate_uuid(raw_id, "training_run")
                run = session.get(TrainingRun, rid)
                if run is None:
                    continue
                exp = session.get(Experiment, run.experiment_id)
                exp_cfg = _parse_json(exp.config_json, {}) if exp else {}
                cv_cfg = exp_cfg.get("cross_validation") or {}
                met_cfg = exp_cfg.get("metrics") or {}
                cands = session.query(TrainingCandidate).filter_by(training_run_id=run.id).all()
                for c in cands:
                    m_blob = _parse_json(c.metrics_json, {})
                    agg = m_blob.get("aggregated") or {}
                    flat_m = {
                        k: v.get("mean") if isinstance(v, dict) else v for k, v in agg.items()
                    }
                    flat_sd = {
                        k: v.get("std") if isinstance(v, dict) else None for k, v in agg.items()
                    }
                    if c.primary_metric_value is not None and run.primary_metric not in flat_m:
                        flat_m[run.primary_metric] = c.primary_metric_value
                    if c.primary_metric_std is not None and run.primary_metric not in flat_sd:
                        flat_sd[run.primary_metric] = c.primary_metric_std
                    folds = [
                        float(v)
                        for f in _parse_json(c.fold_results_json, [])
                        if (
                            v := ((f.get("metrics") or {}).get("values") or {}).get(
                                run.primary_metric
                            )
                        )
                        is not None
                    ]
                    entries.append(
                        ComparableModelEntry(
                            entry_id=f"training:{c.id}",
                            source_kind="training",
                            run_id=run.id,
                            run_name=run.name,
                            model_id=c.model_id,
                            display_name=c.display_name,
                            label=c.label,
                            is_baseline=bool(c.is_baseline),
                            status=c.status,
                            eligible_for_ranking=bool(c.eligible_for_ranking),
                            ineligibility_reason=c.ineligibility_reason,
                            dataset_id=run.dataset_id,
                            dataset_checksum=run.dataset_checksum,
                            target_column=exp.target_column if exp else "",
                            problem_type=run.problem_type,
                            evaluation_source=c.evaluation_source
                            or run.evaluation_source
                            or "cross_validation",
                            split_id=run.split_id,
                            cv_strategy=cv_cfg.get("strategy") if cv_cfg.get("enabled") else None,
                            cv_n_splits=cv_cfg.get("n_splits") if cv_cfg.get("enabled") else None,
                            averaging=met_cfg.get("averaging"),
                            positive_label=met_cfg.get("positive_label"),
                            primary_metric=run.primary_metric,
                            metrics=flat_m,
                            metric_stds=flat_sd,
                            fold_scores=folds,
                            training_duration_seconds=c.total_duration_seconds,
                            hyperparameters=_parse_json(c.hyperparameters_json, {}),
                        )
                    )

            for raw_id in req.optimization_run_ids:
                rid = _validate_uuid(raw_id, "optimization_run")
                run = session.get(OptimizationRun, rid)
                if run is None:
                    continue
                exp = session.get(Experiment, run.experiment_id)
                exp_cfg = _parse_json(exp.config_json, {}) if exp else {}
                cv_cfg = exp_cfg.get("cross_validation") or {}
                met_cfg = exp_cfg.get("metrics") or {}
                trials = (
                    session.query(OptimizationTrial).filter_by(optimization_run_id=run.id).all()
                )
                for t in trials:
                    m_blob = _parse_json(t.metrics_json, {})
                    agg = m_blob.get("aggregated") or {}
                    flat_m = {
                        k: v.get("mean") if isinstance(v, dict) else v for k, v in agg.items()
                    }
                    flat_sd = {
                        k: v.get("std") if isinstance(v, dict) else None for k, v in agg.items()
                    }
                    if t.primary_metric_value is not None and run.primary_metric not in flat_m:
                        flat_m[run.primary_metric] = t.primary_metric_value
                    if t.primary_metric_std is not None and run.primary_metric not in flat_sd:
                        flat_sd[run.primary_metric] = t.primary_metric_std
                    folds = [
                        float(v)
                        for f in _parse_json(t.fold_results_json, [])
                        if (
                            v := ((f.get("metrics") or {}).get("values") or {}).get(
                                run.primary_metric
                            )
                        )
                        is not None
                    ]
                    entries.append(
                        ComparableModelEntry(
                            entry_id=f"optimization:{t.id}",
                            source_kind="optimization",
                            run_id=run.id,
                            run_name=run.name,
                            model_id=t.model_id,
                            display_name=t.display_name,
                            label=f"{t.display_name} (Trial #{t.trial_number})",
                            is_baseline=bool(t.is_baseline),
                            status=t.status,
                            eligible_for_ranking=bool(t.eligible_for_ranking),
                            ineligibility_reason=t.ineligibility_reason,
                            dataset_id=run.dataset_id,
                            dataset_checksum=run.dataset_checksum,
                            target_column=exp.target_column if exp else "",
                            problem_type=run.problem_type,
                            evaluation_source=t.evaluation_source
                            or run.evaluation_source
                            or "cross_validation",
                            split_id=run.split_id,
                            cv_strategy=cv_cfg.get("strategy") if cv_cfg.get("enabled") else None,
                            cv_n_splits=cv_cfg.get("n_splits") if cv_cfg.get("enabled") else None,
                            averaging=met_cfg.get("averaging"),
                            positive_label=met_cfg.get("positive_label"),
                            primary_metric=run.primary_metric,
                            metrics=flat_m,
                            metric_stds=flat_sd,
                            fold_scores=folds,
                            training_duration_seconds=t.total_duration_seconds,
                            hyperparameters=_parse_json(t.hyperparameters_json, {}),
                        )
                    )

            for raw_id in req.evaluation_ids:
                eid = _validate_uuid(raw_id, "evaluation")
                ev = session.get(ModelEvaluation, eid)
                if ev is None:
                    continue
                exp = session.get(Experiment, ev.experiment_id)
                met_blob = _parse_json(ev.metrics_summary_json, {})
                diag_sum = _parse_json(ev.diagnostics_summary_json, {})
                flat_m = {
                    k: v.get("value") if isinstance(v, dict) else v
                    for k, v in (met_blob.get("metrics") or {}).items()
                }
                if ev.primary_metric_value is not None and ev.primary_metric not in flat_m:
                    flat_m[ev.primary_metric] = ev.primary_metric_value
                entries.append(
                    ComparableModelEntry(
                        entry_id=f"evaluation:{ev.id}",
                        source_kind="evaluation",
                        run_id=ev.id,
                        run_name=ev.name,
                        model_id=ev.model_id,
                        display_name=ev.display_name,
                        label=ev.name,
                        is_baseline=False,
                        status=ev.status,
                        eligible_for_ranking=(ev.status == EvaluationStatus.COMPLETED.value),
                        dataset_id=ev.dataset_id,
                        dataset_checksum=ev.dataset_checksum,
                        target_column=exp.target_column if exp else "",
                        problem_type=ev.problem_type,
                        evaluation_source=ev.evaluation_source,
                        split_id=ev.split_id,
                        n_observations=ev.n_observations,
                        primary_metric=ev.primary_metric,
                        metrics=flat_m,
                        inference_duration_seconds=diag_sum.get("inference_duration_seconds"),
                    )
                )

        return compare_model_entries(
            entries,
            rank_by_metric=req.rank_by_metric,
            sort_mode=req.sort_mode,
        )

    def generate_report(
        self, evaluation_id: str, *, report_format: str = "json"
    ) -> tuple[bytes, str, str]:
        eid = _validate_uuid(evaluation_id, "evaluation")
        with self._db.session_scope() as session:
            rec = SQLAlchemyEvaluationRepository(session).get(eid)
            if rec is None:
                raise EvaluationNotFoundError()
            if rec.status != EvaluationStatus.COMPLETED.value:
                raise EvaluationNotReadyError()
            exp = session.get(Experiment, rec.experiment_id)
            ds = session.get(Dataset, rec.dataset_id)
            exp_cfg = _parse_json(exp.config_json, {}) if exp else {}
            met_blob = _parse_json(rec.metrics_summary_json, {})
            diag_blob = self._load_diagnostics_blob(rec)

            hyperparams: dict[str, Any] = {}
            if rec.artifact_source == "optimization" and rec.artifact_id:
                art = session.get(OptimizationArtifact, rec.artifact_id)
                if art:
                    hyperparams = _parse_json(art.metadata_json, {}).get(
                        "effective_hyperparameters", {}
                    )
            elif rec.artifact_id:
                art = session.get(TrainingArtifact, rec.artifact_id)
                if art:
                    hyperparams = _parse_json(art.metadata_json, {}).get(
                        "effective_hyperparameters", {}
                    )

            ctx = {
                "evaluation_id": rec.id,
                "evaluation_name": rec.name,
                "experiment_id": rec.experiment_id,
                "experiment_name": exp.name if exp else "",
                "snapshot_id": rec.snapshot_id,
                "dataset_id": rec.dataset_id,
                "dataset_name": ds.display_name if ds else "",
                "dataset_checksum": rec.dataset_checksum,
                "split_id": rec.split_id,
                "artifact_id": rec.artifact_id,
                "artifact_source": rec.artifact_source,
                "model_id": rec.model_id,
                "display_name": rec.display_name,
                "problem_type": rec.problem_type,
                "target_column": exp.target_column if exp else "",
                "positive_label": (exp_cfg.get("metrics") or {}).get("positive_label"),
                "selected_features": exp_cfg.get("selected_features") or [],
                "preprocessing_summary": exp_cfg.get("preprocessing_config_snapshot") or {},
                "hyperparameters": hyperparams,
                "validation_protocol": {
                    "split": exp_cfg.get("split"),
                    "cross_validation": exp_cfg.get("cross_validation"),
                },
                "evaluation_source": rec.evaluation_source,
                "status": rec.status,
                "evaluated_at": rec.completed_at.isoformat() if rec.completed_at else None,
                "n_observations": rec.n_observations,
                "unique_observations": rec.unique_observations,
                "primary_metric": rec.primary_metric,
                "primary_metric_value": rec.primary_metric_value,
                "metrics": met_blob.get("metrics") or {},
                "development_results": (diag_blob.get("generalization") or {}),
                "baseline_comparison": diag_blob.get("baseline_comparison"),
                "diagnostic_summaries": _parse_json(rec.diagnostics_summary_json, {}),
                "test_reuse_summary": _parse_json(rec.test_reuse_json, None),
                "threshold_config": _parse_json(rec.threshold_config_json, None),
                "calibration_config": _parse_json(rec.calibration_config_json, None),
                "software_versions": _parse_json(rec.software_versions_json, {}),
                "warnings": _parse_json(rec.warnings_json, []),
                "insights": _parse_json(rec.insights_json, []),
            }
        try:
            return render_evaluation_report(ctx, report_format=report_format)
        except EvaluationError as exc:
            raise DatasetValidationError(str(exc)) from exc
