"""Application service for Explainable AI (Phase 10A independent boundaries)."""

from datetime import UTC
import hashlib
import io
import json
import platform
import re
import time
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import sklearn

from app.core.database import DatabaseManager
from app.core.storage import StorageError, StorageService
from app.ml_engine.explainability.artifact_context import (
    ExplainedArtifactContext,
    build_artifact_context,
)
from app.ml_engine.explainability.common import NON_CAUSAL_DISCLAIMER, ExplanationMethodId
from app.ml_engine.explainability.data_selection import (
    select_explanation_data,
    select_single_observation,
    validate_manual_observation,
)
from app.ml_engine.explainability.evaluation_integration import build_evaluation_alignment
from app.ml_engine.explainability.exceptions import (
    ExplainabilityCompatibilityError,
    ExplainabilityConfigError,
    ExplainabilityDataError,
    ExplainabilityDependencyError,
    ExplainabilityError,
)
from app.ml_engine.explainability.feature_mapping import build_feature_lineage
from app.ml_engine.explainability.ice import compute_ice
from app.ml_engine.explainability.insights import generate_explanation_insights
from app.ml_engine.explainability.lime_explainer import compute_lime_explanation
from app.ml_engine.explainability.linear_coefficients import compute_linear_coefficients
from app.ml_engine.explainability.local_explanations import explain_local_prediction
from app.ml_engine.explainability.native_importance import compute_native_importance
from app.ml_engine.explainability.partial_dependence import compute_partial_dependence
from app.ml_engine.explainability.permutation import compute_permutation_importance
from app.ml_engine.explainability.registry import DEFAULT_EXPLANATION_REGISTRY
from app.ml_engine.explainability.reports import (
    generate_combined_evaluation_explainability_report,
    generate_explainability_report,
)
from app.ml_engine.explainability.shap_global import compute_global_shap_summary
from app.models.dataset import utc_now
from app.models.explainability import ExplainabilityRun
from app.repositories.evaluation_repository import SQLAlchemyEvaluationRepository
from app.repositories.experiment_repository import SQLAlchemyExperimentRepository
from app.repositories.explainability_repository import SQLAlchemyExplainabilityRepository
from app.repositories.optimization_repository import SQLAlchemyOptimizationRepository
from app.repositories.training_repository import SQLAlchemyTrainingRepository
from app.schemas.explainability import (
    ExplainabilityRunCreateRequest,
    LocalExplanationRequest,
)
from app.services.dataset_access import DatasetAccessService
from app.services.exceptions import ServiceError
from app.services.split_manifest_store import SplitManifestStore
from app.services.training_artifact_store import TrainingArtifactStore


def _collect_dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


_ABS_PATH_RE = re.compile(
    r"(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\(?:[A-Za-z0-9._ -]+\\)+[A-Za-z0-9._ -]*"
)


def _redact_error_paths(message: str) -> str:
    return _ABS_PATH_RE.sub("<path>", message)[:1000]


def _json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class ExplainabilityService:
    """Coordinates trusted artifacts, split manifests, SQLite persistence, and XAI computation."""

    RESULTS_STORAGE_CATEGORY = "reports"

    def __init__(
        self,
        *,
        access_service: DatasetAccessService,
        db_manager: DatabaseManager,
        storage_service: StorageService,
        job_manager: Any = None,
    ) -> None:
        self._access = access_service
        self._db = db_manager
        self._storage = storage_service
        self._artifact_store = TrainingArtifactStore(storage_service)
        self._manifest_store = SplitManifestStore(storage_service)
        self._job_manager = job_manager

    def list_methods(self) -> dict[str, Any]:
        return {
            "methods": DEFAULT_EXPLANATION_REGISTRY.list_methods(),
            "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
        }

    def _load_artifact_and_data(
        self, *, artifact_id: str, artifact_source: str
    ) -> tuple[ExplainedArtifactContext, Any, dict[str, Any]]:
        with self._db.session_scope() as session:
            if artifact_source == "optimization":
                opt_repo = SQLAlchemyOptimizationRepository(session)
                art = opt_repo.get_artifact(artifact_id)
            else:
                train_repo = SQLAlchemyTrainingRepository(session)
                art = train_repo.get_artifact(artifact_id)
            if art is None:
                raise ServiceError(
                    f"Model artifact '{artifact_id}' was not found.",
                    code="ARTIFACT_NOT_FOUND",
                    status_code=404,
                )
            exp_repo = SQLAlchemyExperimentRepository(session)
            split_rec = exp_repo.get_split_by_id(art.split_id)
            if split_rec is None:
                raise ServiceError(
                    f"Split '{art.split_id}' for artifact '{artifact_id}' was not found.",
                    code="SPLIT_NOT_FOUND",
                    status_code=404,
                )
            dataset_id = art.dataset_id
            dataset_checksum = art.dataset_checksum
            experiment_id = art.experiment_id
            split_id = art.split_id
            storage_key = art.storage_key
            sha256_checksum = art.sha256_checksum
            manifest_storage_key = split_rec.manifest_storage_key
            manifest_sha256 = split_rec.manifest_sha256

        ds, df = self._access.load_ready_dataframe(dataset_id)
        try:
            bundle = self._artifact_store.load_verified_artifact(
                storage_key=storage_key,
                expected_sha256=sha256_checksum,
                expected_dataset_checksum=ds.sha256_checksum,
            )
            ctx = build_artifact_context(
                bundle,
                artifact_id=artifact_id,
                expected_dataset_id=dataset_id,
                expected_dataset_checksum=dataset_checksum,
                expected_experiment_id=experiment_id,
                expected_split_id=split_id,
            )
            manifest = self._manifest_store.load_verified(
                storage_key=manifest_storage_key,
                expected_dataset_checksum=ds.sha256_checksum,
                expected_manifest_sha256=manifest_sha256,
            )
        except ExplainabilityError as exc:
            raise ServiceError(
                str(exc), code="EXPLAINABILITY_COMPATIBILITY", status_code=422
            ) from exc
        except Exception as exc:
            raise ServiceError(
                f"Failed to verify artifact or split integrity: {_redact_error_paths(str(exc))}",
                code="INTEGRITY_ERROR",
                status_code=409,
            ) from exc

        return ctx, df, manifest

    def _resolve_evaluation_record(
        self,
        *,
        evaluation_id: str | None,
        artifact_id: str | None,
        artifact_source: str,
    ) -> tuple[str, str, dict[str, Any] | None, list[str]]:
        if not evaluation_id:
            if not artifact_id:
                raise ServiceError(
                    "Provide either `artifact_id` or `evaluation_id`.",
                    code="MISSING_ARTIFACT_OR_EVALUATION",
                    status_code=422,
                )
            return artifact_id, artifact_source, None, []

        with self._db.session_scope() as session:
            eval_repo = SQLAlchemyEvaluationRepository(session)
            ev = eval_repo.get(evaluation_id)
            if ev is None:
                raise ServiceError(
                    f"Model evaluation '{evaluation_id}' was not found.",
                    code="EVALUATION_NOT_FOUND",
                    status_code=404,
                )
            if ev.status != "completed":
                raise ServiceError(
                    f"Model evaluation '{evaluation_id}' is '{ev.status}' and must be completed "
                    "before generating linked explanations.",
                    code="EVALUATION_NOT_COMPLETED",
                    status_code=409,
                )
            if not ev.artifact_id:
                raise ServiceError(
                    f"Model evaluation '{evaluation_id}' has no linked model artifact.",
                    code="EVALUATION_MISSING_ARTIFACT",
                    status_code=422,
                )
            if artifact_id and artifact_id != ev.artifact_id:
                raise ServiceError(
                    "Provided artifact_id does not match the evaluation's linked artifact_id.",
                    code="ARTIFACT_EVALUATION_MISMATCH",
                    status_code=422,
                )
            import json as _json

            thresh_cfg = _json.loads(ev.threshold_config_json) if ev.threshold_config_json else None
            cal_cfg = (
                _json.loads(ev.calibration_config_json) if ev.calibration_config_json else None
            )
            ev_ctx, ev_warnings = build_evaluation_alignment(
                evaluation_id=ev.id,
                evaluation_source=ev.evaluation_source,
                primary_metric=ev.primary_metric,
                primary_metric_value=ev.primary_metric_value,
                threshold_config=thresh_cfg,
                calibration_config=cal_cfg,
            )
            return ev.artifact_id, ev.artifact_source or artifact_source, ev_ctx, ev_warnings

    def create_run(self, payload: ExplainabilityRunCreateRequest) -> dict[str, Any]:
        resolved_art_id, resolved_art_src, ev_ctx, ev_warnings = self._resolve_evaluation_record(
            evaluation_id=payload.evaluation_id,
            artifact_id=payload.artifact_id,
            artifact_source=payload.artifact_source,
        )
        ctx, df, manifest = self._load_artifact_and_data(
            artifact_id=resolved_art_id, artifact_source=resolved_art_src
        )
        run_id = str(uuid4())
        now = utc_now()
        dep_versions = _collect_dependency_versions()
        params_dict = payload.model_dump(mode="json")

        if payload.background and self._job_manager is not None:
            record = ExplainabilityRun(
                id=run_id,
                dataset_id=ctx.dataset_id,
                experiment_id=ctx.experiment_id,
                evaluation_id=payload.evaluation_id,
                artifact_id=resolved_art_id,
                artifact_source=resolved_art_src,
                model_id=ctx.model_id,
                model_display_name=ctx.display_name,
                problem_type=ctx.problem_type,
                split_id=ctx.split_id,
                status="pending",
                requested_methods_json=json.dumps(list(payload.methods)),
                available_sections_json="[]",
                data_selection_json="{}",
                parameters_json=json.dumps(params_dict),
                feature_lineage_json="[]",
                insights_json="[]",
                evaluation_context_json=json.dumps(ev_ctx) if ev_ctx is not None else None,
                warnings_json=json.dumps(list(ctx.compatibility_warnings) + ev_warnings),
                dependency_versions_json=json.dumps(dep_versions),
            )
            with self._db.session_scope() as session:
                SQLAlchemyExplainabilityRepository(session).create(record)
            try:
                pid = self._job_manager.submit_run(run_id)
            except Exception as exc:
                with self._db.session_scope() as session:
                    repo = SQLAlchemyExplainabilityRepository(session)
                    failed_rec = repo.get(run_id)
                    if failed_rec is not None:
                        repo.update_fields(
                            failed_rec,
                            status="failed",
                            error_message=_redact_error_paths(str(exc)),
                            completed_at=utc_now(),
                        )
                raise
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                persisted = repo.get(run_id)
                if persisted is not None:
                    repo.update_fields(persisted, worker_pid=pid)
                    return self._record_to_summary(persisted)
            return self._record_to_summary(record)

        return self._compute_and_store_run(
            run_id=run_id,
            now=now,
            elapsed_start=time.monotonic(),
            payload=payload,
            resolved_art_id=resolved_art_id,
            resolved_art_src=resolved_art_src,
            ev_ctx=ev_ctx,
            ev_warnings=ev_warnings,
            ctx=ctx,
            df=df,
            manifest=manifest,
            existing_record_id=None,
        )

    def execute_persisted_run(
        self,
        run_id: str,
        payload: ExplainabilityRunCreateRequest,
        *,
        elapsed_start: float | None = None,
    ) -> dict[str, Any]:
        resolved_art_id, resolved_art_src, ev_ctx, ev_warnings = self._resolve_evaluation_record(
            evaluation_id=payload.evaluation_id,
            artifact_id=payload.artifact_id,
            artifact_source=payload.artifact_source,
        )
        ctx, df, manifest = self._load_artifact_and_data(
            artifact_id=resolved_art_id, artifact_source=resolved_art_src
        )
        return self._compute_and_store_run(
            run_id=run_id,
            now=utc_now(),
            elapsed_start=elapsed_start if elapsed_start is not None else time.monotonic(),
            payload=payload,
            resolved_art_id=resolved_art_id,
            resolved_art_src=resolved_art_src,
            ev_ctx=ev_ctx,
            ev_warnings=ev_warnings,
            ctx=ctx,
            df=df,
            manifest=manifest,
            existing_record_id=run_id,
        )

    def _compute_and_store_run(
        self,
        *,
        run_id: str,
        now: Any,
        elapsed_start: float,
        payload: ExplainabilityRunCreateRequest,
        resolved_art_id: str,
        resolved_art_src: str,
        ev_ctx: dict[str, Any] | None,
        ev_warnings: list[str],
        ctx: ExplainedArtifactContext,
        df: Any,
        manifest: dict[str, Any],
        existing_record_id: str | None,
    ) -> dict[str, Any]:
        try:
            sel = select_explanation_data(
                df,
                ctx,
                manifest,
                background_partition=payload.background_partition,
                explain_partition=payload.explain_partition,
                background_sample_size=payload.background_sample_size,
                explain_sample_size=payload.explain_sample_size,
                random_state=payload.random_state,
            )
        except ExplainabilityDataError as exc:
            raise ServiceError(str(exc), code="EXPLAINABILITY_DATA_ERROR", status_code=422) from exc

        sections: dict[str, Any] = {}
        warnings: list[str] = list(ctx.compatibility_warnings) + ev_warnings
        lineage = build_feature_lineage(ctx)

        try:
            for m in payload.methods:
                if m == ExplanationMethodId.NATIVE_IMPORTANCE.value:
                    sections["native_importance"] = compute_native_importance(ctx)
                elif m == ExplanationMethodId.LINEAR_COEFFICIENTS.value:
                    sections["linear_coefficients"] = compute_linear_coefficients(
                        ctx, target_class=payload.target_class
                    )
                elif m == ExplanationMethodId.PERMUTATION_IMPORTANCE.value:
                    sections["permutation_importance"] = compute_permutation_importance(
                        ctx,
                        sel,
                        metric=payload.permutation_metric,
                        n_repeats=payload.permutation_repeats,
                        random_state=payload.random_state,
                    )
                elif m == ExplanationMethodId.SHAP.value:
                    sections["shap"] = compute_global_shap_summary(
                        ctx,
                        sel,
                        target_class=payload.target_class,
                        dependence_feature=payload.shap_dependence_feature,
                        random_state=payload.random_state,
                    )
                elif m == ExplanationMethodId.PARTIAL_DEPENDENCE.value:
                    feats = payload.pdp_features or [ctx.input_features[0]]
                    sections["partial_dependence"] = compute_partial_dependence(
                        ctx,
                        sel,
                        features=feats,
                        grid_resolution=payload.pdp_grid_resolution,
                        target_class=payload.target_class,
                    )
                elif m == ExplanationMethodId.ICE.value:
                    feat = payload.ice_feature or ctx.input_features[0]
                    sections["ice"] = compute_ice(
                        ctx,
                        sel,
                        feature=feat,
                        grid_resolution=payload.pdp_grid_resolution,
                        max_curves=payload.ice_max_curves,
                        centered=payload.ice_centered,
                        target_class=payload.target_class,
                        random_state=payload.random_state,
                    )
        except ExplainabilityDependencyError as exc:
            raise ServiceError(
                str(exc), code="OPTIONAL_DEPENDENCY_MISSING", status_code=422
            ) from exc
        except (
            ExplainabilityCompatibilityError,
            ExplainabilityConfigError,
            ExplainabilityDataError,
        ) as exc:
            raise ServiceError(
                str(exc), code="EXPLAINABILITY_INVALID_REQUEST", status_code=422
            ) from exc

        insights = generate_explanation_insights(
            native_importance=sections.get("native_importance"),
            linear_coefficients=sections.get("linear_coefficients"),
            permutation_importance=sections.get("permutation_importance"),
            shap_global=sections.get("shap"),
            ice=sections.get("ice"),
        )

        dep_versions = _collect_dependency_versions()
        lineage_list = lineage.to_list()
        sel_meta = sel.to_metadata()
        params_dict = payload.model_dump(mode="json")

        payload_blob = json.dumps(
            {
                "sections": sections,
                "feature_lineage": lineage_list,
            },
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        stored_blob = self._storage.save_stream(
            self.RESULTS_STORAGE_CATEGORY,
            io.BytesIO(payload_blob),
            extension=".json",
        )

        duration = round(max(0.0, time.monotonic() - elapsed_start), 4)
        completed_at = utc_now()

        try:
            if existing_record_id is not None:
                with self._db.session_scope() as session:
                    repo = SQLAlchemyExplainabilityRepository(session)
                    rec = repo.get(existing_record_id)
                    if rec is None:
                        raise ServiceError(
                            f"Explainability run '{existing_record_id}' not found.",
                            code="EXPLAINABILITY_RUN_NOT_FOUND",
                            status_code=404,
                        )
                    repo.update_fields(
                        rec,
                        status="completed",
                        available_sections_json=json.dumps(sorted(sections.keys())),
                        data_selection_json=json.dumps(sel_meta),
                        feature_lineage_json=json.dumps(lineage_list),
                        insights_json=json.dumps(insights),
                        evaluation_context_json=json.dumps(ev_ctx) if ev_ctx is not None else None,
                        warnings_json=json.dumps(warnings),
                        dependency_versions_json=json.dumps(dep_versions),
                        results_storage_key=stored_blob.storage_key,
                        results_sha256=stored_blob.sha256_checksum,
                        duration_seconds=duration,
                        completed_at=completed_at,
                    )
                    return self._record_to_summary(rec)

            record = ExplainabilityRun(
                id=run_id,
                dataset_id=ctx.dataset_id,
                experiment_id=ctx.experiment_id,
                evaluation_id=payload.evaluation_id,
                artifact_id=resolved_art_id,
                artifact_source=resolved_art_src,
                model_id=ctx.model_id,
                model_display_name=ctx.display_name,
                problem_type=ctx.problem_type,
                split_id=ctx.split_id,
                status="completed",
                requested_methods_json=json.dumps(list(payload.methods)),
                available_sections_json=json.dumps(sorted(sections.keys())),
                data_selection_json=json.dumps(sel_meta),
                parameters_json=json.dumps(params_dict),
                feature_lineage_json=json.dumps(lineage_list),
                insights_json=json.dumps(insights),
                evaluation_context_json=json.dumps(ev_ctx) if ev_ctx is not None else None,
                warnings_json=json.dumps(warnings),
                dependency_versions_json=json.dumps(dep_versions),
                results_storage_key=stored_blob.storage_key,
                results_sha256=stored_blob.sha256_checksum,
                duration_seconds=duration,
                started_at=now,
                completed_at=completed_at,
            )
            with self._db.session_scope() as session:
                repo = SQLAlchemyExplainabilityRepository(session)
                repo.create(record)
                return self._record_to_summary(record)
        except Exception:
            self._storage.delete_file(self.RESULTS_STORAGE_CATEGORY, stored_blob.storage_key)
            raise

    def get_run_status(self, run_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
            if rec is None:
                raise ServiceError(
                    f"Explainability run '{run_id}' was not found.",
                    code="EXPLAINABILITY_RUN_NOT_FOUND",
                    status_code=404,
                )
            return {
                "run_id": rec.id,
                "status": rec.status,
                "available_sections": _json_loads(rec.available_sections_json, []),
                "cancel_requested": rec.cancel_requested,
                "duration_seconds": rec.duration_seconds,
                "error_message": rec.error_message,
            }

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        if self._job_manager is None:
            raise ServiceError(
                "Background job manager unavailable.", code="NO_JOB_MANAGER", status_code=500
            )
        new_status = self._job_manager.request_cancel(run_id)
        if new_status == "not_found":
            raise ServiceError(
                f"Explainability run '{run_id}' was not found.",
                code="EXPLAINABILITY_RUN_NOT_FOUND",
                status_code=404,
            )
        return {"run_id": run_id, "status": new_status}

    @staticmethod
    def _record_to_summary(rec: ExplainabilityRun) -> dict[str, Any]:
        return {
            "run_id": rec.id,
            "artifact_id": rec.artifact_id,
            "artifact_source": rec.artifact_source,
            "evaluation_id": rec.evaluation_id,
            "evaluation_context": _json_loads(rec.evaluation_context_json, None),
            "model_id": rec.model_id,
            "model_display_name": rec.model_display_name,
            "problem_type": rec.problem_type,
            "dataset_id": rec.dataset_id,
            "experiment_id": rec.experiment_id,
            "split_id": rec.split_id,
            "status": rec.status,
            "requested_methods": _json_loads(rec.requested_methods_json, []),
            "available_sections": _json_loads(rec.available_sections_json, []),
            "data_selection": _json_loads(rec.data_selection_json, {}),
            "feature_lineage": _json_loads(rec.feature_lineage_json, []),
            "insights": _json_loads(rec.insights_json, []),
            "warnings": _json_loads(rec.warnings_json, []),
            "error_message": rec.error_message,
            "duration_seconds": rec.duration_seconds,
            "dependency_versions": _json_loads(rec.dependency_versions_json, {}),
            "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
            "created_at": rec.created_at.astimezone(UTC).isoformat(),
        }

    def _load_sections_blob(self, rec: ExplainabilityRun) -> dict[str, Any]:
        if not rec.results_storage_key or not rec.results_sha256:
            return {}
        try:
            with self._storage.open_file(
                self.RESULTS_STORAGE_CATEGORY, rec.results_storage_key
            ) as fh:
                raw = fh.read()
        except StorageError as exc:
            raise ServiceError(
                "Persisted explainability results are unavailable in storage.",
                code="EXPLAINABILITY_RESULTS_MISSING",
                status_code=404,
            ) from exc
        if hashlib.sha256(raw).hexdigest() != rec.results_sha256:
            raise ServiceError(
                "Explainability results SHA-256 verification failed.",
                code="EXPLAINABILITY_INTEGRITY_ERROR",
                status_code=409,
            )
        parsed = json.loads(raw.decode("utf-8"))
        return dict(parsed.get("sections") or {})

    def list_runs(
        self,
        *,
        dataset_id: str | None = None,
        experiment_id: str | None = None,
        artifact_id: str | None = None,
        evaluation_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            repo = SQLAlchemyExplainabilityRepository(session)
            items, total = repo.list_runs(
                dataset_id=dataset_id,
                experiment_id=experiment_id,
                artifact_id=artifact_id,
                evaluation_id=evaluation_id,
                status=status,
                limit=limit,
                offset=offset,
            )
            return {
                "items": [self._record_to_summary(item) for item in items],
                "pagination": {
                    "total": total,
                    "limit": limit,
                    "offset": offset,
                    "has_more": (offset + len(items)) < total,
                },
            }

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
            if rec is None:
                raise ServiceError(
                    f"Explainability run '{run_id}' was not found.",
                    code="EXPLAINABILITY_RUN_NOT_FOUND",
                    status_code=404,
                )
            return self._record_to_summary(rec)

    def get_run_section(self, run_id: str, section_keys: tuple[str, ...]) -> dict[str, Any]:
        with self._db.session_scope() as session:
            rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
            if rec is None:
                raise ServiceError(
                    f"Explainability run '{run_id}' was not found.",
                    code="EXPLAINABILITY_RUN_NOT_FOUND",
                    status_code=404,
                )
            summary = self._record_to_summary(rec)
            sections = self._load_sections_blob(rec)
        found = {k: sections[k] for k in section_keys if k in sections}
        if not found:
            raise ServiceError(
                f"Requested section(s) {list(section_keys)} were not computed in run '{run_id}'.",
                code="EXPLAINABILITY_SECTION_NOT_FOUND",
                status_code=404,
            )
        return {
            "run_id": run_id,
            "artifact_id": summary["artifact_id"],
            "model_id": summary["model_id"],
            "problem_type": summary["problem_type"],
            "results": found,
            "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
        }

    def explain_local(self, payload: LocalExplanationRequest) -> dict[str, Any]:
        if (payload.row_index is None) == (payload.feature_values is None):
            raise ServiceError(
                "Provide exactly one of `row_index` or `feature_values`.",
                code="INVALID_LOCAL_INPUT",
                status_code=422,
            )
        resolved_art_id, resolved_art_src, ev_ctx, ev_warnings = self._resolve_evaluation_record(
            evaluation_id=payload.evaluation_id,
            artifact_id=payload.artifact_id,
            artifact_source=payload.artifact_source,
        )
        ctx, df, manifest = self._load_artifact_and_data(
            artifact_id=resolved_art_id, artifact_source=resolved_art_src
        )
        try:
            sel = select_explanation_data(
                df,
                ctx,
                manifest,
                background_partition=payload.background_partition,
                explain_partition="train",
                background_sample_size=payload.background_sample_size,
                explain_sample_size=1,
                random_state=payload.random_state,
            )
            if payload.row_index is not None:
                obs_df, source_partition = select_single_observation(
                    df, ctx, manifest, row_index=payload.row_index
                )
            else:
                obs_df = validate_manual_observation(ctx, payload.feature_values or {})
                source_partition = "manual_input"

            if payload.method == "lime":
                result = compute_lime_explanation(
                    ctx,
                    obs_df,
                    sel.background_X,
                    num_features=payload.lime_num_features,
                    num_samples=payload.lime_num_samples,
                    target_class=payload.target_class,
                    random_state=payload.random_state,
                )
            else:
                result = explain_local_prediction(
                    ctx,
                    obs_df,
                    sel.background_X,
                    method=payload.method,
                    target_class=payload.target_class,
                    random_state=payload.random_state,
                )
                result["insights"] = generate_explanation_insights(local_explanation=result)
        except ExplainabilityDependencyError as exc:
            raise ServiceError(
                str(exc), code="OPTIONAL_DEPENDENCY_MISSING", status_code=422
            ) from exc
        except (
            ExplainabilityCompatibilityError,
            ExplainabilityConfigError,
            ExplainabilityDataError,
        ) as exc:
            raise ServiceError(
                str(exc), code="EXPLAINABILITY_INVALID_REQUEST", status_code=422
            ) from exc

        result["observation_source"] = source_partition
        result["row_index"] = payload.row_index
        result["artifact_id"] = resolved_art_id
        result["evaluation_id"] = payload.evaluation_id
        result["evaluation_context"] = ev_ctx
        if ev_warnings:
            result["warnings"] = list(result.get("warnings") or []) + ev_warnings
        return result

    def export_run_report(self, run_id: str, *, fmt: str = "json") -> tuple[str, str, str]:
        with self._db.session_scope() as session:
            rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
            if rec is None:
                raise ServiceError(
                    f"Explainability run '{run_id}' was not found.",
                    code="EXPLAINABILITY_RUN_NOT_FOUND",
                    status_code=404,
                )
            summary = self._record_to_summary(rec)
            sections = self._load_sections_blob(rec)
        full_rec = {**summary, "sections": sections}
        try:
            return generate_explainability_report(full_rec, fmt=fmt)
        except ExplainabilityConfigError as exc:
            raise ServiceError(str(exc), code="INVALID_EXPORT_FORMAT", status_code=422) from exc

    def export_combined_report(self, run_id: str, *, fmt: str = "json") -> tuple[str, str, str]:
        with self._db.session_scope() as session:
            rec = SQLAlchemyExplainabilityRepository(session).get(run_id)
            if rec is None:
                raise ServiceError(
                    f"Explainability run '{run_id}' was not found.",
                    code="EXPLAINABILITY_RUN_NOT_FOUND",
                    status_code=404,
                )
            if not rec.evaluation_id:
                raise ServiceError(
                    "Combined report requires an explainability run linked to a Milestone 9 evaluation.",
                    code="MISSING_EVALUATION_LINK",
                    status_code=422,
                )
            ev = SQLAlchemyEvaluationRepository(session).get(rec.evaluation_id)
            if ev is None:
                raise ServiceError(
                    f"Linked evaluation '{rec.evaluation_id}' was not found.",
                    code="EVALUATION_NOT_FOUND",
                    status_code=404,
                )
            summary = self._record_to_summary(rec)
            sections = self._load_sections_blob(rec)
            ev_dict = {
                "id": ev.id,
                "evaluation_source": ev.evaluation_source,
                "primary_metric": ev.primary_metric,
                "primary_metric_value": ev.primary_metric_value,
                "metrics_summary": _json_loads(ev.metrics_summary_json, None),
                "threshold_config": _json_loads(ev.threshold_config_json, None),
                "calibration_config": _json_loads(ev.calibration_config_json, None),
            }
        full_rec = {**summary, "sections": sections}
        try:
            return generate_combined_evaluation_explainability_report(ev_dict, full_rec, fmt=fmt)
        except ExplainabilityConfigError as exc:
            raise ServiceError(str(exc), code="INVALID_EXPORT_FORMAT", status_code=422) from exc
