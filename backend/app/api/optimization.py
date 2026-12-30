"""Hyperparameter Optimization REST API routes (14 endpoints, Milestone 8 / AML-080)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response, status

from app.api.dependencies import get_dataset_access_service
from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.repositories.optimization_repository import (
    DEFAULT_OPT_LIST_LIMIT,
    DEFAULT_TRIAL_LIST_LIMIT,
    MAX_OPT_LIST_LIMIT,
    MAX_TRIAL_LIST_LIMIT,
)
from app.schemas import ErrorResponse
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
    OptimizationTrialDetailResponse,
    OptimizationTrialListResponse,
)
from app.services.dataset_access import DatasetAccessService
from app.services.optimization_executor import OptimizationJobManager
from app.services.optimization_service import OptimizationService

router = APIRouter(tags=["optimization"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_optimization_service(
    request: Request,
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
) -> OptimizationService:
    db_manager: DatabaseManager = request.app.state.db_manager
    storage_service: StorageService = request.app.state.storage_service
    job_manager: OptimizationJobManager = request.app.state.optimization_executor
    return OptimizationService(
        access_service=access_service,
        db_manager=db_manager,
        storage_service=storage_service,
        job_manager=job_manager,
    )


@router.get("/api/ml/optimization/methods")
def get_optimization_methods_endpoint(
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> dict[str, Any]:
    """Return authoritative optimization methods, Optuna availability, profiles & limits."""
    return service.get_optimization_methods_catalog()


@router.get(
    "/api/ml/models/{model_id}/search-space",
    responses=_COMMON_ERRORS,
)
def get_model_search_space_endpoint(
    model_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> dict[str, Any]:
    """Return authoritative validated hyperparameter search space for a model."""
    return service.get_model_search_space_payload(model_id)


@router.post(
    "/api/optimization/runs",
    response_model=OptimizationRunDetailResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def submit_optimization_run_endpoint(
    payload: OptimizationRunSubmitRequest,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationRunDetailResponse:
    """Validate and submit a non-blocking hyperparameter optimization run."""
    return service.submit_optimization_run(payload)


@router.get(
    "/api/optimization/runs",
    response_model=OptimizationRunListResponse,
    responses=_COMMON_ERRORS,
)
def list_optimization_runs_endpoint(
    experiment_id: Annotated[str | None, Query()] = None,
    dataset_id: Annotated[str | None, Query()] = None,
    problem_type: Annotated[str | None, Query()] = None,
    run_status: Annotated[str | None, Query(alias="status")] = None,
    method: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_OPT_LIST_LIMIT)] = DEFAULT_OPT_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationRunListResponse:
    """List persisted hyperparameter optimization runs with bounded pagination & filters."""
    return service.list_optimization_runs(
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        problem_type=problem_type,
        status=run_status,
        method=method,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/optimization/runs/{run_id}",
    response_model=OptimizationRunDetailResponse,
    responses=_COMMON_ERRORS,
)
def get_optimization_run_endpoint(
    run_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationRunDetailResponse:
    """Retrieve immutable optimization run metadata, config, work estimate & artifacts."""
    return service.get_optimization_run(run_id)


@router.get(
    "/api/optimization/runs/{run_id}/status",
    response_model=OptimizationRunStatusResponse,
    responses=_COMMON_ERRORS,
)
def get_optimization_status_endpoint(
    run_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationRunStatusResponse:
    """Poll genuine optimization execution progress, counts, best score & elapsed time."""
    return service.get_optimization_status(run_id)


@router.get(
    "/api/optimization/runs/{run_id}/trials",
    response_model=OptimizationTrialListResponse,
    responses=_COMMON_ERRORS,
)
def list_optimization_trials_endpoint(
    run_id: str,
    model_id: Annotated[str | None, Query()] = None,
    trial_status: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_TRIAL_LIST_LIMIT)] = DEFAULT_TRIAL_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationTrialListResponse:
    """List trials for an optimization run with pagination and model/status filtering."""
    return service.list_trials(
        run_id,
        model_id=model_id,
        status=trial_status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/optimization/runs/{run_id}/trials/{trial_id}",
    response_model=OptimizationTrialDetailResponse,
    responses=_COMMON_ERRORS,
)
def get_optimization_trial_endpoint(
    run_id: str,
    trial_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationTrialDetailResponse:
    """Retrieve fold-level details, effective parameters, and diagnostics for one trial."""
    return service.get_trial(run_id, trial_id)


@router.get(
    "/api/optimization/runs/{run_id}/results",
    response_model=OptimizationRunResultsResponse,
    responses=_COMMON_ERRORS,
)
def get_optimization_results_endpoint(
    run_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationRunResultsResponse:
    """Retrieve ranked trials, default vs. optimized comparisons, history, importance & artifacts."""
    return service.get_optimization_results(run_id)


@router.post(
    "/api/optimization/runs/{run_id}/cancel",
    response_model=OptimizationCancelResponse,
    responses=_COMMON_ERRORS,
)
def cancel_optimization_run_endpoint(
    run_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationCancelResponse:
    """Safely request cancellation of an active optimization run."""
    return service.cancel_optimization_run(run_id)


@router.post(
    "/api/optimization/runs/{run_id}/resume",
    response_model=OptimizationResumeResponse,
    responses=_COMMON_ERRORS,
)
def resume_optimization_run_endpoint(
    run_id: str,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationResumeResponse:
    """Continue remaining trials of an interrupted or cancelled optimization run."""
    return service.resume_optimization_run(run_id)


@router.post(
    "/api/optimization/runs/{run_id}/refit",
    response_model=OptimizationArtifactResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def refit_optimization_trial_endpoint(
    run_id: str,
    payload: OptimizationRefitRequest,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> OptimizationArtifactResponse:
    """Refit an eligible trial strictly on permitted development data and save SHA-256 artifact."""
    return service.refit_trial(run_id, payload)


@router.get(
    "/api/optimization/runs/{run_id}/export",
    responses=_COMMON_ERRORS,
)
def export_optimization_run_endpoint(
    run_id: str,
    export_format: Annotated[str, Query(alias="format")] = "json",
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> Response:
    """Export optimization summary & hyperparameters as strict JSON or formula-safe CSV."""
    content, media_type, filename = service.export_optimization_run(
        run_id, export_format=export_format
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/api/optimization/configs/validate-import",
    responses=_COMMON_ERRORS,
)
def validate_portable_optimization_config_endpoint(
    payload: OptimizationImportValidateRequest,
    service: OptimizationService = Depends(_get_optimization_service),  # noqa: B008
) -> dict[str, Any]:
    """Safely validate an imported JSON optimization configuration without code execution."""
    return service.validate_portable_config_import(payload)
