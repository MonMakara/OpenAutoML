"""Supervised Training REST API routes (11 endpoints, Milestones 6–7 / AML-060 & AML-070)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, status

from app.api.dependencies import get_dataset_access_service
from app.core.database import DatabaseManager
from app.core.storage import StorageService
from app.repositories.training_repository import DEFAULT_RUN_LIST_LIMIT, MAX_RUN_LIST_LIMIT
from app.schemas import ErrorResponse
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
)
from app.services.dataset_access import DatasetAccessService
from app.services.training_executor import TrainingJobManager
from app.services.training_service import ClassificationTrainingService

router = APIRouter(tags=["training"])

_COMMON_ERRORS = {
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _get_training_service(
    request: Request,
    access_service: DatasetAccessService = Depends(get_dataset_access_service),  # noqa: B008
) -> ClassificationTrainingService:
    db_manager: DatabaseManager = request.app.state.db_manager
    storage_service: StorageService = request.app.state.storage_service
    job_manager: TrainingJobManager = request.app.state.training_executor
    return ClassificationTrainingService(
        access_service=access_service,
        db_manager=db_manager,
        storage_service=storage_service,
        job_manager=job_manager,
    )


@router.get("/api/ml/classification/models")
def get_classification_models_catalog_endpoint(
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> dict[str, Any]:
    """Return authoritative classification algorithm registry, profiles, and baseline options."""
    return service.get_classification_models_catalog()


@router.get("/api/ml/regression/models")
def get_regression_models_catalog_endpoint(
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> dict[str, Any]:
    """Return authoritative regression algorithm registry, profiles, baselines, and transforms."""
    return service.get_regression_models_catalog()


@router.post(
    "/api/training/runs",
    response_model=TrainingRunDetailResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def submit_training_run_endpoint(
    payload: TrainingRunSubmitRequest,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingRunDetailResponse:
    """Validate and submit a supervised training run for non-blocking background execution."""
    return service.submit_training_run(payload)


@router.get(
    "/api/training/runs",
    response_model=TrainingRunListResponse,
    responses=_COMMON_ERRORS,
)
def list_training_runs_endpoint(
    experiment_id: Annotated[str | None, Query()] = None,
    dataset_id: Annotated[str | None, Query()] = None,
    problem_type: Annotated[str | None, Query()] = None,
    run_status: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_RUN_LIST_LIMIT)] = DEFAULT_RUN_LIST_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingRunListResponse:
    """List persisted training runs with bounded pagination and optional filtering."""
    return service.list_training_runs(
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        problem_type=problem_type,
        status=run_status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/training/runs/{run_id}",
    response_model=TrainingRunDetailResponse,
    responses=_COMMON_ERRORS,
)
def get_training_run_endpoint(
    run_id: str,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingRunDetailResponse:
    """Retrieve training run metadata, config, candidates, and artifacts."""
    return service.get_training_run(run_id)


@router.get(
    "/api/training/runs/{run_id}/status",
    response_model=TrainingRunStatusResponse,
    responses=_COMMON_ERRORS,
)
def get_training_run_status_endpoint(
    run_id: str,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingRunStatusResponse:
    """Poll genuine training execution stage, active model/fold, and elapsed time."""
    return service.get_training_status(run_id)


@router.get(
    "/api/training/runs/{run_id}/results",
    response_model=TrainingRunResultsResponse,
    responses=_COMMON_ERRORS,
)
def get_training_run_results_endpoint(
    run_id: str,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingRunResultsResponse:
    """Retrieve ranked validation/CV candidate results and comparison metadata."""
    return service.get_training_results(run_id)


@router.post(
    "/api/training/runs/{run_id}/cancel",
    response_model=TrainingCancelResponse,
    responses=_COMMON_ERRORS,
)
def cancel_training_run_endpoint(
    run_id: str,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingCancelResponse:
    """Safely request cancellation of an active training run."""
    return service.cancel_training_run(run_id)


@router.get(
    "/api/training/runs/{run_id}/candidates",
    response_model=list[TrainingCandidateSummaryResponse],
    responses=_COMMON_ERRORS,
)
def list_training_candidates_endpoint(
    run_id: str,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> list[TrainingCandidateSummaryResponse]:
    """List candidate executions within a training run."""
    return service.list_candidates(run_id)


@router.get(
    "/api/training/runs/{run_id}/candidates/{candidate_id}",
    response_model=TrainingCandidateDetailResponse,
    responses=_COMMON_ERRORS,
)
def get_training_candidate_endpoint(
    run_id: str,
    candidate_id: str,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingCandidateDetailResponse:
    """Retrieve detailed fold-level metrics, hyperparameters, and adjustments for one candidate."""
    return service.get_candidate(run_id, candidate_id)


@router.post(
    "/api/training/runs/{run_id}/refit",
    response_model=TrainingArtifactResponse,
    status_code=status.HTTP_201_CREATED,
    responses=_COMMON_ERRORS,
)
def refit_training_candidate_endpoint(
    run_id: str,
    payload: TrainingRefitRequest,
    service: ClassificationTrainingService = Depends(_get_training_service),  # noqa: B008
) -> TrainingArtifactResponse:
    """Refit a selected candidate on permitted development partitions and persist trusted artifact."""
    return service.refit_candidate(run_id, payload)
