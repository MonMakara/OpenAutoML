"""FastAPI entry point for the OpenAutoML backend."""

from contextlib import asynccontextmanager
import logging
import math
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.dependencies import create_default_storage_service
from app.api.router import api_router
from app.core.config import Settings, ensure_storage_directories, get_settings
from app.core.database import DatabaseManager
from app.core.logging import configure_logging
from app.services.evaluation_executor import EvaluationJobManager
from app.services.exceptions import ServiceError
from app.services.explainability_executor import ExplainabilityJobManager
from app.services.optimization_executor import OptimizationJobManager
from app.services.training_executor import TrainingJobManager
from app.services.unified_job_runtime import UnifiedJobRuntime

logger = logging.getLogger(__name__)


def _sanitize_validation_detail(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) so HTTP 422 validation responses are valid JSON."""
    if isinstance(obj, float):
        return str(obj) if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_validation_detail(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_validation_detail(v) for v in obj]
    return obj


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)
    db_manager = DatabaseManager.from_settings(active_settings)
    storage_service = create_default_storage_service(active_settings)
    unified_job_runtime = UnifiedJobRuntime(
        db_manager=db_manager,
        settings=active_settings,
        storage_service=storage_service,
    )
    training_executor = TrainingJobManager(
        db_manager=db_manager,
        settings=active_settings,
        unified_runtime=unified_job_runtime,
    )
    optimization_executor = OptimizationJobManager(
        db_manager=db_manager,
        settings=active_settings,
        unified_runtime=unified_job_runtime,
    )
    evaluation_executor = EvaluationJobManager(
        db_manager=db_manager,
        settings=active_settings,
        unified_runtime=unified_job_runtime,
    )
    explainability_executor = ExplainabilityJobManager(
        db_manager=db_manager,
        settings=active_settings,
        unified_runtime=unified_job_runtime,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_storage_directories(active_settings)
        unified_report = unified_job_runtime.start()
        if unified_report is not None and unified_report.total_reconciled > 0:
            logger.warning(
                "Unified startup recovery reconciled %d interrupted, %d cancelled, %d completed job(s).",
                len(unified_report.marked_interrupted),
                len(unified_report.finalized_cancelled),
                len(unified_report.reconciled_completed),
            )
        recovered = training_executor.recover_interrupted_runs()
        if recovered > 0:
            logger.warning("Recovered %d interrupted training run(s) on startup.", recovered)
        recovered_opt = optimization_executor.recover_interrupted_runs()
        if recovered_opt > 0:
            logger.warning(
                "Recovered %d interrupted optimization run(s) on startup.", recovered_opt
            )
        recovered_eval = evaluation_executor.recover_interrupted_evaluations()
        if recovered_eval > 0:
            logger.warning("Recovered %d interrupted evaluation(s) on startup.", recovered_eval)
        recovered_xai = explainability_executor.recover_interrupted_runs()
        if recovered_xai > 0:
            logger.warning(
                "Recovered %d interrupted explainability run(s) on startup.", recovered_xai
            )
        logger.info(
            "Starting %s v%s (env=%s)",
            active_settings.app_name,
            active_settings.app_version,
            active_settings.environment,
        )
        yield
        explainability_executor.shutdown()
        evaluation_executor.shutdown()
        optimization_executor.shutdown()
        training_executor.shutdown()
        unified_job_runtime.shutdown()
        db_manager.dispose()

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=active_settings.app_description,
        debug=active_settings.debug,
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.db_manager = db_manager
    application.state.storage_service = storage_service
    application.state.unified_job_runtime = unified_job_runtime
    application.state.training_executor = training_executor
    application.state.optimization_executor = optimization_executor
    application.state.evaluation_executor = evaluation_executor
    application.state.explainability_executor = explainability_executor

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Accept", "Content-Type", "Authorization"],
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = _sanitize_validation_detail(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    @application.exception_handler(ServiceError)
    async def service_exception_handler(request: Request, exc: ServiceError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error(
                "Service error (%s) on %s %s: %s",
                exc.code,
                request.method,
                request.url.path,
                exc.message,
            )
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    application.include_router(api_router)

    @application.get("/", tags=["root"])
    def root() -> dict[str, str]:
        """Basic root endpoint with links to API health and interactive docs."""
        return {
            "message": f"Welcome to {active_settings.app_name} API",
            "version": active_settings.app_version,
            "health": "/api/health",
            "docs": "/docs",
        }

    return application


app = create_app()
