"""Health check endpoints."""

from fastapi import APIRouter

from app.core.config import APP_NAME, APP_VERSION

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return service health metadata for monitoring and frontend checks."""
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
    }
