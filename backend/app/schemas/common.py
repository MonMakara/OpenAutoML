"""Shared API response contracts (errors and pagination)."""

from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Standard JSON error payload returned across OpenAutoML API endpoints."""

    detail: str
    code: str | None = None
    errors: list[dict[str, Any]] | None = None


class PaginationMeta(BaseModel):
    """Bounded pagination metadata for collection endpoints."""

    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool
