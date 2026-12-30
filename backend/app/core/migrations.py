"""Alembic migration helpers for development, CLI, and automated testing."""

from pathlib import Path

from alembic import command
from alembic.config import Config

from app.core.config import BACKEND_DIR, get_settings


def get_alembic_config(database_url: str | None = None) -> Config:
    """Build an Alembic Config pointing at backend/alembic with the target DB URL."""
    alembic_ini = BACKEND_DIR / "alembic.ini"
    alembic_dir = BACKEND_DIR / "alembic"

    config = Config(str(alembic_ini))
    config.set_main_option("script_location", str(alembic_dir))
    config.set_main_option(
        "sqlalchemy.url",
        database_url if database_url is not None else get_settings().resolved_database_url,
    )
    return config


def upgrade_to_head(database_url: str | None = None) -> None:
    """Apply all pending Alembic migrations up to head."""
    config = get_alembic_config(database_url=database_url)
    command.upgrade(config, "head")


def downgrade_to_base(database_url: str | None = None) -> None:
    """Revert Alembic migrations back to base (for test verification only)."""
    config = get_alembic_config(database_url=database_url)
    command.downgrade(config, "base")


def get_versions_dir() -> Path:
    """Return the directory containing Alembic migration scripts."""
    return BACKEND_DIR / "alembic" / "versions"
