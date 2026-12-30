"""SQLAlchemy database engine, session lifecycle, and transaction management."""

from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache
import logging
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, MetaData, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Consistent constraint naming convention enables safe Alembic batch migrations
# on SQLite and clean portability to PostgreSQL.
NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base declarative class shared by all OpenAutoML ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class DatabaseError(Exception):
    """Base error for database configuration, connection, or transaction failures."""


class DatabaseConnectionError(DatabaseError):
    """Raised when the application cannot establish a healthy database connection."""


def _is_sqlite_memory_url(database_url: str) -> bool:
    url = make_url(database_url)
    return url.get_backend_name() == "sqlite" and (
        url.database is None or url.database == ":memory:"
    )


def create_db_engine(
    database_url: str,
    *,
    echo: bool = False,
    sqlite_busy_timeout_ms: int = 5000,
) -> Engine:
    """Create a configured SQLAlchemy Engine supporting SQLite now and PostgreSQL later."""
    if not database_url or not database_url.strip():
        raise DatabaseError("Database URL cannot be empty.")

    try:
        url = make_url(database_url)
    except Exception as exc:
        raise DatabaseError(f"Invalid database URL: {exc}") from exc

    backend = url.get_backend_name()
    engine_kwargs: dict[str, Any] = {
        "echo": echo,
        "future": True,
        "pool_pre_ping": True,
    }

    is_memory_sqlite = _is_sqlite_memory_url(database_url)
    if backend == "sqlite":
        if not is_memory_sqlite and url.database:
            Path(url.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        engine_kwargs["connect_args"] = {
            "check_same_thread": False,
            "timeout": max(sqlite_busy_timeout_ms / 1000.0, 1.0),
        }
        if is_memory_sqlite:
            engine_kwargs["poolclass"] = StaticPool

    engine = create_engine(database_url, **engine_kwargs)

    if backend == "sqlite":

        @event.listens_for(engine, "connect")
        def _configure_sqlite_connection(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute(f"PRAGMA busy_timeout={int(sqlite_busy_timeout_ms)}")
                if not is_memory_sqlite:
                    cursor.execute("PRAGMA journal_mode=WAL")
            finally:
                cursor.close()

    return engine


class DatabaseManager:
    """Manages engine lifecycle, session creation, and explicit transaction boundaries."""

    def __init__(
        self,
        database_url: str,
        *,
        echo: bool = False,
        sqlite_busy_timeout_ms: int = 5000,
    ) -> None:
        self._database_url = database_url
        self._engine = create_db_engine(
            database_url,
            echo=echo,
            sqlite_busy_timeout_ms=sqlite_busy_timeout_ms,
        )
        self._session_factory = sessionmaker(
            bind=self._engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "DatabaseManager":
        active = settings or get_settings()
        return cls(
            database_url=active.resolved_database_url,
            echo=active.database_echo,
            sqlite_busy_timeout_ms=active.sqlite_busy_timeout_ms,
        )

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def database_url(self) -> str:
        return self._database_url

    def create_session(self) -> Session:
        """Create a new unbound SQLAlchemy Session."""
        return self._session_factory()

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional scope around a series of operations."""
        session = self.create_session()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.exception("Database transaction failed; rolled back.")
            raise DatabaseError("Database operation failed.") from exc
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_session(self) -> Generator[Session, None, None]:
        """FastAPI dependency yielding a managed database session per request."""
        session = self.create_session()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def check_connection(self) -> bool:
        """Execute a lightweight parameterized query to confirm database connectivity."""
        try:
            with self._engine.connect() as connection:
                result = connection.execute(text("SELECT 1")).scalar_one()
                return result == 1
        except SQLAlchemyError as exc:
            logger.exception("Database connectivity check failed.")
            raise DatabaseConnectionError("Unable to connect to the database.") from exc

    def dispose(self) -> None:
        """Close all pooled database connections cleanly."""
        self._engine.dispose()


@lru_cache(maxsize=1)
def get_db_manager() -> DatabaseManager:
    """Return the cached default DatabaseManager configured from Settings."""
    return DatabaseManager.from_settings()


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency providing a database session from the default DatabaseManager."""
    yield from get_db_manager().get_session()
