"""Tests for SQLAlchemy database foundation, SQLite PRAGMAs, transactions, and Alembic setup."""

import pytest
from sqlalchemy import text

from app.core.config import load_settings
from app.core.database import DatabaseError, DatabaseManager, create_db_engine
from app.core.migrations import upgrade_to_head


def test_database_url_defaults_inside_storage_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAUTOML_DATABASE_URL", raising=False)
    monkeypatch.setenv("OPENAUTOML_STORAGE_DIR", str(tmp_path))

    settings = load_settings()

    expected_path = (tmp_path / "openautoml.db").resolve()
    assert settings.resolved_database_url == f"sqlite:///{expected_path}"


def test_database_manager_health_check_and_sqlite_pragmas(tmp_path):
    db_file = tmp_path / "nested" / "test.db"
    manager = DatabaseManager(f"sqlite:///{db_file}", sqlite_busy_timeout_ms=6000)

    try:
        assert manager.check_connection() is True
        assert db_file.exists()

        with manager.engine.connect() as conn:
            foreign_keys = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
            journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar_one()
            busy_timeout = conn.execute(text("PRAGMA busy_timeout")).scalar_one()

        assert foreign_keys == 1
        assert str(journal_mode).lower() == "wal"
        assert busy_timeout == 6000
    finally:
        manager.dispose()


def test_in_memory_database_session_commit_and_rollback():
    manager = DatabaseManager("sqlite:///:memory:")
    try:
        with manager.session_scope() as session:
            session.execute(text("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            session.execute(text("INSERT INTO items (name) VALUES (:name)"), {"name": "alpha"})

        with pytest.raises(RuntimeError, match="abort"):
            with manager.session_scope() as session:
                session.execute(text("INSERT INTO items (name) VALUES (:name)"), {"name": "beta"})
                raise RuntimeError("abort")

        with manager.session_scope() as session:
            rows = session.execute(text("SELECT name FROM items")).scalars().all()
            assert rows == ["alpha"]
    finally:
        manager.dispose()


def test_sqlalchemy_error_rolls_back_and_raises_database_error():
    manager = DatabaseManager("sqlite:///:memory:")
    try:
        with pytest.raises(DatabaseError):
            with manager.session_scope() as session:
                session.execute(text("SELECT * FROM table_that_does_not_exist"))
    finally:
        manager.dispose()


def test_empty_database_url_raises_database_error():
    with pytest.raises(DatabaseError, match="empty"):
        create_db_engine("   ")


def test_alembic_upgrade_to_head_runs_against_isolated_test_db(tmp_path):
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file}"

    upgrade_to_head(database_url=db_url)

    assert db_file.exists()
