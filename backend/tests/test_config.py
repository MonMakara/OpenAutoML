"""Tests for environment-driven backend configuration."""

import pytest

from app.core.config import load_settings


def test_load_settings_defaults(monkeypatch):
    for var in (
        "OPENAUTOML_ENV",
        "OPENAUTOML_DEBUG",
        "OPENAUTOML_LOG_LEVEL",
        "OPENAUTOML_CORS_ORIGINS",
        "OPENAUTOML_STORAGE_DIR",
        "OPENAUTOML_MAX_UPLOAD_SIZE_MB",
        "OPENAUTOML_MAX_DATASET_ROWS",
        "OPENAUTOML_MAX_DATASET_COLUMNS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings()

    assert settings.environment == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.max_upload_size_mb == 50
    assert settings.max_dataset_rows == 200_000
    assert settings.max_dataset_columns == 500
    assert "http://localhost:5173" in settings.cors_origins


def test_load_settings_reads_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAUTOML_ENV", "test")
    monkeypatch.setenv("OPENAUTOML_DEBUG", "true")
    monkeypatch.setenv("OPENAUTOML_LOG_LEVEL", "warning")
    monkeypatch.setenv(
        "OPENAUTOML_CORS_ORIGINS", "https://app.example.com, https://admin.example.com"
    )
    monkeypatch.setenv("OPENAUTOML_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAUTOML_MAX_UPLOAD_SIZE_MB", "10")
    monkeypatch.setenv("OPENAUTOML_MAX_DATASET_ROWS", "5000")
    monkeypatch.setenv("OPENAUTOML_MAX_DATASET_COLUMNS", "40")

    settings = load_settings()

    assert settings.environment == "test"
    assert settings.debug is True
    assert settings.log_level == "WARNING"
    assert settings.cors_origins == ("https://app.example.com", "https://admin.example.com")
    assert settings.storage_dir == tmp_path.resolve()
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024
    assert settings.max_dataset_rows == 5000
    assert settings.max_dataset_columns == 40


def test_production_forbids_debug_mode(monkeypatch):
    monkeypatch.setenv("OPENAUTOML_ENV", "production")
    monkeypatch.setenv("OPENAUTOML_DEBUG", "true")

    with pytest.raises(ValueError, match="OPENAUTOML_DEBUG"):
        load_settings()


def test_invalid_numeric_limit_raises_value_error(monkeypatch):
    monkeypatch.setenv("OPENAUTOML_MAX_UPLOAD_SIZE_MB", "0")

    with pytest.raises(ValueError, match="greater than 0"):
        load_settings()
