"""Environment-driven application configuration and storage paths."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

APP_NAME = "OpenAutoML"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = "An open-source Automated Machine Learning platform for tabular datasets."

# Resolve paths relative to the repository root so no personal paths are hardcoded.
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

ALLOWED_DATASET_EXTENSIONS = frozenset({".csv", ".xlsx"})
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
VALID_ENVIRONMENTS = frozenset({"development", "test", "production"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse a boolean environment variable safely."""
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean configuration value: {value!r}")


def _parse_positive_int(name: str, default: int) -> int:
    """Parse a positive integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than 0, got {parsed}")
    return parsed


def _parse_positive_float(name: str, default: float) -> float:
    """Parse a positive float environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than 0, got {parsed}")
    return parsed


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated CORS origins string."""
    if raw is None or not raw.strip():
        return DEFAULT_CORS_ORIGINS
    origins = tuple(origin.strip() for origin in raw.split(",") if origin.strip())
    if not origins:
        return DEFAULT_CORS_ORIGINS
    return origins


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    app_name: str = APP_NAME
    app_version: str = APP_VERSION
    app_description: str = APP_DESCRIPTION
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    storage_dir: Path = PROJECT_ROOT / "storage"
    database_url: str = ""
    database_echo: bool = False
    sqlite_busy_timeout_ms: int = 5000
    max_upload_size_mb: int = 50
    max_total_storage_mb: int = 1024
    max_dataset_rows: int = 200_000
    max_dataset_columns: int = 500
    max_xlsx_uncompressed_mb: int = 250
    max_xlsx_zip_members: int = 500
    max_xlsx_compression_ratio: float = 100.0

    @property
    def resolved_database_url(self) -> str:
        """Return configured database URL or default local SQLite path inside storage_dir."""
        if self.database_url:
            return self.database_url
        db_path = (self.storage_dir / "openautoml.db").resolve()
        return f"sqlite:///{db_path}"

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.storage_dir / "reports"

    @property
    def temporary_dir(self) -> Path:
        return self.storage_dir / "temporary"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def max_total_storage_bytes(self) -> int:
        return self.max_total_storage_mb * 1024 * 1024

    @property
    def max_xlsx_uncompressed_bytes(self) -> int:
        return self.max_xlsx_uncompressed_mb * 1024 * 1024


def load_settings() -> Settings:
    """Load and validate application settings from process environment variables."""
    environment = os.getenv("OPENAUTOML_ENV", "development").strip().lower()
    if environment not in VALID_ENVIRONMENTS:
        allowed = ", ".join(sorted(VALID_ENVIRONMENTS))
        raise ValueError(f"OPENAUTOML_ENV must be one of ({allowed}), got {environment!r}")

    debug = _parse_bool(os.getenv("OPENAUTOML_DEBUG"), default=False)
    if environment == "production" and debug:
        raise ValueError("OPENAUTOML_DEBUG cannot be enabled when OPENAUTOML_ENV=production.")

    log_level = os.getenv("OPENAUTOML_LOG_LEVEL", "INFO").strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        allowed = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ValueError(f"OPENAUTOML_LOG_LEVEL must be one of ({allowed}), got {log_level!r}")

    storage_override = os.getenv("OPENAUTOML_STORAGE_DIR", "").strip()
    storage_dir = (
        Path(storage_override).expanduser().resolve()
        if storage_override
        else PROJECT_ROOT / "storage"
    )

    database_url = os.getenv("OPENAUTOML_DATABASE_URL", "").strip()
    database_echo = _parse_bool(os.getenv("OPENAUTOML_DATABASE_ECHO"), default=False)
    sqlite_busy_timeout_ms = _parse_positive_int("OPENAUTOML_SQLITE_BUSY_TIMEOUT_MS", 5000)

    return Settings(
        environment=environment,
        debug=debug,
        log_level=log_level,
        cors_origins=_parse_cors_origins(os.getenv("OPENAUTOML_CORS_ORIGINS")),
        storage_dir=storage_dir,
        database_url=database_url,
        database_echo=database_echo,
        sqlite_busy_timeout_ms=sqlite_busy_timeout_ms,
        max_upload_size_mb=_parse_positive_int("OPENAUTOML_MAX_UPLOAD_SIZE_MB", 50),
        max_total_storage_mb=_parse_positive_int("OPENAUTOML_MAX_TOTAL_STORAGE_MB", 1024),
        max_dataset_rows=_parse_positive_int("OPENAUTOML_MAX_DATASET_ROWS", 200_000),
        max_dataset_columns=_parse_positive_int("OPENAUTOML_MAX_DATASET_COLUMNS", 500),
        max_xlsx_uncompressed_mb=_parse_positive_int("OPENAUTOML_MAX_XLSX_UNCOMPRESSED_MB", 250),
        max_xlsx_zip_members=_parse_positive_int("OPENAUTOML_MAX_XLSX_ZIP_MEMBERS", 500),
        max_xlsx_compression_ratio=_parse_positive_float(
            "OPENAUTOML_MAX_XLSX_COMPRESSION_RATIO", 100.0
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return load_settings()


# Backward-compatible module defaults resolved from current settings.
_default_settings = get_settings()
STORAGE_DIR = _default_settings.storage_dir
DATASETS_DIR = _default_settings.datasets_dir
MODELS_DIR = _default_settings.models_dir
REPORTS_DIR = _default_settings.reports_dir
TEMPORARY_DIR = _default_settings.temporary_dir
MAX_UPLOAD_SIZE_MB = _default_settings.max_upload_size_mb
MAX_UPLOAD_SIZE_BYTES = _default_settings.max_upload_size_bytes
MAX_TOTAL_STORAGE_BYTES = _default_settings.max_total_storage_bytes
MAX_DATASET_ROWS = _default_settings.max_dataset_rows
MAX_DATASET_COLUMNS = _default_settings.max_dataset_columns
MAX_XLSX_UNCOMPRESSED_BYTES = _default_settings.max_xlsx_uncompressed_bytes
MAX_XLSX_ZIP_MEMBERS = _default_settings.max_xlsx_zip_members
MAX_XLSX_COMPRESSION_RATIO = _default_settings.max_xlsx_compression_ratio
CORS_ORIGINS = list(_default_settings.cors_origins)


def ensure_storage_directories(settings: Settings | None = None) -> None:
    """Create local storage directories if they do not already exist."""
    active = settings or get_settings()
    for directory in (
        active.datasets_dir,
        active.models_dir,
        active.reports_dir,
        active.temporary_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
