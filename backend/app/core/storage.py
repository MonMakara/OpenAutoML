"""Safe local filesystem storage abstraction with path-traversal protection."""

from pathlib import Path
import re
from uuid import uuid4

from app.core.config import Settings, get_settings

VALID_STORAGE_CATEGORIES = frozenset({"datasets", "models", "reports", "temporary"})
_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_STORAGE_KEY_PATTERN = re.compile(r"^[a-f0-9]{32}(\.[a-z0-9]{1,10})?$")


class StorageError(Exception):
    """Base error raised for unsafe or invalid storage operations."""


class InvalidStoragePathError(StorageError):
    """Raised when a requested storage path violates containment rules."""


def sanitize_filename(raw_filename: str, max_length: int = 120) -> str:
    """Sanitize a user-supplied filename for display metadata only.

    The sanitized value is intended strictly for metadata display and must
    never be used directly to construct filesystem paths.
    """
    if not raw_filename or not raw_filename.strip():
        raise StorageError("Filename cannot be empty.")

    # Strip any directory components supplied by Windows or POSIX clients.
    normalized = raw_filename.replace("\\", "/")
    basename = normalized.rsplit("/", maxsplit=1)[-1].strip()
    cleaned = _SAFE_FILENAME_PATTERN.sub("_", basename).lstrip(".")

    if not cleaned:
        raise StorageError("Filename contains no valid characters.")

    if len(cleaned) > max_length:
        stem, dot, suffix = cleaned.rpartition(".")
        if dot and stem and len(suffix) <= 10:
            allowed_stem = max(1, max_length - len(suffix) - 1)
            cleaned = f"{stem[:allowed_stem]}.{suffix}"
        else:
            cleaned = cleaned[:max_length]

    return cleaned


def generate_storage_key(extension: str = "") -> str:
    """Generate a random UUID-based storage key independent of user input."""
    clean_ext = extension.strip().lower()
    if clean_ext:
        if not clean_ext.startswith("."):
            clean_ext = f".{clean_ext}"
        if not re.fullmatch(r"\.[a-z0-9]{1,10}", clean_ext):
            raise StorageError(f"Invalid storage file extension: {extension!r}")
    return f"{uuid4().hex}{clean_ext}"


class LocalStorageService:
    """Containment-enforced local storage gateway for datasets, models, and reports."""

    def __init__(self, base_dir: Path | None = None) -> None:
        resolved_base = Path(base_dir) if base_dir is not None else get_settings().storage_dir
        self._base_dir = resolved_base.resolve()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "LocalStorageService":
        active = settings or get_settings()
        return cls(base_dir=active.storage_dir)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def ensure_directories(self) -> None:
        """Create all managed storage subdirectories."""
        for category in VALID_STORAGE_CATEGORIES:
            (self._base_dir / category).mkdir(parents=True, exist_ok=True)

    def _category_dir(self, category: str) -> Path:
        if category not in VALID_STORAGE_CATEGORIES:
            allowed = ", ".join(sorted(VALID_STORAGE_CATEGORIES))
            raise StorageError(f"Unknown storage category {category!r}. Allowed: {allowed}.")
        return (self._base_dir / category).resolve()

    def resolve_safe_path(self, category: str, storage_key: str) -> Path:
        """Resolve a storage key inside a category directory and reject traversal."""
        if not _SAFE_STORAGE_KEY_PATTERN.fullmatch(storage_key):
            raise InvalidStoragePathError(f"Invalid storage key format: {storage_key!r}")

        category_dir = self._category_dir(category)
        candidate = (category_dir / storage_key).resolve()

        if not candidate.is_relative_to(category_dir):
            raise InvalidStoragePathError("Resolved storage path escapes base directory.")

        return candidate

    def save_bytes(
        self,
        category: str,
        data: bytes,
        extension: str = "",
    ) -> tuple[str, Path]:
        """Persist raw bytes under a random UUID storage key inside the given category."""
        self.ensure_directories()
        storage_key = generate_storage_key(extension=extension)
        destination = self.resolve_safe_path(category, storage_key)
        destination.write_bytes(data)
        return storage_key, destination

    def delete_file(self, category: str, storage_key: str) -> bool:
        """Delete a stored file by storage key. Returns True if removed, False if missing."""
        target = self.resolve_safe_path(category, storage_key)
        if not target.exists():
            return False
        if not target.is_file():
            raise InvalidStoragePathError("Target storage path is not a regular file.")
        target.unlink()
        return True
