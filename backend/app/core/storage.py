"""Safe local filesystem storage abstraction with containment and capacity guards.

Database / Storage Consistency Protocol:
1. Upload: Stream bytes into `temporary/` (enforcing per-file and total-storage caps
   while computing SHA-256), validate contents, promote into `datasets/` using
   exclusive creation (never overwriting), and commit the DB row. If any step fails
   before DB commit succeeds, remove the temporary or promoted file in cleanup.
2. Delete: Transition the dataset row to `deleting` (or delete inside a DB transaction),
   delete the stored file via `delete_file()`, and commit. If file removal raises a
   filesystem error, keep failure logged and avoid silently leaving active records
   pointing at missing files.
3. Crash Recovery: Interrupted uploads leave only unreferenced files under `temporary/`
   which are reaped safely by `cleanup_temporary()`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
import errno
import hashlib
import os
from pathlib import Path
import re
import time
from typing import BinaryIO, Protocol, runtime_checkable
from uuid import uuid4

from app.core.config import Settings, get_settings

VALID_STORAGE_CATEGORIES = frozenset({"datasets", "models", "reports", "temporary"})
_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_STORAGE_KEY_PATTERN = re.compile(r"^[a-f0-9]{32}(\.[a-z0-9]{1,10})?$")
_CHUNK_SIZE_BYTES = 64 * 1024


class StorageError(Exception):
    """Base error raised for unsafe or invalid storage operations."""


class InvalidStoragePathError(StorageError):
    """Raised when a requested storage path violates containment or symlink rules."""


class StorageFileNotFoundError(StorageError):
    """Raised when a requested stored file does not exist."""


class StorageCapacityError(StorageError):
    """Raised when a file exceeds size limits, storage quota, or free disk space."""


class StoragePermissionError(StorageError):
    """Raised when the filesystem denies access to a storage operation."""


class StorageConflictError(StorageError):
    """Raised when an operation would overwrite an existing storage object."""


@dataclass(frozen=True)
class StoredFileMetadata:
    """API-safe metadata describing a stored file (never exposes absolute OS paths)."""

    category: str
    storage_key: str
    size_bytes: int
    sha256_checksum: str
    modified_at: datetime


@runtime_checkable
class StorageService(Protocol):
    """Storage gateway interface enabling future object-storage backends."""

    def ensure_directories(self) -> None: ...

    def save_stream(
        self,
        category: str,
        stream: BinaryIO,
        extension: str = "",
        *,
        max_file_size_bytes: int | None = None,
    ) -> StoredFileMetadata: ...

    def save_bytes(
        self,
        category: str,
        data: bytes,
        extension: str = "",
    ) -> tuple[str, Path]: ...

    def resolve_safe_path(self, category: str, storage_key: str) -> Path: ...

    def exists(self, category: str, storage_key: str) -> bool: ...

    def open_file(self, category: str, storage_key: str) -> Iterator[BinaryIO]: ...

    def get_metadata(self, category: str, storage_key: str) -> StoredFileMetadata: ...

    def delete_file(self, category: str, storage_key: str) -> bool: ...

    def cleanup_temporary(self, max_age_seconds: int = 3600) -> int: ...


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


def _translate_os_error(exc: OSError, action: str) -> StorageError:
    """Convert low-level OS errors into structured storage domain exceptions."""
    if isinstance(exc, PermissionError) or exc.errno in {errno.EACCES, errno.EPERM}:
        return StoragePermissionError(f"Permission denied while attempting to {action}.")
    if exc.errno == errno.ENOSPC:
        return StorageCapacityError(f"Insufficient disk space while attempting to {action}.")
    if exc.errno == errno.ELOOP:
        return InvalidStoragePathError(
            f"Symbolic links are not permitted while attempting to {action}."
        )
    if exc.errno == errno.EEXIST:
        return StorageConflictError(f"Storage object already exists while attempting to {action}.")
    return StorageError(f"Filesystem error while attempting to {action}.")


class LocalStorageService:
    """Containment-enforced local storage gateway for datasets, models, and reports."""

    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        max_file_size_bytes: int | None = None,
        max_total_storage_bytes: int | None = None,
    ) -> None:
        settings = get_settings()
        resolved_base = Path(base_dir) if base_dir is not None else settings.storage_dir
        self._base_dir = resolved_base.resolve()
        self._max_file_size_bytes = (
            max_file_size_bytes
            if max_file_size_bytes is not None
            else settings.max_upload_size_bytes
        )
        self._max_total_storage_bytes = (
            max_total_storage_bytes
            if max_total_storage_bytes is not None
            else settings.max_total_storage_bytes
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "LocalStorageService":
        active = settings or get_settings()
        return cls(
            base_dir=active.storage_dir,
            max_file_size_bytes=active.max_upload_size_bytes,
            max_total_storage_bytes=active.max_total_storage_bytes,
        )

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def ensure_directories(self) -> None:
        """Create all managed storage subdirectories."""
        try:
            for category in VALID_STORAGE_CATEGORIES:
                (self._base_dir / category).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise _translate_os_error(exc, "initialize storage directories") from exc

    def _category_dir(self, category: str) -> Path:
        if category not in VALID_STORAGE_CATEGORIES:
            allowed = ", ".join(sorted(VALID_STORAGE_CATEGORIES))
            raise StorageError(f"Unknown storage category {category!r}. Allowed: {allowed}.")
        raw_dir = self._base_dir / category
        if raw_dir.is_symlink():
            raise InvalidStoragePathError(
                f"Storage category directory {category!r} cannot be a symlink."
            )
        return raw_dir.resolve()

    def _current_storage_usage_bytes(self) -> int:
        """Calculate total bytes currently occupied across managed storage categories."""
        total = 0
        for category in VALID_STORAGE_CATEGORIES:
            cat_dir = self._base_dir / category
            if not cat_dir.exists() or cat_dir.is_symlink():
                continue
            for entry in cat_dir.iterdir():
                if entry.name == ".gitkeep" or entry.is_symlink() or not entry.is_file():
                    continue
                total += entry.stat().st_size
        return total

    def resolve_safe_path(self, category: str, storage_key: str) -> Path:
        """Resolve a storage key inside a category directory, rejecting traversal and symlinks."""
        if not _SAFE_STORAGE_KEY_PATTERN.fullmatch(storage_key):
            raise InvalidStoragePathError(f"Invalid storage key format: {storage_key!r}")

        category_dir = self._category_dir(category)
        raw_candidate = category_dir / storage_key

        if raw_candidate.is_symlink():
            raise InvalidStoragePathError("Symbolic links are not permitted in storage.")

        candidate = raw_candidate.resolve()
        if not candidate.is_relative_to(category_dir):
            raise InvalidStoragePathError("Resolved storage path escapes base directory.")

        return candidate

    def _write_stream_exclusively(
        self,
        destination: Path,
        stream: BinaryIO,
        *,
        max_file_size_bytes: int,
        remaining_quota_bytes: int,
    ) -> tuple[int, str]:
        """Stream bytes into a newly created exclusive file, computing SHA-256."""
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW

        effective_limit = min(max_file_size_bytes, remaining_quota_bytes)
        if effective_limit <= 0:
            raise StorageCapacityError("Configured storage capacity limit has been reached.")

        hasher = hashlib.sha256()
        total_written = 0
        fd: int | None = None
        created_file = False

        try:
            fd = os.open(destination, flags, 0o600)
            created_file = True
            with os.fdopen(fd, "wb") as handle:
                fd = None
                while True:
                    chunk = stream.read(_CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_file_size_bytes:
                        raise StorageCapacityError(
                            f"File exceeds the maximum allowed size of {max_file_size_bytes} bytes."
                        )
                    if total_written > remaining_quota_bytes:
                        raise StorageCapacityError(
                            "Writing file would exceed configured total storage capacity."
                        )
                    handle.write(chunk)
                    hasher.update(chunk)
        except StorageError:
            if created_file:
                destination.unlink(missing_ok=True)
            raise
        except OSError as exc:
            if fd is not None:
                os.close(fd)
            if created_file:
                destination.unlink(missing_ok=True)
            raise _translate_os_error(exc, "write stored file") from exc

        if total_written == 0:
            destination.unlink(missing_ok=True)
            raise StorageError("Cannot store an empty (0-byte) file.")

        return total_written, hasher.hexdigest()

    def save_stream(
        self,
        category: str,
        stream: BinaryIO,
        extension: str = "",
        *,
        max_file_size_bytes: int | None = None,
    ) -> StoredFileMetadata:
        """Stream an uploaded file safely into storage under a unique UUID key."""
        self.ensure_directories()
        file_limit = (
            max_file_size_bytes if max_file_size_bytes is not None else self._max_file_size_bytes
        )
        if file_limit <= 0:
            raise ValueError("max_file_size_bytes must be greater than 0.")

        used_bytes = self._current_storage_usage_bytes()
        remaining_quota = self._max_total_storage_bytes - used_bytes
        if remaining_quota <= 0:
            raise StorageCapacityError("Configured total storage capacity limit has been reached.")

        storage_key = generate_storage_key(extension=extension)
        destination = self.resolve_safe_path(category, storage_key)

        size_bytes, checksum = self._write_stream_exclusively(
            destination,
            stream,
            max_file_size_bytes=file_limit,
            remaining_quota_bytes=remaining_quota,
        )
        stat = destination.stat()
        modified_at = datetime.fromtimestamp(stat.st_mtime, tz=UTC)

        return StoredFileMetadata(
            category=category,
            storage_key=storage_key,
            size_bytes=size_bytes,
            sha256_checksum=checksum,
            modified_at=modified_at,
        )

    def save_bytes(
        self,
        category: str,
        data: bytes,
        extension: str = "",
    ) -> tuple[str, Path]:
        """Persist raw bytes under a random UUID storage key without overwriting."""
        import io

        metadata = self.save_stream(category, io.BytesIO(data), extension=extension)
        return metadata.storage_key, self.resolve_safe_path(category, metadata.storage_key)

    def save_bytes_at_key(self, category: str, storage_key: str, data: bytes) -> StoredFileMetadata:
        """Persist bytes at an explicit validated storage key, refusing to overwrite."""
        import io

        self.ensure_directories()
        destination = self.resolve_safe_path(category, storage_key)
        used_bytes = self._current_storage_usage_bytes()
        remaining_quota = self._max_total_storage_bytes - used_bytes

        size_bytes, checksum = self._write_stream_exclusively(
            destination,
            io.BytesIO(data),
            max_file_size_bytes=self._max_file_size_bytes,
            remaining_quota_bytes=remaining_quota,
        )
        stat = destination.stat()
        return StoredFileMetadata(
            category=category,
            storage_key=storage_key,
            size_bytes=size_bytes,
            sha256_checksum=checksum,
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
        )

    def exists(self, category: str, storage_key: str) -> bool:
        """Return True if a regular, non-symlink file exists for the given key."""
        target = self.resolve_safe_path(category, storage_key)
        return target.exists() and target.is_file() and not target.is_symlink()

    @contextmanager
    def open_file(self, category: str, storage_key: str) -> Iterator[BinaryIO]:
        """Safely open a stored file in read-only binary mode without following symlinks."""
        target = self.resolve_safe_path(category, storage_key)
        if not target.exists():
            raise StorageFileNotFoundError(f"Stored file not found: {storage_key}")
        if not target.is_file():
            raise InvalidStoragePathError("Target storage path is not a regular file.")

        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW

        try:
            fd = os.open(target, flags)
        except OSError as exc:
            raise _translate_os_error(exc, "open stored file") from exc

        with os.fdopen(fd, "rb") as handle:
            yield handle

    def get_metadata(self, category: str, storage_key: str) -> StoredFileMetadata:
        """Compute API-safe metadata (size, SHA-256, modified timestamp) for a stored file."""
        target = self.resolve_safe_path(category, storage_key)
        if not target.exists():
            raise StorageFileNotFoundError(f"Stored file not found: {storage_key}")

        hasher = hashlib.sha256()
        with self.open_file(category, storage_key) as handle:
            while chunk := handle.read(_CHUNK_SIZE_BYTES):
                hasher.update(chunk)

        stat = target.stat()
        return StoredFileMetadata(
            category=category,
            storage_key=storage_key,
            size_bytes=stat.st_size,
            sha256_checksum=hasher.hexdigest(),
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
        )

    def delete_file(self, category: str, storage_key: str) -> bool:
        """Delete a stored file by storage key. Returns True if removed, False if missing."""
        target = self.resolve_safe_path(category, storage_key)
        if not target.exists():
            return False
        if not target.is_file():
            raise InvalidStoragePathError("Target storage path is not a regular file.")
        try:
            target.unlink()
        except OSError as exc:
            raise _translate_os_error(exc, "delete stored file") from exc
        return True

    def cleanup_temporary(self, max_age_seconds: int = 3600) -> int:
        """Remove stale regular files from `temporary/` older than `max_age_seconds`."""
        if max_age_seconds < 0:
            raise ValueError("max_age_seconds must be non-negative.")

        temp_dir = self._category_dir("temporary")
        if not temp_dir.exists():
            return 0

        cutoff = time.time() - max_age_seconds
        removed = 0
        for entry in temp_dir.iterdir():
            if entry.name == ".gitkeep" or entry.is_symlink() or not entry.is_file():
                continue
            try:
                if entry.stat().st_mtime <= cutoff:
                    entry.unlink()
                    removed += 1
            except OSError as exc:
                raise _translate_os_error(exc, "clean up temporary file") from exc
        return removed
