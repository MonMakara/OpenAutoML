"""Comprehensive tests for LocalStorageService operations, limits, symlinks, and failure modes."""

import errno
import hashlib
import io
import os
import time

import pytest

from app.core.storage import (
    InvalidStoragePathError,
    LocalStorageService,
    StorageCapacityError,
    StorageConflictError,
    StorageError,
    StorageFileNotFoundError,
    StoragePermissionError,
    StorageService,
    generate_storage_key,
)


def test_storage_stream_save_open_metadata_exists_and_delete(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)
    assert isinstance(storage, StorageService)

    payload = b"id,value\n1,42\n2,99\n"
    expected_sha256 = hashlib.sha256(payload).hexdigest()

    meta = storage.save_stream("datasets", io.BytesIO(payload), extension=".csv")

    assert meta.category == "datasets"
    assert meta.storage_key.endswith(".csv")
    assert meta.size_bytes == len(payload)
    assert meta.sha256_checksum == expected_sha256
    assert storage.exists("datasets", meta.storage_key) is True

    with storage.open_file("datasets", meta.storage_key) as handle:
        assert handle.read() == payload

    fetched_meta = storage.get_metadata("datasets", meta.storage_key)
    assert fetched_meta.size_bytes == len(payload)
    assert fetched_meta.sha256_checksum == expected_sha256
    # API-safe metadata must not expose absolute filesystem paths.
    assert not hasattr(fetched_meta, "path")

    assert storage.delete_file("datasets", meta.storage_key) is True
    assert storage.exists("datasets", meta.storage_key) is False


def test_storage_refuses_symlinks_in_resolve_open_and_delete(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)
    storage.ensure_directories()

    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    fake_key = generate_storage_key(".csv")
    symlink_path = tmp_path / "datasets" / fake_key
    symlink_path.symlink_to(outside_file)

    with pytest.raises(InvalidStoragePathError, match="Symbolic links"):
        storage.resolve_safe_path("datasets", fake_key)

    with pytest.raises(InvalidStoragePathError, match="Symbolic links"):
        with storage.open_file("datasets", fake_key):
            pass

    with pytest.raises(InvalidStoragePathError, match="Symbolic links"):
        storage.delete_file("datasets", fake_key)


def test_storage_enforces_per_file_and_total_capacity_limits_without_leaking_files(tmp_path):
    storage = LocalStorageService(
        base_dir=tmp_path,
        max_file_size_bytes=50,
        max_total_storage_bytes=80,
    )

    # Exceeds per-file limit
    with pytest.raises(StorageCapacityError, match="maximum allowed size"):
        storage.save_stream("datasets", io.BytesIO(b"x" * 60), extension=".csv")
    assert list((tmp_path / "datasets").iterdir()) == []

    # First file fits (45 bytes <= 50 and <= 80)
    first = storage.save_stream("datasets", io.BytesIO(b"a" * 45), extension=".csv")
    assert first.size_bytes == 45

    # Second file fits per-file limit (40 <= 50) but exceeds total quota (45 + 40 > 80)
    with pytest.raises(StorageCapacityError, match="total storage capacity"):
        storage.save_stream("datasets", io.BytesIO(b"b" * 40), extension=".csv")

    # Only the first file remains stored
    assert len(list((tmp_path / "datasets").iterdir())) == 1


def test_storage_prevents_unintended_overwrite_of_existing_key(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)
    key = generate_storage_key(".csv")

    storage.save_bytes_at_key("datasets", key, b"col\n1\n")

    with pytest.raises(StorageConflictError, match="already exists"):
        storage.save_bytes_at_key("datasets", key, b"col\n2\n")

    with storage.open_file("datasets", key) as handle:
        assert handle.read() == b"col\n1\n"


def test_storage_rejects_empty_file_and_missing_file_reads(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)
    storage.ensure_directories()

    with pytest.raises(StorageError, match="empty"):
        storage.save_stream("datasets", io.BytesIO(b""), extension=".csv")

    missing_key = generate_storage_key(".csv")
    with pytest.raises(StorageFileNotFoundError):
        with storage.open_file("datasets", missing_key):
            pass

    with pytest.raises(StorageFileNotFoundError):
        storage.get_metadata("datasets", missing_key)


def test_storage_translates_permission_and_enospc_errors(tmp_path, monkeypatch):
    storage = LocalStorageService(base_dir=tmp_path)
    storage.ensure_directories()

    def raise_permission(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "open", raise_permission)
    with pytest.raises(StoragePermissionError):
        storage.save_stream("datasets", io.BytesIO(b"a,b\n1,2\n"), extension=".csv")

    def raise_enospc(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "open", raise_enospc)
    with pytest.raises(StorageCapacityError, match="Insufficient disk space"):
        storage.save_stream("datasets", io.BytesIO(b"a,b\n1,2\n"), extension=".csv")


def test_cleanup_temporary_removes_stale_files_and_preserves_gitkeep_and_fresh_files(tmp_path):
    storage = LocalStorageService(base_dir=tmp_path)
    storage.ensure_directories()

    temp_dir = tmp_path / "temporary"
    gitkeep = temp_dir / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")

    stale_key, stale_path = storage.save_bytes("temporary", b"old", extension=".tmp")
    fresh_key, fresh_path = storage.save_bytes("temporary", b"new", extension=".tmp")

    old_timestamp = time.time() - 7200
    os.utime(stale_path, (old_timestamp, old_timestamp))

    removed_count = storage.cleanup_temporary(max_age_seconds=3600)

    assert removed_count == 1
    assert not stale_path.exists()
    assert fresh_path.exists()
    assert gitkeep.exists()
    assert storage.exists("temporary", stale_key) is False
    assert storage.exists("temporary", fresh_key) is True
