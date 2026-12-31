"""Execution environment snapshot capture & comparison without secrets or paths (Step 13 / AML-120)."""

import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

from app.core.config import get_settings
from app.core.database import DatabaseManager
from app.models.lifecycle import EnvironmentSnapshot
from app.repositories.lifecycle_repository import SQLAlchemyLifecycleRepository

RELEVANT_CORE_PACKAGES: tuple[str, ...] = (
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "joblib",
    "openpyxl",
    "sqlalchemy",
    "pydantic",
)

RELEVANT_OPTIONAL_PACKAGES: tuple[str, ...] = (
    "xgboost",
    "lightgbm",
    "catboost",
    "optuna",
    "shap",
    "lime",
)


def _safe_pkg_version(dist_name: str) -> str | None:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _read_git_head_commit() -> str | None:
    """Read current Git HEAD commit hash purely via filesystem without spawning subprocesses."""
    try:
        repo_root = Path(__file__).resolve().parents[3]
        git_dir = repo_root / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return None
        head_text = head_file.read_text(encoding="utf-8").strip()
        if head_text.startswith("ref: "):
            ref_rel = head_text[5:].strip()
            ref_path = (git_dir / ref_rel).resolve()
            if ref_path.is_relative_to(git_dir.resolve()) and ref_path.is_file():
                commit = ref_path.read_text(encoding="utf-8").strip()
                return commit[:40] if commit else None
            # Check packed-refs fallback
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(f" {ref_rel}"):
                        return line.split(" ", 1)[0][:40]
            return None
        return head_text[:40] if len(head_text) >= 7 else None
    except OSError:
        return None


def collect_runtime_environment(
    *,
    random_state: int | None = None,
    cpu_workers: int | None = None,
    blas_threads: int | None = None,
    app_version: str | None = None,
) -> dict[str, Any]:
    """Capture genuine local runtime metadata (zero secrets, tokens, hostnames, or OS paths)."""
    version = app_version or get_settings().app_version
    packages: dict[str, str | None] = {}
    for pkg in (*RELEVANT_CORE_PACKAGES, *RELEVANT_OPTIONAL_PACKAGES):
        packages[pkg] = _safe_pkg_version(pkg)

    exec_config = {
        "logical_cpu_count": os.cpu_count() or 1,
        "configured_cpu_workers": cpu_workers,
        "blas_threads": {
            "requested": blas_threads,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
        "gpu_used": False,
        "gpu_note": "CPU-only execution active.",
    }
    payload = {
        "app_version": version,
        "git_commit": _read_git_head_commit(),
        "git_dirty": None,  # Unavailable without spawning git CLI; honestly reported as None
        "python_version": sys.version.split()[0],
        "os_name": platform.system(),
        "cpu_architecture": platform.machine(),
        "packages": packages,
        "random_state": random_state,
        "execution_config": exec_config,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["snapshot_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def compare_environment_payloads(
    reference_env: dict[str, Any] | None,
    current_env: dict[str, Any],
) -> dict[str, Any]:
    """Compare two environment snapshots and highlight runtime/package differences."""
    if reference_env is None:
        return {
            "comparable": False,
            "identical": False,
            "differences": [],
            "missing_packages": [],
            "note": "Reference run predates environment snapshot capture; exact environment unavailable.",
        }

    diffs: list[dict[str, Any]] = []
    for key in ("app_version", "python_version", "os_name", "cpu_architecture", "git_commit"):
        rv = reference_env.get(key)
        cv = current_env.get(key)
        if rv != cv:
            diffs.append({"field": key, "reference": rv, "current": cv})

    ref_pkgs = reference_env.get("packages") or {}
    cur_pkgs = current_env.get("packages") or {}
    missing_pkgs: list[str] = []
    for pkg in sorted(set(ref_pkgs) | set(cur_pkgs)):
        rv = ref_pkgs.get(pkg)
        cv = cur_pkgs.get(pkg)
        if rv is not None and cv is None:
            missing_pkgs.append(pkg)
        if rv != cv:
            diffs.append({"field": f"packages.{pkg}", "reference": rv, "current": cv})

    return {
        "comparable": True,
        "identical": len(diffs) == 0,
        "differences": diffs,
        "missing_packages": missing_pkgs,
        "note": (
            "Environments match on recorded runtime and package versions."
            if not diffs
            else f"Detected {len(diffs)} runtime/package difference(s) between reference and current environment."
        ),
    }


class EnvironmentSnapshotService:
    """Persists and retrieves genuine execution environment snapshots."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    @staticmethod
    def _to_dict(snap: EnvironmentSnapshot) -> dict[str, Any]:
        return {
            "id": snap.id,
            "entity_type": snap.entity_type,
            "entity_id": snap.entity_id,
            "app_version": snap.app_version,
            "git_commit": snap.git_commit,
            "git_dirty": snap.git_dirty,
            "python_version": snap.python_version,
            "os_name": snap.os_name,
            "cpu_architecture": snap.cpu_architecture,
            "packages": json.loads(snap.packages_json) if snap.packages_json else {},
            "random_state": snap.random_state,
            "execution_config": (
                json.loads(snap.execution_config_json) if snap.execution_config_json else {}
            ),
            "snapshot_sha256": snap.snapshot_sha256,
            "created_at": snap.created_at.isoformat(),
        }

    def capture_and_persist(
        self,
        *,
        entity_type: str,
        entity_id: str,
        random_state: int | None = None,
        cpu_workers: int | None = None,
        blas_threads: int | None = None,
    ) -> dict[str, Any]:
        env_data = collect_runtime_environment(
            random_state=random_state,
            cpu_workers=cpu_workers,
            blas_threads=blas_threads,
        )
        with self._db.session_scope() as session:
            repo = SQLAlchemyLifecycleRepository(session)
            rec = repo.create_env_snapshot(
                EnvironmentSnapshot(
                    entity_type=entity_type,
                    entity_id=entity_id,
                    app_version=env_data["app_version"],
                    git_commit=env_data["git_commit"],
                    git_dirty=env_data["git_dirty"],
                    python_version=env_data["python_version"],
                    os_name=env_data["os_name"],
                    cpu_architecture=env_data["cpu_architecture"],
                    packages_json=json.dumps(env_data["packages"], sort_keys=True),
                    random_state=env_data["random_state"],
                    execution_config_json=json.dumps(env_data["execution_config"], sort_keys=True),
                    snapshot_sha256=env_data["snapshot_sha256"],
                )
            )
            return self._to_dict(rec)

    def get_latest_for_entity(self, entity_type: str, entity_id: str) -> dict[str, Any] | None:
        with self._db.session_scope() as session:
            rec = SQLAlchemyLifecycleRepository(session).get_latest_env_snapshot(
                entity_type, entity_id
            )
            return self._to_dict(rec) if rec is not None else None
