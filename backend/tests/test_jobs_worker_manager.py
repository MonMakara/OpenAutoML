"""Step 7 unit & integration tests for UnifiedWorkerManager (AML-110)."""

from pathlib import Path
import sys
import threading

import pytest

from app.core.config import Settings
from app.core.storage import LocalStorageService
from app.jobs.exceptions import JobConfigurationError
from app.jobs.queue import ClaimedJob
from app.jobs.state_machine import generate_ownership_token
from app.jobs.worker_manager import (
    UnifiedWorkerManager,
    WorkerExitResult,
    build_worker_command,
    verify_owned_process,
)


def test_worker_command_allowlist_and_argument_injection_rejection(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", database_url=f"sqlite:///{tmp_path}/t.db")
    cmd = build_worker_command(
        job_type="training",
        job_id="job-123",
        entity_id="run-456",
        settings=settings,
    )
    assert cmd[1:3] == ["-m", "app.services.training_worker"]
    assert "--run-id" in cmd and "run-456" in cmd

    with pytest.raises(JobConfigurationError):
        build_worker_command(
            job_type="arbitrary_shell",
            job_id="job-1",
            entity_id="run-1",
            settings=settings,
        )

    for bad in ("--evil-flag", "run; rm -rf /", "../../etc/passwd", "run 1"):
        with pytest.raises(JobConfigurationError):
            build_worker_command(
                job_type="evaluation",
                job_id="job-1",
                entity_id=bad,
                settings=settings,
            )


def test_worker_manager_lifecycle_bounded_logs_and_safe_termination(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", database_url=f"sqlite:///{tmp_path}/w.db")
    storage = LocalStorageService(settings.storage_dir)
    exits: list[WorkerExitResult] = []
    done_ev = threading.Event()

    def _on_exit(res: WorkerExitResult) -> None:
        exits.append(res)
        done_ev.set()

    mgr = UnifiedWorkerManager(settings=settings, storage_service=storage, on_worker_exit=_on_exit)
    ticket = ClaimedJob(
        job_id="job-ok-1",
        attempt_id="att-1",
        attempt_number=1,
        job_type="training",
        entity_id="run-1",
        display_name="Test Worker",
        ownership_token=generate_ownership_token(),
        worker_id="worker-1",
        request_config={},
        resource_config={"blas_threads": 1, "timeout_seconds": 30},
    )
    mgr.start_worker(
        ticket,
        cmd_override=[sys.executable, "-c", f"print('hello from {tmp_path}/secret/file')"],
    )
    assert done_ev.wait(timeout=5.0)
    assert len(exits) == 1
    assert exits[0].exit_code == 0
    assert exits[0].log_storage_key is not None
    assert str(tmp_path) not in exits[0].log_excerpt

    # Test safe process-group termination of a long-sleeping worker
    done_sleep = threading.Event()
    mgr2 = UnifiedWorkerManager(
        settings=settings,
        storage_service=storage,
        on_worker_exit=lambda _r: done_sleep.set(),
    )
    sleep_ticket = ClaimedJob(
        job_id="job-sleep-1",
        attempt_id="att-2",
        attempt_number=1,
        job_type="training",
        entity_id="run-2",
        display_name="Sleeping Worker",
        ownership_token=generate_ownership_token(),
        worker_id="worker-2",
        request_config={},
        resource_config={"blas_threads": 1, "timeout_seconds": 30},
    )
    handle = mgr2.start_worker(
        sleep_ticket,
        cmd_override=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    assert verify_owned_process(handle.pid, handle.process_start_ticks) is True
    # Wrong start ticks must refuse ownership verification (PID reuse guard!)
    assert verify_owned_process(handle.pid, (handle.process_start_ticks or 0) + 99999) is False

    assert mgr2.terminate_worker("job-sleep-1", grace_seconds=1.0) is True
    assert done_sleep.wait(timeout=3.0)
