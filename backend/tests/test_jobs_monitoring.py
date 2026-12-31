"""Step 9 unit tests for genuine system and worker telemetry collection (AML-110)."""

import os
from pathlib import Path

from app.jobs.monitoring import SystemTelemetryCollector


def test_system_telemetry_collector_reports_genuine_scoped_metrics(tmp_path: Path) -> None:
    collector = SystemTelemetryCollector(
        storage_dir=tmp_path,
        min_refresh_interval_seconds=0.2,
        history_size=10,
    )
    snap = collector.collect(
        active_workers=[
            {"worker_id": "w-self", "job_id": "j-1", "job_type": "training", "pid": os.getpid()}
        ],
        active_job_count=1,
        queued_job_count=2,
        force=True,
    )
    assert snap["system"]["scope"] == "entire_system"
    assert snap["system"]["logical_cpu_count"] >= 1
    assert snap["system"]["disk"]["total_gb"] is not None and snap["system"]["disk"]["total_gb"] > 0
    assert snap["application_process"]["scope"] == "application_process"
    assert snap["application_process"]["pid"] == os.getpid()
    assert snap["worker_processes"][0]["scope"] == "worker_process"
    assert snap["worker_processes"][0]["alive"] is True
    assert snap["gpu"]["available"] is False
    assert snap["active_job_count"] == 1
    assert snap["queued_job_count"] == 2
    assert len(snap["history"]) == 1

    # Bounded ring never exceeds history_size
    for _ in range(15):
        snap2 = collector.collect(force=True)
    assert len(snap2["history"]) == 10
