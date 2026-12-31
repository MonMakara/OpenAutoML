"""Genuine system & worker resource telemetry (optional psutil + native Linux /proc fallback)."""

from collections import deque
import importlib
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from app.models.dataset import utc_now

MAX_TELEMETRY_HISTORY = 60
logger = logging.getLogger(__name__)


def _try_import_psutil() -> Any | None:
    try:
        return importlib.import_module("psutil")
    except ImportError:
        return None


def _read_proc_cpu_totals() -> tuple[int, int] | None:
    """Read Linux /proc/stat aggregate CPU (total_jiffies, idle_jiffies)."""
    if os.name != "posix":
        return None
    try:
        first_line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        parts = first_line.split()
        if not parts or parts[0] != "cpu":
            return None
        nums = [int(x) for x in parts[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        return sum(nums), idle
    except (OSError, ValueError, IndexError):
        return None


def _read_proc_meminfo() -> dict[str, float | None]:
    """Read Linux /proc/meminfo into MiB; return None fields when unavailable."""
    out: dict[str, float | None] = {
        "total_mb": None,
        "available_mb": None,
        "used_mb": None,
        "used_percent": None,
        "swap_total_mb": None,
        "swap_used_mb": None,
    }
    if os.name != "posix":
        return out
    try:
        kv: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            toks = val.strip().split()
            if toks:
                kv[key.strip()] = int(toks[0])  # KiB
        total_kb = kv.get("MemTotal")
        avail_kb = kv.get("MemAvailable", kv.get("MemFree"))
        if total_kb and total_kb > 0 and avail_kb is not None:
            used_kb = max(0, total_kb - avail_kb)
            out["total_mb"] = round(total_kb / 1024.0, 2)
            out["available_mb"] = round(avail_kb / 1024.0, 2)
            out["used_mb"] = round(used_kb / 1024.0, 2)
            out["used_percent"] = round((used_kb / total_kb) * 100.0, 2)
        swap_tot = kv.get("SwapTotal")
        swap_free = kv.get("SwapFree")
        if swap_tot is not None and swap_free is not None:
            out["swap_total_mb"] = round(swap_tot / 1024.0, 2)
            out["swap_used_mb"] = round(max(0, swap_tot - swap_free) / 1024.0, 2)
    except (OSError, ValueError):
        pass
    return out


def _read_process_stats(pid: int) -> dict[str, Any]:
    """Read genuine RSS memory & CPU seconds for one PID without fabricating values."""
    psutil_mod = _try_import_psutil()
    if psutil_mod is not None:
        try:
            proc = psutil_mod.Process(pid)
            mem = proc.memory_info()
            times = proc.cpu_times()
            return {
                "pid": pid,
                "alive": proc.is_running(),
                "rss_mb": round(mem.rss / (1024.0 * 1024.0), 2),
                "cpu_time_seconds": round(float(times.user + times.system), 3),
                "measurement_source": "psutil",
            }
        except Exception:  # noqa: BLE001
            return {
                "pid": pid,
                "alive": False,
                "rss_mb": None,
                "cpu_time_seconds": None,
                "measurement_source": "psutil",
            }

    rss_mb: float | None = None
    cpu_sec: float | None = None
    alive = False
    if os.name == "posix":
        try:
            status_text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
            alive = True
            for line in status_text.splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    rss_mb = round(kb / 1024.0, 2)
                    break
        except (OSError, ValueError, IndexError):
            alive = False
        if alive:
            try:
                stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                rparen = stat_text.rfind(")")
                fields = stat_text[rparen + 2 :].split()
                utime = int(fields[11])
                stime = int(fields[12])
                clk = os.sysconf("SC_CLK_TCK")
                cpu_sec = round((utime + stime) / float(clk), 3)
            except (OSError, ValueError, IndexError):
                cpu_sec = None

    return {
        "pid": pid,
        "alive": alive,
        "rss_mb": rss_mb,
        "cpu_time_seconds": cpu_sec,
        "measurement_source": "procfs" if os.name == "posix" else "unavailable",
    }


class SystemTelemetryCollector:
    """Bounded-interval genuine telemetry collector (stored in memory ring, never spams SQLite)."""

    def __init__(
        self,
        *,
        storage_dir: Path,
        min_refresh_interval_seconds: float = 1.0,
        history_size: int = MAX_TELEMETRY_HISTORY,
    ) -> None:
        self._storage_dir = storage_dir
        self._min_interval = max(0.2, float(min_refresh_interval_seconds))
        self._lock = threading.Lock()
        self._history: deque[dict[str, Any]] = deque(maxlen=max(5, int(history_size)))
        self._last_cpu_totals: tuple[int, int] | None = _read_proc_cpu_totals()
        self._last_sample_monotonic: float = 0.0
        self._last_snapshot: dict[str, Any] | None = None

    def _measure_system_cpu_percent(self) -> float | None:
        psutil_mod = _try_import_psutil()
        if psutil_mod is not None:
            try:
                return round(float(psutil_mod.cpu_percent(interval=None)), 2)
            except Exception:  # noqa: BLE001
                return None

        cur = _read_proc_cpu_totals()
        prev = self._last_cpu_totals
        self._last_cpu_totals = cur
        if cur is None or prev is None:
            return None
        d_total = cur[0] - prev[0]
        d_idle = cur[1] - prev[1]
        if d_total <= 0:
            return None
        busy = max(0.0, min(100.0, ((d_total - d_idle) / float(d_total)) * 100.0))
        return round(busy, 2)

    def _measure_system_memory(self) -> dict[str, float | None]:
        psutil_mod = _try_import_psutil()
        if psutil_mod is not None:
            try:
                vm = psutil_mod.virtual_memory()
                sw = psutil_mod.swap_memory()
                return {
                    "total_mb": round(vm.total / (1024.0 * 1024.0), 2),
                    "available_mb": round(vm.available / (1024.0 * 1024.0), 2),
                    "used_mb": round(vm.used / (1024.0 * 1024.0), 2),
                    "used_percent": round(float(vm.percent), 2),
                    "swap_total_mb": round(sw.total / (1024.0 * 1024.0), 2),
                    "swap_used_mb": round(sw.used / (1024.0 * 1024.0), 2),
                }
            except Exception:  # noqa: BLE001
                logger.debug("psutil memory read failed; falling back to /proc/meminfo")
        return _read_proc_meminfo()

    def _measure_disk(self) -> dict[str, float | None]:
        target = self._storage_dir if self._storage_dir.exists() else self._storage_dir.parent
        try:
            usage = shutil.disk_usage(target)
            gb = 1024.0**3
            used_pct = round((usage.used / float(usage.total)) * 100.0, 2) if usage.total else None
            return {
                "total_gb": round(usage.total / gb, 2),
                "used_gb": round(usage.used / gb, 2),
                "free_gb": round(usage.free / gb, 2),
                "used_percent": used_pct,
            }
        except OSError:
            return {"total_gb": None, "used_gb": None, "free_gb": None, "used_percent": None}

    def collect(
        self,
        *,
        active_workers: list[dict[str, Any]] | None = None,
        active_job_count: int = 0,
        queued_job_count: int = 0,
        resource_limits: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Collect a bounded genuine telemetry snapshot with explicit measurement scopes."""
        now_m = time.monotonic()
        with self._lock:
            if (
                not force
                and self._last_snapshot is not None
                and (now_m - self._last_sample_monotonic) < self._min_interval
            ):
                cached = dict(self._last_snapshot)
                cached["active_job_count"] = active_job_count
                cached["queued_job_count"] = queued_job_count
                cached["history"] = list(self._history)
                return cached

            ts = utc_now().isoformat()
            cpu_pct = self._measure_system_cpu_percent()
            mem = self._measure_system_memory()
            disk = self._measure_disk()
            load_avg: list[float] | None = None
            try:
                load_avg = [round(v, 2) for v in os.getloadavg()]
            except (AttributeError, OSError):
                load_avg = None

            app_proc = _read_process_stats(os.getpid())
            worker_telemetry: list[dict[str, Any]] = []
            for w in active_workers or []:
                pid = w.get("pid")
                pstats = _read_process_stats(int(pid)) if pid else {}
                worker_telemetry.append(
                    {
                        "worker_id": w.get("worker_id"),
                        "job_id": w.get("job_id"),
                        "job_type": w.get("job_type"),
                        "pid": pid,
                        "alive": pstats.get("alive", False),
                        "rss_mb": pstats.get("rss_mb"),
                        "cpu_time_seconds": pstats.get("cpu_time_seconds"),
                        "elapsed_seconds": w.get("elapsed_seconds"),
                        "scope": "worker_process",
                    }
                )

            psutil_installed = _try_import_psutil() is not None
            point = {
                "timestamp": ts,
                "cpu_percent": cpu_pct,
                "memory_used_percent": mem.get("used_percent"),
                "active_job_count": active_job_count,
                "queued_job_count": queued_job_count,
            }
            self._history.append(point)

            snapshot: dict[str, Any] = {
                "timestamp": ts,
                "telemetry_backend": "psutil" if psutil_installed else "native_os_procfs",
                "system": {
                    "scope": "entire_system",
                    "logical_cpu_count": os.cpu_count() or 1,
                    "cpu_percent": cpu_pct,
                    "load_average_1m_5m_15m": load_avg,
                    "memory": mem,
                    "disk": disk,
                },
                "application_process": {
                    "scope": "application_process",
                    **app_proc,
                },
                "worker_processes": worker_telemetry,
                "gpu": {
                    "available": False,
                    "scope": "optional_hardware",
                    "reason": "Optional GPU telemetry not configured; CPU-only mode active.",
                },
                "active_job_count": active_job_count,
                "queued_job_count": queued_job_count,
                "resource_limits": resource_limits or {},
                "history": list(self._history),
            }
            self._last_snapshot = snapshot
            self._last_sample_monotonic = now_m
            return snapshot
