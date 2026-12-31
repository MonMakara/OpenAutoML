import { useCallback, useEffect, useState } from "react";

import {
  fetchSystemQueue,
  fetchSystemResources,
  fetchSystemSettings,
  runStorageMaintenance,
  updateSystemSettings,
} from "../../services/jobsApi.js";
import "./jobs.css";

function fmtVal(val, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "Unavailable";
  }
  return `${val}${suffix}`;
}

function TelemetryTrendChart({ history }) {
  if (!Array.isArray(history) || history.length < 2) {
    return (
      <p className="muted" style={{ fontSize: "0.85rem" }}>
        Collecting telemetry history samples...
      </p>
    );
  }
  const width = 640;
  const height = 160;
  const pad = 28;
  const usableW = width - pad * 2;
  const usableH = height - pad * 2;
  const stepX = usableW / Math.max(1, history.length - 1);

  const buildPolyline = (key) =>
    history
      .map((pt, idx) => {
        const raw = pt[key];
        if (typeof raw !== "number" || !Number.isFinite(raw)) return null;
        const clamped = Math.max(0, Math.min(100, raw));
        const x = pad + idx * stepX;
        const y = pad + usableH * (1 - clamped / 100);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .filter(Boolean)
      .join(" ");

  const cpuPoints = buildPolyline("cpu_percent");
  const memPoints = buildPolyline("memory_used_percent");

  return (
    <svg
      className="jobs-svg-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Bounded in-memory CPU and memory utilization history chart"
    >
      <title>System CPU and Memory Utilization History (0% to 100%)</title>
      <rect x="0" y="0" width={width} height={height} fill="#f8fafc" rx="6" />
      {[0, 50, 100].map((pct) => {
        const y = pad + usableH * (1 - pct / 100);
        return (
          <g key={pct}>
            <line x1={pad} y1={y} x2={width - pad} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
            <text x="4" y={y + 4} fontSize="10" fill="#64748b">
              {pct}%
            </text>
          </g>
        );
      })}
      {cpuPoints && <polyline fill="none" stroke="#2563eb" strokeWidth="2" points={cpuPoints} />}
      {memPoints && <polyline fill="none" stroke="#16a34a" strokeWidth="2" points={memPoints} />}
      <text x={pad} y={height - 6} fontSize="11" fill="#2563eb">
        ■ CPU %
      </text>
      <text x={pad + 70} y={height - 6} fontSize="11" fill="#16a34a">
        ■ Memory %
      </text>
    </svg>
  );
}

function SystemResourcesPage() {
  const [resources, setResources] = useState(null);
  const [queueInfo, setQueueInfo] = useState(null);
  const [settingsPayload, setSettingsPayload] = useState(null);
  const [formValues, setFormValues] = useState({
    max_concurrent_jobs: 2,
    max_cpu_workers: 2,
    max_queued_jobs: 100,
    default_job_timeout_seconds: 1800,
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [statusMsg, setStatusMsg] = useState("");
  const [saving, setSaving] = useState(false);

  const loadAll = useCallback(async (signal) => {
    try {
      const [res, q, cfg] = await Promise.all([
        fetchSystemResources({ signal }),
        fetchSystemQueue({ signal }),
        fetchSystemSettings({ signal }),
      ]);
      setResources(res);
      setQueueInfo(q);
      setSettingsPayload(cfg);
      if (cfg?.settings) {
        setFormValues({
          max_concurrent_jobs: cfg.settings.max_concurrent_jobs,
          max_cpu_workers: cfg.settings.max_cpu_workers,
          max_queued_jobs: cfg.settings.max_queued_jobs,
          default_job_timeout_seconds: cfg.settings.default_job_timeout_seconds,
        });
      }
      setError("");
    } catch (err) {
      if (err.name === "AbortError") return;
      setError(err.message || "Failed to load system resource telemetry.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadAll(controller.signal);
    return () => controller.abort();
  }, [loadAll]);

  useEffect(() => {
    const intervalMs = Math.max(2000, settingsPayload?.settings?.polling_interval_ms || 3000);
    const timer = setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      fetchSystemResources()
        .then((res) => setResources(res))
        .catch(() => {});
      fetchSystemQueue()
        .then((q) => setQueueInfo(q))
        .catch(() => {});
    }, intervalMs);
    return () => clearInterval(timer);
  }, [settingsPayload?.settings?.polling_interval_ms]);

  async function handleSaveSettings(e) {
    e.preventDefault();
    setSaving(true);
    setStatusMsg("");
    setError("");
    try {
      const updated = await updateSystemSettings({
        max_concurrent_jobs: Number(formValues.max_concurrent_jobs),
        max_cpu_workers: Number(formValues.max_cpu_workers),
        max_queued_jobs: Number(formValues.max_queued_jobs),
        default_job_timeout_seconds: Number(formValues.default_job_timeout_seconds),
      });
      setSettingsPayload(updated);
      setStatusMsg("Execution settings applied live.");
      await loadAll();
    } catch (err) {
      setError(err.message || "Failed to save execution settings.");
    } finally {
      setSaving(false);
    }
  }

  async function handleCleanup() {
    setStatusMsg("");
    setError("");
    try {
      const rep = await runStorageMaintenance();
      setStatusMsg(
        `Storage maintenance complete: removed ${rep.removed_temp_files} temp file(s), ` +
          `${rep.removed_expired_attempt_logs} expired log(s), pruned ${rep.pruned_job_events} event(s).`
      );
      await loadAll();
    } catch (err) {
      setError(err.message || "Storage maintenance failed.");
    }
  }

  const sys = resources?.system || {};
  const mem = sys.memory || {};
  const disk = sys.disk || {};
  const appProc = resources?.application_process || {};
  const hardLimits = resources?.resource_limits?.hard_enforced_limits || {};
  const softLimits = resources?.resource_limits?.soft_advisory_limits || {};
  const workers = resources?.worker_processes || [];

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">System Resources &amp; Workers</h1>
          <p className="app-subtitle">
            Genuine local host telemetry, worker isolation, concurrency limits, and safe storage maintenance
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/jobs" className="btn btn-secondary btn-sm">
            Job Center
          </a>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadAll()}>
            Refresh
          </button>
          <a href="#/" className="btn btn-primary btn-sm">
            Dashboard
          </a>
        </div>
      </header>

      {error && (
        <p className="error-text" role="alert">
          {error}
        </p>
      )}
      {statusMsg && (
        <p className="muted" role="status">
          {statusMsg}
        </p>
      )}

      {loading && !resources ? (
        <section className="card">
          <p className="muted">Collecting local telemetry...</p>
        </section>
      ) : (
        <>
          <section className="jobs-telemetry-grid" aria-label="Host telemetry overview">
            <div className="jobs-kpi-card">
              <div className="jobs-kpi-label">
                System CPU
                <span className="jobs-scope-badge">{sys.scope || "entire_system"}</span>
              </div>
              <div className="jobs-kpi-value">{fmtVal(sys.cpu_percent, "%")}</div>
              <div className="muted" style={{ fontSize: "0.8rem" }}>
                Logical cores: {fmtVal(sys.logical_cpu_count)} · Backend:{" "}
                {resources?.telemetry_backend || "unknown"}
              </div>
            </div>

            <div className="jobs-kpi-card">
              <div className="jobs-kpi-label">
                System Memory
                <span className="jobs-scope-badge">{sys.scope || "entire_system"}</span>
              </div>
              <div className="jobs-kpi-value">{fmtVal(mem.used_percent, "%")}</div>
              <div className="muted" style={{ fontSize: "0.8rem" }}>
                Available: {fmtVal(mem.available_mb, " MB")} / {fmtVal(mem.total_mb, " MB")}
              </div>
            </div>

            <div className="jobs-kpi-card">
              <div className="jobs-kpi-label">
                Storage Disk Free
                <span className="jobs-scope-badge">{sys.scope || "entire_system"}</span>
              </div>
              <div className="jobs-kpi-value">{fmtVal(disk.free_gb, " GB")}</div>
              <div className="muted" style={{ fontSize: "0.8rem" }}>
                Used: {fmtVal(disk.used_gb, " GB")} / {fmtVal(disk.total_gb, " GB")}
              </div>
            </div>

            <div className="jobs-kpi-card">
              <div className="jobs-kpi-label">
                App Server Process
                <span className="jobs-scope-badge">{appProc.scope || "application_process"}</span>
              </div>
              <div className="jobs-kpi-value">{fmtVal(appProc.rss_mb, " MB")}</div>
              <div className="muted" style={{ fontSize: "0.8rem" }}>
                PID: {fmtVal(appProc.pid)} · Active jobs: {resources?.active_job_count ?? 0} ·
                Queued: {resources?.queued_job_count ?? 0}
              </div>
            </div>
          </section>

          <section className="card">
            <h2>Recent Utilization Trend (In-Memory Ring)</h2>
            <TelemetryTrendChart history={resources?.history || []} />
            {resources?.gpu && (
              <p className="muted" style={{ marginTop: "0.6rem", fontSize: "0.84rem" }}>
                <strong>Hardware Acceleration:</strong>{" "}
                {resources.gpu.available ? "GPU available" : resources.gpu.reason}
              </p>
            )}
          </section>

          <section className="card">
            <h2>Active Worker Subprocesses ({workers.length})</h2>
            {workers.length === 0 ? (
              <p className="muted">No active background worker subprocesses running right now.</p>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Worker ID</th>
                      <th>Job</th>
                      <th>Type</th>
                      <th>PID</th>
                      <th>RSS (MB)</th>
                      <th>CPU Time (s)</th>
                      <th>Elapsed (s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {workers.map((w) => (
                      <tr key={w.worker_id || w.job_id}>
                        <td>{w.worker_id}</td>
                        <td>
                          <a href={`#/jobs/${encodeURIComponent(w.job_id)}`}>{w.job_id}</a>
                        </td>
                        <td>{w.job_type}</td>
                        <td>{w.pid ?? "—"}</td>
                        <td>{fmtVal(w.rss_mb)}</td>
                        <td>{fmtVal(w.cpu_time_seconds)}</td>
                        <td>{fmtVal(w.elapsed_seconds)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {queueInfo && (
              <p className="muted" style={{ marginTop: "0.65rem", fontSize: "0.84rem" }}>
                Scheduler capacity: {queueInfo.running_count} running /{" "}
                {queueInfo.scheduler?.max_running_jobs} max concurrent · {queueInfo.queued_count}{" "}
                queued · {queueInfo.blocked_count} blocked (cap {queueInfo.max_queued_jobs}).
              </p>
            )}
          </section>

          <section className="card">
            <h2>Configured Resource Limits &amp; Local Execution Settings</h2>
            <p className="muted" style={{ fontSize: "0.85rem" }}>
              Hard-enforced limits: max concurrent jobs = {hardLimits.max_concurrent_jobs ?? "—"},
              max CPU workers = {hardLimits.max_cpu_workers ?? "—"}, BLAS threads/worker ={" "}
              {hardLimits.blas_threads_per_worker ?? "—"}. Soft advisory indicators: memory ={" "}
              {softLimits.soft_memory_advisory_mb ?? "—"} MB, CPU ={" "}
              {softLimits.soft_cpu_advisory_percent ?? "—"}%.
            </p>
            {softLimits.enforcement_note && (
              <p className="muted" style={{ fontSize: "0.8rem" }}>
                {softLimits.enforcement_note}
              </p>
            )}

            <form onSubmit={handleSaveSettings}>
              <div className="jobs-settings-grid">
                <label>
                  Max Concurrent Jobs (1-8)
                  <input
                    type="number"
                    min="1"
                    max="8"
                    value={formValues.max_concurrent_jobs}
                    onChange={(e) =>
                      setFormValues((prev) => ({ ...prev, max_concurrent_jobs: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Max CPU Workers (1-16)
                  <input
                    type="number"
                    min="1"
                    max="16"
                    value={formValues.max_cpu_workers}
                    onChange={(e) =>
                      setFormValues((prev) => ({ ...prev, max_cpu_workers: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Max Queued Jobs (1-1000)
                  <input
                    type="number"
                    min="1"
                    max="1000"
                    value={formValues.max_queued_jobs}
                    onChange={(e) =>
                      setFormValues((prev) => ({ ...prev, max_queued_jobs: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Default Job Timeout (seconds)
                  <input
                    type="number"
                    min="10"
                    max="14400"
                    value={formValues.default_job_timeout_seconds}
                    onChange={(e) =>
                      setFormValues((prev) => ({
                        ...prev,
                        default_job_timeout_seconds: e.target.value,
                      }))
                    }
                  />
                </label>
              </div>
              <div className="jobs-actions-cell">
                <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
                  {saving ? "Saving..." : "Apply Live Settings"}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleCleanup}
                >
                  Run Safe Storage Cleanup
                </button>
              </div>
            </form>

            {settingsPayload?.deployment_trust_model && (
              <p className="muted" style={{ marginTop: "0.75rem", fontSize: "0.8rem" }}>
                <strong>Trust Model:</strong> {settingsPayload.deployment_trust_model}
              </p>
            )}
          </section>
        </>
      )}
    </main>
  );
}

export default SystemResourcesPage;
