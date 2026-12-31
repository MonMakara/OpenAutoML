import { useCallback, useEffect, useState } from "react";

import {
  getReproduction,
  listReproductions,
  preflightReproduction,
  startReproduction,
  verifyReproduction,
} from "../../services/lifecycleApi.js";
import { listOptimizationRuns } from "../../services/optimizationApi.js";
import { listTrainingRuns } from "../../services/trainingApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "./lifecycle.css";

const DEFAULT_API = {
  listTrainingRuns,
  listOptimizationRuns,
  listReproductions,
  preflightReproduction,
  startReproduction,
  getReproduction,
  verifyReproduction,
};

const MODES = [
  { id: "reproduce_selected_model", label: "Reproduce Selected Model" },
  { id: "reproduce_configuration", label: "Reproduce Full Configuration" },
  { id: "reproduce_split", label: "Reproduce Split Only" },
  { id: "reproduce_optimization_search", label: "Reproduce Optimization Search" },
];

function ReproducibilityWorkspacePage({ api = DEFAULT_API }) {
  const [trainingRuns, setTrainingRuns] = useState([]);
  const [optRuns, setOptRuns] = useState([]);
  const [reproductions, setReproductions] = useState([]);
  const [runType, setRunType] = useState("training");
  const [referenceRunId, setReferenceRunId] = useState("");
  const [mode, setMode] = useState("reproduce_selected_model");
  const [preflight, setPreflight] = useState(null);
  const [selectedRepro, setSelectedRepro] = useState(null);
  const [metricTol, setMetricTol] = useState("0.0001");
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const loadData = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const [tr, op, reps] = await Promise.all([
          api.listTrainingRuns({ limit: 50, offset: 0, signal }),
          api.listOptimizationRuns({ limit: 50, offset: 0, signal }),
          api.listReproductions({ limit: 50, offset: 0 }, { signal }),
        ]);
        if (signal?.aborted) return;
        const trList = tr?.items || [];
        const opList = op?.items || [];
        setTrainingRuns(trList);
        setOptRuns(opList);
        setReproductions(reps?.items || []);
        if (!referenceRunId && trList.length > 0) {
          setReferenceRunId(trList[0].id);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load reproducibility workspace.");
        }
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, referenceRunId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadData(controller.signal);
    return () => controller.abort();
  }, [loadData]);

  const activeRunOptions = runType === "training" ? trainingRuns : optRuns;

  async function handlePreflight() {
    if (!referenceRunId) return;
    setError("");
    setNotice("");
    try {
      const res = await api.preflightReproduction({
        reference_run_type: runType,
        reference_run_id: referenceRunId,
        mode,
      });
      setPreflight(res);
    } catch (err) {
      setError(err?.message || "Preflight check failed.");
    }
  }

  async function handleStart() {
    if (!referenceRunId) return;
    setSubmitting(true);
    setError("");
    setNotice("");
    try {
      const res = await api.startReproduction({
        reference_run_type: runType,
        reference_run_id: referenceRunId,
        mode,
      });
      setNotice(
        `Controlled reproduction started (ID: ${res.id}). Reference run preserved untouched.`
      );
      setSelectedRepro(res);
      await loadData();
    } catch (err) {
      setError(err?.message || "Failed to start controlled reproduction.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleVerify(reproId) {
    setError("");
    setNotice("");
    try {
      const res = await api.verifyReproduction(reproId, {
        metric_abs_tolerance: Number(metricTol) || 1e-4,
      });
      setSelectedRepro(res);
      setNotice(`Verification completed: ${res.verification_status || "recorded"}.`);
      await loadData();
    } catch (err) {
      setError(err?.message || "Verification failed.");
    }
  }

  return (
    <main>
      <nav className="detail-nav" aria-label="Reproducibility navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Dashboard
        </a>
        <a href="#/experiments" className="btn btn-secondary btn-sm">
          ML Experiments
        </a>
        <a href="#/models" className="btn btn-secondary btn-sm">
          Model Registry
        </a>
        <a href="#/jobs" className="btn btn-secondary btn-sm">
          Job Center
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <h1 className="detail-title">Reproducibility Workspace</h1>
          <p className="app-subtitle">
            Inspect reproduction prerequisites, launch controlled reruns through the unified Job
            Center, and verify numerical consistency within explicit tolerances.
          </p>
        </div>
      </header>

      <div className="lifecycle-notice" role="note">
        <strong>Honest Reproducibility Scope:</strong> OpenAutoML captures dataset SHA-256
        checksums, split manifests, seeds, hyperparameters, and environment snapshots, but cannot
        guarantee bit-for-bit identical floating-point results across different OS, CPU/BLAS, or
        library versions. Reproductions never overwrite reference runs or auto-trigger held-out
        test evaluations.
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}
      {notice && (
        <div className="lifecycle-notice" role="status">
          {notice}
        </div>
      )}

      <section className="card">
        <h2>Preflight & Launch Controlled Rerun</h2>
        <div className="lifecycle-form-row">
          <div className="lifecycle-form-field" style={{ maxWidth: 180 }}>
            <label htmlFor="repro-run-type">Reference Run Type</label>
            <select
              id="repro-run-type"
              value={runType}
              onChange={(e) => {
                setRunType(e.target.value);
                setReferenceRunId("");
                setPreflight(null);
              }}
            >
              <option value="training">Training Run</option>
              <option value="optimization">Optimization Run</option>
            </select>
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="repro-run-id">Reference Run</label>
            <select
              id="repro-run-id"
              value={referenceRunId}
              onChange={(e) => {
                setReferenceRunId(e.target.value);
                setPreflight(null);
              }}
            >
              <option value="">Select a completed run</option>
              {activeRunOptions.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name} ({r.status}) — {r.id.slice(0, 8)}
                </option>
              ))}
            </select>
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="repro-mode">Reproduction Mode</label>
            <select id="repro-mode" value={mode} onChange={(e) => setMode(e.target.value)}>
              {MODES.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handlePreflight}
            disabled={!referenceRunId}
          >
            Run Preflight Check
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={handleStart}
            disabled={!referenceRunId || submitting}
          >
            {submitting ? "Launching..." : "Start Controlled Rerun"}
          </button>
        </div>

        {preflight && (
          <div className="lifecycle-notice" role="region" aria-label="Preflight results">
            <strong>
              Preflight Status:{" "}
              {preflight.ready ? "READY TO REPRODUCE" : "BLOCKED — Missing Prerequisites"}
            </strong>
            {preflight.manifest_checksum && (
              <div>
                Manifest SHA-256: <code>{preflight.manifest_checksum.slice(0, 16)}</code>
              </div>
            )}
            {(preflight.blocking_reasons || []).length > 0 && (
              <ul>
                {preflight.blocking_reasons.map((b, i) => (
                  <li key={i}>{b}</li>
                ))}
              </ul>
            )}
            {(preflight.warnings || []).length > 0 && (
              <ul>
                {preflight.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      <section className="card">
        <div className="lifecycle-form-row">
          <h2 style={{ margin: 0, flex: 1 }}>Reproduction History & Verification</h2>
          <div className="lifecycle-form-field" style={{ maxWidth: 180 }}>
            <label htmlFor="repro-tol">Metric Abs Tolerance</label>
            <input
              id="repro-tol"
              type="number"
              step="0.0001"
              min="0"
              max="1"
              value={metricTol}
              onChange={(e) => setMetricTol(e.target.value)}
            />
          </div>
        </div>

        {loading && <p className="muted">Loading reproductions...</p>}
        {!loading && reproductions.length === 0 && (
          <p className="muted">No controlled reproductions have been executed yet.</p>
        )}
        {!loading && reproductions.length > 0 && (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">ID</th>
                  <th scope="col">Mode</th>
                  <th scope="col">Reference</th>
                  <th scope="col">Status</th>
                  <th scope="col">Verification</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {reproductions.map((rep) => (
                  <tr key={rep.id}>
                    <td>
                      <code>{rep.id.slice(0, 8)}</code>
                    </td>
                    <td>{rep.mode}</td>
                    <td>
                      {rep.reference_run_type}: <code>{rep.reference_run_id?.slice(0, 8)}</code>
                    </td>
                    <td>{rep.status}</td>
                    <td>
                      <span className="format-pill">
                        {rep.verification_status || "pending"}
                      </span>
                    </td>
                    <td>
                      <div className="prep-step-actions">
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => handleVerify(rep.id)}
                        >
                          Verify Consistency
                        </button>
                        {rep.reproduced_job_id && (
                          <a
                            href={`#/jobs/${encodeURIComponent(rep.reproduced_job_id)}`}
                            className="btn btn-secondary btn-sm"
                          >
                            View Job
                          </a>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {selectedRepro && (
          <div style={{ marginTop: "1rem" }}>
            <h3>Selected Reproduction Verification Details</h3>
            <pre className="lifecycle-pre">
              {JSON.stringify(
                selectedRepro.verification_report || selectedRepro,
                null,
                2
              )}
            </pre>
          </div>
        )}
      </section>
    </main>
  );
}

export default ReproducibilityWorkspacePage;
