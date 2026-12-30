import { useCallback, useEffect, useState } from "react";

import {
  buildOptimizationExportUrl,
  fetchOptimizationRun,
  listOptimizationRuns,
} from "../../services/optimizationApi.js";
import { REUSE_OPT_CONFIG_STORAGE_KEY } from "./optimizationUtils.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "../training/training.css";
import "./optimization.css";

const PAGE_SIZE = 15;
const DEFAULT_API = { listOptimizationRuns, fetchOptimizationRun };

function formatNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function OptimizationHistoryPage({ api = DEFAULT_API }) {
  const [runs, setRuns] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [problemTypeFilter, setProblemTypeFilter] = useState("");
  const [methodFilter, setMethodFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [reusingId, setReusingId] = useState("");

  const loadRuns = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const res = await api.listOptimizationRuns({
          problemType: problemTypeFilter || null,
          method: methodFilter || null,
          status: statusFilter || null,
          limit: PAGE_SIZE,
          offset,
          signal,
        });
        if (!signal?.aborted) {
          setRuns(res.items || []);
          setTotal(res.pagination?.total ?? (res.items || []).length);
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err.message || "Failed to load optimization history.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, methodFilter, offset, problemTypeFilter, statusFilter]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadRuns(controller.signal);
    return () => controller.abort();
  }, [loadRuns]);

  const handleReuse = async (run) => {
    setReusingId(run.id);
    setError("");
    try {
      const detail = await api.fetchOptimizationRun(run.id);
      try {
        window.sessionStorage?.setItem(
          REUSE_OPT_CONFIG_STORAGE_KEY,
          JSON.stringify({
            experiment_id: detail.experiment_id,
            config: detail.run_config || {},
          })
        );
      } catch {
        // Ignore restricted sessionStorage.
      }
      window.location.hash = `#/optimization/new?experimentId=${encodeURIComponent(
        detail.experiment_id
      )}`;
    } catch (err) {
      setError(err.message || "Could not load configuration for reuse.");
    } finally {
      setReusingId("");
    }
  };

  const distinctProblemTypes = new Set(runs.map((r) => r.problem_type).filter(Boolean));
  const distinctSplitIds = new Set(runs.map((r) => r.split_id).filter(Boolean));
  const distinctMetrics = new Set(runs.map((r) => r.primary_metric).filter(Boolean));

  const hasMixedProblemTypes = distinctProblemTypes.size > 1;
  const hasMixedSplits = distinctSplitIds.size > 1;
  const hasMixedMetrics = !hasMixedProblemTypes && distinctMetrics.size > 1;

  return (
    <main>
      <header className="app-header">
        <div>
          <h1 className="app-title">Hyperparameter Optimization History</h1>
          <p className="app-subtitle">
            Review past hyperparameter searches, inspect trial rankings, export JSON/CSV reports,
            or reuse validated optimization configurations.
          </p>
        </div>
        <div className="eda-header-actions">
          <a href="#/optimization/new" className="btn btn-primary btn-sm">
            + New Optimization
          </a>
          <a href="#/training" className="btn btn-secondary btn-sm">
            Standard Training History
          </a>
          <a href="#/experiments" className="btn btn-secondary btn-sm">
            Experiments
          </a>
          <a href="#/" className="btn btn-secondary btn-sm">
            Dashboard
          </a>
        </div>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          {error}
        </div>
      )}

      {hasMixedProblemTypes && (
        <div className="eda-warning-box" role="note" style={{ marginBottom: "0.75rem" }}>
          <strong>Mixed Task Families:</strong> This page includes both classification and
          regression optimization runs. Do not compare classification scores directly against
          regression error metrics.
        </div>
      )}
      {hasMixedSplits && (
        <div className="eda-note-box" role="note" style={{ marginBottom: "0.75rem" }}>
          <strong>Different Dataset Splits:</strong> Listed runs were evaluated across different
          split manifests; compare scores only across runs sharing the same experiment and split
          ID.
        </div>
      )}
      {hasMixedMetrics && (
        <div className="eda-note-box" role="note" style={{ marginBottom: "0.75rem" }}>
          <strong>Mixed Primary Metrics:</strong> Listed runs optimize different primary metrics
          and are not directly comparable on a single scale.
        </div>
      )}

      <section className="card stack">
        <div className="eda-controls">
          <div className="eda-control-group">
            <label htmlFor="opt-hist-problem">Problem Type</label>
            <select
              id="opt-hist-problem"
              value={problemTypeFilter}
              onChange={(e) => {
                setProblemTypeFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All Problem Types</option>
              <option value="binary_classification">Binary Classification</option>
              <option value="multiclass_classification">Multiclass Classification</option>
              <option value="regression">Regression</option>
            </select>
          </div>
          <div className="eda-control-group">
            <label htmlFor="opt-hist-method">Search Method</label>
            <select
              id="opt-hist-method"
              value={methodFilter}
              onChange={(e) => {
                setMethodFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All Methods</option>
              <option value="grid_search">Grid Search</option>
              <option value="random_search">Random Search</option>
              <option value="optuna_tpe">Optuna TPE</option>
            </select>
          </div>
          <div className="eda-control-group">
            <label htmlFor="opt-hist-status">Status</label>
            <select
              id="opt-hist-status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All Statuses</option>
              <option value="completed">Completed</option>
              <option value="partially_completed">Partially Completed</option>
              <option value="running">Running</option>
              <option value="cancelled">Cancelled</option>
              <option value="interrupted">Interrupted</option>
              <option value="failed">Failed</option>
            </select>
          </div>
        </div>

        {loading ? (
          <p className="muted">Loading optimization history…</p>
        ) : runs.length === 0 ? (
          <div className="eda-note-box">
            No optimization runs found.{" "}
            <a href="#/optimization/new">Launch your first hyperparameter optimization run</a>.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run Name</th>
                  <th>Problem</th>
                  <th>Method</th>
                  <th>Primary Metric</th>
                  <th>Best Score</th>
                  <th>Trials</th>
                  <th>Status</th>
                  <th>Duration</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id}>
                    <td>
                      <strong>{run.name}</strong>
                      {run.experiment_name && (
                        <div className="muted" style={{ fontSize: "0.78rem" }}>
                          {run.experiment_name}
                        </div>
                      )}
                    </td>
                    <td>{run.problem_type.replaceAll("_", " ")}</td>
                    <td>{run.method.replaceAll("_", " ")}</td>
                    <td>
                      {run.primary_metric} ({run.direction})
                    </td>
                    <td>
                      <strong>{formatNum(run.best_score)}</strong>
                    </td>
                    <td>
                      {run.completed_trials} / {run.max_trials}
                      {(run.failed_trials > 0 || run.pruned_trials > 0) && (
                        <div className="muted" style={{ fontSize: "0.76rem" }}>
                          {run.failed_trials} failed · {run.pruned_trials} pruned
                        </div>
                      )}
                    </td>
                    <td>
                      <span className={`format-pill train-status-${run.status}`}>
                        {run.status.replaceAll("_", " ")}
                      </span>
                    </td>
                    <td>{run.duration_seconds != null ? `${formatNum(run.duration_seconds, 2)}s` : "—"}</td>
                    <td>
                      <div className="train-tag-row">
                        <a
                          href={`#/optimization/${encodeURIComponent(run.id)}`}
                          className="btn btn-primary btn-sm"
                        >
                          Open
                        </a>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={reusingId === run.id}
                          onClick={() => handleReuse(run)}
                        >
                          {reusingId === run.id ? "Loading…" : "Reuse"}
                        </button>
                        <a
                          href={buildOptimizationExportUrl(run.id, "json")}
                          className="btn btn-secondary btn-sm"
                          download
                        >
                          JSON
                        </a>
                        <a
                          href={buildOptimizationExportUrl(run.id, "csv")}
                          className="btn btn-secondary btn-sm"
                          download
                        >
                          CSV
                        </a>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {total > PAGE_SIZE && (
          <div className="pagination-controls">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
            >
              Previous
            </button>
            <span className="muted">
              Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset((o) => o + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
        )}
      </section>
    </main>
  );
}

export default OptimizationHistoryPage;
