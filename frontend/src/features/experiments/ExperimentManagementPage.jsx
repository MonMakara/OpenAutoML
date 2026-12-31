import { useCallback, useEffect, useState } from "react";

import {
  deleteExperiment,
  duplicateExperiment,
  listExperiments,
  updateExperiment,
} from "../../services/experimentsApi.js";
import "../dataset-management/datasetManagement.css";
import "../eda/eda.css";
import "./experiments.css";

const DEFAULT_API = {
  listExperiments,
  updateExperiment,
  duplicateExperiment,
  deleteExperiment,
};

const PAGE_SIZE = 10;

const STATUS_META = {
  draft: { label: "Draft", className: "exp-status-draft" },
  invalid: { label: "Invalid Configuration", className: "exp-status-invalid" },
  ready_for_training: { label: "Ready for Future Training", className: "exp-status-ready" },
};

function ExperimentManagementPage({ api = DEFAULT_API }) {
  const [items, setItems] = useState([]);
  const [pagination, setPagination] = useState({ total: 0, limit: PAGE_SIZE, offset: 0, has_more: false });
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [renamingId, setRenamingId] = useState(null);
  const [renameValue, setRenameValue] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);

  const loadExperiments = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const data = await api.listExperiments({
          limit: PAGE_SIZE,
          offset: (page - 1) * PAGE_SIZE,
          signal,
        });
        setItems(data.items || []);
        setPagination(data.pagination || { total: 0, limit: PAGE_SIZE, offset: 0, has_more: false });
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load ML experiments.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, page]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadExperiments(controller.signal);
    return () => controller.abort();
  }, [loadExperiments]);

  async function handleRenameSubmit(expId) {
    if (!renameValue.trim()) return;
    try {
      await api.updateExperiment(expId, { name: renameValue.trim() });
      setRenamingId(null);
      setRenameValue("");
      await loadExperiments();
    } catch (err) {
      setError(err?.message || "Failed to rename experiment.");
    }
  }

  async function handleDuplicate(expId) {
    try {
      await api.duplicateExperiment(expId);
      await loadExperiments();
    } catch (err) {
      setError(err?.message || "Failed to duplicate experiment.");
    }
  }

  async function handleDelete(expId) {
    try {
      await api.deleteExperiment(expId);
      setConfirmDeleteId(null);
      await loadExperiments();
    } catch (err) {
      setError(err?.message || "Failed to delete experiment.");
    }
  }

  return (
    <main>
      <nav className="detail-nav" aria-label="Experiments navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Back to Datasets
        </a>
        <a href="#/models" className="btn btn-secondary btn-sm">
          Model Registry
        </a>
        <a href="#/reproducibility" className="btn btn-secondary btn-sm">
          Reproducibility
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <h1 className="detail-title">ML Experiments</h1>
          <p className="app-subtitle">
            Configure reproducible machine learning experiments, data splits, cross-validation,
            evaluation metrics, and verify training readiness.
          </p>
        </div>
        <a href="#/experiments/new" className="btn btn-primary btn-sm">
          + Create Experiment
        </a>
      </header>

      {loading && (
        <section className="card" role="status" aria-live="polite">
          <p className="muted">Loading experiments...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadExperiments()}>
            Retry
          </button>
        </div>
      )}

      {!loading && !error && items.length === 0 && (
        <section className="card">
          <h2>No Experiments Configured Yet</h2>
          <p className="muted">
            Create your first ML experiment using the guided setup wizard to configure target
            selection, problem type, features, splitting, cross-validation, and metrics.
          </p>
          <a href="#/experiments/new" className="btn btn-primary btn-sm">
            Start Guided Setup Wizard
          </a>
        </section>
      )}

      {!loading && !error && items.length > 0 && (
        <section className="card">
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Experiment</th>
                  <th scope="col">Dataset</th>
                  <th scope="col">Target</th>
                  <th scope="col">Problem Type</th>
                  <th scope="col">Status</th>
                  <th scope="col">Updated</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((exp) => {
                  const badge = STATUS_META[exp.status] || STATUS_META.draft;
                  return (
                    <tr key={exp.id}>
                      <td>
                        {renamingId === exp.id ? (
                          <div className="prep-step-actions">
                            <input
                              type="text"
                              aria-label="New experiment name"
                              value={renameValue}
                              onChange={(e) => setRenameValue(e.target.value)}
                            />
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              onClick={() => handleRenameSubmit(exp.id)}
                            >
                              Save
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => setRenamingId(null)}
                            >
                              Cancel
                            </button>
                          </div>
                        ) : (
                          <>
                            <strong>{exp.name}</strong>{" "}
                            <span className="format-pill">v{exp.version}</span>
                          </>
                        )}
                      </td>
                      <td>{exp.dataset_display_name || exp.dataset_id}</td>
                      <td>{exp.target_column}</td>
                      <td>{exp.problem_type.replaceAll("_", " ")}</td>
                      <td>
                        <span className={`eda-badge ${badge.className}`}>{badge.label}</span>
                      </td>
                      <td>{new Date(exp.updated_at).toLocaleString()}</td>
                      <td>
                        <div className="prep-step-actions">
                          <a
                            href={`#/experiments/${encodeURIComponent(exp.id)}/hub`}
                            className="btn btn-primary btn-sm"
                          >
                            Hub
                          </a>
                          <a
                            href={`#/experiments/${encodeURIComponent(exp.id)}`}
                            className="btn btn-secondary btn-sm"
                          >
                            Open
                          </a>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => {
                              setRenamingId(exp.id);
                              setRenameValue(exp.name);
                            }}
                          >
                            Rename
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => handleDuplicate(exp.id)}
                          >
                            Duplicate
                          </button>
                          {confirmDeleteId === exp.id ? (
                            <>
                              <button
                                type="button"
                                className="btn btn-danger btn-sm"
                                onClick={() => handleDelete(exp.id)}
                              >
                                Confirm Delete
                              </button>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => setConfirmDeleteId(null)}
                              >
                                Cancel
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              onClick={() => setConfirmDeleteId(exp.id)}
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="exp-wizard-nav">
            <span className="muted">
              Showing {items.length} of {pagination.total} experiment(s)
            </span>
            <div className="prep-step-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!pagination.has_more}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </div>
        </section>
      )}
    </main>
  );
}

export default ExperimentManagementPage;
