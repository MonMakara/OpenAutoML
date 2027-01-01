import { useCallback, useEffect, useState } from "react";

import {
  buildModelExportDownloadUrl,
  buildPredictionDownloadUrl,
  deleteModelExport,
  deletePrediction,
  listModelExports,
  listPredictions,
} from "../../services/inferenceApi.js";

const DEFAULT_API = {
  listPredictions,
  deletePrediction,
  buildPredictionDownloadUrl,
  listModelExports,
  deleteModelExport,
  buildModelExportDownloadUrl,
};

function InferenceHistoryPanel({ modelVersionId = "", api = DEFAULT_API }) {
  const [modeFilter, setModeFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [scopeToVersion, setScopeToVersion] = useState(false);
  const [predPage, setPredPage] = useState({ items: [], total: 0, has_more: false });
  const [predOffset, setPredOffset] = useState(0);
  const [expPage, setExpPage] = useState({ items: [], total: 0, has_more: false });
  const [expOffset, setExpOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const limit = 15;

  const loadHistory = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const versionFilter = scopeToVersion && modelVersionId ? modelVersionId : undefined;
        const [preds, exps] = await Promise.all([
          api.listPredictions(
            {
              model_version_id: versionFilter,
              prediction_mode: modeFilter || undefined,
              status: statusFilter || undefined,
              limit,
              offset: predOffset,
            },
            { signal }
          ),
          api.listModelExports(
            {
              model_version_id: versionFilter,
              limit,
              offset: expOffset,
            },
            { signal }
          ),
        ]);
        if (signal?.aborted) return;
        setPredPage(preds || { items: [], total: 0, has_more: false });
        setExpPage(exps || { items: [], total: 0, has_more: false });
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load prediction and export history.");
        }
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, expOffset, modeFilter, modelVersionId, predOffset, scopeToVersion, statusFilter]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadHistory(controller.signal);
    return () => controller.abort();
  }, [loadHistory]);

  async function handleDeletePrediction(id) {
    setError("");
    setNotice("");
    try {
      await api.deletePrediction(id);
      setNotice(`Deleted prediction record '${id}' and cleaned up local result artifacts.`);
      await loadHistory();
    } catch (err) {
      setError(err?.message || "Failed to delete prediction record.");
    }
  }

  async function handleDeleteExport(id) {
    setError("");
    setNotice("");
    try {
      await api.deleteModelExport(id);
      setNotice(`Deleted model export '${id}' and removed stored package file.`);
      await loadHistory();
    } catch (err) {
      setError(err?.message || "Failed to delete model export.");
    }
  }

  return (
    <div style={{ display: "grid", gap: "1.15rem" }}>
      <div className="lifecycle-form-row">
        <div className="lifecycle-form-field">
          <label htmlFor="hist-mode-filter">Prediction Mode</label>
          <select
            id="hist-mode-filter"
            value={modeFilter}
            onChange={(e) => {
              setPredOffset(0);
              setModeFilter(e.target.value);
            }}
          >
            <option value="">All modes</option>
            <option value="single">Single</option>
            <option value="batch">Batch</option>
          </select>
        </div>
        <div className="lifecycle-form-field">
          <label htmlFor="hist-status-filter">Status</label>
          <select
            id="hist-status-filter"
            value={statusFilter}
            onChange={(e) => {
              setPredOffset(0);
              setStatusFilter(e.target.value);
            }}
          >
            <option value="">All statuses</option>
            <option value="completed">Completed</option>
            <option value="running">Running</option>
            <option value="queued">Queued</option>
            <option value="failed">Failed</option>
          </select>
        </div>
        {modelVersionId && (
          <label style={{ display: "flex", alignItems: "center", gap: "0.4rem", alignSelf: "flex-end" }}>
            <input
              type="checkbox"
              checked={scopeToVersion}
              onChange={(e) => {
                setPredOffset(0);
                setExpOffset(0);
                setScopeToVersion(e.target.checked);
              }}
            />
            Filter to selected version
          </label>
        )}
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

      {loading ? (
        <p className="muted">Loading local prediction and export history...</p>
      ) : (
        <>
          <section aria-label="Prediction history">
            <div className="lifecycle-form-row">
              <h2 style={{ margin: 0, flex: 1 }}>
                Prediction History ({predPage.total || 0})
              </h2>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={predOffset === 0}
                onClick={() => setPredOffset(Math.max(0, predOffset - limit))}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!predPage.has_more}
                onClick={() => setPredOffset(predOffset + limit)}
              >
                Next
              </button>
            </div>

            {(predPage.items || []).length === 0 ? (
              <p className="muted" style={{ marginTop: "0.5rem" }}>
                No prediction runs recorded for the current filter.
              </p>
            ) : (
              <div className="table-scroll" style={{ marginTop: "0.6rem" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model & Immutable Version</th>
                      <th>Mode / Status</th>
                      <th>Rows</th>
                      <th>Input Retention</th>
                      <th>Created</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(predPage.items || []).map((item) => (
                      <tr key={item.id}>
                        <td>
                          <strong>{item.registered_model_name}</strong> v{item.model_version_number}
                          <div className="muted" style={{ fontSize: "0.75rem" }}>
                            <code>{item.model_version_id}</code>
                          </div>
                        </td>
                        <td>
                          <span className="format-pill">{item.prediction_mode}</span>{" "}
                          <span className={`lifecycle-pill lifecycle-pill-${item.status}`}>
                            {item.status}
                          </span>
                        </td>
                        <td>
                          {item.successful_row_count}/{item.input_row_count}
                          {item.failed_row_count > 0 && ` (${item.failed_row_count} failed)`}
                        </td>
                        <td>
                          {item.retain_raw_inputs
                            ? "Raw inputs retained (opt-in)"
                            : "Metadata only (privacy default)"}
                        </td>
                        <td>
                          {item.created_at ? new Date(item.created_at).toLocaleString() : "—"}
                        </td>
                        <td>
                          <div className="prep-step-actions">
                            {item.result_available && (
                              <a
                                className="btn btn-secondary btn-sm"
                                href={api.buildPredictionDownloadUrl(item.id, { format: "csv" })}
                              >
                                CSV
                              </a>
                            )}
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleDeletePrediction(item.id)}
                            >
                              Delete
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section aria-label="Model export history">
            <div className="lifecycle-form-row">
              <h2 style={{ margin: 0, flex: 1 }}>
                Model Export History ({expPage.total || 0})
              </h2>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={expOffset === 0}
                onClick={() => setExpOffset(Math.max(0, expOffset - limit))}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!expPage.has_more}
                onClick={() => setExpOffset(expOffset + limit)}
              >
                Next
              </button>
            </div>

            {(expPage.items || []).length === 0 ? (
              <p className="muted" style={{ marginTop: "0.5rem" }}>
                No model exports recorded yet.
              </p>
            ) : (
              <div className="table-scroll" style={{ marginTop: "0.6rem" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model & Immutable Version</th>
                      <th>Format / Status</th>
                      <th>Parity</th>
                      <th>SHA-256</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(expPage.items || []).map((exp) => {
                      const parityStatus =
                        exp.parity_verification?.status || exp.parity_status || "not_applicable";
                      const sha = exp.sha256_checksum || exp.package_sha256;
                      return (
                        <tr key={exp.id}>
                          <td>
                            <strong>{exp.registered_model_name}</strong> v{exp.model_version_number}
                            <div className="muted" style={{ fontSize: "0.75rem" }}>
                              <code>{exp.model_version_id}</code>
                            </div>
                          </td>
                          <td>
                            <code>{exp.export_format}</code>{" "}
                            <span className={`lifecycle-pill lifecycle-pill-${exp.status}`}>
                              {exp.status}
                            </span>
                          </td>
                          <td>
                            <code>{parityStatus}</code>
                          </td>
                          <td>
                            {sha ? <code>{sha.slice(0, 12)}…</code> : "—"}
                          </td>
                          <td>
                            <div className="prep-step-actions">
                              {exp.download_available && (
                                <a
                                  className="btn btn-secondary btn-sm"
                                  href={api.buildModelExportDownloadUrl(exp.id)}
                                >
                                  Download
                                </a>
                              )}
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => handleDeleteExport(exp.id)}
                              >
                                Delete
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

export default InferenceHistoryPanel;
