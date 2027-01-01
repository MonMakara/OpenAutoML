import { useState } from "react";

import {
  buildPredictionDownloadUrl,
  getPredictionResults,
  getPredictionStatus,
  inspectBatchPredictionUpload,
  submitBatchPrediction,
} from "../../services/inferenceApi.js";

const DEFAULT_API = {
  inspectBatchPredictionUpload,
  submitBatchPrediction,
  getPredictionStatus,
  getPredictionResults,
  buildPredictionDownloadUrl,
};

function BatchPredictionPanel({ modelVersionId, api = DEFAULT_API }) {
  const [file, setFile] = useState(null);
  const [inspection, setInspection] = useState(null);
  const [columnMapping, setColumnMapping] = useState({});
  const [failurePolicy, setFailurePolicy] = useState("partial");
  const [extraColumnsPolicy, setExtraColumnsPolicy] = useState("ignore_extra");
  const [includeInputColumns, setIncludeInputColumns] = useState(false);
  const [background, setBackground] = useState(true);
  const [inspecting, setInspecting] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [runStatus, setRunStatus] = useState(null);
  const [resultsPage, setResultsPage] = useState(null);
  const [pageOffset, setPageOffset] = useState(0);
  const [error, setError] = useState("");
  const pageLimit = 25;

  function handleFileChange(event) {
    const selected = event.target.files?.[0] || null;
    setFile(selected);
    setInspection(null);
    setColumnMapping({});
    setRunStatus(null);
    setResultsPage(null);
    setPageOffset(0);
    setError("");
  }

  async function handleInspect() {
    if (!modelVersionId || !file) return;
    setInspecting(true);
    setError("");
    try {
      const res = await api.inspectBatchPredictionUpload(modelVersionId, { file });
      setInspection(res);
      setColumnMapping({});
    } catch (err) {
      setError(err?.message || "Failed to inspect uploaded batch file.");
    } finally {
      setInspecting(false);
    }
  }

  function handleMappingChange(targetFeature, sourceColumn) {
    setColumnMapping((prev) => {
      const next = { ...prev };
      Object.keys(next).forEach((src) => {
        if (next[src] === targetFeature) {
          delete next[src];
        }
      });
      if (sourceColumn) {
        next[sourceColumn] = targetFeature;
      }
      return next;
    });
  }

  function getMappedSourceForFeature(targetFeature) {
    const entry = Object.entries(columnMapping).find(([, target]) => target === targetFeature);
    return entry ? entry[0] : "";
  }

  async function loadResults(predictionId, nextOffset = 0) {
    const page = await api.getPredictionResults(predictionId, {
      limit: pageLimit,
      offset: nextOffset,
    });
    setResultsPage(page);
    setPageOffset(nextOffset);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!modelVersionId || !file) return;
    setSubmitting(true);
    setError("");
    setResultsPage(null);
    setPageOffset(0);
    try {
      const res = await api.submitBatchPrediction(modelVersionId, {
        file,
        failurePolicy,
        columnMapping,
        extraColumnsPolicy,
        includeInputColumns,
        retainRawInputs: false,
        background,
      });
      setRunStatus(res);
      if (res?.result_available && res?.id) {
        await loadResults(res.id, 0);
      }
    } catch (err) {
      setError(err?.message || "Batch prediction submission failed.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRefreshStatus() {
    if (!runStatus?.id) return;
    setRefreshing(true);
    setError("");
    try {
      const updated = await api.getPredictionStatus(runStatus.id);
      setRunStatus((prev) => ({ ...(prev || {}), ...updated }));
      if (updated?.result_available) {
        await loadResults(runStatus.id, pageOffset);
      }
    } catch (err) {
      setError(err?.message || "Failed to refresh batch prediction status.");
    } finally {
      setRefreshing(false);
    }
  }

  async function handlePageChange(nextOffset) {
    if (!runStatus?.id || nextOffset < 0) return;
    setError("");
    try {
      await loadResults(runStatus.id, nextOffset);
    } catch (err) {
      setError(err?.message || "Failed to load prediction results page.");
    }
  }

  if (!modelVersionId) {
    return <p className="muted">Select an active model version to configure batch predictions.</p>;
  }

  const missingFeatures = inspection?.missing_features || [];
  const detectedColumns = inspection?.detected_columns || [];

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <div>
        <h2>Batch Prediction Upload</h2>
        <p className="muted" style={{ margin: "0.25rem 0 0", fontSize: "0.88rem" }}>
          Upload a CSV or XLSX file containing feature records (target column is never required).
          Uploaded input files are removed automatically after processing unless retention is
          explicitly enabled.
        </p>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      <form onSubmit={handleSubmit} style={{ display: "grid", gap: "1rem" }}>
        <div className="lifecycle-form-row">
          <div className="lifecycle-form-field">
            <label htmlFor="batch-upload-file">CSV or XLSX Input File</label>
            <input
              id="batch-upload-file"
              type="file"
              accept=".csv,.xlsx"
              onChange={handleFileChange}
            />
          </div>
          <div style={{ alignSelf: "flex-end" }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={!file || inspecting}
              onClick={handleInspect}
            >
              {inspecting ? "Inspecting..." : "Inspect Columns"}
            </button>
          </div>
        </div>

        {inspection && (
          <div className="lifecycle-notice" role="status">
            <strong>
              File Inspection: <code>{inspection.filename}</code>
            </strong>
            <div className="muted" style={{ fontSize: "0.85rem", marginTop: "0.3rem" }}>
              Rows: <strong>{inspection.row_count}</strong> · Columns:{" "}
              <strong>{inspection.column_count}</strong> · Ready without mapping:{" "}
              <strong>{inspection.ready_without_mapping ? "Yes" : "Column mapping required"}</strong>
            </div>
            {inspection.target_column_present && (
              <div className="muted" style={{ fontSize: "0.84rem", marginTop: "0.25rem" }}>
                Note: The model target column is present in this file and will be treated as an extra
                column (never used for refitting).
              </div>
            )}
            {inspection.extra_columns?.length > 0 && (
              <div className="muted" style={{ fontSize: "0.84rem", marginTop: "0.25rem" }}>
                Extra columns detected: {inspection.extra_columns.join(", ")}
              </div>
            )}
          </div>
        )}

        {missingFeatures.length > 0 && (
          <div className="card" style={{ margin: 0 }}>
            <h3>Explicit Column Mapping</h3>
            <p className="muted" style={{ fontSize: "0.84rem" }}>
              Map uploaded columns to each missing required model feature before starting batch
              inference.
            </p>
            <div className="inference-form-grid">
              {missingFeatures.map((feature) => (
                <div key={feature} className="inference-field">
                  <label htmlFor={`map-feature-${feature}`}>
                    Model feature: <code>{feature}</code>
                  </label>
                  <select
                    id={`map-feature-${feature}`}
                    value={getMappedSourceForFeature(feature)}
                    onChange={(e) => handleMappingChange(feature, e.target.value)}
                  >
                    <option value="">-- Select uploaded column --</option>
                    {detectedColumns.map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="lifecycle-form-row">
          <div className="lifecycle-form-field">
            <label htmlFor="batch-failure-policy">Row Failure Policy</label>
            <select
              id="batch-failure-policy"
              value={failurePolicy}
              onChange={(e) => setFailurePolicy(e.target.value)}
            >
              <option value="partial">Partial (predict valid rows, report invalid rows)</option>
              <option value="strict">Strict (fail batch if any row is invalid)</option>
            </select>
          </div>
          <div className="lifecycle-form-field">
            <label htmlFor="batch-extra-policy">Extra Columns Policy</label>
            <select
              id="batch-extra-policy"
              value={extraColumnsPolicy}
              onChange={(e) => setExtraColumnsPolicy(e.target.value)}
            >
              <option value="ignore_extra">Ignore extra columns with warning</option>
              <option value="reject_unknown">Reject files with extra columns</option>
            </select>
          </div>
        </div>

        <div className="lifecycle-form-row">
          <label style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <input
              type="checkbox"
              checked={includeInputColumns}
              onChange={(e) => setIncludeInputColumns(e.target.checked)}
            />
            Include original input columns in downloadable results (formula-neutralized)
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <input
              type="checkbox"
              checked={background}
              onChange={(e) => setBackground(e.target.checked)}
            />
            Execute via M11 Background Job Manager
          </label>
        </div>

        <div>
          <button type="submit" className="btn btn-primary btn-sm" disabled={!file || submitting}>
            {submitting ? "Submitting Batch..." : "Start Batch Prediction"}
          </button>
        </div>
      </form>

      {runStatus && (
        <section className="card" style={{ margin: 0 }} aria-label="Batch prediction status">
          <div className="lifecycle-form-row">
            <h3 style={{ margin: 0, flex: 1 }}>
              Batch Run <code>{runStatus.id}</code>
            </h3>
            <span className={`lifecycle-pill lifecycle-pill-${runStatus.status}`}>
              {runStatus.status}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={refreshing}
              onClick={handleRefreshStatus}
            >
              {refreshing ? "Refreshing..." : "Refresh Status"}
            </button>
          </div>

          <div className="inference-status-grid">
            <div>
              <span className="muted">Total Rows</span>
              <strong>{runStatus.input_row_count ?? 0}</strong>
            </div>
            <div>
              <span className="muted">Valid Rows</span>
              <strong>{runStatus.valid_row_count ?? 0}</strong>
            </div>
            <div>
              <span className="muted">Successful</span>
              <strong>{runStatus.successful_row_count ?? 0}</strong>
            </div>
            <div>
              <span className="muted">Failed</span>
              <strong>{runStatus.failed_row_count ?? 0}</strong>
            </div>
          </div>

          {runStatus.background_job_id && (
            <p className="muted" style={{ fontSize: "0.85rem", marginTop: "0.6rem" }}>
              Background Job:{" "}
              <a href={`#/jobs/${encodeURIComponent(runStatus.background_job_id)}`}>
                View in Job Center ({runStatus.background_job_id})
              </a>
            </p>
          )}

          {runStatus.error_message && (
            <div className="alert alert-error" role="alert" style={{ marginTop: "0.6rem" }}>
              {runStatus.error_message}
            </div>
          )}

          {runStatus.result_available && (
            <div className="lifecycle-form-row" style={{ marginTop: "0.75rem" }}>
              <a
                className="btn btn-secondary btn-sm"
                href={api.buildPredictionDownloadUrl(runStatus.id, {
                  format: "csv",
                  includeInputColumns,
                })}
              >
                Download CSV
              </a>
              <a
                className="btn btn-secondary btn-sm"
                href={api.buildPredictionDownloadUrl(runStatus.id, {
                  format: "json",
                  includeInputColumns,
                })}
              >
                Download JSON
              </a>
              <a
                className="btn btn-secondary btn-sm"
                href={api.buildPredictionDownloadUrl(runStatus.id, {
                  format: "xlsx",
                  includeInputColumns,
                })}
              >
                Download XLSX
              </a>
            </div>
          )}
        </section>
      )}

      {resultsPage && (
        <section className="card" style={{ margin: 0 }} aria-label="Batch prediction results preview">
          <div className="lifecycle-form-row">
            <h3 style={{ margin: 0, flex: 1 }}>
              Paginated Results Preview ({resultsPage.total_rows} total rows)
            </h3>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={pageOffset === 0}
              onClick={() => handlePageChange(Math.max(0, pageOffset - pageLimit))}
            >
              Previous
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={!resultsPage.has_more}
              onClick={() => handlePageChange(pageOffset + pageLimit)}
            >
              Next
            </button>
          </div>

          <div className="table-scroll" style={{ marginTop: "0.75rem" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Row #</th>
                  <th>Status</th>
                  <th>Prediction</th>
                  <th>Probabilities / Details</th>
                  <th>Warnings / Errors</th>
                </tr>
              </thead>
              <tbody>
                {(resultsPage.rows || []).map((row) => (
                  <tr key={row.row_index}>
                    <td>{row.row_index}</td>
                    <td>{row.status}</td>
                    <td>
                      {row.prediction !== null && row.prediction !== undefined
                        ? String(row.prediction)
                        : "—"}
                    </td>
                    <td>
                      {row.probabilities
                        ? Object.entries(row.probabilities)
                            .map(([cls, prob]) => `${cls}: ${(Number(prob) * 100).toFixed(1)}%`)
                            .join(", ")
                        : "—"}
                    </td>
                    <td>
                      {row.errors?.length
                        ? row.errors.map((e) => e.message || e.code).join("; ")
                        : row.warnings?.length
                          ? row.warnings.map((w) => w.message || w.code).join("; ")
                          : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

export default BatchPredictionPanel;
