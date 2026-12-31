import { useCallback, useEffect, useState } from "react";

import { fetchDatasetAnalysis } from "../../services/datasetInspectionApi.js";
import { formatFileSize } from "../dataset-management/formatters.js";
import DatasetVersionsPanel from "../lifecycle/DatasetVersionsPanel.jsx";
import DatasetPreviewTable from "./DatasetPreviewTable.jsx";
import DatasetQualityView from "./DatasetQualityView.jsx";
import DatasetStatisticsView from "./DatasetStatisticsView.jsx";
import "../dataset-management/datasetManagement.css";
import "./datasetInspection.css";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "preview", label: "Data Preview" },
  { id: "columns", label: "Columns" },
  { id: "quality", label: "Data Quality" },
  { id: "statistics", label: "Statistics" },
  { id: "versions", label: "Versions" },
];

const DEFAULT_INSPECTION_API = {
  fetchDatasetAnalysis,
};

function DatasetDetailPage({
  datasetId,
  api = DEFAULT_INSPECTION_API,
  renderPreviewTab,
  renderQualityTab,
  renderStatisticsTab,
}) {
  const [activeTab, setActiveTab] = useState("overview");
  const [analysis, setAnalysis] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");

  const loadAnalysis = useCallback(
    async (signal) => {
      setLoading(true);
      setErrorMessage("");
      try {
        const data = await api.fetchDatasetAnalysis(datasetId, { signal });
        setAnalysis(data);
      } catch (err) {
        if (err?.name === "AbortError") {
          return;
        }
        setErrorMessage(err?.message || "Failed to load dataset profile.");
      } finally {
        if (!signal?.aborted) {
          setLoading(false);
        }
      }
    },
    [api, datasetId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadAnalysis(controller.signal);
    return () => controller.abort();
  }, [loadAnalysis]);

  const columns = analysis?.columns || [];
  const typeCounts = analysis?.column_type_counts || {};

  return (
    <main>
      <nav className="detail-nav" aria-label="Dataset navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Back to Datasets
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <div className="detail-title-row">
            <h1 className="detail-title">
              {analysis?.display_name || "Dataset Details"}
            </h1>
            {analysis?.file_format && (
              <span className="format-pill">{analysis.file_format}</span>
            )}
          </div>
          <p className="app-subtitle">
            Inspect dataset rows, inferred column types, data quality observations, and
            descriptive statistics.
          </p>
        </div>
        <div className="detail-actions">
          <a
            href={`#/datasets/${encodeURIComponent(datasetId)}/eda`}
            className="btn btn-primary btn-sm"
          >
            Open EDA Workspace
          </a>
          <a
            href={`#/datasets/${encodeURIComponent(datasetId)}/preprocessing`}
            className="btn btn-secondary btn-sm"
          >
            Open Preprocessing
          </a>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadAnalysis()}
            disabled={loading}
          >
            Refresh Profile
          </button>
        </div>
      </header>

      {loading && (
        <section className="card" role="status" aria-live="polite">
          <p className="muted">Loading dataset profile...</p>
        </section>
      )}

      {!loading && errorMessage && (
        <section className="card">
          <div className="alert alert-error" role="alert">
            <span>{errorMessage}</span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => loadAnalysis()}
            >
              Retry
            </button>
          </div>
        </section>
      )}

      {!loading && !errorMessage && analysis && (
        <>
          <section className="kpi-grid" aria-label="Dataset summary metrics">
            <div className="kpi-card">
              <span className="kpi-label">Rows</span>
              <span className="kpi-value">{analysis.row_count.toLocaleString()}</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Columns</span>
              <span className="kpi-value">{analysis.column_count}</span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">File Size</span>
              <span className="kpi-value">
                {analysis.file_size_bytes != null
                  ? formatFileSize(analysis.file_size_bytes)
                  : "—"}
              </span>
              <span className="kpi-sub">
                Format: {(analysis.file_format || "unknown").toUpperCase()}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Missing Values</span>
              <span className="kpi-value">
                {analysis.total_missing_values.toLocaleString()}
              </span>
              <span className="kpi-sub">
                {analysis.total_missing_percentage ?? 0}% of all cells
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Duplicate Rows</span>
              <span className="kpi-value">
                {analysis.duplicate_row_count.toLocaleString()}
              </span>
              <span className="kpi-sub">
                {analysis.duplicate_row_percentage ?? 0}% of rows
              </span>
            </div>
          </section>

          <div className="tabs-bar" role="tablist" aria-label="Dataset inspection sections">
            {TABS.map((tab) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`tab-${tab.id}`}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={`panel-${tab.id}`}
                  className={`tab-btn${selected ? " tab-btn-active" : ""}`}
                  onClick={() => setActiveTab(tab.id)}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {activeTab === "overview" && (
            <section
              id="panel-overview"
              role="tabpanel"
              aria-labelledby="tab-overview"
              className="card"
            >
              <h2>Dataset Overview</h2>
              <p className="muted">
                Column types below are automatically inferred from your data. Review them
                before configuring any future machine learning experiment.
              </p>
              <div className="type-dist-grid">
                {Object.entries(typeCounts)
                  .filter(([, count]) => count > 0)
                  .map(([typeName, count]) => (
                    <div key={typeName} className="type-dist-item">
                      <span className={`type-pill type-${typeName}`}>{typeName}</span>
                      <div className="kpi-value">{count}</div>
                      <span className="kpi-sub">
                        {count === 1 ? "column" : "columns"}
                      </span>
                    </div>
                  ))}
              </div>
              {analysis.methodology_notes?.length > 0 && (
                <>
                  <h3>How These Numbers Are Calculated</h3>
                  <ul className="notes-list">
                    {analysis.methodology_notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </>
              )}
            </section>
          )}

          {activeTab === "preview" && (
            <section
              id="panel-preview"
              role="tabpanel"
              aria-labelledby="tab-preview"
              className="card"
            >
              {renderPreviewTab ? (
                renderPreviewTab(datasetId)
              ) : (
                <DatasetPreviewTable datasetId={datasetId} />
              )}
            </section>
          )}

          {activeTab === "columns" && (
            <section
              id="panel-columns"
              role="tabpanel"
              aria-labelledby="tab-columns"
              className="card"
            >
              <h2>Columns ({columns.length})</h2>
              {columns.length === 0 ? (
                <div className="empty-state">No column metadata available.</div>
              ) : (
                <div className="dataset-table-wrap">
                  <table className="dataset-table">
                    <thead>
                      <tr>
                        <th scope="col">Column</th>
                        <th scope="col">Inferred Type</th>
                        <th scope="col">Raw Dtype</th>
                        <th scope="col">Missing</th>
                        <th scope="col">Unique Values</th>
                        <th scope="col">Notes</th>
                      </tr>
                    </thead>
                    <tbody>
                      {columns.map((col) => {
                        const flags = [];
                        if (col.is_all_missing) flags.push("All missing");
                        if (col.is_constant) flags.push("Constant");
                        if (col.is_high_cardinality) flags.push("High cardinality");
                        if (col.has_mixed_types) flags.push("Mixed types");
                        if (col.non_finite_count > 0) {
                          flags.push(`${col.non_finite_count} non-finite`);
                        }

                        return (
                          <tr key={col.name}>
                            <td>
                              <strong>{col.name}</strong>
                            </td>
                            <td>
                              <span
                                className={`type-pill type-${col.detected_type || col.inferred_type}`}
                              >
                                {col.detected_type || col.inferred_type}
                              </span>
                            </td>
                            <td>
                              <code>{col.dtype}</code>
                            </td>
                            <td>
                              {col.missing_count} ({col.missing_percentage}%)
                            </td>
                            <td>
                              {col.unique_count} ({col.unique_percentage ?? 0}%)
                            </td>
                            <td>
                              {flags.length > 0 ? (
                                <div className="flag-chips">
                                  {flags.map((flag) => (
                                    <span key={flag} className="flag-chip">
                                      {flag}
                                    </span>
                                  ))}
                                </div>
                              ) : (
                                <span className="muted">—</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {activeTab === "quality" && (
            <section
              id="panel-quality"
              role="tabpanel"
              aria-labelledby="tab-quality"
              className="card"
            >
              {renderQualityTab ? (
                renderQualityTab(analysis)
              ) : (
                <DatasetQualityView analysis={analysis} />
              )}
            </section>
          )}

          {activeTab === "statistics" && (
            <section
              id="panel-statistics"
              role="tabpanel"
              aria-labelledby="tab-statistics"
              className="card"
            >
              {renderStatisticsTab ? (
                renderStatisticsTab(analysis)
              ) : (
                <DatasetStatisticsView analysis={analysis} />
              )}
            </section>
          )}

          {activeTab === "versions" && (
            <section
              id="panel-versions"
              role="tabpanel"
              aria-labelledby="tab-versions"
              className="card"
            >
              <DatasetVersionsPanel
                datasetId={datasetId}
                onVersionRestored={() => loadAnalysis()}
              />
            </section>
          )}
        </>
      )}
    </main>
  );
}

export default DatasetDetailPage;
