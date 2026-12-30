import { useCallback, useEffect, useState } from "react";

import { downloadEdaReport, fetchEdaOverview } from "../../services/edaApi.js";
import { formatFileSize } from "../dataset-management/formatters.js";
import CorrelationPanel from "./CorrelationPanel.jsx";
import DistributionsPanel from "./DistributionsPanel.jsx";
import InsightsPanel from "./InsightsPanel.jsx";
import MissingValuesPanel from "./MissingValuesPanel.jsx";
import OutliersPanel from "./OutliersPanel.jsx";
import RelationshipsPanel from "./RelationshipsPanel.jsx";
import TargetExplorationPanel from "./TargetExplorationPanel.jsx";
import "../dataset-management/datasetManagement.css";
import "../dataset-inspection/datasetInspection.css";
import "./eda.css";

const EDA_SECTIONS = [
  { id: "overview", label: "Overview" },
  { id: "distributions", label: "Distributions" },
  { id: "relationships", label: "Relationships" },
  { id: "correlation", label: "Correlation" },
  { id: "missing", label: "Missing Values" },
  { id: "outliers", label: "Outliers" },
  { id: "target", label: "Target Exploration" },
  { id: "insights", label: "Insights" },
];

const DEFAULT_EDA_API = {
  fetchEdaOverview,
  downloadEdaReport,
};

function formatStatNumber(value) {
  if (value === null || value === undefined) {
    return "—";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(4);
  }
  return String(value);
}

function EdaOverviewSection({ overview }) {
  const columns = overview.columns || [];
  const typeCounts = overview.type_counts || {};
  const descriptive = overview.descriptive_statistics || [];
  const numericDescriptive = descriptive.filter((d) => d.detected_type === "numerical");
  const nonNumericDescriptive = descriptive.filter((d) => d.detected_type !== "numerical");

  return (
    <div className="stack">
      <section className="card">
        <h2>Dataset Snapshot</h2>
        <div className="eda-stats-grid">
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Rows</div>
            <div className="eda-stat-value">{overview.row_count.toLocaleString()}</div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Columns</div>
            <div className="eda-stat-value">{overview.column_count.toLocaleString()}</div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">File Size</div>
            <div className="eda-stat-value">{formatFileSize(overview.file_size_bytes)}</div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Missing Cells</div>
            <div className="eda-stat-value">
              {overview.total_missing_cells.toLocaleString()} ({overview.total_missing_percentage}%)
            </div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Duplicate Rows</div>
            <div className="eda-stat-value">
              {overview.duplicate_row_count.toLocaleString()} ({overview.duplicate_row_percentage}%)
            </div>
          </div>
        </div>

        <div className="type-pills" aria-label="Inferred column type summary">
          {Object.entries(typeCounts).map(([typeName, count]) => (
            <span key={typeName} className="format-pill">
              {typeName}: {count}
            </span>
          ))}
        </div>
      </section>

      {numericDescriptive.length > 0 && (
        <section className="card">
          <h2>Extended Numerical Descriptive Statistics</h2>
          <p className="muted">
            Computed over finite, non-null values using sample estimators (ddof=1). Undefined
            statistics appear as &ldquo;—&rdquo;.
          </p>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Column</th>
                  <th scope="col">Valid</th>
                  <th scope="col">Missing</th>
                  <th scope="col">Mean</th>
                  <th scope="col">Median</th>
                  <th scope="col">Std</th>
                  <th scope="col">Min</th>
                  <th scope="col">Q1</th>
                  <th scope="col">Q3</th>
                  <th scope="col">Max</th>
                  <th scope="col">IQR</th>
                  <th scope="col">Skewness</th>
                  <th scope="col">Kurtosis</th>
                </tr>
              </thead>
              <tbody>
                {numericDescriptive.map((item) => {
                  const s = item.statistics || {};
                  return (
                    <tr key={item.column}>
                      <td>{item.column}</td>
                      <td>{formatStatNumber(s.valid_count)}</td>
                      <td>{formatStatNumber(s.missing_count)}</td>
                      <td>{formatStatNumber(s.mean)}</td>
                      <td>{formatStatNumber(s.median)}</td>
                      <td>{formatStatNumber(s.std)}</td>
                      <td>{formatStatNumber(s.min)}</td>
                      <td>{formatStatNumber(s.q1)}</td>
                      <td>{formatStatNumber(s.q3)}</td>
                      <td>{formatStatNumber(s.max)}</td>
                      <td>{formatStatNumber(s.iqr)}</td>
                      <td>{formatStatNumber(s.skewness)}</td>
                      <td>{formatStatNumber(s.excess_kurtosis)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {nonNumericDescriptive.length > 0 && (
        <section className="card">
          <h2>Categorical, Boolean &amp; Datetime Summary</h2>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Column</th>
                  <th scope="col">Inferred Type</th>
                  <th scope="col">Valid</th>
                  <th scope="col">Missing</th>
                  <th scope="col">Unique / Range</th>
                  <th scope="col">Top Value / Breakdown</th>
                </tr>
              </thead>
              <tbody>
                {nonNumericDescriptive.map((item) => {
                  const s = item.statistics || {};
                  let uniqueSummary = formatStatNumber(s.unique_count);
                  let topSummary = "—";
                  if (item.detected_type === "boolean") {
                    uniqueSummary = "2 (True / False)";
                    topSummary = `True: ${s.true_count ?? 0} (${s.true_percentage ?? 0}%), False: ${s.false_count ?? 0} (${s.false_percentage ?? 0}%)`;
                  } else if (item.detected_type === "datetime") {
                    uniqueSummary =
                      s.earliest && s.latest
                        ? `${s.earliest} → ${s.latest}`
                        : formatStatNumber(s.unique_count);
                    topSummary =
                      s.date_range_days !== null && s.date_range_days !== undefined
                        ? `Span: ${s.date_range_days} days`
                        : "—";
                  } else if (s.most_frequent_value !== null && s.most_frequent_value !== undefined) {
                    topSummary = `${s.most_frequent_value} (${s.most_frequent_percentage ?? 0}%)`;
                  }

                  return (
                    <tr key={item.column}>
                      <td>{item.column}</td>
                      <td>{item.detected_type}</td>
                      <td>{formatStatNumber(s.valid_count)}</td>
                      <td>{formatStatNumber(s.missing_count)}</td>
                      <td>{uniqueSummary}</td>
                      <td>{topSummary}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {columns.length === 0 && (
        <section className="card">
          <p className="muted">No columns were found in this dataset.</p>
        </section>
      )}

      <section className="card">
        <h3>Methodology &amp; Read-Only Guarantee</h3>
        <ul className="muted">
          {(overview.methodology_notes || []).map((note, idx) => (
            <li key={idx}>{note}</li>
          ))}
          <li>
            All exploratory analyses are strictly read-only. Original uploaded datasets are never
            modified, imputed, filtered, or resampled.
          </li>
        </ul>
      </section>
    </div>
  );
}

function EdaWorkspacePage({
  datasetId,
  api = DEFAULT_EDA_API,
  sectionRenderers = {},
  headerExtraActions = null,
}) {
  const [activeSection, setActiveSection] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [exportingFormat, setExportingFormat] = useState("");
  const [exportError, setExportError] = useState("");

  async function handleExport(format) {
    setExportingFormat(format);
    setExportError("");
    try {
      const { blob, filename } = await api.downloadEdaReport(datasetId, format);
      const url = window.URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      setExportError(err?.message || "Failed to export EDA summary.");
    } finally {
      setExportingFormat("");
    }
  }

  const loadOverview = useCallback(
    async (signal) => {
      setLoading(true);
      setErrorMessage("");
      try {
        const data = await api.fetchEdaOverview(datasetId, { signal });
        setOverview(data);
      } catch (err) {
        if (err?.name === "AbortError") {
          return;
        }
        setErrorMessage(err?.message || "Failed to load exploratory data analysis overview.");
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
    loadOverview(controller.signal);
    return () => controller.abort();
  }, [loadOverview]);

  const encodedId = encodeURIComponent(datasetId);

  return (
    <main>
      <nav className="detail-nav eda-nav-links" aria-label="EDA navigation">
        <a href="#/" className="btn btn-secondary btn-sm">
          ← Back to Datasets
        </a>
        <a href={`#/datasets/${encodedId}`} className="btn btn-secondary btn-sm">
          ← Dataset Details
        </a>
        <a href={`#/datasets/${encodedId}/preprocessing`} className="btn btn-primary btn-sm">
          Preprocessing →
        </a>
      </nav>

      <header className="detail-header">
        <div>
          <div className="detail-title-row">
            <h1 className="detail-title">
              {overview?.display_name
                ? `${overview.display_name} — EDA Workspace`
                : "Exploratory Data Analysis"}
            </h1>
            {overview?.file_format && (
              <span className="format-pill">{overview.file_format}</span>
            )}
            <span className="eda-readonly-pill">Read-only Analysis</span>
          </div>
          <p className="app-subtitle">
            Explore distributions, variable relationships, correlations, missingness, outlier
            candidates, potential targets, and deterministic statistical insights.
          </p>
        </div>

        <div className="eda-header-actions">
          {headerExtraActions}
          {overview && (
            <>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => handleExport("json")}
                disabled={Boolean(exportingFormat)}
              >
                {exportingFormat === "json" ? "Exporting..." : "Export JSON"}
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => handleExport("csv")}
                disabled={Boolean(exportingFormat)}
              >
                {exportingFormat === "csv" ? "Exporting..." : "Export CSV"}
              </button>
            </>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadOverview()}
            disabled={loading}
          >
            Refresh Overview
          </button>
        </div>
      </header>

      {exportError && (
        <div className="alert alert-error" role="alert">
          <span>{exportError}</span>
        </div>
      )}

      {loading && (
        <section className="card" role="status" aria-live="polite">
          <p className="muted">Loading exploratory data analysis workspace...</p>
        </section>
      )}

      {!loading && errorMessage && (
        <section className="card">
          <div className="alert alert-error" role="alert">
            <span>{errorMessage}</span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => loadOverview()}
            >
              Retry
            </button>
          </div>
        </section>
      )}

      {!loading && !errorMessage && overview && (
        <>
          <div className="eda-tabs" role="tablist" aria-label="EDA sections">
            {EDA_SECTIONS.map((section) => {
              const isSelected = activeSection === section.id;
              return (
                <button
                  key={section.id}
                  type="button"
                  role="tab"
                  id={`eda-tab-${section.id}`}
                  aria-selected={isSelected}
                  aria-controls={`eda-panel-${section.id}`}
                  className={`eda-tab-btn${isSelected ? " active" : ""}`}
                  onClick={() => setActiveSection(section.id)}
                >
                  {section.label}
                </button>
              );
            })}
          </div>

          <section
            id={`eda-panel-${activeSection}`}
            role="tabpanel"
            aria-labelledby={`eda-tab-${activeSection}`}
          >
            {activeSection === "overview" && <EdaOverviewSection overview={overview} />}

            {activeSection === "distributions" &&
              (sectionRenderers.distributions ? (
                sectionRenderers.distributions(overview)
              ) : (
                <DistributionsPanel datasetId={datasetId} columns={overview.columns || []} />
              ))}

            {activeSection === "relationships" &&
              (sectionRenderers.relationships ? (
                sectionRenderers.relationships(overview)
              ) : (
                <RelationshipsPanel datasetId={datasetId} columns={overview.columns || []} />
              ))}

            {activeSection === "correlation" &&
              (sectionRenderers.correlation ? (
                sectionRenderers.correlation(overview)
              ) : (
                <CorrelationPanel datasetId={datasetId} />
              ))}

            {activeSection === "missing" &&
              (sectionRenderers.missing ? (
                sectionRenderers.missing(overview)
              ) : (
                <MissingValuesPanel datasetId={datasetId} />
              ))}

            {activeSection === "outliers" &&
              (sectionRenderers.outliers ? (
                sectionRenderers.outliers(overview)
              ) : (
                <OutliersPanel datasetId={datasetId} />
              ))}

            {activeSection === "target" &&
              (sectionRenderers.target ? (
                sectionRenderers.target(overview)
              ) : (
                <TargetExplorationPanel datasetId={datasetId} columns={overview.columns || []} />
              ))}

            {activeSection === "insights" &&
              (sectionRenderers.insights ? (
                sectionRenderers.insights(overview)
              ) : (
                <InsightsPanel datasetId={datasetId} columns={overview.columns || []} />
              ))}
          </section>
        </>
      )}
    </main>
  );
}

export default EdaWorkspacePage;
