import { useCallback, useEffect, useState } from "react";

import { fetchEdaMissingValues } from "../../services/edaApi.js";
import BarHistogramChart from "./charts/BarHistogramChart.jsx";
import HeatmapChart from "./charts/HeatmapChart.jsx";

const DEFAULT_API = { fetchEdaMissingValues };

function MissingValuesPanel({ datasetId, api = DEFAULT_API }) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadMissing = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const data = await api.fetchEdaMissingValues(datasetId, {}, { signal });
        setResult(data.result);
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load missing value analysis.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, datasetId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadMissing(controller.signal);
    return () => controller.abort();
  }, [loadMissing]);

  if (loading) {
    return (
      <section className="card" role="status">
        <p className="muted">Analyzing missing value patterns...</p>
      </section>
    );
  }

  if (error) {
    return (
      <div className="alert alert-error" role="alert">
        <span>{error}</span>
        <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadMissing()}>
          Retry
        </button>
      </div>
    );
  }

  if (!result) return null;

  const summary = result.summary || {};
  const cols = result.columns || [];
  const matrixData = result.missingness_matrix || {};

  return (
    <div className="stack">
      <div className="eda-stats-grid">
        <div className="eda-stat-tile">
          <div className="eda-stat-label">Overall Completeness</div>
          <div className="eda-stat-value">{summary.overall_completeness_percentage}%</div>
        </div>
        <div className="eda-stat-tile">
          <div className="eda-stat-label">Missing Cells</div>
          <div className="eda-stat-value">
            {summary.total_missing_cells?.toLocaleString()} ({summary.total_missing_percentage}%)
          </div>
        </div>
        <div className="eda-stat-tile">
          <div className="eda-stat-label">Complete Rows</div>
          <div className="eda-stat-value">
            {summary.rows_without_missing?.toLocaleString()} ({summary.complete_rows_percentage}%)
          </div>
        </div>
        <div className="eda-stat-tile">
          <div className="eda-stat-label">Empty Strings / Non-Finite</div>
          <div className="eda-stat-value">
            {summary.total_empty_string_cells ?? 0} / {summary.total_non_finite_cells ?? 0}
          </div>
        </div>
      </div>

      <BarHistogramChart
        title="Missing Values by Column (%)"
        subtitle="Sorted from highest to lowest missing percentage."
        xLabel="Column"
        yLabel="Missing %"
        mode="bar"
        items={cols.map((c) => ({
          label: c.name,
          value: c.missing_percentage,
          detail: `${c.missing_count} missing, ${c.completeness_percentage}% complete`,
        }))}
      />

      <HeatmapChart
        title="Missingness Matrix"
        subtitle="Visualizes where null values occur across dataset rows and columns."
        variant="missingness"
        columns={matrixData.columns || []}
        matrix={matrixData.matrix || []}
        rowIndices={matrixData.row_indices || []}
        sampling={matrixData.sampling}
      />

      {(result.patterns || []).length > 0 && (
        <section className="card">
          <h3>Common Missing-Value Co-occurrence Patterns</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Columns Missing Together</th>
                  <th scope="col">Row Count</th>
                  <th scope="col">% of Rows</th>
                </tr>
              </thead>
              <tbody>
                {result.patterns.map((p, idx) => (
                  <tr key={idx}>
                    <td>{p.missing_columns.join(", ")}</td>
                    <td>{p.row_count.toLocaleString()}</td>
                    <td>{p.percentage_of_rows}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <div className="eda-note-box">{result.conventions}</div>
    </div>
  );
}

export default MissingValuesPanel;
