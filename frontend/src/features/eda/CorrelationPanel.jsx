import { useCallback, useEffect, useState } from "react";

import { fetchEdaCorrelation } from "../../services/edaApi.js";
import HeatmapChart from "./charts/HeatmapChart.jsx";

const DEFAULT_API = { fetchEdaCorrelation };

function CorrelationPanel({ datasetId, api = DEFAULT_API }) {
  const [method, setMethod] = useState("pearson");
  const [threshold, setThreshold] = useState(0.7);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadCorrelation = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const data = await api.fetchEdaCorrelation(
          datasetId,
          { method, threshold: Number(threshold) },
          { signal }
        );
        setResult(data.result);
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load correlation analysis.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, datasetId, method, threshold]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadCorrelation(controller.signal);
    return () => controller.abort();
  }, [loadCorrelation]);

  function handleReset() {
    setMethod("pearson");
    setThreshold(0.7);
  }

  const cols = result?.columns || [];
  const matrix2d = cols.map((r) => cols.map((c) => result?.matrix?.[r]?.[c] ?? null));
  const counts2d = cols.map((r) => cols.map((c) => result?.pairwise_counts?.[r]?.[c] ?? 0));

  return (
    <div className="stack">
      <div className="eda-controls" aria-label="Correlation controls">
        <div className="eda-control-group">
          <label htmlFor="eda-corr-method">Correlation Method</label>
          <select
            id="eda-corr-method"
            value={method}
            onChange={(e) => setMethod(e.target.value)}
          >
            <option value="pearson">Pearson (linear)</option>
            <option value="spearman">Spearman (rank / monotonic)</option>
          </select>
        </div>

        <div className="eda-control-group">
          <label htmlFor="eda-corr-threshold">Highlight Threshold (|r| ≥ {threshold})</label>
          <input
            id="eda-corr-threshold"
            type="number"
            min={0.1}
            max={0.99}
            step={0.05}
            value={threshold}
            onChange={(e) =>
              setThreshold(Math.max(0.1, Math.min(0.99, Number(e.target.value) || 0.7)))
            }
          />
        </div>

        <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
          Reset Settings
        </button>
      </div>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Computing correlation matrix...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadCorrelation()}
          >
            Retry
          </button>
        </div>
      )}

      {!loading && !error && result && (
        <>
          <HeatmapChart
            title={`${method === "pearson" ? "Pearson" : "Spearman"} Correlation Matrix`}
            subtitle={result.missing_value_handling}
            variant="correlation"
            columns={cols}
            matrix={matrix2d}
            pairwiseCounts={counts2d}
          />

          <section className="card">
            <h3>Highly Correlated Pairs (|r| ≥ {result.threshold})</h3>
            {(result.high_correlations || []).length === 0 ? (
              <p className="muted">No feature pairs exceed the current heuristic threshold.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Column A</th>
                      <th scope="col">Column B</th>
                      <th scope="col">Correlation</th>
                      <th scope="col">Direction</th>
                      <th scope="col">Valid Pairs</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.high_correlations.map((pair) => (
                      <tr key={`${pair.column_a}-${pair.column_b}`}>
                        <td>{pair.column_a}</td>
                        <td>{pair.column_b}</td>
                        <td>{pair.correlation}</td>
                        <td>{pair.direction}</td>
                        <td>{pair.valid_count?.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="eda-note-box">{result.note}</div>
          </section>
        </>
      )}
    </div>
  );
}

export default CorrelationPanel;
