import { useCallback, useEffect, useState } from "react";

import { fetchEdaOutliers } from "../../services/edaApi.js";

const DEFAULT_API = { fetchEdaOutliers };

function OutliersPanel({ datasetId, api = DEFAULT_API }) {
  const [method, setMethod] = useState("both");
  const [iqrMultiplier, setIqrMultiplier] = useState(1.5);
  const [zThreshold, setZThreshold] = useState(3.0);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadOutliers = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const data = await api.fetchEdaOutliers(
          datasetId,
          {
            method,
            iqr_multiplier: Number(iqrMultiplier) || 1.5,
            z_threshold: Number(zThreshold) || 3.0,
          },
          { signal }
        );
        setResult(data.result);
      } catch (err) {
        if (err?.name === "AbortError") return;
        setError(err?.message || "Failed to load outlier detection results.");
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [api, datasetId, iqrMultiplier, method, zThreshold]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadOutliers(controller.signal);
    return () => controller.abort();
  }, [loadOutliers]);

  function handleReset() {
    setMethod("both");
    setIqrMultiplier(1.5);
    setZThreshold(3.0);
  }

  return (
    <div className="stack">
      <div className="eda-controls" aria-label="Outlier detection controls">
        <div className="eda-control-group">
          <label htmlFor="eda-out-method">Detection Method</label>
          <select
            id="eda-out-method"
            value={method}
            onChange={(e) => setMethod(e.target.value)}
          >
            <option value="both">IQR &amp; Z-Score</option>
            <option value="iqr">IQR Fences Only</option>
            <option value="zscore">Z-Score Only</option>
          </select>
        </div>

        {(method === "both" || method === "iqr") && (
          <div className="eda-control-group">
            <label htmlFor="eda-out-iqr">IQR Multiplier (0.5–10)</label>
            <input
              id="eda-out-iqr"
              type="number"
              min={0.5}
              max={10}
              step={0.1}
              value={iqrMultiplier}
              onChange={(e) =>
                setIqrMultiplier(Math.max(0.5, Math.min(10, Number(e.target.value) || 1.5)))
              }
            />
          </div>
        )}

        {(method === "both" || method === "zscore") && (
          <div className="eda-control-group">
            <label htmlFor="eda-out-z">Z-Score Threshold (1–10)</label>
            <input
              id="eda-out-z"
              type="number"
              min={1}
              max={10}
              step={0.25}
              value={zThreshold}
              onChange={(e) =>
                setZThreshold(Math.max(1, Math.min(10, Number(e.target.value) || 3.0)))
              }
            />
          </div>
        )}

        <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
          Reset Settings
        </button>
      </div>

      {loading && (
        <section className="card" role="status">
          <p className="muted">Running statistical outlier detection...</p>
        </section>
      )}

      {!loading && error && (
        <div className="alert alert-error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadOutliers()}
          >
            Retry
          </button>
        </div>
      )}

      {!loading && !error && result && (
        <>
          {(result.columns || []).length === 0 ? (
            <section className="card">
              <p className="muted">No numerical columns were found for outlier detection.</p>
            </section>
          ) : (
            <section className="card">
              <h3>Outlier Candidates by Numerical Column</h3>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">Column</th>
                      <th scope="col">Valid n</th>
                      {(method === "both" || method === "iqr") && (
                        <>
                          <th scope="col">IQR Bounds</th>
                          <th scope="col">IQR Outliers</th>
                        </>
                      )}
                      {(method === "both" || method === "zscore") && (
                        <>
                          <th scope="col">Mean ± Std</th>
                          <th scope="col">Z-Score Outliers</th>
                        </>
                      )}
                      <th scope="col">Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.columns.map((col) => (
                      <tr key={col.column}>
                        <td>{col.column}</td>
                        <td>{col.valid_finite_count?.toLocaleString()}</td>
                        {(method === "both" || method === "iqr") && (
                          <>
                            <td>
                              {col.iqr?.applicable
                                ? `[${col.iqr.lower_bound}, ${col.iqr.upper_bound}]`
                                : "N/A"}
                            </td>
                            <td>
                              {col.iqr?.applicable
                                ? `${col.iqr.outlier_count} (${col.iqr.outlier_percentage}%)`
                                : col.iqr?.reason || "N/A"}
                            </td>
                          </>
                        )}
                        {(method === "both" || method === "zscore") && (
                          <>
                            <td>
                              {col.zscore?.applicable
                                ? `${col.zscore.mean} ± ${col.zscore.std}`
                                : "N/A"}
                            </td>
                            <td>
                              {col.zscore?.applicable
                                ? `${col.zscore.outlier_count} (${col.zscore.outlier_percentage}%)`
                                : col.zscore?.reason || "N/A"}
                            </td>
                          </>
                        )}
                        <td>{col.skewness_note || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {result.limitations && (
            <div className="eda-note-box">
              <strong>Method Limitations:</strong> {result.limitations.general}{" "}
              {result.limitations.iqr} {result.limitations.zscore}
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default OutliersPanel;
