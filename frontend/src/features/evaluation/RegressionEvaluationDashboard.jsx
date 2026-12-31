import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";

function fmt(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function ScatterSvg({
  ariaLabel,
  xLabel,
  yLabel,
  points = [],
  xKey,
  yKey,
  color = "#2563eb",
  diagonalRef = false,
  zeroYRef = false,
}) {
  if (!points || points.length === 0) {
    return <p className="muted">No points available for this plot.</p>;
  }
  const w = 440;
  const h = 230;
  const pad = { top: 16, right: 16, bottom: 36, left: 52 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xs = points.map((p) => Number(p[xKey] ?? 0));
  const ys = points.map((p) => Number(p[yKey] ?? 0));
  let minX = Math.min(...xs);
  let maxX = Math.max(...xs);
  let minY = Math.min(...ys);
  let maxY = Math.max(...ys);
  if (zeroYRef) {
    minY = Math.min(minY, 0);
    maxY = Math.max(maxY, 0);
  }
  if (diagonalRef) {
    const lo = Math.min(minX, minY);
    const hi = Math.max(maxX, maxY);
    minX = lo;
    minY = lo;
    maxX = hi;
    maxY = hi;
  }

  const sx = (v) => pad.left + ((v - minX) / (maxX - minX || 1)) * pw;
  const sy = (v) => pad.top + ph - ((v - minY) / (maxY - minY || 1)) * ph;

  return (
    <svg className="opt-svg-chart" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={ariaLabel}>
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + ph} stroke="#cbd5e1" />
      <line x1={pad.left} y1={pad.top + ph} x2={pad.left + pw} y2={pad.top + ph} stroke="#cbd5e1" />
      {diagonalRef && (
        <line
          x1={sx(minX)}
          y1={sy(minY)}
          x2={sx(maxX)}
          y2={sy(maxY)}
          stroke="#94a3b8"
          strokeDasharray="4 4"
        />
      )}
      {zeroYRef && (
        <line
          x1={pad.left}
          y1={sy(0)}
          x2={pad.left + pw}
          y2={sy(0)}
          stroke="#ef4444"
          strokeDasharray="4 4"
        />
      )}
      {points.map((p, idx) => (
        <circle
          key={idx}
          cx={sx(Number(p[xKey]))}
          cy={sy(Number(p[yKey]))}
          r={3.2}
          fill={color}
          opacity={0.78}
        />
      ))}
      <text x={pad.left + pw / 2} y={h - 6} textAnchor="middle" fontSize="11" fill="#475569">
        {xLabel}
      </text>
      <text
        x={14}
        y={pad.top + ph / 2}
        textAnchor="middle"
        fontSize="11"
        fill="#475569"
        transform={`rotate(-90 14 ${pad.top + ph / 2})`}
      >
        {yLabel}
      </text>
    </svg>
  );
}

function RegressionEvaluationDashboard({ metricsData, diagnosticsData }) {
  const metricsMap = metricsData?.metrics || {};
  const residuals = diagnosticsData?.residuals || null;
  const adv = diagnosticsData?.advanced_residuals || null;

  return (
    <div className="stack">
      <section className="card stack">
        <h2>Regression Error &amp; Fit Metrics</h2>
        {metricsData?.interpretation_note && (
          <div className="eda-note-box">{metricsData.interpretation_note}</div>
        )}
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Value</th>
                <th>Direction</th>
                <th>Units</th>
                <th>Definition / Availability</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metricsMap).map(([mid, m]) => (
                <tr key={mid}>
                  <td>
                    <code>{mid}</code>
                  </td>
                  <td>
                    <strong>{m.available ? fmt(m.value) : "Unavailable"}</strong>
                  </td>
                  <td>{m.direction}</td>
                  <td style={{ fontSize: "0.82rem" }}>{m.unit || "Original target units"}</td>
                  <td style={{ fontSize: "0.82rem" }}>
                    {m.available ? m.definition : m.unavailable_reason}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {residuals?.available && (
        <section className="card stack">
          <h2>Residual Diagnostics ({residuals.formula})</h2>
          <div className="eda-note-box">
            <strong>Full-Partition Summary ({residuals.total_observations} rows):</strong> Mean
            residual <strong>{fmt(residuals.residual_summary?.mean)}</strong> · Median{" "}
            <strong>{fmt(residuals.residual_summary?.median)}</strong> · SD{" "}
            <strong>{fmt(residuals.residual_summary?.std)}</strong> · Max |error|{" "}
            <strong>{fmt(residuals.absolute_error_summary?.max)}</strong>.{" "}
            <em>
              Scatter display: {residuals.displayed_observations} / {residuals.total_observations}{" "}
              rows ({residuals.sampling_method}).
            </em>
          </div>

          <div className="opt-chart-grid">
            <div className="opt-chart-card">
              <h3 style={{ margin: 0 }}>Actual vs. Predicted</h3>
              <ScatterSvg
                ariaLabel="Actual versus predicted scatter plot"
                xLabel="Predicted Value"
                yLabel="Actual Value"
                points={residuals.actual_vs_predicted}
                xKey="predicted"
                yKey="actual"
                diagonalRef
              />
            </div>

            <div className="opt-chart-card">
              <h3 style={{ margin: 0 }}>Residual vs. Predicted</h3>
              <ScatterSvg
                ariaLabel="Residual versus predicted scatter plot"
                xLabel="Predicted Value"
                yLabel="Residual (Actual - Predicted)"
                points={residuals.residual_vs_predicted}
                xKey="predicted"
                yKey="residual"
                color="#059669"
                zeroYRef
              />
            </div>
          </div>

          <div className="opt-chart-grid">
            <BarHistogramChart
              title="Residual Distribution"
              subtitle="Full evaluation partition residuals"
              xLabel="Residual Bin"
              yLabel="Count"
              mode="histogram"
              items={(residuals.residual_histogram || []).map((b) => ({
                label: b.label,
                value: b.count,
              }))}
            />
            <BarHistogramChart
              title="Absolute Error Distribution"
              subtitle="Full evaluation partition |Actual - Predicted|"
              xLabel="Absolute Error Bin"
              yLabel="Count"
              mode="histogram"
              items={(residuals.absolute_error_histogram || []).map((b) => ({
                label: b.label,
                value: b.count,
              }))}
            />
          </div>
        </section>
      )}

      {adv?.available && (
        <section className="card stack">
          <h2>Advanced Regression Diagnostics</h2>
          <div className="opt-chart-grid">
            <div className="opt-chart-card">
              <h3 style={{ margin: 0 }}>Residual Normal Q-Q Plot</h3>
              {adv.qq_plot?.available ? (
                <>
                  <ScatterSvg
                    ariaLabel="Residual normal Q-Q plot"
                    xLabel="Theoretical Normal Quantile"
                    yLabel="Standardized Residual Quantile"
                    points={adv.qq_plot.points}
                    xKey="theoretical_quantile"
                    yKey="sample_quantile"
                    color="#7c3aed"
                    diagonalRef
                  />
                  <p className="muted" style={{ margin: 0, fontSize: "0.8rem" }}>
                    {adv.qq_plot.caveat}
                  </p>
                </>
              ) : (
                <p className="muted">{adv.qq_plot?.reason || "Q-Q plot unavailable."}</p>
              )}
            </div>

            <div className="opt-chart-card">
              <h3 style={{ margin: 0 }}>Error Distribution by Target Range</h3>
              {(adv.error_by_target_range || []).length > 0 ? (
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Actual Target Range</th>
                        <th>Rows</th>
                        <th>MAE</th>
                        <th>RMSE</th>
                        <th>Mean Residual</th>
                      </tr>
                    </thead>
                    <tbody>
                      {adv.error_by_target_range.map((r) => (
                        <tr key={r.range_label}>
                          <td>{r.range_label}</td>
                          <td>{r.count}</td>
                          <td>{fmt(r.mae)}</td>
                          <td>{fmt(r.rmse)}</td>
                          <td>{fmt(r.mean_residual)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="muted">Target-range breakdown unavailable for small/constant targets.</p>
              )}
            </div>
          </div>

          {(adv.largest_errors || []).length > 0 && (
            <div className="stack">
              <h3 style={{ margin: 0 }}>Largest Absolute Prediction Errors</h3>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Row</th>
                      <th>Actual</th>
                      <th>Predicted</th>
                      <th>Residual</th>
                      <th>|Error|</th>
                    </tr>
                  </thead>
                  <tbody>
                    {adv.largest_errors.slice(0, 15).map((er) => (
                      <tr key={er.row_index}>
                        <td>#{er.row_index}</td>
                        <td>{fmt(er.actual)}</td>
                        <td>{fmt(er.predicted)}</td>
                        <td>{fmt(er.residual)}</td>
                        <td>
                          <strong>{fmt(er.absolute_error)}</strong>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export default RegressionEvaluationDashboard;
