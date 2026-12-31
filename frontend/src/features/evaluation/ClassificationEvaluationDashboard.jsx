import { useState } from "react";

function fmt(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function SimpleLineCurveSvg({
  title,
  ariaLabel,
  xLabel,
  yLabel,
  points = [],
  xKey,
  yKey,
  stroke = "#2563eb",
  refLine = null,
}) {
  if (!points || points.length === 0) {
    return <p className="muted">No curve points available.</p>;
  }
  const w = 440;
  const h = 230;
  const pad = { top: 16, right: 16, bottom: 36, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xs = points.map((p) => Number(p[xKey] ?? 0));
  const ys = points.map((p) => Number(p[yKey] ?? 0));
  const minX = Math.min(0, ...xs);
  const maxX = Math.max(1, ...xs);
  const minY = Math.min(0, ...ys);
  const maxY = Math.max(1, ...ys);

  const sx = (v) => pad.left + ((v - minX) / (maxX - minX || 1)) * pw;
  const sy = (v) => pad.top + ph - ((v - minY) / (maxY - minY || 1)) * ph;

  const d = points
    .map((p, i) => `${i === 0 ? "M" : "L"} ${sx(Number(p[xKey])).toFixed(1)} ${sy(Number(p[yKey])).toFixed(1)}`)
    .join(" ");

  return (
    <svg className="opt-svg-chart" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={ariaLabel || title}>
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + ph} stroke="#cbd5e1" />
      <line x1={pad.left} y1={pad.top + ph} x2={pad.left + pw} y2={pad.top + ph} stroke="#cbd5e1" />
      {refLine && (
        <line
          x1={sx(refLine.x1)}
          y1={sy(refLine.y1)}
          x2={sx(refLine.x2)}
          y2={sy(refLine.y2)}
          stroke="#94a3b8"
          strokeDasharray="4 4"
        />
      )}
      <path d={d} fill="none" stroke={stroke} strokeWidth="2.2" />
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

function ClassificationEvaluationDashboard({ metricsData, diagnosticsData }) {
  const [cmNorm, setCmNorm] = useState("raw");
  const [avgMode, setAvgMode] = useState(metricsData?.default_averaging || "macro");
  const [selectedClassIdx, setSelectedClassIdx] = useState(0);

  const metricsMap = metricsData?.metrics || {};
  const perClass = metricsData?.per_class || [];
  const averages = metricsData?.averages || {};
  const cm = diagnosticsData?.confusion_matrix || null;
  const roc = diagnosticsData?.roc || null;
  const pr = diagnosticsData?.precision_recall || null;
  const cal = diagnosticsData?.calibration || null;
  const thr = diagnosticsData?.threshold_analysis || null;
  const errs = diagnosticsData?.errors || null;

  const activeAvg = averages[avgMode] || averages[metricsData?.default_averaging] || null;
  const cmMatrix = cm?.matrices?.[cmNorm] || [];
  const cmMax = Math.max(1, ...cmMatrix.flat().map((v) => Number(v) || 0));

  const rocCurve = roc?.curves?.[selectedClassIdx] || roc?.curves?.[0] || null;
  const prCurve = pr?.curves?.[selectedClassIdx] || pr?.curves?.[0] || null;
  const calCurve = cal?.reliability_curves?.[selectedClassIdx] || cal?.reliability_curves?.[0] || null;

  return (
    <div className="stack">
      <section className="card stack">
        <h2>Classification Metrics Summary</h2>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Value</th>
                <th>Direction</th>
                <th>Averaging</th>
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
                  <td>{m.averaging || "—"}</td>
                  <td style={{ fontSize: "0.84rem" }}>
                    {m.available ? m.definition : m.unavailable_reason}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card stack">
        <div className="opt-param-header">
          <h2 style={{ margin: 0 }}>Per-Class Classification Report</h2>
          {Object.keys(averages).length > 0 && (
            <select
              aria-label="Select averaging method"
              value={avgMode}
              onChange={(e) => setAvgMode(e.target.value)}
            >
              {Object.keys(averages).map((k) => (
                <option key={k} value={k}>
                  Average: {k}
                </option>
              ))}
            </select>
          )}
        </div>
        {activeAvg && (
          <div className="eda-note-box">
            <strong>{activeAvg.averaging.toUpperCase()} Average:</strong> Precision{" "}
            <strong>{fmt(activeAvg.precision)}</strong> · Recall{" "}
            <strong>{fmt(activeAvg.recall)}</strong> · F1 <strong>{fmt(activeAvg.f1)}</strong>{" "}
            (support: {activeAvg.support})
          </div>
        )}
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Class</th>
                <th>Support</th>
                <th>Predicted</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Specificity</th>
              </tr>
            </thead>
            <tbody>
              {perClass.map((row) => (
                <tr key={row.class_label}>
                  <td>
                    <strong>{row.class_label}</strong>
                    {row.is_positive_class && (
                      <span className="format-pill" style={{ marginLeft: "0.35rem" }}>
                        Positive
                      </span>
                    )}
                  </td>
                  <td>{row.support}</td>
                  <td>{row.predicted_count}</td>
                  <td>{row.precision != null ? fmt(row.precision) : row.precision_unavailable_reason || "—"}</td>
                  <td>{row.recall != null ? fmt(row.recall) : row.recall_unavailable_reason || "—"}</td>
                  <td>{row.f1 != null ? fmt(row.f1) : row.f1_unavailable_reason || "—"}</td>
                  <td>{fmt(row.specificity)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {cm && (
        <section className="card stack">
          <div className="opt-param-header">
            <h2 style={{ margin: 0 }}>Confusion Matrix</h2>
            <select
              aria-label="Confusion matrix normalization"
              value={cmNorm}
              onChange={(e) => setCmNorm(e.target.value)}
            >
              <option value="raw">Raw Counts</option>
              <option value="true">Normalized by Actual (True)</option>
              <option value="pred">Normalized by Predicted</option>
              <option value="all">Normalized Across All</option>
            </select>
          </div>
          <p className="muted" style={{ margin: 0, fontSize: "0.84rem" }}>
            {cm.normalization_labels?.[cmNorm]}
          </p>
          {cm.binary_breakdown && (
            <div className="train-tag-row">
              <span className="format-pill">TP: {cm.binary_breakdown.tp}</span>
              <span className="format-pill">TN: {cm.binary_breakdown.tn}</span>
              <span className="format-pill">FP: {cm.binary_breakdown.fp}</span>
              <span className="format-pill">FN: {cm.binary_breakdown.fn}</span>
            </div>
          )}
          <div className="table-scroll">
            <table className="data-table eval-cm-table">
              <thead>
                <tr>
                  <th>Actual \ Predicted</th>
                  {(cm.displayed_classes || []).map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(cm.displayed_classes || []).map((rowCls, ri) => (
                  <tr key={rowCls}>
                    <th>{rowCls}</th>
                    {(cmMatrix[ri] || []).map((cellVal, ci) => {
                      const intensity = Math.min(0.45, (Number(cellVal) / cmMax) * 0.42);
                      return (
                        <td
                          key={`${ri}-${ci}`}
                          style={{ background: `rgba(37, 99, 235, ${intensity.toFixed(2)})` }}
                        >
                          {cmNorm === "raw" ? cellVal : fmt(cellVal, 3)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <div className="opt-chart-grid">
        <div className="opt-chart-card">
          <div className="opt-param-header">
            <h3 style={{ margin: 0 }}>ROC Curve</h3>
            {roc?.curves?.length > 1 && (
              <select
                aria-label="Select class for curves"
                value={selectedClassIdx}
                onChange={(e) => setSelectedClassIdx(Number(e.target.value))}
              >
                {roc.curves.map((c, idx) => (
                  <option key={c.class_label} value={idx}>
                    Class: {c.class_label}
                  </option>
                ))}
              </select>
            )}
          </div>
          {roc?.available && rocCurve ? (
            <>
              <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
                AUC = <strong>{fmt(rocCurve.auc)}</strong> ({roc.score_source}). {roc.score_note}
              </p>
              <SimpleLineCurveSvg
                title="ROC Curve"
                ariaLabel={`ROC curve for ${rocCurve.class_label}`}
                xLabel="False Positive Rate"
                yLabel="True Positive Rate"
                points={rocCurve.points}
                xKey="fpr"
                yKey="tpr"
                refLine={{ x1: 0, y1: 0, x2: 1, y2: 1 }}
              />
            </>
          ) : (
            <p className="muted">{roc?.reason || "ROC curve unavailable for this estimator."}</p>
          )}
        </div>

        <div className="opt-chart-card">
          <h3 style={{ margin: 0 }}>Precision-Recall Curve</h3>
          {pr?.available && prCurve ? (
            <>
              <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
                Average Precision = <strong>{fmt(prCurve.average_precision)}</strong> · Trapezoidal
                PR-AUC = <strong>{fmt(prCurve.trapezoidal_pr_auc)}</strong> · Prevalence baseline ={" "}
                {fmt(prCurve.prevalence, 3)}
              </p>
              <SimpleLineCurveSvg
                title="Precision-Recall Curve"
                ariaLabel={`Precision-Recall curve for ${prCurve.class_label}`}
                xLabel="Recall"
                yLabel="Precision"
                points={prCurve.points}
                xKey="recall"
                yKey="precision"
                stroke="#059669"
                refLine={{ x1: 0, y1: prCurve.prevalence, x2: 1, y2: prCurve.prevalence }}
              />
              <p className="muted" style={{ margin: 0, fontSize: "0.78rem" }}>
                {pr.convention_note}
              </p>
            </>
          ) : (
            <p className="muted">{pr?.reason || "Precision-Recall curve unavailable."}</p>
          )}
        </div>
      </div>

      <div className="opt-chart-grid">
        <div className="opt-chart-card">
          <h3 style={{ margin: 0 }}>Probability Calibration (Reliability Diagram)</h3>
          {cal?.available && calCurve ? (
            <>
              <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
                Brier Score = <strong>{fmt(cal.brier_score)}</strong> · ECE ={" "}
                <strong>{fmt(cal.expected_calibration_error)}</strong> · Log Loss ={" "}
                <strong>{fmt(cal.log_loss)}</strong>
              </p>
              <SimpleLineCurveSvg
                title="Calibration Curve"
                ariaLabel="Probability calibration reliability diagram"
                xLabel="Mean Predicted Probability"
                yLabel="Observed Fraction Positive"
                points={calCurve.points}
                xKey="mean_predicted_probability"
                yKey="fraction_of_positives"
                stroke="#7c3aed"
                refLine={{ x1: 0, y1: 0, x2: 1, y2: 1 }}
              />
              <p className="muted" style={{ margin: 0, fontSize: "0.78rem" }}>
                {cal.caveat}
              </p>
            </>
          ) : (
            <p className="muted">{cal?.reason || "Calibration unavailable (no genuine probabilities)."}</p>
          )}
        </div>

        <div className="opt-chart-card">
          <h3 style={{ margin: 0 }}>Threshold Trade-Off Analysis</h3>
          {thr?.available ? (
            <>
              <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
                Score type: <code>{thr.score_type}</code> · Default ({thr.default_threshold}) F1 ={" "}
                <strong>{fmt(thr.default_operating_point?.f1)}</strong>
                {!thr.selection_allowed && " · Threshold optimization disabled on held-out test."}
              </p>
              <SimpleLineCurveSvg
                title="F1 vs Threshold"
                ariaLabel="F1 score across decision thresholds"
                xLabel={`Decision Threshold (${thr.score_type})`}
                yLabel="F1 Score"
                points={(thr.points || []).filter((p) => p.f1 != null)}
                xKey="threshold"
                yKey="f1"
                stroke="#d97706"
              />
            </>
          ) : (
            <p className="muted">{thr?.reason || "Threshold analysis applies to binary models only."}</p>
          )}
        </div>
      </div>

      {errs?.available && (
        <section className="card stack">
          <h2>
            Misclassification Analysis ({errs.incorrect_count} errors / {errs.total_observations}{" "}
            rows)
          </h2>
          <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
            {errs.disclaimer}
          </p>
          {(errs.examples || []).length > 0 ? (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Row</th>
                    <th>Actual</th>
                    <th>Predicted</th>
                    <th>Error Type</th>
                    <th>Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {errs.examples.slice(0, 20).map((ex) => (
                    <tr key={`${ex.row_index}-${ex.predicted_class}`}>
                      <td>#{ex.row_index}</td>
                      <td>{ex.actual_class}</td>
                      <td>{ex.predicted_class}</td>
                      <td>{ex.error_type.replaceAll("_", " ")}</td>
                      <td>{fmt(ex.predicted_confidence)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="muted">Zero misclassifications on this evaluation partition.</p>
          )}
        </section>
      )}
    </div>
  );
}

export default ClassificationEvaluationDashboard;
