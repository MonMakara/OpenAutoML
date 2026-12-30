import { useState } from "react";

import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";

function fmtTick(val) {
  if (!Number.isFinite(val)) return "0";
  if (Math.abs(val) >= 1000 || (Math.abs(val) > 0 && Math.abs(val) < 0.01)) {
    return val.toExponential(1);
  }
  return Number(val.toFixed(2)).toString();
}

function fmtStat(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(4);
}

function DiagnosticScatterSvg({
  title,
  subtitle,
  points,
  xKey,
  yKey,
  xLabel,
  yLabel,
  referenceLine = null,
}) {
  const [hovered, setHovered] = useState(null);

  if (!points || points.length === 0) {
    return (
      <div className="eda-chart-card">
        <div className="eda-chart-header">
          <h4 className="eda-chart-title">{title}</h4>
        </div>
        <p className="muted">No points available for this diagnostic chart.</p>
      </div>
    );
  }

  const width = 460;
  const height = 270;
  const pad = { top: 18, right: 20, bottom: 48, left: 58 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xs = points.map((p) => Number(p[xKey]));
  const ys = points.map((p) => Number(p[yKey]));

  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);

  if (referenceLine?.kind === "diagonal") {
    const sharedMin = Math.min(xMin, yMin);
    const sharedMax = Math.max(xMax, yMax);
    xMin = sharedMin;
    yMin = sharedMin;
    xMax = sharedMax;
    yMax = sharedMax;
  } else if (referenceLine?.kind === "horizontal") {
    yMin = Math.min(yMin, referenceLine.value);
    yMax = Math.max(yMax, referenceLine.value);
  }

  if (xMax - xMin <= 1e-12) {
    xMin -= 1;
    xMax += 1;
  }
  if (yMax - yMin <= 1e-12) {
    yMin -= 1;
    yMax += 1;
  }

  const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const xTicks = [0, 0.5, 1].map((f) => xMin + f * (xMax - xMin));
  const yTicks = [0, 0.5, 1].map((f) => yMin + f * (yMax - yMin));

  return (
    <div className="eda-chart-card">
      <div className="eda-chart-header">
        <h4 className="eda-chart-title">{title}</h4>
        {subtitle && <p className="eda-chart-subtitle">{subtitle}</p>}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="eda-svg-chart"
        role="img"
        aria-label={`${title}: scatter plot of ${points.length} validation points`}
      >
        {/* Grid and axes */}
        {yTicks.map((t, i) => (
          <g key={`yt-${i}`}>
            <line
              x1={pad.left}
              y1={sy(t)}
              x2={width - pad.right}
              y2={sy(t)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={pad.left - 8}
              y={sy(t) + 4}
              textAnchor="end"
              fontSize="10"
              fill="#64748b"
            >
              {fmtTick(t)}
            </text>
          </g>
        ))}

        {xTicks.map((t, i) => (
          <text
            key={`xt-${i}`}
            x={sx(t)}
            y={height - pad.bottom + 16}
            textAnchor="middle"
            fontSize="10"
            fill="#64748b"
          >
            {fmtTick(t)}
          </text>
        ))}

        <line
          x1={pad.left}
          y1={pad.top}
          x2={pad.left}
          y2={height - pad.bottom}
          stroke="#94a3b8"
          strokeWidth="1"
        />
        <line
          x1={pad.left}
          y1={height - pad.bottom}
          x2={width - pad.right}
          y2={height - pad.bottom}
          stroke="#94a3b8"
          strokeWidth="1"
        />

        {/* Reference line */}
        {referenceLine?.kind === "diagonal" && (
          <line
            x1={sx(xMin)}
            y1={sy(yMin)}
            x2={sx(xMax)}
            y2={sy(yMax)}
            stroke="#0f766e"
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />
        )}
        {referenceLine?.kind === "horizontal" && (
          <line
            x1={pad.left}
            y1={sy(referenceLine.value)}
            x2={width - pad.right}
            y2={sy(referenceLine.value)}
            stroke="#dc2626"
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />
        )}

        {/* Data points */}
        {points.map((pt, idx) => (
          <circle
            key={idx}
            cx={sx(Number(pt[xKey]))}
            cy={sy(Number(pt[yKey]))}
            r="3"
            fill="#2563eb"
            fillOpacity="0.65"
            onMouseEnter={() => setHovered(pt)}
            onMouseLeave={() => setHovered(null)}
          />
        ))}

        {/* Axis labels */}
        <text
          x={pad.left + plotW / 2}
          y={height - 10}
          textAnchor="middle"
          fontSize="11"
          fill="#334155"
        >
          {xLabel}
        </text>
        <text
          x={16}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fontSize="11"
          fill="#334155"
          transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>
      <p className="muted" style={{ margin: "0.25rem 0 0", fontSize: "0.82rem" }}>
        {hovered
          ? `${xLabel}: ${fmtStat(hovered[xKey])} · ${yLabel}: ${fmtStat(hovered[yKey])}`
          : referenceLine?.legend || "Hover a point to inspect exact validation coordinates."}
      </p>
    </div>
  );
}

function RegressionDiagnosticsCharts({ diagnostics, modelLabel = "" }) {
  if (!diagnostics || !diagnostics.available) {
    return (
      <div className="eda-note-box">
        {diagnostics?.reason || "Validation residual diagnostics are not available for this model."}
      </div>
    );
  }

  const summary = diagnostics.residual_summary || {};
  const histItems = (diagnostics.residual_histogram || []).map((b) => ({
    label: b.label,
    value: b.count,
    detail: `${b.count} obs`,
  }));

  const sourceLabel =
    diagnostics.evaluation_source === "cross_validation"
      ? "Cross-Validation Out-of-Fold Predictions"
      : "Validation Partition Predictions";

  return (
    <div className="stack">
      <div>
        <h4 style={{ marginBottom: "0.25rem" }}>
          Basic Validation Residual Diagnostics{modelLabel ? ` — ${modelLabel}` : ""}
        </h4>
        <p className="muted" style={{ margin: 0, fontSize: "0.88rem" }}>
          Source: <strong>{sourceLabel}</strong> · Definition:{" "}
          <code>{diagnostics.residual_definition || "actual - predicted"}</code> · Showing{" "}
          <strong>
            {diagnostics.displayed_observation_count} of {diagnostics.original_observation_count}
          </strong>{" "}
          validation observations
          {diagnostics.sampled ? " (deterministic stride sample for responsiveness)" : ""}.
        </p>
      </div>

      {diagnostics.repeat_handling_note && (
        <div className="eda-note-box" role="note">
          <strong>Repeated CV Handling:</strong> {diagnostics.repeat_handling_note}
        </div>
      )}

      <div className="train-kpi-row">
        <div className="train-kpi-card">
          <span className="train-kpi-label">Residual Mean</span>
          <span className="train-kpi-value">{fmtStat(summary.mean)}</span>
        </div>
        <div className="train-kpi-card">
          <span className="train-kpi-label">Residual Std</span>
          <span className="train-kpi-value">{fmtStat(summary.std)}</span>
        </div>
        <div className="train-kpi-card">
          <span className="train-kpi-label">Min Residual</span>
          <span className="train-kpi-value">{fmtStat(summary.min)}</span>
        </div>
        <div className="train-kpi-card">
          <span className="train-kpi-label">Median Residual</span>
          <span className="train-kpi-value">{fmtStat(summary.median)}</span>
        </div>
        <div className="train-kpi-card">
          <span className="train-kpi-label">Max Residual</span>
          <span className="train-kpi-value">{fmtStat(summary.max)}</span>
        </div>
        <div className="train-kpi-card">
          <span className="train-kpi-label">Max |Residual|</span>
          <span className="train-kpi-value">{fmtStat(summary.abs_max)}</span>
        </div>
      </div>

      <div className="train-diag-grid">
        <DiagnosticScatterSvg
          title="Actual vs. Predicted"
          subtitle="Points closer to the dashed diagonal line (y = x) indicate smaller prediction error."
          points={diagnostics.actual_vs_predicted}
          xKey="actual"
          yKey="predicted"
          xLabel="Actual Target"
          yLabel="Predicted Target"
          referenceLine={{
            kind: "diagonal",
            legend: "Dashed teal line shows ideal prediction (Predicted = Actual).",
          }}
        />
        <DiagnosticScatterSvg
          title="Residual vs. Predicted"
          subtitle="Residuals (Actual − Predicted) centered randomly around zero suggest unbiased fit."
          points={diagnostics.residual_vs_predicted}
          xKey="predicted"
          yKey="residual"
          xLabel="Predicted Target"
          yLabel="Residual (Actual − Predicted)"
          referenceLine={{
            kind: "horizontal",
            value: diagnostics.zero_reference ?? 0,
            legend: "Dashed red line marks zero residual error (y = 0).",
          }}
        />
      </div>

      {histItems.length > 0 && (
        <BarHistogramChart
          title="Residual Distribution"
          subtitle="Histogram of validation residuals (Actual − Predicted) across all validation observations."
          xLabel="Residual Bin"
          yLabel="Observation Count"
          mode="histogram"
          items={histItems}
        />
      )}

      {diagnostics.disclaimer && (
        <div className="eda-note-box" role="note">
          {diagnostics.disclaimer}
        </div>
      )}
    </div>
  );
}

export default RegressionDiagnosticsCharts;
