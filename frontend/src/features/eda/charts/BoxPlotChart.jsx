import { useState } from "react";

function truncateLabel(text, maxLen = 14) {
  const s = String(text ?? "");
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

/**
 * Reusable accessible SVG Box Plot (supports single or grouped boxes).
 *
 * boxes: [{
 *   label: string,
 *   count?: number,
 *   min: number,
 *   whisker_low?: number,
 *   q1: number,
 *   median: number,
 *   q3: number,
 *   whisker_high?: number,
 *   max: number,
 *   outliers?: number[],
 * }]
 */
function BoxPlotChart({ title, subtitle = "", valueLabel = "Value", boxes = [] }) {
  const [hoveredText, setHoveredText] = useState("");

  const validBoxes = boxes.filter(
    (b) =>
      b &&
      typeof b.q1 === "number" &&
      typeof b.median === "number" &&
      typeof b.q3 === "number"
  );

  if (validBoxes.length === 0) {
    return (
      <div className="eda-chart-card">
        <div className="eda-chart-header">
          <h3 className="eda-chart-title">{title}</h3>
        </div>
        <p className="muted">No box plot statistics available to render.</p>
      </div>
    );
  }

  const allValues = validBoxes.flatMap((b) => [
    b.min ?? b.whisker_low ?? b.q1,
    b.max ?? b.whisker_high ?? b.q3,
    b.whisker_low ?? b.q1,
    b.whisker_high ?? b.q3,
    ...(b.outliers || []),
  ]);
  let dataMin = Math.min(...allValues);
  let dataMax = Math.max(...allValues);
  if (dataMin === dataMax) {
    dataMin -= 1;
    dataMax += 1;
  }

  const width = 680;
  const height = Math.max(160, 72 + validBoxes.length * 46);
  const pad = { top: 20, right: 24, bottom: 44, left: 120 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const scaleX = (v) => pad.left + ((v - dataMin) / (dataMax - dataMin)) * plotW;

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
    const val = dataMin + frac * (dataMax - dataMin);
    return { value: Math.round(val * 100) / 100, x: scaleX(val) };
  });

  return (
    <div className="eda-chart-card">
      <div className="eda-chart-header">
        <h3 className="eda-chart-title">{title}</h3>
        {subtitle && <p className="eda-chart-subtitle">{subtitle}</p>}
      </div>

      <div className="eda-svg-wrapper">
        <svg
          className="eda-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={title}
        >
          {xTicks.map((tick, idx) => (
            <g key={idx}>
              <line
                x1={tick.x}
                x2={tick.x}
                y1={pad.top}
                y2={pad.top + plotH}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <text
                x={tick.x}
                y={pad.top + plotH + 16}
                textAnchor="middle"
                fontSize="10"
                fill="#475569"
              >
                {tick.value}
              </text>
            </g>
          ))}

          {validBoxes.map((b, idx) => {
            const rowH = plotH / validBoxes.length;
            const cy = pad.top + idx * rowH + rowH / 2;
            const boxH = Math.min(24, rowH * 0.55);
            const wLow = b.whisker_low ?? b.min ?? b.q1;
            const wHigh = b.whisker_high ?? b.max ?? b.q3;
            const xLow = scaleX(wLow);
            const xQ1 = scaleX(b.q1);
            const xMed = scaleX(b.median);
            const xQ3 = scaleX(b.q3);
            const xHigh = scaleX(wHigh);
            const tip = `${b.label}: min=${b.min ?? wLow}, Q1=${b.q1}, median=${b.median}, Q3=${b.q3}, max=${b.max ?? wHigh}${
              b.count !== undefined ? ` (n=${b.count})` : ""
            }`;

            return (
              <g
                key={`${b.label}-${idx}`}
                tabIndex={0}
                aria-label={tip}
                onMouseEnter={() => setHoveredText(tip)}
                onFocus={() => setHoveredText(tip)}
              >
                <title>{tip}</title>
                <text
                  x={pad.left - 10}
                  y={cy + 4}
                  textAnchor="end"
                  fontSize="11"
                  fill="#334155"
                >
                  {truncateLabel(b.label, 16)}
                </text>
                <line x1={xLow} x2={xHigh} y1={cy} y2={cy} stroke="#334155" strokeWidth="1.5" />
                <line
                  x1={xLow}
                  x2={xLow}
                  y1={cy - boxH / 3}
                  y2={cy + boxH / 3}
                  stroke="#334155"
                  strokeWidth="1.5"
                />
                <line
                  x1={xHigh}
                  x2={xHigh}
                  y1={cy - boxH / 3}
                  y2={cy + boxH / 3}
                  stroke="#334155"
                  strokeWidth="1.5"
                />
                <rect
                  x={xQ1}
                  y={cy - boxH / 2}
                  width={Math.max(2, xQ3 - xQ1)}
                  height={boxH}
                  fill="#bfdbfe"
                  stroke="#2563eb"
                  strokeWidth="2"
                  rx="2"
                />
                <line
                  x1={xMed}
                  x2={xMed}
                  y1={cy - boxH / 2}
                  y2={cy + boxH / 2}
                  stroke="#1e3a8a"
                  strokeWidth="2.5"
                />
                {(b.outliers || []).slice(0, 40).map((ov, oIdx) => (
                  <circle
                    key={oIdx}
                    cx={scaleX(ov)}
                    cy={cy}
                    r="3"
                    fill="#d97706"
                    opacity="0.85"
                  />
                ))}
              </g>
            );
          })}

          <text
            x={pad.left + plotW / 2}
            y={height - 8}
            textAnchor="middle"
            fontSize="12"
            fontWeight="600"
            fill="#334155"
          >
            {valueLabel}
          </text>
        </svg>
      </div>

      <div className="eda-tooltip-bar" aria-live="polite">
        {hoveredText || "Hover or focus a box to inspect quartiles and whiskers."}
      </div>

      <details className="eda-table-fallback">
        <summary>View box plot summary as table</summary>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Group</th>
                <th scope="col">Min</th>
                <th scope="col">Q1</th>
                <th scope="col">Median</th>
                <th scope="col">Q3</th>
                <th scope="col">Max</th>
              </tr>
            </thead>
            <tbody>
              {validBoxes.map((b, idx) => (
                <tr key={`${b.label}-${idx}`}>
                  <td>{b.label}</td>
                  <td>{b.min ?? b.whisker_low ?? "—"}</td>
                  <td>{b.q1}</td>
                  <td>{b.median}</td>
                  <td>{b.q3}</td>
                  <td>{b.max ?? b.whisker_high ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

export default BoxPlotChart;
