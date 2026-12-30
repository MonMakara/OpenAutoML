import { useState } from "react";

function truncateLabel(text, maxLen = 12) {
  const s = String(text ?? "");
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

/**
 * Reusable accessible SVG Scatter Plot or Time-Series Line Chart.
 *
 * Props:
 * - mode: "scatter" | "line"
 * - points:
 *   - scatter: [{ x: number, y: number }]
 *   - line: [{ label: string, y: number, count?: number }]
 */
function ScatterLineChart({
  title,
  subtitle = "",
  xLabel = "X",
  yLabel = "Y",
  mode = "scatter",
  points = [],
  sampling = null,
}) {
  const [hoveredText, setHoveredText] = useState("");

  if (!points || points.length === 0) {
    return (
      <div className="eda-chart-card">
        <div className="eda-chart-header">
          <h3 className="eda-chart-title">{title}</h3>
        </div>
        <p className="muted">No points available to render for this visualization.</p>
      </div>
    );
  }

  const width = 680;
  const height = 290;
  const pad = { top: 20, right: 24, bottom: 56, left: 60 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const yVals = points.map((p) => Number(p.y)).filter((v) => Number.isFinite(v));
  let yMin = Math.min(...yVals);
  let yMax = Math.max(...yVals);
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const scaleY = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  let xMin = 0;
  let xMax = Math.max(points.length - 1, 1);
  if (mode === "scatter") {
    const xVals = points.map((p) => Number(p.x)).filter((v) => Number.isFinite(v));
    xMin = Math.min(...xVals);
    xMax = Math.max(...xVals);
    if (xMin === xMax) {
      xMin -= 1;
      xMax += 1;
    }
  }
  const scaleX = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => {
    const val = yMin + f * (yMax - yMin);
    return { value: Math.round(val * 100) / 100, y: scaleY(val) };
  });

  const lineCoords =
    mode === "line"
      ? points.map((p, idx) => ({
          cx: points.length === 1 ? pad.left + plotW / 2 : scaleX(idx),
          cy: scaleY(Number(p.y)),
          p,
          idx,
        }))
      : [];

  return (
    <div className="eda-chart-card">
      <div className="eda-chart-header">
        <h3 className="eda-chart-title">{title}</h3>
        {subtitle && <p className="eda-chart-subtitle">{subtitle}</p>}
      </div>

      {sampling?.sampled && (
        <div className="eda-sampling-banner" role="note">
          {sampling.note}
        </div>
      )}

      <div className="eda-svg-wrapper">
        <svg
          className="eda-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={title}
        >
          {yTicks.map((t, idx) => (
            <g key={idx}>
              <line
                x1={pad.left}
                x2={pad.left + plotW}
                y1={t.y}
                y2={t.y}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <text x={pad.left - 8} y={t.y + 4} textAnchor="end" fontSize="10" fill="#475569">
                {t.value}
              </text>
            </g>
          ))}

          {mode === "scatter" && (
            <>
              {[0, 0.25, 0.5, 0.75, 1].map((f, idx) => {
                const val = xMin + f * (xMax - xMin);
                const x = scaleX(val);
                return (
                  <text
                    key={idx}
                    x={x}
                    y={pad.top + plotH + 16}
                    textAnchor="middle"
                    fontSize="10"
                    fill="#475569"
                  >
                    {Math.round(val * 100) / 100}
                  </text>
                );
              })}
              {points.map((pt, idx) => {
                const cx = scaleX(Number(pt.x));
                const cy = scaleY(Number(pt.y));
                const tip = `${xLabel}=${pt.x}, ${yLabel}=${pt.y}`;
                return (
                  <circle
                    key={idx}
                    cx={cx}
                    cy={cy}
                    r="3.5"
                    fill="#2563eb"
                    opacity="0.72"
                    onMouseEnter={() => setHoveredText(tip)}
                  >
                    <title>{tip}</title>
                  </circle>
                );
              })}
            </>
          )}

          {mode === "line" && (
            <>
              {lineCoords.length > 1 && (
                <polyline
                  fill="none"
                  stroke="#2563eb"
                  strokeWidth="2.2"
                  points={lineCoords.map((c) => `${c.cx},${c.cy}`).join(" ")}
                />
              )}
              {lineCoords.map(({ cx, cy, p, idx }) => {
                const tip = `${p.label}: ${p.y}${
                  p.count !== undefined ? ` (n=${p.count})` : ""
                }`;
                const showTick =
                  lineCoords.length <= 10 ||
                  idx % Math.ceil(lineCoords.length / 8) === 0 ||
                  idx === lineCoords.length - 1;
                return (
                  <g key={`${p.label}-${idx}`}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r="4"
                      fill="#1d4ed8"
                      tabIndex={0}
                      aria-label={tip}
                      onMouseEnter={() => setHoveredText(tip)}
                      onFocus={() => setHoveredText(tip)}
                    >
                      <title>{tip}</title>
                    </circle>
                    {showTick && (
                      <text
                        x={cx}
                        y={pad.top + plotH + 16}
                        textAnchor="middle"
                        fontSize="10"
                        fill="#475569"
                      >
                        {truncateLabel(p.label, 11)}
                      </text>
                    )}
                  </g>
                );
              })}
            </>
          )}

          <text
            x={pad.left + plotW / 2}
            y={height - 10}
            textAnchor="middle"
            fontSize="12"
            fontWeight="600"
            fill="#334155"
          >
            {xLabel}
          </text>
          <text
            x={16}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            fontSize="12"
            fontWeight="600"
            fill="#334155"
            transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
          >
            {yLabel}
          </text>
        </svg>
      </div>

      <div className="eda-tooltip-bar" aria-live="polite">
        {hoveredText || "Hover points to inspect exact coordinates."}
      </div>

      <details className="eda-table-fallback">
        <summary>View sample points as table (first 25)</summary>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">{xLabel}</th>
                <th scope="col">{yLabel}</th>
                {mode === "line" && points.some((p) => p.count !== undefined) && (
                  <th scope="col">Observations</th>
                )}
              </tr>
            </thead>
            <tbody>
              {points.slice(0, 25).map((pt, idx) => (
                <tr key={idx}>
                  <td>{mode === "line" ? pt.label : pt.x}</td>
                  <td>{pt.y}</td>
                  {mode === "line" && points.some((p) => p.count !== undefined) && (
                    <td>{pt.count ?? "—"}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

export default ScatterLineChart;
