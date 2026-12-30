import { useState } from "react";

function corrCellStyle(val) {
  if (val === null || val === undefined) {
    return { backgroundColor: "#f1f5f9", color: "#64748b" };
  }
  const intensity = Math.min(Math.abs(val), 1);
  if (val >= 0) {
    const alpha = (0.12 + intensity * 0.58).toFixed(2);
    return {
      backgroundColor: `rgba(37, 99, 235, ${alpha})`,
      color: intensity > 0.55 ? "#ffffff" : "#0f172a",
    };
  }
  const alpha = (0.12 + intensity * 0.58).toFixed(2);
  return {
    backgroundColor: `rgba(217, 119, 6, ${alpha})`,
    color: intensity > 0.55 ? "#ffffff" : "#0f172a",
  };
}

/**
 * Accessible Correlation Heatmap & Missingness Matrix visualizations.
 * Never relies solely on color: correlation cells display numeric values directly,
 * and missingness cells provide interactive text descriptions and a legend.
 */
function HeatmapChart({
  title,
  subtitle = "",
  variant = "correlation",
  columns = [],
  matrix = [],
  pairwiseCounts = [],
  rowIndices = [],
  sampling = null,
}) {
  const [selectedDetail, setSelectedDetail] = useState("");

  if (variant === "missingness") {
    if (!columns.length || !matrix.length) {
      return (
        <div className="eda-chart-card">
          <h3 className="eda-chart-title">{title}</h3>
          <p className="muted">No missingness matrix data available.</p>
        </div>
      );
    }

    const cellW = Math.max(16, Math.min(44, Math.floor(620 / columns.length)));
    const cellH = Math.max(3, Math.min(10, Math.floor(220 / matrix.length)));
    const padLeft = 44;
    const padTop = 36;
    const svgW = padLeft + columns.length * cellW + 16;
    const svgH = padTop + matrix.length * cellH + 16;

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

        <div className="type-pills" aria-label="Missingness matrix legend">
          <span className="format-pill">
            <span
              aria-hidden="true"
              style={{
                display: "inline-block",
                width: 10,
                height: 10,
                background: "#dbeafe",
                border: "1px solid #93c5fd",
                marginRight: 6,
              }}
            />
            Present (0)
          </span>
          <span className="format-pill">
            <span
              aria-hidden="true"
              style={{
                display: "inline-block",
                width: 10,
                height: 10,
                background: "#b45309",
                marginRight: 6,
              }}
            />
            Missing (1)
          </span>
        </div>

        <div className="eda-svg-wrapper">
          <svg
            className="eda-svg"
            viewBox={`0 0 ${svgW} ${svgH}`}
            role="img"
            aria-label={title}
          >
            {columns.map((col, cIdx) => (
              <text
                key={col}
                x={padLeft + cIdx * cellW + cellW / 2}
                y={padTop - 8}
                textAnchor="middle"
                fontSize="9"
                fill="#334155"
              >
                {col.length > 8 ? `${col.slice(0, 7)}…` : col}
              </text>
            ))}
            {matrix.map((row, rIdx) =>
              row.map((isMissing, cIdx) => {
                const rowNum = rowIndices[rIdx] ?? rIdx;
                const colName = columns[cIdx];
                return (
                  <rect
                    key={`${rIdx}-${cIdx}`}
                    x={padLeft + cIdx * cellW}
                    y={padTop + rIdx * cellH}
                    width={Math.max(1, cellW - 1)}
                    height={Math.max(2, cellH - 0.5)}
                    fill={isMissing ? "#b45309" : "#dbeafe"}
                    onMouseEnter={() =>
                      setSelectedDetail(
                        `Row ${rowNum}, column "${colName}": ${isMissing ? "Missing" : "Present"}`
                      )
                    }
                  />
                );
              })
            )}
          </svg>
        </div>

        <div className="eda-tooltip-bar" aria-live="polite">
          {selectedDetail || "Hover cells to inspect row-level missingness."}
        </div>
      </div>
    );
  }

  // Correlation heatmap rendered as an accessible color-coded HTML table with numeric values.
  if (!columns.length || !matrix.length) {
    return (
      <div className="eda-chart-card">
        <h3 className="eda-chart-title">{title}</h3>
        <p className="muted">At least two numerical columns are needed for a correlation heatmap.</p>
      </div>
    );
  }

  return (
    <div className="eda-chart-card">
      <div className="eda-chart-header">
        <h3 className="eda-chart-title">{title}</h3>
        {subtitle && <p className="eda-chart-subtitle">{subtitle}</p>}
      </div>

      <div className="type-pills" aria-label="Correlation color legend">
        <span className="format-pill">Blue: Positive (+1.0)</span>
        <span className="format-pill">Neutral: Weak (0.0)</span>
        <span className="format-pill">Amber: Negative (-1.0)</span>
        <span className="format-pill">N/A: Undefined</span>
      </div>

      <div className="table-scroll">
        <table className="eda-heatmap-table" aria-label={title}>
          <thead>
            <tr>
              <th scope="col">Column</th>
              {columns.map((col) => (
                <th key={col} scope="col">
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {columns.map((rowCol, rIdx) => (
              <tr key={rowCol}>
                <th scope="row">{rowCol}</th>
                {columns.map((colName, cIdx) => {
                  const val = matrix[rIdx]?.[cIdx] ?? null;
                  const n = pairwiseCounts[rIdx]?.[cIdx];
                  const detail =
                    val === null
                      ? `${rowCol} vs ${colName}: undefined (n=${n ?? 0})`
                      : `${rowCol} vs ${colName}: r = ${val.toFixed(3)} (n=${n ?? 0} valid pairs)`;
                  return (
                    <td
                      key={colName}
                      style={corrCellStyle(val)}
                      tabIndex={0}
                      title={detail}
                      onMouseEnter={() => setSelectedDetail(detail)}
                      onFocus={() => setSelectedDetail(detail)}
                    >
                      {val === null ? "N/A" : val.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="eda-tooltip-bar" aria-live="polite">
        {selectedDetail || "Hover or focus any matrix cell to inspect exact correlation and sample size."}
      </div>
    </div>
  );
}

export default HeatmapChart;
