import "./datasetInspection.css";

function formatNumber(value) {
  if (value === null || value === undefined) {
    return "—";
  }
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: 4 });
}

function DatasetStatisticsView({ analysis }) {
  const numericColumns = (analysis?.columns || []).filter(
    (col) => col.detected_type === "numerical" || col.inferred_type === "numerical"
  );

  return (
    <div>
      <h2>Numerical Summary Statistics</h2>
      <p className="muted section-help">
        Calculated strictly over finite non-null values. Sample standard deviation uses
        N−1 (<code>ddof=1</code>) and shows &ldquo;—&rdquo; when fewer than 2 finite
        values are present.
      </p>

      {numericColumns.length === 0 ? (
        <div className="empty-state">
          No numerical columns were detected in this dataset.
        </div>
      ) : (
        <div className="dataset-table-wrap">
          <table className="dataset-table">
            <thead>
              <tr>
                <th scope="col">Column</th>
                <th scope="col">Finite Count</th>
                <th scope="col">Missing</th>
                <th scope="col">Non-Finite</th>
                <th scope="col">Min</th>
                <th scope="col">Q1 (25%)</th>
                <th scope="col">Median</th>
                <th scope="col">Mean</th>
                <th scope="col">Q3 (75%)</th>
                <th scope="col">Max</th>
                <th scope="col">Std Dev</th>
              </tr>
            </thead>
            <tbody>
              {numericColumns.map((col) => (
                <tr key={col.name}>
                  <td>
                    <strong>{col.name}</strong>
                  </td>
                  <td>{col.finite_count ?? col.non_null_count ?? 0}</td>
                  <td>{col.missing_count}</td>
                  <td>{col.non_finite_count ?? 0}</td>
                  <td>{formatNumber(col.min)}</td>
                  <td>{formatNumber(col.q1)}</td>
                  <td>{formatNumber(col.median)}</td>
                  <td>{formatNumber(col.mean)}</td>
                  <td>{formatNumber(col.q3)}</td>
                  <td>{formatNumber(col.max)}</td>
                  <td>{formatNumber(col.std)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default DatasetStatisticsView;
