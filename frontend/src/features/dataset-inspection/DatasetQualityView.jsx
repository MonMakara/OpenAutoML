import "./datasetInspection.css";

function DatasetQualityView({ analysis }) {
  const columns = analysis?.columns || [];
  const typeCounts = analysis?.column_type_counts || {};
  const totalColumns = Math.max(analysis?.column_count || 0, 1);
  const indicators = analysis?.quality_indicators || {};

  const observations = [];
  if (analysis.duplicate_row_count > 0) {
    observations.push(
      `${analysis.duplicate_row_count} exact duplicate ${analysis.duplicate_row_count === 1 ? "row" : "rows"} (${analysis.duplicate_row_percentage}%) detected. Repeated rows can be valid in transactional logs or may need review before splitting train/test sets.`
    );
  }
  if (indicators.all_missing_columns?.length > 0) {
    observations.push(
      `Columns with 100% missing values: ${indicators.all_missing_columns.join(", ")}.`
    );
  }
  if (indicators.constant_columns?.length > 0) {
    observations.push(
      `Constant columns (only 1 unique non-null value): ${indicators.constant_columns.join(", ")}. Constant features usually carry no predictive variation.`
    );
  }
  if (indicators.high_cardinality_columns?.length > 0) {
    observations.push(
      `High-cardinality non-numerical columns: ${indicators.high_cardinality_columns.join(", ")}. These may be identifiers or free text.`
    );
  }
  if (indicators.mixed_type_columns?.length > 0) {
    observations.push(
      `Columns with mixed data types: ${indicators.mixed_type_columns.join(", ")}. Values span incompatible scalar types.`
    );
  }
  if (indicators.non_finite_columns?.length > 0) {
    observations.push(
      `Columns containing non-finite values (+/-Infinity): ${indicators.non_finite_columns.join(", ")}.`
    );
  }

  return (
    <div>
      <h2>Data Quality Summary</h2>
      <p className="muted section-help">
        Missing values, duplicate rows, and unusual column patterns are highlighted for
        your review. They are not automatically errors and your original dataset has not
        been modified.
      </p>

      <h3>Duplicate Rows</h3>
      <p>
        <strong>{analysis.duplicate_row_count.toLocaleString()}</strong> duplicate{" "}
        {analysis.duplicate_row_count === 1 ? "row" : "rows"} (
        <strong>{analysis.duplicate_row_percentage ?? 0}%</strong> of{" "}
        {analysis.row_count.toLocaleString()} rows).
      </p>

      <h3>Inferred Column Type Distribution</h3>
      <div className="dataset-table-wrap">
        <table className="dataset-table">
          <thead>
            <tr>
              <th scope="col">Inferred Type</th>
              <th scope="col">Columns</th>
              <th scope="col">Share</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(typeCounts)
              .filter(([, count]) => count > 0)
              .map(([typeName, count]) => {
                const pct = Math.round((count / totalColumns) * 100);
                return (
                  <tr key={typeName}>
                    <td>
                      <span className={`type-pill type-${typeName}`}>{typeName}</span>
                    </td>
                    <td>
                      {count} / {analysis.column_count}
                    </td>
                    <td>
                      <div
                        className="bar-track"
                        role="progressbar"
                        aria-label={`${typeName} column share`}
                        aria-valuenow={pct}
                        aria-valuemin={0}
                        aria-valuemax={100}
                      >
                        <div className="bar-fill" style={{ width: `${pct}%` }} />
                      </div>
                    </td>
                  </tr>
                );
              })}
          </tbody>
        </table>
      </div>

      <h3>Missing Values &amp; Uniqueness by Column</h3>
      <div className="dataset-table-wrap">
        <table className="dataset-table">
          <thead>
            <tr>
              <th scope="col">Column</th>
              <th scope="col">Missing Count</th>
              <th scope="col">Missing %</th>
              <th scope="col">Missing Visual</th>
              <th scope="col">Unique Values</th>
            </tr>
          </thead>
          <tbody>
            {columns.map((col) => {
              const clampedPct = Math.min(100, Math.max(0, col.missing_percentage || 0));
              return (
                <tr key={col.name}>
                  <td>
                    <strong>{col.name}</strong>
                  </td>
                  <td>{col.missing_count.toLocaleString()}</td>
                  <td>{col.missing_percentage}%</td>
                  <td>
                    <div
                      className="bar-track"
                      role="progressbar"
                      aria-label={`Missing percentage for ${col.name}`}
                      aria-valuenow={Math.round(clampedPct)}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        className={`bar-fill${clampedPct > 0 ? " bar-fill-warn" : ""}`}
                        style={{ width: `${clampedPct}%` }}
                      />
                    </div>
                  </td>
                  <td>
                    {col.unique_count.toLocaleString()} ({col.unique_percentage ?? 0}%)
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <h3>Observations to Review</h3>
      {observations.length === 0 ? (
        <p className="muted">
          No duplicate rows, all-missing columns, constant columns, mixed types, or
          non-finite values were detected.
        </p>
      ) : (
        <ul className="quality-obs-list">
          {observations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default DatasetQualityView;
