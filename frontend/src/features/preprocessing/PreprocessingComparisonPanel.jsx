import BarHistogramChart from "../eda/charts/BarHistogramChart.jsx";

function formatCell(value) {
  if (value === null || value === undefined) return "—";
  return String(value);
}

function SampleTable({ title, sample }) {
  const cols = sample?.columns || [];
  const rows = sample?.rows || [];
  return (
    <section className="card">
      <h3>{title}</h3>
      {sample?.columns_truncated && (
        <p className="muted">
          Showing first {cols.length} of {sample.total_columns} columns.
        </p>
      )}
      {rows.length === 0 ? (
        <p className="muted">No sample rows available.</p>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                {cols.map((c) => (
                  <th key={c} scope="col">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, idx) => (
                <tr key={idx}>
                  {cols.map((c) => (
                    <td key={c}>{formatCell(row[c])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/**
 * Before-and-after exploratory preprocessing comparison panel.
 */
function PreprocessingComparisonPanel({ previewResult, onRunPreview }) {
  if (!previewResult) {
    return (
      <section className="card">
        <h2>Before &amp; After Preview</h2>
        <p className="muted">
          Run an isolated exploratory preview to compare row counts, missing values, generated
          features, distribution shifts, and sample records before saving your pipeline.
        </p>
        {onRunPreview && (
          <button type="button" className="btn btn-primary btn-sm" onClick={onRunPreview}>
            Generate Exploratory Preview
          </button>
        )}
      </section>
    );
  }

  const orig = previewResult.original_summary || {};
  const proc = previewResult.processed_summary || {};
  const distChanges = previewResult.numerical_distribution_changes || [];
  const generated = previewResult.generated_features || [];
  const excluded = previewResult.excluded_features || [];
  const warnings = previewResult.warnings || [];

  return (
    <div className="stack">
      <div className="eda-sampling-banner" role="note">
        <strong>Exploratory Preview Only:</strong> {previewResult.exploratory_notice}
      </div>

      {previewResult.sampling?.sampled && (
        <div className="eda-warning-box" role="note">
          <strong>Sampled Preview:</strong> {previewResult.sampling.note}
        </div>
      )}

      <section className="card">
        <h2>Original vs. Transformed Summary</h2>
        <div className="eda-stats-grid">
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Rows (Before → After)</div>
            <div className="eda-stat-value">
              {orig.row_count?.toLocaleString()} → {proc.row_count?.toLocaleString()}
            </div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Feature Columns</div>
            <div className="eda-stat-value">
              {orig.column_count?.toLocaleString()} → {proc.column_count?.toLocaleString()}
            </div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Missing Cells</div>
            <div className="eda-stat-value">
              {orig.missing_cells?.toLocaleString()} → {proc.missing_cells?.toLocaleString()}
            </div>
          </div>
          <div className="eda-stat-tile">
            <div className="eda-stat-label">Duplicate Rows</div>
            <div className="eda-stat-value">
              {orig.duplicate_rows?.toLocaleString()} → {proc.duplicate_rows?.toLocaleString()}
            </div>
          </div>
        </div>

        <BarHistogramChart
          title="Before vs. After Dataset Counts"
          subtitle="Visual comparison of rows, columns, missing cells, and duplicate rows."
          xLabel="Metric"
          yLabel="Count"
          mode="grouped"
          categories={["Rows", "Columns", "Missing Cells", "Duplicates"]}
          series={[
            {
              name: "Original",
              values: [
                orig.row_count ?? 0,
                orig.column_count ?? 0,
                orig.missing_cells ?? 0,
                orig.duplicate_rows ?? 0,
              ],
            },
            {
              name: "Transformed Preview",
              values: [
                proc.row_count ?? 0,
                proc.column_count ?? 0,
                proc.missing_cells ?? 0,
                proc.duplicate_rows ?? 0,
              ],
            },
          ]}
        />
      </section>

      <div className="prep-grid-2">
        <section className="card">
          <h3>Generated Features ({generated.length})</h3>
          {generated.length === 0 ? (
            <p className="muted">No new features were generated.</p>
          ) : (
            <div className="type-pills">
              {generated.map((f) => (
                <span key={f} className="format-pill">
                  {f}
                </span>
              ))}
            </div>
          )}
        </section>

        <section className="card">
          <h3>Excluded / Replaced Columns ({excluded.length})</h3>
          {excluded.length === 0 ? (
            <p className="muted">No original feature columns were excluded or replaced.</p>
          ) : (
            <div className="type-pills">
              {excluded.map((f) => (
                <span key={f} className="format-pill">
                  {f}
                </span>
              ))}
            </div>
          )}
        </section>
      </div>

      {warnings.length > 0 && (
        <section className="card">
          <h3>Transformation Warnings</h3>
          {warnings.map((w, idx) => (
            <div key={idx} className="eda-warning-box" role="note">
              {w}
            </div>
          ))}
        </section>
      )}

      {distChanges.length > 0 && (
        <section className="card">
          <h3>Numerical Distribution Changes</h3>
          <p className="muted">
            Note: After scaling or power/log transformations, feature values are no longer in
            their original physical units (for example, standardized values represent z-scores).
          </p>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Column</th>
                  <th scope="col">Mean (Before → After)</th>
                  <th scope="col">Median (Before → After)</th>
                  <th scope="col">Std (Before → After)</th>
                  <th scope="col">Skewness (Before → After)</th>
                </tr>
              </thead>
              <tbody>
                {distChanges.map((item) => (
                  <tr key={item.column}>
                    <td>{item.column}</td>
                    <td>
                      {formatCell(item.before?.mean)} → {formatCell(item.after?.mean)}
                    </td>
                    <td>
                      {formatCell(item.before?.median)} → {formatCell(item.after?.median)}
                    </td>
                    <td>
                      {formatCell(item.before?.std)} → {formatCell(item.after?.std)}
                    </td>
                    <td>
                      {formatCell(item.before?.skewness)} → {formatCell(item.after?.skewness)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <SampleTable title="Original Dataset Sample (Untouched)" sample={previewResult.original_sample} />
      <SampleTable
        title="Transformed Feature Preview Sample (Exploratory)"
        sample={previewResult.processed_sample}
      />
    </div>
  );
}

export default PreprocessingComparisonPanel;
