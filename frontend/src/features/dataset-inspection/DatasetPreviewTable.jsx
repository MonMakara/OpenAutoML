import { useCallback, useEffect, useState } from "react";

import { fetchDatasetPreview } from "../../services/datasetInspectionApi.js";
import "./datasetInspection.css";

const PAGE_SIZE_OPTIONS = [10, 25, 50, 100];
const LONG_VALUE_THRESHOLD = 60;

const DEFAULT_PREVIEW_API = {
  fetchDatasetPreview,
};

function PreviewCell({ value, cellKey, expanded, onToggle }) {
  if (value === null || value === undefined) {
    return <span className="missing-cell">Missing</span>;
  }

  const text = typeof value === "boolean" ? String(value) : String(value);
  if (text.length <= LONG_VALUE_THRESHOLD) {
    return text;
  }

  const display = expanded ? text : `${text.slice(0, LONG_VALUE_THRESHOLD)}…`;
  return (
    <span className="long-cell-wrap" title={text}>
      <span>{display}</span>
      <button
        type="button"
        className="cell-toggle-btn"
        onClick={() => onToggle(cellKey)}
        aria-expanded={expanded}
      >
        {expanded ? "Less" : "More"}
      </button>
    </span>
  );
}

function DatasetPreviewTable({
  datasetId,
  initialPageSize = 10,
  api = DEFAULT_PREVIEW_API,
}) {
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(initialPageSize);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [expandedCells, setExpandedCells] = useState({});

  const loadPreview = useCallback(
    async (targetPage, targetSize, signal) => {
      setLoading(true);
      setErrorMessage("");
      try {
        const data = await api.fetchDatasetPreview(datasetId, {
          page: targetPage,
          pageSize: targetSize,
          signal,
        });
        setPreview(data);
        setExpandedCells({});
      } catch (err) {
        if (err?.name === "AbortError") {
          return;
        }
        setErrorMessage(err?.message || "Failed to load dataset preview.");
      } finally {
        if (!signal?.aborted) {
          setLoading(false);
        }
      }
    },
    [api, datasetId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadPreview(page, pageSize, controller.signal);
    return () => controller.abort();
  }, [loadPreview, page, pageSize]);

  function handlePageSizeChange(event) {
    const nextSize = Number(event.target.value);
    setPageSize(nextSize);
    setPage(1);
  }

  function handleToggleCell(cellKey) {
    setExpandedCells((prev) => ({
      ...prev,
      [cellKey]: !prev[cellKey],
    }));
  }

  const columns = preview?.columns || [];
  const rows = preview?.rows || [];
  const dtypes = preview?.column_dtypes || {};
  const totalRows = preview?.total_rows ?? 0;
  const totalPages = preview?.total_pages ?? 1;
  const offset = preview?.offset ?? 0;
  const startRow = rows.length === 0 ? 0 : offset + 1;
  const endRow = offset + rows.length;

  return (
    <div>
      <div className="preview-controls">
        <div>
          <h2>Data Preview</h2>
          <p className="muted section-help">
            Showing one page of rows at a time in original dataset order.
          </p>
        </div>

        <div className="page-size-group">
          <label htmlFor="preview-page-size">Rows per page</label>
          <select
            id="preview-page-size"
            value={pageSize}
            onChange={handlePageSizeChange}
            disabled={loading}
          >
            {PAGE_SIZE_OPTIONS.map((size) => (
              <option key={size} value={size}>
                {size}
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && (
        <p className="muted" role="status" aria-live="polite">
          Loading preview rows...
        </p>
      )}

      {!loading && errorMessage && (
        <div className="alert alert-error" role="alert">
          <span>{errorMessage}</span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadPreview(page, pageSize)}
          >
            Retry
          </button>
        </div>
      )}

      {!loading && !errorMessage && rows.length === 0 && (
        <div className="empty-state">No rows found for this page.</div>
      )}

      {!loading && !errorMessage && rows.length > 0 && (
        <>
          <div className="preview-table-wrap">
            <table className="preview-table">
              <caption className="visually-hidden">
                Paginated dataset preview table
              </caption>
              <thead>
                <tr>
                  <th scope="col">#</th>
                  {columns.map((col) => (
                    <th key={col} scope="col">
                      <span>{col}</span>
                      {dtypes[col] && (
                        <span className="col-dtype-label">{dtypes[col]}</span>
                      )}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, rowIdx) => {
                  const rowNumber = offset + rowIdx + 1;
                  return (
                    <tr key={rowNumber}>
                      <td className="muted">{rowNumber}</td>
                      {columns.map((col) => {
                        const cellKey = `${rowNumber}-${col}`;
                        return (
                          <td key={cellKey}>
                            <PreviewCell
                              value={row[col]}
                              cellKey={cellKey}
                              expanded={Boolean(expandedCells[cellKey])}
                              onToggle={handleToggleCell}
                            />
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="pagination-bar" aria-label="Preview pagination">
            <span className="muted">
              Page {preview.page} of {totalPages} · Showing {startRow}–{endRow} of{" "}
              {totalRows.toLocaleString()} rows
            </span>
            <div className="row-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setPage((prev) => Math.max(1, prev - 1))}
                disabled={!preview.has_previous || loading}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setPage((prev) => prev + 1)}
                disabled={!preview.has_next || loading}
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default DatasetPreviewTable;
