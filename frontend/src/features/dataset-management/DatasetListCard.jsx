import { useCallback, useEffect, useState } from "react";

import StatusBadge from "../../components/StatusBadge.jsx";
import {
  deleteDataset,
  getDatasetDownloadUrl,
  listDatasets,
  renameDataset,
} from "../../services/datasetManagementApi.js";
import {
  DEFAULT_LIST_LIMIT,
  formatFileSize,
  formatUploadDate,
  getDatasetDetailRoute,
  validateDisplayName,
} from "./formatters.js";
import "./datasetManagement.css";

const DEFAULT_API = {
  listDatasets,
  renameDataset,
  deleteDataset,
  getDatasetDownloadUrl,
};

function mapStatusVariant(status) {
  if (status === "ready") {
    return "ok";
  }
  if (status === "failed") {
    return "error";
  }
  return "loading";
}

function DatasetListCard({
  refreshToken = 0,
  pageSize = DEFAULT_LIST_LIMIT,
  api = DEFAULT_API,
}) {
  const [items, setItems] = useState([]);
  const [pagination, setPagination] = useState({
    total: 0,
    limit: pageSize,
    offset: 0,
    has_more: false,
  });
  const [offset, setOffset] = useState(0);
  const [prevRefreshToken, setPrevRefreshToken] = useState(refreshToken);
  if (refreshToken !== prevRefreshToken) {
    setPrevRefreshToken(refreshToken);
    if (offset !== 0) {
      setOffset(0);
    }
  }
  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [actionError, setActionError] = useState("");

  const [editingId, setEditingId] = useState(null);
  const [draftName, setDraftName] = useState("");
  const [savingRename, setSavingRename] = useState(false);

  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  const loadPage = useCallback(
    async (targetOffset, signal) => {
      setLoading(true);
      setErrorMessage("");
      try {
        const data = await api.listDatasets({
          limit: pageSize,
          offset: targetOffset,
          signal,
        });
        setItems(data.items || []);
        setPagination(
          data.pagination || {
            total: 0,
            limit: pageSize,
            offset: targetOffset,
            has_more: false,
          }
        );
      } catch (err) {
        if (err?.name === "AbortError") {
          return;
        }
        setErrorMessage(err?.message || "Failed to load datasets.");
      } finally {
        if (!signal?.aborted) {
          setLoading(false);
        }
      }
    },
    [api, pageSize]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadPage(offset, controller.signal);
    return () => controller.abort();
  }, [loadPage, offset, refreshToken]);

  function startRename(dataset) {
    setActionError("");
    setConfirmDeleteId(null);
    setEditingId(dataset.id);
    setDraftName(dataset.display_name);
  }

  function cancelRename() {
    setEditingId(null);
    setDraftName("");
    setActionError("");
  }

  async function submitRename(event, datasetId) {
    event.preventDefault();
    if (savingRename) {
      return;
    }

    const validationError = validateDisplayName(draftName);
    if (validationError) {
      setActionError(validationError);
      return;
    }

    setSavingRename(true);
    setActionError("");
    try {
      const updated = await api.renameDataset(datasetId, draftName.trim());
      setItems((prev) => prev.map((item) => (item.id === datasetId ? updated : item)));
      setEditingId(null);
      setDraftName("");
    } catch (err) {
      setActionError(err?.message || "Failed to rename dataset.");
    } finally {
      setSavingRename(false);
    }
  }

  async function confirmDelete(datasetId) {
    if (deletingId) {
      return;
    }
    setDeletingId(datasetId);
    setActionError("");
    try {
      await api.deleteDataset(datasetId);
      setConfirmDeleteId(null);
      const nextOffset = items.length === 1 && offset > 0 ? Math.max(0, offset - pageSize) : offset;
      if (nextOffset !== offset) {
        setOffset(nextOffset);
      } else {
        await loadPage(nextOffset);
      }
    } catch (err) {
      setActionError(err?.message || "Failed to delete dataset.");
    } finally {
      setDeletingId(null);
    }
  }

  const startIndex = pagination.total === 0 ? 0 : pagination.offset + 1;
  const endIndex = Math.min(pagination.offset + items.length, pagination.total);

  return (
    <section className="card" aria-labelledby="datasets-heading">
      <div className="section-heading-row">
        <div>
          <h2 id="datasets-heading">Datasets</h2>
          <p className="muted section-help">
            Manage uploaded datasets, download originals, or open a dataset to inspect it.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => loadPage(offset)}
          disabled={loading}
        >
          Refresh
        </button>
      </div>

      {actionError && (
        <div className="alert alert-error" role="alert">
          <span>{actionError}</span>
        </div>
      )}

      {loading && (
        <p className="muted" role="status" aria-live="polite">
          Loading datasets...
        </p>
      )}

      {!loading && errorMessage && (
        <div className="alert alert-error" role="alert">
          <span>{errorMessage}</span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadPage(offset)}
          >
            Retry
          </button>
        </div>
      )}

      {!loading && !errorMessage && items.length === 0 && (
        <div className="empty-state">
          <p>No datasets uploaded yet. Upload a CSV or Excel file above to get started.</p>
        </div>
      )}

      {!loading && !errorMessage && items.length > 0 && (
        <>
          <div className="dataset-table-wrap">
            <table className="dataset-table">
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Format</th>
                  <th scope="col">Size</th>
                  <th scope="col">Rows</th>
                  <th scope="col">Columns</th>
                  <th scope="col">Uploaded</th>
                  <th scope="col">Status</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((dataset) => {
                  const isEditing = editingId === dataset.id;
                  const isConfirmingDelete = confirmDeleteId === dataset.id;
                  const isDeleting = deletingId === dataset.id;
                  const isReady = dataset.status === "ready";

                  return (
                    <tr key={dataset.id}>
                      <td className="dataset-name-cell">
                        {isEditing ? (
                          <form
                            className="inline-rename-form"
                            onSubmit={(event) => submitRename(event, dataset.id)}
                          >
                            <label
                              htmlFor={`rename-${dataset.id}`}
                              className="visually-hidden"
                            >
                              New display name for {dataset.display_name}
                            </label>
                            <input
                              id={`rename-${dataset.id}`}
                              type="text"
                              value={draftName}
                              maxLength={120}
                              onChange={(event) => setDraftName(event.target.value)}
                              disabled={savingRename}
                            />
                            <button
                              type="submit"
                              className="btn btn-primary btn-sm"
                              disabled={savingRename}
                            >
                              {savingRename ? "Saving..." : "Save"}
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={cancelRename}
                              disabled={savingRename}
                            >
                              Cancel
                            </button>
                          </form>
                        ) : (
                          <>
                            <strong>{dataset.display_name}</strong>
                            <span className="dataset-orig-name">
                              {dataset.original_filename}
                            </span>
                          </>
                        )}

                        {isConfirmingDelete && (
                          <div className="confirm-bar" role="alert">
                            <span>Delete &ldquo;{dataset.display_name}&rdquo;?</span>
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              onClick={() => confirmDelete(dataset.id)}
                              disabled={isDeleting}
                            >
                              {isDeleting ? "Deleting..." : "Confirm Delete"}
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => setConfirmDeleteId(null)}
                              disabled={isDeleting}
                            >
                              Cancel
                            </button>
                          </div>
                        )}
                      </td>
                      <td>
                        <span className="format-pill">{dataset.file_format}</span>
                      </td>
                      <td>{formatFileSize(dataset.file_size_bytes)}</td>
                      <td>{dataset.row_count ?? "—"}</td>
                      <td>{dataset.column_count ?? "—"}</td>
                      <td>{formatUploadDate(dataset.created_at)}</td>
                      <td>
                        <StatusBadge
                          status={mapStatusVariant(dataset.status)}
                          label={dataset.status}
                        />
                      </td>
                      <td>
                        <div className="row-actions">
                          {isReady && (
                            <a
                              className="btn btn-primary btn-sm"
                              href={getDatasetDetailRoute(dataset.id)}
                            >
                              Open Dataset
                            </a>
                          )}
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => startRename(dataset)}
                            disabled={isEditing || isDeleting}
                          >
                            Rename
                          </button>
                          {isReady && (
                            <a
                              className="btn btn-secondary btn-sm"
                              href={api.getDatasetDownloadUrl(dataset.id)}
                              download={dataset.original_filename}
                            >
                              Download
                            </a>
                          )}
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            onClick={() => {
                              setEditingId(null);
                              setActionError("");
                              setConfirmDeleteId(dataset.id);
                            }}
                            disabled={isDeleting}
                          >
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="pagination-bar" aria-label="Dataset pagination">
            <span className="muted">
              Showing {startIndex}–{endIndex} of {pagination.total}
            </span>
            <div className="row-actions">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setOffset((prev) => Math.max(0, prev - pageSize))}
                disabled={offset === 0 || loading}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setOffset((prev) => prev + pageSize)}
                disabled={!pagination.has_more || loading}
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}
    </section>
  );
}

export default DatasetListCard;
