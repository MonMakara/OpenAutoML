/**
 * Dataset upload and lifecycle management API client (owned by AML-021).
 * Uses XMLHttpRequest for upload so browser-measured transfer progress is
 * reported honestly (never fabricated), and shared `apiRequest` for JSON calls.
 */

import { apiRequest } from "./api.js";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export const ACCEPTED_EXTENSIONS = [".csv", ".xlsx"];
export const MAX_UPLOAD_SIZE_MB = 50;
export const MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024;

function parseXhrError(xhr) {
  try {
    const parsed = JSON.parse(xhr.responseText);
    if (typeof parsed?.detail === "string" && parsed.detail.trim()) {
      return parsed.detail;
    }
  } catch {
    // Non-JSON response; fall back to HTTP status text.
  }
  return `Upload failed with status ${xhr.status || "network error"}`;
}

export function uploadDatasetFile({ file, displayName, onProgress, onProcessing, signal }) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append("file", file);
    if (displayName && displayName.trim()) {
      formData.append("display_name", displayName.trim());
    }

    const handleAbort = () => xhr.abort();
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException("Upload cancelled.", "AbortError"));
        return;
      }
      signal.addEventListener("abort", handleAbort, { once: true });
    }

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener("abort", handleAbort);
      }
    };

    if (xhr.upload) {
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable && event.total > 0) {
          const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));
          onProgress?.({ loaded: event.loaded, total: event.total, percent });
          if (percent === 100) {
            onProcessing?.();
          }
        }
      });

      xhr.upload.addEventListener("load", () => {
        onProcessing?.();
      });
    }

    xhr.addEventListener("load", () => {
      cleanup();
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText));
        } catch {
          reject(new Error("Server returned an unreadable upload response."));
        }
        return;
      }
      reject(new Error(parseXhrError(xhr)));
    });

    xhr.addEventListener("error", () => {
      cleanup();
      reject(new Error("Network error while uploading dataset. Check that the backend is running."));
    });

    xhr.addEventListener("abort", () => {
      cleanup();
      reject(new DOMException("Upload cancelled.", "AbortError"));
    });

    xhr.open("POST", `${API_BASE_URL}/api/datasets/upload`);
    xhr.send(formData);
  });
}

export function listDatasets({ limit = 20, offset = 0, status, signal } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  if (status) {
    params.set("status", status);
  }
  return apiRequest(`/api/datasets?${params.toString()}`, { signal });
}

export function getDatasetMetadata(datasetId, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}`, { signal });
}

export function renameDataset(datasetId, displayName, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ display_name: displayName }),
    signal,
  });
}

export function deleteDataset(datasetId, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}`, {
    method: "DELETE",
    signal,
  });
}

export function getDatasetDownloadUrl(datasetId) {
  return `${API_BASE_URL}/api/datasets/${encodeURIComponent(datasetId)}/download`;
}
