/**
 * Display formatting and client-side file validation helpers for dataset management.
 */

import {
  ACCEPTED_EXTENSIONS,
  MAX_UPLOAD_SIZE_BYTES,
  MAX_UPLOAD_SIZE_MB,
} from "../../services/datasetManagementApi.js";

export const DEFAULT_LIST_LIMIT = 10;

export function getDatasetDetailRoute(datasetId) {
  return `#/datasets/${encodeURIComponent(datasetId)}`;
}

export function formatFileSize(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes) || bytes < 0) {
    return "—";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatUploadDate(isoString) {
  if (!isoString) {
    return "—";
  }
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function validateSelectedFile(file) {
  if (!file) {
    return "Please select a CSV or Excel (.xlsx) file.";
  }

  const lowerName = (file.name || "").toLowerCase();
  const hasValidExt = ACCEPTED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  if (!hasValidExt) {
    return `Unsupported file type. Please choose a ${ACCEPTED_EXTENSIONS.join(" or ")} file.`;
  }

  if (file.size === 0) {
    return "Selected file is empty (0 bytes).";
  }

  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    return `File exceeds the maximum allowed size of ${MAX_UPLOAD_SIZE_MB} MB.`;
  }

  return "";
}

export function validateDisplayName(value) {
  const cleaned = (value || "").trim();
  if (!cleaned) {
    return "Display name cannot be blank.";
  }
  if (cleaned.length > 120) {
    return "Display name must be 120 characters or fewer.";
  }
  if (cleaned.includes("/") || cleaned.includes("\\") || cleaned.includes("..")) {
    return "Display name cannot contain path separators or '..'.";
  }
  return "";
}
