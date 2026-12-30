/**
 * Centralized Data Preprocessing & Feature Engineering API client (Milestone 4 / AML-040).
 */

import { apiRequest } from "./api.js";

const PREP_TIMEOUT_MS = 30000;

export function fetchPreprocessingOptions(datasetId, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/options`, {
    signal,
    timeoutMs: PREP_TIMEOUT_MS,
  });
}

export function fetchPreprocessingRecommendations(datasetId, { targetColumn = null, signal } = {}) {
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/recommendations`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(targetColumn ? { target_column: targetColumn } : {}),
      signal,
      timeoutMs: PREP_TIMEOUT_MS,
    }
  );
}

export function validatePreprocessingConfigApi(datasetId, config, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/validate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config }),
    signal,
    timeoutMs: PREP_TIMEOUT_MS,
  });
}

export function previewPreprocessingConfigApi(
  datasetId,
  config,
  { displayRows = 10, signal } = {}
) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config, display_rows: displayRows }),
    signal,
    timeoutMs: PREP_TIMEOUT_MS,
  });
}

export function listPreprocessingConfigurations(datasetId, { limit = 50, offset = 0, signal } = {}) {
  const qs = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/configurations?${qs.toString()}`,
    { signal, timeoutMs: PREP_TIMEOUT_MS }
  );
}

export function createPreprocessingConfiguration(datasetId, config) {
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/configurations`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config }),
      timeoutMs: PREP_TIMEOUT_MS,
    }
  );
}

export function updatePreprocessingConfiguration(configId, payload) {
  return apiRequest(`/api/preprocessing/configurations/${encodeURIComponent(configId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    timeoutMs: PREP_TIMEOUT_MS,
  });
}

export function duplicatePreprocessingConfiguration(configId, name = null) {
  return apiRequest(
    `/api/preprocessing/configurations/${encodeURIComponent(configId)}/duplicate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(name ? { name } : {}),
      timeoutMs: PREP_TIMEOUT_MS,
    }
  );
}

export function deletePreprocessingConfiguration(configId) {
  return apiRequest(`/api/preprocessing/configurations/${encodeURIComponent(configId)}`, {
    method: "DELETE",
    timeoutMs: PREP_TIMEOUT_MS,
  });
}

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export async function downloadPreprocessingConfiguration(configId) {
  const response = await fetch(
    `${API_BASE_URL}/api/preprocessing/configurations/${encodeURIComponent(configId)}/export`
  );
  if (!response.ok) {
    throw new Error(`Export failed with status ${response.status}`);
  }
  const blob = await response.blob();
  const disp = response.headers.get("Content-Disposition") || "";
  const match = disp.match(/filename="([^"]+)"/);
  return { blob, filename: match ? match[1] : "preprocessing-config.json" };
}

export function importPreprocessingConfiguration(datasetId, file) {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/preprocessing/configurations/import`,
    {
      method: "POST",
      body: formData,
      timeoutMs: PREP_TIMEOUT_MS,
    }
  );
}
