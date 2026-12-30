/**
 * Dataset preview and exploratory analysis API client (owned by AML-022).
 */

import { apiRequest } from "./api.js";

export function fetchDatasetPreview(datasetId, { page = 1, pageSize = 10, signal } = {}) {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/preview?${params.toString()}`, {
    signal,
  });
}

export function fetchDatasetAnalysis(datasetId, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/analysis`, {
    signal,
    timeoutMs: 30000,
  });
}
