/**
 * Centralized ML Experiment Configuration, Splitting & Catalog API client (AML-050).
 */

import { apiRequest } from "./api.js";

const EXP_TIMEOUT_MS = 30000;

export function fetchProblemTypes({ signal } = {}) {
  return apiRequest("/api/ml/problem-types", { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function fetchMetricsCatalog(problemType = null, { signal } = {}) {
  const qs = problemType ? `?problem_type=${encodeURIComponent(problemType)}` : "";
  return apiRequest(`/api/ml/metrics${qs}`, { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function fetchSplittingStrategies({ signal } = {}) {
  return apiRequest("/api/ml/splitting-strategies", { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function fetchCvStrategies({ signal } = {}) {
  return apiRequest("/api/ml/cross-validation-strategies", { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function fetchImbalanceStrategies({ signal } = {}) {
  return apiRequest("/api/ml/imbalance-strategies", { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function fetchResourceProfiles({ signal } = {}) {
  return apiRequest("/api/ml/resource-profiles", { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function fetchProblemRecommendation(datasetId, targetColumn, { signal } = {}) {
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/ml/problem-recommendation`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column: targetColumn }),
      signal,
      timeoutMs: EXP_TIMEOUT_MS,
    }
  );
}

export function listExperiments({ datasetId = null, limit = 20, offset = 0, signal } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (datasetId) params.set("dataset_id", datasetId);
  return apiRequest(`/api/experiments?${params.toString()}`, { signal, timeoutMs: EXP_TIMEOUT_MS });
}

export function createExperiment(datasetId, config) {
  return apiRequest("/api/experiments", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_id: datasetId, config }),
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function fetchExperiment(experimentId, { signal } = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}`, {
    signal,
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function updateExperiment(experimentId, payload) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function duplicateExperiment(experimentId, name = null) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/duplicate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(name ? { name } : {}),
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function deleteExperiment(experimentId) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}`, {
    method: "DELETE",
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function validateExperiment(experimentId) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/validate`, {
    method: "POST",
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function generateExperimentSplit(experimentId) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/split`, {
    method: "POST",
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function fetchExperimentSplit(experimentId, { signal } = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/split`, {
    signal,
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function createExperimentSnapshot(experimentId) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/snapshot`, {
    method: "POST",
    timeoutMs: EXP_TIMEOUT_MS,
  });
}

export function listExperimentSnapshots(experimentId, { signal } = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/snapshots`, {
    signal,
    timeoutMs: EXP_TIMEOUT_MS,
  });
}
