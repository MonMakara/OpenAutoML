/**
 * Centralized Hyperparameter Optimization API client (Milestone 8 / AML-080).
 */

import { apiRequest } from "./api.js";

const OPT_TIMEOUT_MS = 30000;
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function fetchOptimizationMethods({ signal } = {}) {
  return apiRequest("/api/ml/optimization/methods", {
    signal,
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function fetchModelSearchSpace(modelId, { signal } = {}) {
  return apiRequest(`/api/ml/models/${encodeURIComponent(modelId)}/search-space`, {
    signal,
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function submitOptimizationRun(experimentId, config) {
  return apiRequest("/api/optimization/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ experiment_id: experimentId, config }),
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function listOptimizationRuns({
  experimentId = null,
  datasetId = null,
  problemType = null,
  status = null,
  method = null,
  limit = 20,
  offset = 0,
  signal,
} = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (experimentId) params.set("experiment_id", experimentId);
  if (datasetId) params.set("dataset_id", datasetId);
  if (problemType) params.set("problem_type", problemType);
  if (status) params.set("status", status);
  if (method) params.set("method", method);
  return apiRequest(`/api/optimization/runs?${params.toString()}`, {
    signal,
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function fetchOptimizationRun(runId, { signal } = {}) {
  return apiRequest(`/api/optimization/runs/${encodeURIComponent(runId)}`, {
    signal,
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function fetchOptimizationStatus(runId, { signal } = {}) {
  return apiRequest(`/api/optimization/runs/${encodeURIComponent(runId)}/status`, {
    signal,
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function listOptimizationTrials(
  runId,
  { modelId = null, status = null, limit = 50, offset = 0, signal } = {}
) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (modelId) params.set("model_id", modelId);
  if (status) params.set("status", status);
  return apiRequest(
    `/api/optimization/runs/${encodeURIComponent(runId)}/trials?${params.toString()}`,
    {
      signal,
      timeoutMs: OPT_TIMEOUT_MS,
    }
  );
}

export function fetchOptimizationTrial(runId, trialId, { signal } = {}) {
  return apiRequest(
    `/api/optimization/runs/${encodeURIComponent(runId)}/trials/${encodeURIComponent(trialId)}`,
    {
      signal,
      timeoutMs: OPT_TIMEOUT_MS,
    }
  );
}

export function fetchOptimizationResults(runId, { signal } = {}) {
  return apiRequest(`/api/optimization/runs/${encodeURIComponent(runId)}/results`, {
    signal,
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function cancelOptimizationRun(runId) {
  return apiRequest(`/api/optimization/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function resumeOptimizationRun(runId) {
  return apiRequest(`/api/optimization/runs/${encodeURIComponent(runId)}/resume`, {
    method: "POST",
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function refitOptimizationTrial(runId, trialId, includeValidationInRefit = false) {
  return apiRequest(`/api/optimization/runs/${encodeURIComponent(runId)}/refit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      trial_id: trialId,
      include_validation_in_refit: Boolean(includeValidationInRefit),
    }),
    timeoutMs: OPT_TIMEOUT_MS,
  });
}

export function buildOptimizationExportUrl(runId, format = "json") {
  const params = new URLSearchParams({ format });
  return `${API_BASE_URL}/api/optimization/runs/${encodeURIComponent(runId)}/export?${params.toString()}`;
}

export function validateOptimizationImport(problemType, config) {
  return apiRequest("/api/optimization/configs/validate-import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ problem_type: problemType, config }),
    timeoutMs: OPT_TIMEOUT_MS,
  });
}
