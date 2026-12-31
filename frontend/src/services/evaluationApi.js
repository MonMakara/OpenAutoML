/**
 * Centralized Model Evaluation & Comparison API client (Milestone 9 / AML-090).
 */

import { apiRequest } from "./api.js";

const EVAL_TIMEOUT_MS = 30000;
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function submitModelEvaluation(payload) {
  return apiRequest("/api/evaluations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function listModelEvaluations({
  experimentId = null,
  datasetId = null,
  problemType = null,
  evaluationSource = null,
  status = null,
  limit = 20,
  offset = 0,
  signal,
} = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (experimentId) params.set("experiment_id", experimentId);
  if (datasetId) params.set("dataset_id", datasetId);
  if (problemType) params.set("problem_type", problemType);
  if (evaluationSource) params.set("evaluation_source", evaluationSource);
  if (status) params.set("status", status);
  return apiRequest(`/api/evaluations?${params.toString()}`, {
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function fetchHeldOutTestUsage(datasetId, splitId, { signal } = {}) {
  const params = new URLSearchParams({ dataset_id: datasetId, split_id: splitId });
  return apiRequest(`/api/evaluations/test-usage?${params.toString()}`, {
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function compareModelsAcrossRuns(payload, { signal } = {}) {
  return apiRequest("/api/evaluations/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function fetchModelEvaluation(evaluationId, { signal } = {}) {
  return apiRequest(`/api/evaluations/${encodeURIComponent(evaluationId)}`, {
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function fetchEvaluationStatus(evaluationId, { signal } = {}) {
  return apiRequest(`/api/evaluations/${encodeURIComponent(evaluationId)}/status`, {
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function fetchEvaluationMetrics(evaluationId, { signal } = {}) {
  return apiRequest(`/api/evaluations/${encodeURIComponent(evaluationId)}/metrics`, {
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function fetchEvaluationDiagnostics(evaluationId, { signal } = {}) {
  return apiRequest(`/api/evaluations/${encodeURIComponent(evaluationId)}/diagnostics`, {
    signal,
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function cancelModelEvaluation(evaluationId) {
  return apiRequest(`/api/evaluations/${encodeURIComponent(evaluationId)}/cancel`, {
    method: "POST",
    timeoutMs: EVAL_TIMEOUT_MS,
  });
}

export function buildEvaluationReportUrl(evaluationId, format = "json") {
  const params = new URLSearchParams({ format });
  return `${API_BASE_URL}/api/evaluations/${encodeURIComponent(evaluationId)}/report?${params.toString()}`;
}
