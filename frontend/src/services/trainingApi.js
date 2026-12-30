/**
 * Centralized Supervised Training API client (Milestones 6–7 / AML-060 & AML-070).
 */

import { apiRequest } from "./api.js";

const TRAIN_TIMEOUT_MS = 30000;

export function fetchClassificationModels({ signal } = {}) {
  return apiRequest("/api/ml/classification/models", {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function fetchRegressionModels({ signal } = {}) {
  return apiRequest("/api/ml/regression/models", {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function submitTrainingRun(experimentId, config) {
  return apiRequest("/api/training/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ experiment_id: experimentId, config }),
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function listTrainingRuns({
  experimentId = null,
  datasetId = null,
  problemType = null,
  status = null,
  limit = 20,
  offset = 0,
  signal,
} = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (experimentId) params.set("experiment_id", experimentId);
  if (datasetId) params.set("dataset_id", datasetId);
  if (problemType) params.set("problem_type", problemType);
  if (status) params.set("status", status);
  return apiRequest(`/api/training/runs?${params.toString()}`, {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function fetchTrainingRun(runId, { signal } = {}) {
  return apiRequest(`/api/training/runs/${encodeURIComponent(runId)}`, {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function fetchTrainingRunStatus(runId, { signal } = {}) {
  return apiRequest(`/api/training/runs/${encodeURIComponent(runId)}/status`, {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function fetchTrainingRunResults(runId, { signal } = {}) {
  return apiRequest(`/api/training/runs/${encodeURIComponent(runId)}/results`, {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function cancelTrainingRun(runId) {
  return apiRequest(`/api/training/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function listTrainingCandidates(runId, { signal } = {}) {
  return apiRequest(`/api/training/runs/${encodeURIComponent(runId)}/candidates`, {
    signal,
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}

export function fetchTrainingCandidate(runId, candidateId, { signal } = {}) {
  return apiRequest(
    `/api/training/runs/${encodeURIComponent(runId)}/candidates/${encodeURIComponent(candidateId)}`,
    { signal, timeoutMs: TRAIN_TIMEOUT_MS }
  );
}

export function refitTrainingCandidate(runId, candidateId, includeValidationInRefit = false) {
  return apiRequest(`/api/training/runs/${encodeURIComponent(runId)}/refit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      candidate_id: candidateId,
      include_validation_in_refit: Boolean(includeValidationInRefit),
    }),
    timeoutMs: TRAIN_TIMEOUT_MS,
  });
}
