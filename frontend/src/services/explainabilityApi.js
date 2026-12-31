/**
 * Centralized Explainable AI (XAI) API client.
 */

import { apiRequest } from "./api.js";

export function listExplainabilityMethods({ signal } = {}) {
  return apiRequest("/api/explainability/methods", { signal });
}

export function createExplainabilityRun(payload, { signal } = {}) {
  return apiRequest("/api/explainability/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    timeoutMs: 30000,
    signal,
  });
}

export function getExplainabilityRun(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}`, { signal });
}

export function getExplainabilityImportance(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}/importance`, { signal });
}

export function getExplainabilityShap(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}/shap`, { signal });
}

export function getExplainabilityPartialDependence(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}/partial-dependence`, {
    signal,
  });
}

export function getExplainabilityIce(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}/ice`, { signal });
}

export function explainLocalPrediction(payload, { signal } = {}) {
  return apiRequest("/api/explainability/local", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    timeoutMs: 30000,
    signal,
  });
}
