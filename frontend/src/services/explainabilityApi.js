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

export function listExplainabilityRuns(params = {}, { signal } = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return apiRequest(`/api/explainability/runs${suffix}`, { signal });
}

export function getExplainabilityRun(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}`, { signal });
}

export function getExplainabilityRunStatus(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}/status`, { signal });
}

export function cancelExplainabilityRun(runId, { signal } = {}) {
  return apiRequest(`/api/explainability/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
    signal,
  });
}

export function getExplainabilityReportUrl(runId, format = "json") {
  const base = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
  return `${base}/api/explainability/runs/${encodeURIComponent(runId)}/export?format=${encodeURIComponent(format)}`;
}

export function getCombinedReportUrl(runId, format = "json") {
  const base = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
  return `${base}/api/explainability/runs/${encodeURIComponent(runId)}/combined-report?format=${encodeURIComponent(format)}`;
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
