/**
 * Centralized Exploratory Data Analysis (EDA) API client (Milestone 3 / AML-030).
 */

import { apiRequest } from "./api.js";

const EDA_TIMEOUT_MS = 30000;

function postEda(datasetId, endpoint, body = {}, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/eda/${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
    timeoutMs: EDA_TIMEOUT_MS,
  });
}

export function fetchEdaOverview(datasetId, { signal } = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/eda/overview`, {
    signal,
    timeoutMs: EDA_TIMEOUT_MS,
  });
}

export function fetchEdaUnivariate(datasetId, payload, options = {}) {
  return postEda(datasetId, "univariate", payload, options);
}

export function fetchEdaBivariate(datasetId, payload, options = {}) {
  return postEda(datasetId, "bivariate", payload, options);
}

export function fetchEdaCorrelation(datasetId, payload = {}, options = {}) {
  return postEda(datasetId, "correlation", payload, options);
}

export function fetchEdaMissingValues(datasetId, payload = {}, options = {}) {
  return postEda(datasetId, "missing-values", payload, options);
}

export function fetchEdaOutliers(datasetId, payload = {}, options = {}) {
  return postEda(datasetId, "outliers", payload, options);
}

export function fetchEdaTarget(datasetId, payload, options = {}) {
  return postEda(datasetId, "target", payload, options);
}

export function fetchEdaInsights(datasetId, payload = {}, options = {}) {
  return postEda(datasetId, "insights", payload, options);
}

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export async function downloadEdaReport(datasetId, format = "json", extraParams = {}) {
  const response = await fetch(
    `${API_BASE_URL}/api/datasets/${encodeURIComponent(datasetId)}/eda/export`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format, ...extraParams }),
    }
  );
  if (!response.ok) {
    let detail = `Export failed with status ${response.status}`;
    try {
      const err = await response.json();
      if (typeof err?.detail === "string") detail = err.detail;
    } catch {
      // ignore non-JSON errors
    }
    throw new Error(detail);
  }
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") || "";
  const match = disposition.match(/filename="([^"]+)"/);
  const filename = match ? match[1] : `eda-report.${format}`;
  return { blob, filename };
}
