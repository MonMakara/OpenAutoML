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
