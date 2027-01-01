/**
 * Frontend API client for Milestone 13:
 * Local Prediction, Dynamic Input Schemas, Local Explanations, Batch Prediction,
 * Privacy-Aware History, Integration Examples & Portable Model Exports.
 */

import { apiRequest } from "./api.js";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function buildQuery(params = {}) {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      qs.set(key, String(value));
    }
  });
  const text = qs.toString();
  return text ? `?${text}` : "";
}

// --- Schema, Single Prediction & Explanations ---

export function getModelVersionInputSchema(versionId, { allowArchived = false } = {}, options = {}) {
  const qs = buildQuery({ allow_archived: allowArchived || undefined });
  return apiRequest(
    `/api/models/versions/${encodeURIComponent(versionId)}/input-schema${qs}`,
    options
  );
}

export function predictModelVersion(versionId, payload, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function explainModelVersionPrediction(versionId, payload, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/explain-prediction`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

// --- Batch Prediction ---

export async function inspectBatchPredictionUpload(
  versionId,
  { file, allowArchived = false } = {}
) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("allow_archived", String(Boolean(allowArchived)));

  const response = await fetch(
    `${API_BASE_URL}/api/models/versions/${encodeURIComponent(versionId)}/batch-predict/inspect`,
    { method: "POST", body: formData }
  );
  if (!response.ok) {
    let detail = `Inspection failed with status ${response.status}`;
    try {
      const data = await response.json();
      if (typeof data?.detail === "string") detail = data.detail;
    } catch {
      // ignore non-json
    }
    throw new Error(detail);
  }
  return response.json();
}

export async function submitBatchPrediction(
  versionId,
  {
    file,
    failurePolicy = "partial",
    columnMapping = {},
    extraColumnsPolicy = "ignore_extra",
    includeInputColumns = false,
    retainRawInputs = false,
    background = true,
    allowArchived = false,
  } = {}
) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("failure_policy", failurePolicy);
  formData.append("column_mapping_json", JSON.stringify(columnMapping || {}));
  formData.append("extra_columns_policy", extraColumnsPolicy);
  formData.append("include_input_columns", String(Boolean(includeInputColumns)));
  formData.append("retain_raw_inputs", String(Boolean(retainRawInputs)));
  formData.append("background", String(Boolean(background)));
  formData.append("allow_archived", String(Boolean(allowArchived)));

  const response = await fetch(
    `${API_BASE_URL}/api/models/versions/${encodeURIComponent(versionId)}/batch-predict`,
    { method: "POST", body: formData }
  );
  if (!response.ok) {
    let detail = `Batch prediction submission failed with status ${response.status}`;
    try {
      const data = await response.json();
      if (typeof data?.detail === "string") detail = data.detail;
    } catch {
      // ignore non-json
    }
    throw new Error(detail);
  }
  return response.json();
}

export function listPredictions(params = {}, options = {}) {
  return apiRequest(`/api/predictions${buildQuery(params)}`, options);
}

export function getPredictionStatus(predictionId, options = {}) {
  return apiRequest(`/api/predictions/${encodeURIComponent(predictionId)}/status`, options);
}

export function getPredictionResults(predictionId, params = {}, options = {}) {
  return apiRequest(
    `/api/predictions/${encodeURIComponent(predictionId)}/results${buildQuery(params)}`,
    options
  );
}

export function buildPredictionDownloadUrl(
  predictionId,
  { format = "csv", includeInputColumns = false } = {}
) {
  const qs = buildQuery({ format, include_input_columns: includeInputColumns });
  return `${API_BASE_URL}/api/predictions/${encodeURIComponent(predictionId)}/download${qs}`;
}

export function deletePrediction(predictionId, options = {}) {
  return apiRequest(`/api/predictions/${encodeURIComponent(predictionId)}`, {
    method: "DELETE",
    ...options,
  });
}

// --- Model Exports & Integration Examples ---

export function listModelExportFormats(versionId, { allowArchived = false } = {}, options = {}) {
  const qs = buildQuery({ allow_archived: allowArchived || undefined });
  return apiRequest(
    `/api/models/versions/${encodeURIComponent(versionId)}/export-formats${qs}`,
    options
  );
}

export function getModelIntegrationExamples(
  versionId,
  { allowArchived = false } = {},
  options = {}
) {
  const qs = buildQuery({ allow_archived: allowArchived || undefined });
  return apiRequest(
    `/api/models/versions/${encodeURIComponent(versionId)}/integration-examples${qs}`,
    options
  );
}

export function createModelExport(versionId, payload, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/exports`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function listModelExports(params = {}, options = {}) {
  return apiRequest(`/api/model-exports${buildQuery(params)}`, options);
}

export function getModelExport(exportId, options = {}) {
  return apiRequest(`/api/model-exports/${encodeURIComponent(exportId)}`, options);
}

export function buildModelExportDownloadUrl(exportId) {
  return `${API_BASE_URL}/api/model-exports/${encodeURIComponent(exportId)}/download`;
}

export function deleteModelExport(exportId, options = {}) {
  return apiRequest(`/api/model-exports/${encodeURIComponent(exportId)}`, {
    method: "DELETE",
    ...options,
  });
}
