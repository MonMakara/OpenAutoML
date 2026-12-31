/**
 * Frontend API client for Milestone 12:
 * Experiment Lifecycle, Dataset Versions, Model Registry, Lineage,
 * Historical Comparison, Portability, Tags/Notes & Reproducibility.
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

// --- Dataset Versions ---

export function listDatasetVersions(datasetId, options = {}) {
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/versions`, options);
}

export async function uploadDatasetVersion(
  datasetId,
  { file, description = "", displayName = "", activate = false } = {}
) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("description", description);
  if (displayName) {
    formData.append("display_name", displayName);
  }
  formData.append("activate", String(Boolean(activate)));

  const response = await fetch(
    `${API_BASE_URL}/api/datasets/${encodeURIComponent(datasetId)}/versions`,
    {
      method: "POST",
      body: formData,
    }
  );
  if (!response.ok) {
    let detail = `Upload failed with status ${response.status}`;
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

export function compareDatasetVersions(datasetId, baseVersionId, targetVersionId, options = {}) {
  const qs = buildQuery({
    base_version_id: baseVersionId,
    target_version_id: targetVersionId,
  });
  return apiRequest(`/api/datasets/${encodeURIComponent(datasetId)}/versions/compare${qs}`, options);
}

export function restoreDatasetVersion(datasetId, versionId, options = {}) {
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/versions/${encodeURIComponent(versionId)}/restore`,
    { method: "POST", ...options }
  );
}

export function inspectDatasetVersionDependencies(datasetId, versionId, options = {}) {
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/versions/${encodeURIComponent(versionId)}/dependencies`,
    options
  );
}

export function deleteDatasetVersion(datasetId, versionId, { force = false } = {}, options = {}) {
  const qs = buildQuery({ force });
  return apiRequest(
    `/api/datasets/${encodeURIComponent(datasetId)}/versions/${encodeURIComponent(versionId)}${qs}`,
    { method: "DELETE", ...options }
  );
}

// --- Experiment Lifecycle, Timeline, Versions, Lineage, Comparison, Portability ---

export function searchExperimentsLifecycle(params = {}, options = {}) {
  const qs = buildQuery(params);
  return apiRequest(`/api/experiments/lifecycle/search${qs}`, options);
}

export function getExperimentOverview(experimentId, options = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/overview`, options);
}

export function archiveExperiment(experimentId, reason = "", options = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/archive`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason }),
    ...options,
  });
}

export function restoreExperiment(experimentId, options = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/restore`, {
    method: "POST",
    ...options,
  });
}

export function updateExperimentMetadata(experimentId, payload, options = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/metadata`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function bindExperimentDatasetVersion(experimentId, versionId, options = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/dataset-version`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ version_id: versionId }),
    ...options,
  });
}

export function getExperimentTimeline(experimentId, params = {}, options = {}) {
  const qs = buildQuery(params);
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/timeline${qs}`, options);
}

export function listExperimentConfigVersions(experimentId, options = {}) {
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/versions`, options);
}

export function compareConfigVersions(baseVersionId, targetVersionId, options = {}) {
  const qs = buildQuery({
    base_version_id: baseVersionId,
    target_version_id: targetVersionId,
  });
  return apiRequest(`/api/experiments/versions/compare${qs}`, options);
}

export function getExperimentLineage(experimentId, maxNodes = 120, options = {}) {
  const qs = buildQuery({ max_nodes: maxNodes });
  return apiRequest(`/api/experiments/${encodeURIComponent(experimentId)}/lineage${qs}`, options);
}

export function compareHistoricalEntries(payload, options = {}) {
  return apiRequest("/api/experiments/compare-historical", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function buildExperimentExportUrl(
  experimentId,
  { format = "json_config", runType = "", runId = "" } = {}
) {
  const qs = buildQuery({ format, run_type: runType, run_id: runId });
  return `${API_BASE_URL}/api/experiments/${encodeURIComponent(experimentId)}/export${qs}`;
}

export function importExperimentConfig(payload, options = {}) {
  return apiRequest("/api/experiments/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

// --- Tags, Notes & Dependencies ---

export function inspectEntityDependencies(entityType, entityId, options = {}) {
  return apiRequest(
    `/api/lifecycle/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}/dependencies`,
    options
  );
}

export function listEntityTags(entityType, entityId, options = {}) {
  return apiRequest(
    `/api/lifecycle/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}/tags`,
    options
  );
}

export function addEntityTag(entityType, entityId, tag, options = {}) {
  return apiRequest(
    `/api/lifecycle/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}/tags`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tag }),
      ...options,
    }
  );
}

export function removeEntityTag(entityType, entityId, tag, options = {}) {
  return apiRequest(
    `/api/lifecycle/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}/tags/${encodeURIComponent(tag)}`,
    { method: "DELETE", ...options }
  );
}

export function listEntityNotes(entityType, entityId, options = {}) {
  return apiRequest(
    `/api/lifecycle/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}/notes`,
    options
  );
}

export function createEntityNote(entityType, entityId, payload, options = {}) {
  return apiRequest(
    `/api/lifecycle/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}/notes`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      ...options,
    }
  );
}

export function deleteEntityNote(noteId, options = {}) {
  return apiRequest(`/api/lifecycle/notes/${encodeURIComponent(noteId)}`, {
    method: "DELETE",
    ...options,
  });
}

// --- Model Registry ---

export function listRegisteredModels(params = {}, options = {}) {
  const qs = buildQuery(params);
  return apiRequest(`/api/models/registry${qs}`, options);
}

export function createRegisteredModel(payload, options = {}) {
  return apiRequest("/api/models/registry", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function getRegisteredModel(modelId, options = {}) {
  return apiRequest(`/api/models/registry/${encodeURIComponent(modelId)}`, options);
}

export function updateRegisteredModel(modelId, payload, options = {}) {
  return apiRequest(`/api/models/registry/${encodeURIComponent(modelId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function registerModelVersion(modelId, payload, options = {}) {
  return apiRequest(`/api/models/registry/${encodeURIComponent(modelId)}/versions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function transitionModelVersionLifecycle(versionId, payload, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/lifecycle`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function updateModelVersionNotes(versionId, payload, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/notes`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function verifyModelVersionIntegrity(versionId, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/integrity`, options);
}

export function getModelCard(versionId, options = {}) {
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/card`, options);
}

export function buildModelCardMarkdownUrl(versionId) {
  return `${API_BASE_URL}/api/models/versions/${encodeURIComponent(versionId)}/card?format=markdown`;
}

export function getModelVersionLineage(versionId, maxNodes = 120, options = {}) {
  const qs = buildQuery({ max_nodes: maxNodes });
  return apiRequest(`/api/models/versions/${encodeURIComponent(versionId)}/lineage${qs}`, options);
}

// --- Controlled Experiment Reproductions ---

export function preflightReproduction(payload, options = {}) {
  return apiRequest("/api/reproductions/preflight", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function startReproduction(payload, options = {}) {
  return apiRequest("/api/reproductions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}

export function listReproductions(params = {}, options = {}) {
  const qs = buildQuery(params);
  return apiRequest(`/api/reproductions${qs}`, options);
}

export function getReproduction(reproductionId, autoVerify = true, options = {}) {
  const qs = buildQuery({ auto_verify: autoVerify });
  return apiRequest(`/api/reproductions/${encodeURIComponent(reproductionId)}${qs}`, options);
}

export function verifyReproduction(reproductionId, payload = {}, options = {}) {
  return apiRequest(`/api/reproductions/${encodeURIComponent(reproductionId)}/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    ...options,
  });
}
