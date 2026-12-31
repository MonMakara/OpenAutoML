/**
 * Centralized API client for Milestone 11 Unified Job Management & System Telemetry.
 */

import { apiRequest } from "./api.js";

function buildQuery(params = {}) {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      qs.set(key, String(value));
    }
  });
  const str = qs.toString();
  return str ? `?${str}` : "";
}

export function fetchJobs(filters = {}, options = {}) {
  return apiRequest(`/api/jobs${buildQuery(filters)}`, options);
}

export function fetchJobDetail(jobId, options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}`, options);
}

export function fetchJobStatus(jobId, options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/status`, options);
}

export function fetchJobEvents(jobId, params = {}, options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/events${buildQuery(params)}`, options);
}

export function fetchJobLogs(jobId, params = {}, options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/logs${buildQuery(params)}`, options);
}

export function fetchJobAttempts(jobId, options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/attempts`, options);
}

export function cancelJob(jobId, reason = "", options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(reason ? { reason } : {}),
    ...options,
  });
}

export function retryJob(jobId, reason = "", options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(reason ? { reason } : {}),
    ...options,
  });
}

export function resumeJob(jobId, reason = "", options = {}) {
  return apiRequest(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(reason ? { reason } : {}),
    ...options,
  });
}

export function fetchSystemResources(options = {}) {
  return apiRequest("/api/system/resources", options);
}

export function fetchSystemWorkers(options = {}) {
  return apiRequest("/api/system/workers", options);
}

export function fetchSystemQueue(options = {}) {
  return apiRequest("/api/system/queue", options);
}

export function fetchSystemSettings(options = {}) {
  return apiRequest("/api/system/settings", options);
}

export function updateSystemSettings(patch, options = {}) {
  return apiRequest("/api/system/settings", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
    ...options,
  });
}

export function runStorageMaintenance(options = {}) {
  return apiRequest("/api/system/maintenance/cleanup", {
    method: "POST",
    ...options,
  });
}
