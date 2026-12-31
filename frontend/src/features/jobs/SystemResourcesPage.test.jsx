import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import SystemResourcesPage from "./SystemResourcesPage.jsx";

describe("SystemResourcesPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("displays scoped telemetry, handles unavailable values honestly, and applies live settings", async () => {
    const mockResources = {
      timestamp: "2026-12-31T00:00:00Z",
      telemetry_backend: "native_os_procfs",
      system: {
        scope: "entire_system",
        logical_cpu_count: 8,
        cpu_percent: 24.5,
        memory: { total_mb: 16384, available_mb: 8192, used_percent: 50.0 },
        disk: { total_gb: 256, used_gb: 100, free_gb: 156 },
      },
      application_process: { scope: "application_process", pid: 4242, rss_mb: 118.2 },
      worker_processes: [
        {
          worker_id: "worker-abc",
          job_id: "job-1",
          job_type: "training",
          pid: 5151,
          rss_mb: 220.4,
          cpu_time_seconds: 3.2,
          elapsed_seconds: 8.5,
        },
      ],
      gpu: { available: false, reason: "CPU-only mode active." },
      active_job_count: 1,
      queued_job_count: 2,
      resource_limits: {
        hard_enforced_limits: { max_concurrent_jobs: 2, max_cpu_workers: 4, blas_threads_per_worker: 1 },
        soft_advisory_limits: {
          soft_memory_advisory_mb: 4096,
          soft_cpu_advisory_percent: 85,
          enforcement_note: "Soft advisory indicators only.",
        },
      },
      history: [
        { timestamp: "t1", cpu_percent: 10, memory_used_percent: 45 },
        { timestamp: "t2", cpu_percent: 24.5, memory_used_percent: 50 },
      ],
    };
    const mockQueue = {
      scheduler: { max_running_jobs: 2 },
      max_queued_jobs: 100,
      running_count: 1,
      queued_count: 2,
      blocked_count: 0,
    };
    const mockSettings = {
      settings: {
        max_concurrent_jobs: 2,
        max_cpu_workers: 4,
        max_queued_jobs: 100,
        default_job_timeout_seconds: 1800,
        polling_interval_ms: 3000,
      },
      deployment_trust_model: "Trusted local single-user workstation deployment.",
    };

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((url, init) => {
      const s = String(url);
      if (s.includes("/api/system/resources")) {
        return Promise.resolve(new Response(JSON.stringify(mockResources), { status: 200 }));
      }
      if (s.includes("/api/system/queue")) {
        return Promise.resolve(new Response(JSON.stringify(mockQueue), { status: 200 }));
      }
      if (s.includes("/api/system/settings") && init?.method === "PATCH") {
        return Promise.resolve(new Response(JSON.stringify(mockSettings), { status: 200 }));
      }
      if (s.includes("/api/system/settings")) {
        return Promise.resolve(new Response(JSON.stringify(mockSettings), { status: 200 }));
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({ removed_temp_files: 1, removed_expired_attempt_logs: 0, pruned_job_events: 2 }),
          { status: 200 }
        )
      );
    });

    render(<SystemResourcesPage />);

    await waitFor(() => {
      expect(screen.getByText("24.5%")).toBeInTheDocument();
      expect(screen.getByText("worker-abc")).toBeInTheDocument();
      expect(screen.getByText(/CPU-only mode active/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Apply Live Settings" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/api/system/settings"),
        expect.objectContaining({ method: "PATCH" })
      );
    });
  });
});
