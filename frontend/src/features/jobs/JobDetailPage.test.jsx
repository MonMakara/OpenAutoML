import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import JobDetailPage from "./JobDetailPage.jsx";

describe("JobDetailPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders job metadata, attempts, structured events, and redacted worker logs", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((url) => {
      const s = String(url);
      if (s.endsWith("/status")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              id: "job-det-1",
              status: "completed",
              liveness: { state: "not_running", worker_pid: 4321 },
            }),
            { status: 200 }
          )
        );
      }
      if (s.includes("/events")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              job_id: "job-det-1",
              total: 1,
              items: [
                {
                  id: 1,
                  event_type: "worker_started",
                  severity: "info",
                  message: "Worker started cleanly.",
                  created_at: "2026-12-31T00:00:00Z",
                },
              ],
            }),
            { status: 200 }
          )
        );
      }
      if (s.includes("/logs")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              job_id: "job-det-1",
              attempt_number: 1,
              source: "stored_attempt_log",
              truncated: false,
              content: "Training completed safely under <storage>.",
            }),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            job: {
              id: "job-det-1",
              job_type: "training",
              display_name: "Random Forest Run",
              entity_id: "tr-99",
              status: "completed",
              current_stage: "completed",
              progress_current: 3,
              progress_total: 3,
              attempt_number: 1,
              resume_capability: "restart_from_beginning",
              created_at: "2026-12-31T00:00:00Z",
            },
            attempts: [
              {
                id: "att-1",
                attempt_number: 1,
                status: "completed",
                worker_id: "worker-1",
                worker_pid: 4321,
                exit_code: 0,
                duration_seconds: 2.35,
              },
            ],
            dependencies: { upstream: [], downstream: [], satisfied: true },
            retry_eligibility: { eligible: false, reason: "Completed jobs cannot be retried." },
            resume_eligibility: {
              eligible: false,
              capability: "restart_from_beginning",
              disclosure: "Training restarts cleanly from locked split manifest.",
            },
          }),
          { status: 200 }
        )
      );
    });

    render(<JobDetailPage jobId="job-det-1" />);

    await waitFor(() => {
      expect(screen.getByText("Random Forest Run")).toBeInTheDocument();
      expect(screen.getByText("3 / 3 completed units")).toBeInTheDocument();
      expect(screen.getByText("Worker started cleanly.")).toBeInTheDocument();
      expect(screen.getByText(/Training completed safely under <storage>/i)).toBeInTheDocument();
    });
  });
});
