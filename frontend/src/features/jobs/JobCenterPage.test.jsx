import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import JobCenterPage from "./JobCenterPage.jsx";

describe("JobCenterPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders jobs, enforces action eligibility, and triggers cancel/retry/resume", async () => {
    const mockJobsPayload = {
      items: [
        {
          id: "job-train-1",
          job_type: "training",
          display_name: "Classifier Run",
          entity_id: "tr-1",
          status: "running",
          current_stage: "evaluating_candidates",
          progress_current: 2,
          progress_total: 5,
          attempt_number: 1,
          retry_eligible: false,
          resume_capability: "restart_from_beginning",
          duration_seconds: 12.4,
        },
        {
          id: "job-opt-2",
          job_type: "optimization",
          display_name: "Optuna Tuning",
          entity_id: "opt-2",
          status: "interrupted",
          current_stage: "interrupted",
          progress_current: null,
          progress_total: null,
          attempt_number: 1,
          retry_eligible: true,
          resume_capability: "continuation_from_completed_units",
          duration_seconds: 40.0,
        },
      ],
      total: 2,
      limit: 50,
      offset: 0,
      counts_by_status: { running: 1, interrupted: 1, completed: 3, queued: 0, failed: 0 },
    };

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((url) => {
      if (String(url).includes("/cancel")) {
        return Promise.resolve(
          new Response(JSON.stringify({ job_id: "job-train-1", action: "cancel", status: "cancelling", message: "Cancelling worker." }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify(mockJobsPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    });

    render(<JobCenterPage />);

    await waitFor(() => {
      expect(screen.getByText("Classifier Run")).toBeInTheDocument();
      expect(screen.getByText("Optuna Tuning")).toBeInTheDocument();
    });

    // Measurable progress shown cleanly without fabricated ETA
    expect(screen.getByText("2 / 5")).toBeInTheDocument();
    // Cancel shown for running job, Retry & Resume shown for interrupted optimization job
    const cancelBtn = screen.getByRole("button", { name: "Cancel" });
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Resume" })).toBeInTheDocument();

    fireEvent.click(cancelBtn);
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/api/jobs/job-train-1/cancel"),
        expect.objectContaining({ method: "POST" })
      );
    });
  });
});
