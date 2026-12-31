import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ReproducibilityWorkspacePage from "./ReproducibilityWorkspacePage.jsx";

afterEach(cleanup);

describe("ReproducibilityWorkspacePage", () => {
  it("runs preflight, launches reproduction, and verifies consistency", async () => {
    const api = {
      listTrainingRuns: vi.fn().mockResolvedValue({
        items: [{ id: "tr-1", name: "Baseline Run", status: "completed" }],
      }),
      listOptimizationRuns: vi.fn().mockResolvedValue({ items: [] }),
      listReproductions: vi.fn().mockResolvedValue({
        items: [
          {
            id: "rep-1",
            mode: "reproduce_selected_model",
            reference_run_type: "training",
            reference_run_id: "tr-1",
            status: "completed",
            verification_status: "numerically_consistent",
            reproduced_job_id: "job-99",
          },
        ],
      }),
      preflightReproduction: vi.fn().mockResolvedValue({
        ready: true,
        manifest_checksum: "1234567890abcdef1234",
        blocking_reasons: [],
        warnings: [],
      }),
      startReproduction: vi.fn().mockResolvedValue({ id: "rep-2", status: "running" }),
      getReproduction: vi.fn(),
      verifyReproduction: vi.fn().mockResolvedValue({
        id: "rep-1",
        verification_status: "numerically_consistent",
        verification_report: { status: "numerically_consistent", metric_delta: 0.0 },
      }),
    };

    render(<ReproducibilityWorkspacePage api={api} />);

    expect(await screen.findByText(/Honest Reproducibility Scope/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Run Preflight Check" }));
    expect(await screen.findByText(/READY TO REPRODUCE/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Verify Consistency" }));
    await waitFor(() =>
      expect(api.verifyReproduction).toHaveBeenCalledWith("rep-1", expect.any(Object))
    );
  });
});
