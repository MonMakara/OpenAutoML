import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import BatchPredictionPanel from "./BatchPredictionPanel.jsx";

afterEach(cleanup);

describe("BatchPredictionPanel", () => {
  it("inspects CSV columns, maps missing feature, submits batch job, refreshes status, and previews results", async () => {
    const api = {
      inspectBatchPredictionUpload: vi.fn().mockResolvedValue({
        filename: "students.csv",
        row_count: 2,
        column_count: 2,
        detected_columns: ["study_hrs", "tier"],
        required_features: ["hours", "tier"],
        missing_features: ["hours"],
        extra_columns: ["study_hrs"],
        target_column_present: false,
        ready_without_mapping: false,
      }),
      submitBatchPrediction: vi.fn().mockResolvedValue({
        id: "pred-batch-1",
        status: "queued",
        background_job_id: "job-99",
        input_row_count: 2,
        valid_row_count: 0,
        successful_row_count: 0,
        failed_row_count: 0,
        result_available: false,
      }),
      getPredictionStatus: vi.fn().mockResolvedValue({
        id: "pred-batch-1",
        status: "completed",
        background_job_id: "job-99",
        input_row_count: 2,
        valid_row_count: 2,
        successful_row_count: 2,
        failed_row_count: 0,
        result_available: true,
      }),
      getPredictionResults: vi.fn().mockResolvedValue({
        prediction_id: "pred-batch-1",
        total_rows: 2,
        successful_rows: 2,
        failed_rows: 0,
        limit: 25,
        offset: 0,
        has_more: false,
        rows: [
          {
            row_index: 0,
            status: "succeeded",
            prediction: "Pass",
            probabilities: { Fail: 0.1, Pass: 0.9 },
            warnings: [],
            errors: [],
          },
          {
            row_index: 1,
            status: "succeeded",
            prediction: "Fail",
            probabilities: { Fail: 0.85, Pass: 0.15 },
            warnings: [],
            errors: [],
          },
        ],
      }),
      buildPredictionDownloadUrl: vi.fn(
        (id, { format }) => `/api/predictions/${id}/download?format=${format}`
      ),
    };

    render(<BatchPredictionPanel modelVersionId="mv-1" api={api} />);

    const fileInput = screen.getByLabelText(/CSV or XLSX Input File/i);
    const file = new File(["study_hrs,tier\n10,pro\n2,basic\n"], "students.csv", {
      type: "text/csv",
    });
    fireEvent.change(fileInput, { target: { files: [file] } });

    fireEvent.click(screen.getByRole("button", { name: "Inspect Columns" }));
    expect(await screen.findByText(/Explicit Column Mapping/i)).toBeTruthy();

    const mappingSelect = screen.getByLabelText(/Model feature:/i);
    fireEvent.change(mappingSelect, { target: { value: "study_hrs" } });

    fireEvent.click(screen.getByRole("button", { name: "Start Batch Prediction" }));
    expect(await screen.findByText(/View in Job Center \(job-99\)/i)).toBeTruthy();
    expect(api.submitBatchPrediction).toHaveBeenCalledWith(
      "mv-1",
      expect.objectContaining({
        columnMapping: { study_hrs: "hours" },
        failurePolicy: "partial",
        background: true,
      })
    );

    fireEvent.click(screen.getByRole("button", { name: "Refresh Status" }));
    await waitFor(() =>
      expect(screen.getByText(/Paginated Results Preview \(2 total rows\)/i)).toBeTruthy()
    );
    expect(screen.getByRole("link", { name: "Download CSV" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Download XLSX" })).toBeTruthy();
  });
});
