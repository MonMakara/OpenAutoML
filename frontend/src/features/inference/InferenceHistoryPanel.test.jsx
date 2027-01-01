import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import InferenceHistoryPanel from "./InferenceHistoryPanel.jsx";

afterEach(cleanup);

describe("InferenceHistoryPanel", () => {
  it("lists prediction & export history with immutable versions, retention labels, downloads, and safe delete", async () => {
    const api = {
      listPredictions: vi.fn().mockResolvedValue({
        total: 1,
        has_more: false,
        items: [
          {
            id: "pred-1",
            registered_model_name: "Churn Classifier",
            model_version_id: "mv-immutable-1",
            model_version_number: 2,
            prediction_mode: "batch",
            status: "completed",
            input_row_count: 10,
            successful_row_count: 10,
            failed_row_count: 0,
            retain_raw_inputs: false,
            result_available: true,
            created_at: "2027-01-01T00:00:00Z",
          },
        ],
      }),
      listModelExports: vi.fn().mockResolvedValue({
        total: 1,
        has_more: false,
        items: [
          {
            id: "exp-1",
            registered_model_name: "Churn Classifier",
            model_version_id: "mv-immutable-1",
            model_version_number: 2,
            export_format: "openautoml_package",
            status: "completed",
            parity_status: "verified",
            package_sha256: "0123456789abcdef",
            download_available: true,
          },
        ],
      }),
      deletePrediction: vi.fn().mockResolvedValue({ deleted: true }),
      deleteModelExport: vi.fn().mockResolvedValue({ deleted: true }),
      buildPredictionDownloadUrl: vi.fn((id) => `/api/predictions/${id}/download?format=csv`),
      buildModelExportDownloadUrl: vi.fn((id) => `/api/model-exports/${id}/download`),
    };

    render(<InferenceHistoryPanel modelVersionId="mv-immutable-1" api={api} />);

    expect(await screen.findByText(/Prediction History \(1\)/i)).toBeTruthy();
    expect(screen.getByText(/Model Export History \(1\)/i)).toBeTruthy();
    expect(screen.getByText(/Metadata only \(privacy default\)/i)).toBeTruthy();
    expect(screen.getByRole("link", { name: "CSV" }).getAttribute("href")).toBe(
      "/api/predictions/pred-1/download?format=csv"
    );
    expect(screen.getByRole("link", { name: "Download" }).getAttribute("href")).toBe(
      "/api/model-exports/exp-1/download"
    );

    const deleteButtons = screen.getAllByRole("button", { name: "Delete" });
    fireEvent.click(deleteButtons[0]);
    await waitFor(() => expect(api.deletePrediction).toHaveBeenCalledWith("pred-1"));
  });
});
