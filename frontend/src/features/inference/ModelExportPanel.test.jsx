import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import ModelExportPanel from "./ModelExportPanel.jsx";

afterEach(cleanup);

describe("ModelExportPanel", () => {
  it("displays format availability including unavailable ONNX, creates export with parity, and switches code examples", async () => {
    const api = {
      listModelExportFormats: vi.fn().mockResolvedValue({
        model_version_id: "mv-1",
        formats: [
          {
            format: "openautoml_package",
            label: "OpenAutoML Portable Model Package (.zip)",
            available: true,
            unavailable_reasons: [],
            dependency_requirements: ["python>=3.11", "scikit-learn"],
            security_warning: "Load exported .joblib files ONLY from trusted OpenAutoML runs.",
          },
          {
            format: "onnx",
            label: "ONNX Model Graph (.onnx)",
            available: false,
            unavailable_reasons: ["Optional ONNX dependencies are not installed: onnx, skl2onnx, onnxruntime."],
            dependency_requirements: ["onnx", "skl2onnx", "onnxruntime"],
          },
        ],
      }),
      getModelIntegrationExamples: vi.fn().mockResolvedValue({
        model_version_id: "mv-1",
        examples: {
          "predict.py": "import joblib\nprint('hello')",
          "curl_examples.sh": "curl -X POST http://127.0.0.1:8000/api/models/versions/mv-1/predict",
        },
      }),
      listModelExports: vi
        .fn()
        .mockResolvedValueOnce({ items: [] })
        .mockResolvedValueOnce({
          items: [
            {
              id: "exp-1",
              export_format: "openautoml_package",
              status: "completed",
              parity_status: "verified",
              parity_summary: { max_abs_diff: 0.0, tested_observations: 3 },
              package_size_bytes: 12345,
              package_sha256: "abcdef1234567890",
              download_available: true,
            },
          ],
        }),
      createModelExport: vi.fn().mockResolvedValue({
        id: "exp-1",
        export_format: "openautoml_package",
        status: "completed",
        parity_status: "verified",
      }),
      buildModelExportDownloadUrl: vi.fn((id) => `/api/model-exports/${id}/download`),
    };

    render(<ModelExportPanel modelVersionId="mv-1" versionLabel="Churn v1" api={api} />);

    expect(await screen.findByText(/OpenAutoML Portable Model Package/i)).toBeTruthy();
    expect(screen.getByText(/Optional ONNX dependencies are not installed/i)).toBeTruthy();

    const onnxBtn = screen.getByRole("button", { name: "Export onnx" });
    expect(onnxBtn.disabled).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Export openautoml_package" }));
    await waitFor(() => expect(screen.getByText("verified")).toBeTruthy());
    expect(screen.getByRole("link", { name: "Download" }).getAttribute("href")).toBe(
      "/api/model-exports/exp-1/download"
    );

    fireEvent.click(screen.getByRole("tab", { name: "curl_examples.sh" }));
    expect(screen.getByText(/curl -X POST/i)).toBeTruthy();
  });
});
