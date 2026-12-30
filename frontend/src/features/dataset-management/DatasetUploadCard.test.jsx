import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import DatasetUploadCard from "./DatasetUploadCard.jsx";

describe("DatasetUploadCard", () => {
  it("shows format and max size guidance and validates unsupported/empty files", () => {
    render(<DatasetUploadCard uploader={vi.fn()} />);

    expect(screen.getByText(/\.csv, \.xlsx/i)).toBeInTheDocument();
    expect(screen.getByText(/50 MB/i)).toBeInTheDocument();

    const input = document.getElementById("dataset-file-input");

    const badFile = new File(["hello"], "notes.txt", { type: "text/plain" });
    fireEvent.change(input, { target: { files: [badFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file type/i);

    const emptyFile = new File([], "empty.csv", { type: "text/csv" });
    fireEvent.change(input, { target: { files: [emptyFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/empty/i);
  });

  it("supports drag-and-drop, measurable progress, processing state, duplicate prevention, and success", async () => {
    let resolveUpload;
    const uploader = vi.fn(
      ({ onProgress, onProcessing }) =>
        new Promise((resolve) => {
          resolveUpload = () => {
            onProgress({ loaded: 50, total: 100, percent: 50 });
            onProcessing();
            resolve({
              id: "11111111-1111-4111-8111-111111111111",
              display_name: "Housing",
              row_count: 10,
              column_count: 4,
            });
          };
        })
    );
    const onSuccess = vi.fn();

    render(<DatasetUploadCard uploader={uploader} onUploadSuccess={onSuccess} />);

    const csvFile = new File(["a,b\n1,2\n"], "housing.csv", { type: "text/csv" });
    fireEvent.drop(screen.getByTestId("dataset-dropzone"), {
      dataTransfer: { files: [csvFile] },
    });

    expect(screen.getByTestId("selected-file-summary")).toHaveTextContent("housing.csv");

    fireEvent.change(screen.getByLabelText(/Display name/i), {
      target: { value: "Housing" },
    });

    const submitBtn = screen.getByRole("button", { name: /Upload Dataset/i });
    fireEvent.click(submitBtn);
    // Attempt duplicate click while upload is in flight
    fireEvent.click(submitBtn);
    expect(uploader).toHaveBeenCalledTimes(1);
    expect(submitBtn).toBeDisabled();

    resolveUpload();

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/Housing/i);
    });
    expect(onSuccess).toHaveBeenCalledTimes(1);
  });

  it("shows error state and supports retry after failure", async () => {
    const uploader = vi
      .fn()
      .mockRejectedValueOnce(new Error("Invalid CSV structure"))
      .mockResolvedValueOnce({
        id: "22222222-2222-4222-8222-222222222222",
        display_name: "retry_ok",
        row_count: 3,
        column_count: 2,
      });

    render(<DatasetUploadCard uploader={uploader} />);

    const input = document.getElementById("dataset-file-input");
    const csvFile = new File(["x,y\n1,2\n"], "retry_ok.csv", { type: "text/csv" });
    fireEvent.change(input, { target: { files: [csvFile] } });

    fireEvent.click(screen.getByRole("button", { name: /Upload Dataset/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Invalid CSV structure/i);
    });

    fireEvent.click(screen.getByRole("button", { name: /Retry Upload/i }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(/retry_ok/i);
    });
    expect(uploader).toHaveBeenCalledTimes(2);
  });
});
