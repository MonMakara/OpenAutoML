import { useRef, useState } from "react";

import {
  ACCEPTED_EXTENSIONS,
  MAX_UPLOAD_SIZE_MB,
  uploadDatasetFile,
} from "../../services/datasetManagementApi.js";
import { formatFileSize, validateDisplayName, validateSelectedFile } from "./formatters.js";
import "./datasetManagement.css";

function DatasetUploadCard({ onUploadSuccess, uploader = uploadDatasetFile }) {
  const fileInputRef = useRef(null);
  const submittingRef = useRef(false);

  const [selectedFile, setSelectedFile] = useState(null);
  const [displayName, setDisplayName] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [phase, setPhase] = useState("idle"); // idle | uploading | processing | success | error
  const [progress, setProgress] = useState(null); // { loaded, total, percent } | null
  const [errorMessage, setErrorMessage] = useState("");
  const [uploadedDataset, setUploadedDataset] = useState(null);

  const isBusy = phase === "uploading" || phase === "processing";

  function handleFileChosen(file) {
    setUploadedDataset(null);
    setProgress(null);

    const validationError = validateSelectedFile(file);
    if (validationError) {
      setSelectedFile(null);
      setPhase("error");
      setErrorMessage(validationError);
      return;
    }

    setSelectedFile(file);
    setErrorMessage("");
    setPhase("idle");
  }

  function handleInputChange(event) {
    const file = event.target.files?.[0];
    if (file) {
      handleFileChosen(file);
    }
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    if (isBusy) {
      return;
    }
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      handleFileChosen(file);
    }
  }

  function handleDragOver(event) {
    event.preventDefault();
    if (!isBusy) {
      setIsDragging(true);
    }
  }

  function handleDragLeave(event) {
    event.preventDefault();
    setIsDragging(false);
  }

  function handleReset() {
    if (isBusy) {
      return;
    }
    setSelectedFile(null);
    setDisplayName("");
    setProgress(null);
    setErrorMessage("");
    setUploadedDataset(null);
    setPhase("idle");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  async function executeUpload() {
    if (submittingRef.current || isBusy) {
      return;
    }

    const fileError = validateSelectedFile(selectedFile);
    if (fileError) {
      setPhase("error");
      setErrorMessage(fileError);
      return;
    }

    if (displayName.trim()) {
      const nameError = validateDisplayName(displayName);
      if (nameError) {
        setPhase("error");
        setErrorMessage(nameError);
        return;
      }
    }

    submittingRef.current = true;
    setPhase("uploading");
    setProgress(null);
    setErrorMessage("");
    setUploadedDataset(null);

    try {
      const result = await uploader({
        file: selectedFile,
        displayName: displayName.trim() || undefined,
        onProgress: (info) => {
          setProgress(info);
        },
        onProcessing: () => {
          setPhase("processing");
        },
      });
      setUploadedDataset(result);
      setPhase("success");
      onUploadSuccess?.(result);
    } catch (err) {
      if (err?.name === "AbortError") {
        setPhase("idle");
        return;
      }
      setPhase("error");
      setErrorMessage(err?.message || "Upload failed. Please try again.");
    } finally {
      submittingRef.current = false;
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    executeUpload();
  }

  return (
    <section className="card" aria-labelledby="upload-heading">
      <div className="section-heading-row">
        <div>
          <h2 id="upload-heading">Upload Dataset</h2>
          <p className="muted section-help">
            Accepted formats: <strong>{ACCEPTED_EXTENSIONS.join(", ")}</strong> · Maximum file
            size: <strong>{MAX_UPLOAD_SIZE_MB} MB</strong>
          </p>
        </div>
      </div>

      <form onSubmit={handleSubmit} noValidate>
        <div
          className={`dropzone${isDragging ? " dropzone-active" : ""}${isBusy ? " dropzone-disabled" : ""}`}
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          data-testid="dataset-dropzone"
        >
          <input
            ref={fileInputRef}
            id="dataset-file-input"
            type="file"
            accept={ACCEPTED_EXTENSIONS.join(",")}
            onChange={handleInputChange}
            disabled={isBusy}
            className="visually-hidden"
          />
          <p className="dropzone-prompt">Drag and drop a CSV or Excel file here, or</p>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={isBusy}
            onClick={() => fileInputRef.current?.click()}
          >
            Choose File
          </button>
        </div>

        {selectedFile && (
          <div className="selected-file-box" data-testid="selected-file-summary">
            <div>
              <strong>{selectedFile.name}</strong>
              <span className="muted"> ({formatFileSize(selectedFile.size)})</span>
            </div>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={handleReset}
              disabled={isBusy}
            >
              Clear
            </button>
          </div>
        )}

        <div className="form-field">
          <label htmlFor="dataset-display-name">Display name (optional)</label>
          <input
            id="dataset-display-name"
            type="text"
            maxLength={120}
            value={displayName}
            onChange={(event) => setDisplayName(event.target.value)}
            disabled={isBusy}
            placeholder="Defaults to the uploaded file name"
          />
        </div>

        {phase === "uploading" && (
          <div className="upload-status-box" role="status" aria-live="polite">
            {progress !== null ? (
              <>
                <div className="progress-label-row">
                  <span>Uploading file...</span>
                  <span>{progress.percent}%</span>
                </div>
                <progress max={100} value={progress.percent} className="upload-progress" />
              </>
            ) : (
              <span>Uploading file...</span>
            )}
          </div>
        )}

        {phase === "processing" && (
          <div className="upload-status-box" role="status" aria-live="polite">
            Validating dataset structure and extracting metadata...
          </div>
        )}

        {phase === "error" && errorMessage && (
          <div className="alert alert-error" role="alert">
            <span>{errorMessage}</span>
            {selectedFile && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={executeUpload}
              >
                Retry Upload
              </button>
            )}
          </div>
        )}

        {phase === "success" && uploadedDataset && (
          <div className="alert alert-success" role="status" aria-live="polite">
            <div>
              Uploaded <strong>{uploadedDataset.display_name}</strong> (
              {uploadedDataset.row_count} rows × {uploadedDataset.column_count} columns).
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
              Upload Another
            </button>
          </div>
        )}

        <div className="form-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!selectedFile || isBusy}
          >
            {phase === "uploading"
              ? "Uploading..."
              : phase === "processing"
                ? "Processing..."
                : "Upload Dataset"}
          </button>
        </div>
      </form>
    </section>
  );
}

export default DatasetUploadCard;
