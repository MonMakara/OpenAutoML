/**
 * Accessible vertical step-based visual representation of the preprocessing pipeline.
 * Displays valid dependency order, step diagnostics, parameters, and safe reorder controls.
 */

function VisualPipelinePanel({
  config,
  validationResult = null,
  stageOrder = {},
  onToggleStep,
  onRemoveStep,
  onMoveStep,
}) {
  const steps = config?.steps || [];
  const errorsByStep = new Map();
  for (const err of validationResult?.errors || []) {
    if (err.step_id) {
      const list = errorsByStep.get(err.step_id) || [];
      list.push(err.message);
      errorsByStep.set(err.step_id, list);
    }
  }
  const warningsByStep = new Map();
  for (const warn of validationResult?.warnings || []) {
    if (warn.step_id) {
      const list = warningsByStep.get(warn.step_id) || [];
      list.push(warn.message);
      warningsByStep.set(warn.step_id, list);
    }
  }

  return (
    <section className="card" aria-label="Visual preprocessing pipeline">
      <h2>Visual Preprocessing Pipeline</h2>
      <p className="muted">
        Steps run in strict dependency order: column management → duplicate/missing/outlier
        preparation → feature engineering → transformations → encoding → scaling.
      </p>

      <div className="prep-pipeline-flow" role="list">
        <div className="prep-pipeline-node anchor" role="listitem">
          Original Dataset (Immutable on Disk)
          {config?.target_column && (
            <div className="muted">Protected Target: {config.target_column}</div>
          )}
        </div>

        {steps.length === 0 && (
          <>
            <div className="prep-pipeline-arrow" aria-hidden="true">
              ↓
            </div>
            <div className="prep-pipeline-node disabled" role="listitem">
              No transformation steps configured yet. Accept recommendations or add steps in
              Manual mode.
            </div>
          </>
        )}

        {steps.map((step, idx) => {
          const stepErrors = errorsByStep.get(step.id) || [];
          const stepWarnings = warningsByStep.get(step.id) || [];
          const prevSameStage =
            idx > 0 &&
            (stageOrder[steps[idx - 1].category] ?? 0) === (stageOrder[step.category] ?? 0);
          const nextSameStage =
            idx < steps.length - 1 &&
            (stageOrder[steps[idx + 1].category] ?? 0) === (stageOrder[step.category] ?? 0);

          const statusClass = !step.enabled
            ? "disabled"
            : stepErrors.length > 0
            ? "invalid"
            : "";

          return (
            <div key={step.id} role="listitem">
              <div className="prep-pipeline-arrow" aria-hidden="true">
                ↓
              </div>
              <article className={`prep-pipeline-node ${statusClass}`}>
                <div className="prep-step-head">
                  <div>
                    <strong>
                      {idx + 1}. {step.name || step.operation}
                    </strong>{" "}
                    <span className="format-pill">{step.category.replaceAll("_", " ")}</span>{" "}
                    {!step.enabled && <span className="eda-badge eda-badge-warning">Disabled</span>}
                    {step.enabled && stepErrors.length > 0 && (
                      <span className="eda-badge prep-badge-destructive">Error</span>
                    )}
                    {step.enabled && validationResult && stepErrors.length === 0 && (
                      <span className="eda-badge prep-badge-safe">Valid</span>
                    )}
                  </div>

                  <div className="prep-step-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onMoveStep?.(step.id, -1)}
                      disabled={!prevSameStage}
                      title={
                        prevSameStage
                          ? "Move up within stage"
                          : "Cannot move above an earlier dependency stage"
                      }
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onMoveStep?.(step.id, 1)}
                      disabled={!nextSameStage}
                      title={
                        nextSameStage
                          ? "Move down within stage"
                          : "Cannot move below a later dependency stage"
                      }
                    >
                      ↓
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onToggleStep?.(step.id)}
                    >
                      {step.enabled ? "Disable" : "Enable"}
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      onClick={() => onRemoveStep?.(step.id)}
                    >
                      Remove
                    </button>
                  </div>
                </div>

                <p className="muted">
                  <strong>Operation:</strong> <code>{step.operation}</code> ·{" "}
                  <strong>Columns:</strong>{" "}
                  {step.columns?.length ? step.columns.join(", ") : "Dataset-wide / parameter-defined"}
                </p>

                {step.params && Object.keys(step.params).length > 0 && (
                  <p className="muted">
                    <strong>Parameters:</strong> <code>{JSON.stringify(step.params)}</code>
                  </p>
                )}

                {stepErrors.map((msg, i) => (
                  <div key={i} className="eda-warning-box high" role="alert">
                    {msg}
                  </div>
                ))}

                {stepWarnings.map((msg, i) => (
                  <div key={i} className="eda-warning-box" role="note">
                    {msg}
                  </div>
                ))}
              </article>
            </div>
          );
        })}

        <div className="prep-pipeline-arrow" aria-hidden="true">
          ↓
        </div>
        <div className="prep-pipeline-node anchor" role="listitem">
          Preprocessed Feature Preview (Isolated — Training Fits Fresh Pipelines on Train Splits Only)
        </div>
      </div>
    </section>
  );
}

export default VisualPipelinePanel;
