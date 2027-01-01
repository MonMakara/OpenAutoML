import { useEffect, useState } from "react";

import "./inference.css";

function SinglePredictionForm({ schema, submitting, onSubmit }) {
  const [values, setValues] = useState({});
  const [nullFlags, setNullFlags] = useState({});
  const [retainRawInputs, setRetainRawInputs] = useState(false);
  const [localError, setLocalError] = useState("");

  useEffect(() => {
    const initial = {};
    const nulls = {};
    for (const f of schema?.original_input_features || []) {
      initial[f.name] = "";
      nulls[f.name] = false;
    }
    setValues(initial);
    setNullFlags(nulls);
    setLocalError("");
  }, [schema]);

  if (!schema) return null;

  const features = schema.original_input_features || [];

  function handleFillSynthetic() {
    const synth = schema.synthetic_example || {};
    const next = {};
    const nulls = {};
    for (const f of features) {
      const val = synth[f.name];
      next[f.name] = val === undefined || val === null ? "" : String(val);
      nulls[f.name] = false;
    }
    setValues(next);
    setNullFlags(nulls);
    setLocalError("");
  }

  function handleReset() {
    const empty = {};
    const nulls = {};
    for (const f of features) {
      empty[f.name] = "";
      nulls[f.name] = false;
    }
    setValues(empty);
    setNullFlags(nulls);
    setLocalError("");
  }

  function handleSubmit(e) {
    e.preventDefault();
    const payloadFeatures = {};
    for (const f of features) {
      if (nullFlags[f.name]) {
        payloadFeatures[f.name] = null;
        continue;
      }
      const raw = values[f.name];
      if (raw === "" || raw === undefined) {
        if (f.nullable) {
          payloadFeatures[f.name] = null;
          continue;
        }
        setLocalError(`Feature '${f.name}' is required and cannot be blank.`);
        return;
      }
      if (f.data_type === "numerical") {
        const parsed = Number(raw);
        if (!Number.isFinite(parsed)) {
          setLocalError(`Feature '${f.name}' must be a valid finite number.`);
          return;
        }
        payloadFeatures[f.name] = parsed;
      } else if (f.data_type === "boolean") {
        payloadFeatures[f.name] = raw === "true";
      } else {
        payloadFeatures[f.name] = String(raw);
      }
    }
    setLocalError("");
    onSubmit({
      features: payloadFeatures,
      retain_raw_inputs: retainRawInputs,
      extra_columns_policy: "reject_unknown",
    });
  }

  return (
    <form onSubmit={handleSubmit}>
      <div className="lifecycle-form-row" style={{ marginBottom: "0.75rem" }}>
        <p className="muted" style={{ margin: 0, flex: 1 }}>
          Provide original input features ({features.length} required). Forms are never prefilled
          with private training records.
        </p>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={handleFillSynthetic}
        >
          Fill Synthetic Example
        </button>
        <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
          Reset Form
        </button>
      </div>

      {localError && (
        <div className="alert alert-error" role="alert">
          {localError}
        </div>
      )}

      <div className="inference-form-grid">
        {features.map((f) => {
          const isNull = Boolean(nullFlags[f.name]);
          const inputId = `pred-field-${f.name}`;
          return (
            <div key={f.name} className="inference-field">
              <label htmlFor={inputId}>
                {f.name} {!f.nullable && <span aria-label="required">*</span>}
              </label>

              {f.data_type === "boolean" ? (
                <select
                  id={inputId}
                  disabled={isNull}
                  value={values[f.name] ?? ""}
                  onChange={(e) => setValues((prev) => ({ ...prev, [f.name]: e.target.value }))}
                >
                  <option value="">Select boolean...</option>
                  <option value="true">true</option>
                  <option value="false">false</option>
                </select>
              ) : f.data_type === "categorical" && f.allowed_categories?.length > 0 ? (
                <select
                  id={inputId}
                  disabled={isNull}
                  value={values[f.name] ?? ""}
                  onChange={(e) => setValues((prev) => ({ ...prev, [f.name]: e.target.value }))}
                >
                  <option value="">Select category...</option>
                  {f.allowed_categories.map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              ) : f.data_type === "numerical" ? (
                <input
                  id={inputId}
                  type="number"
                  step="any"
                  disabled={isNull}
                  value={values[f.name] ?? ""}
                  onChange={(e) => setValues((prev) => ({ ...prev, [f.name]: e.target.value }))}
                  placeholder="Enter number"
                />
              ) : f.data_type === "datetime" ? (
                <input
                  id={inputId}
                  type="text"
                  disabled={isNull}
                  value={values[f.name] ?? ""}
                  onChange={(e) => setValues((prev) => ({ ...prev, [f.name]: e.target.value }))}
                  placeholder="YYYY-MM-DD"
                />
              ) : (
                <input
                  id={inputId}
                  type="text"
                  disabled={isNull}
                  value={values[f.name] ?? ""}
                  onChange={(e) => setValues((prev) => ({ ...prev, [f.name]: e.target.value }))}
                  placeholder={`Enter ${f.data_type}`}
                />
              )}

              <div className="inference-field-meta">
                Type: <code>{f.data_type}</code>
                {f.observed_min !== null && f.observed_max !== null && (
                  <>
                    {" "}
                    · Observed: [{f.observed_min}, {f.observed_max}]
                  </>
                )}
              </div>

              {f.nullable && (
                <label style={{ fontSize: "0.76rem", fontWeight: 400 }}>
                  <input
                    type="checkbox"
                    checked={isNull}
                    onChange={(e) =>
                      setNullFlags((prev) => ({ ...prev, [f.name]: e.target.checked }))
                    }
                  />{" "}
                  Send as missing (pipeline handles via {f.missing_value_handling})
                </label>
              )}
            </div>
          );
        })}
      </div>

      <div className="lifecycle-form-row">
        <label style={{ display: "flex", alignItems: "center", gap: "0.4rem", flex: 1 }}>
          <input
            type="checkbox"
            checked={retainRawInputs}
            onChange={(e) => setRetainRawInputs(e.target.checked)}
          />
          Opt in to retain raw input values in local prediction history (disabled by default for
          privacy)
        </label>
        <button type="submit" className="btn btn-primary btn-sm" disabled={submitting}>
          {submitting ? "Predicting..." : "Run Prediction"}
        </button>
      </div>
    </form>
  );
}

export default SinglePredictionForm;
