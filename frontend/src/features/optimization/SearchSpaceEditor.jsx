import { useEffect, useState } from "react";

import { fetchModelSearchSpace } from "../../services/optimizationApi.js";
import { countValidGridCombinations } from "./optimizationUtils.js";

const DEFAULT_SPACE_API = {
  fetchModelSearchSpace,
};

function normalizeChoiceValue(raw) {
  if (raw === null) return "__null__";
  if (typeof raw === "boolean") return raw ? "__bool_true__" : "__bool_false__";
  return String(raw);
}

function formatDisplayValue(val) {
  if (val === null || val === undefined) return "None";
  if (typeof val === "boolean") return val ? "True" : "False";
  return String(val);
}

function parseGridValuesString(rawText, paramSpec) {
  const tokens = rawText
    .split(",")
    .map((t) => t.trim())
    .filter((t) => t.length > 0);
  const parsed = [];
  for (const tok of tokens) {
    if (tok.toLowerCase() === "none" && paramSpec.nullable) {
      parsed.push(null);
      continue;
    }
    if (paramSpec.param_type === "int" || paramSpec.param_type === "int_or_none") {
      const n = Number.parseInt(tok, 10);
      if (!Number.isNaN(n)) parsed.push(n);
    } else if (paramSpec.param_type === "float") {
      const n = Number.parseFloat(tok);
      if (Number.isFinite(n)) parsed.push(n);
    } else {
      parsed.push(tok);
    }
  }
  return parsed;
}

function SearchSpaceEditor({
  selectedModelIds = [],
  method = "random_search",
  maxTrials = 20,
  maxTrialsPerModel = 12,
  maxGridCombinations = 120,
  searchSpacesByModel = {},
  onChangeSearchSpaces,
  api = DEFAULT_SPACE_API,
}) {
  const [schemasByModel, setSchemasByModel] = useState({});
  const [loadingModels, setLoadingModels] = useState({});
  const [loadErrors, setLoadErrors] = useState({});

  const fetchSpaceFn = api.fetchModelSearchSpace;

  useEffect(() => {
    const missing = selectedModelIds.filter((mid) => !schemasByModel[mid]);
    if (missing.length === 0 || !fetchSpaceFn) return;

    const controller = new AbortController();
    missing.forEach(async (mid) => {
      setLoadingModels((prev) => ({ ...prev, [mid]: true }));
      setLoadErrors((prev) => ({ ...prev, [mid]: "" }));
      try {
        const schema = await fetchSpaceFn(mid, { signal: controller.signal });
        if (!controller.signal.aborted) {
          setSchemasByModel((prev) => ({ ...prev, [mid]: schema }));
        }
      } catch (err) {
        if (err.name === "AbortError") return;
        setLoadErrors((prev) => ({
          ...prev,
          [mid]: err.message || `Failed to load search space for ${mid}.`,
        }));
      } finally {
        if (!controller.signal.aborted) {
          setLoadingModels((prev) => ({ ...prev, [mid]: false }));
        }
      }
    });
    return () => controller.abort();
  }, [fetchSpaceFn, schemasByModel, selectedModelIds]);

  const updateParamOverride = (modelId, paramName, patch) => {
    if (!onChangeSearchSpaces) return;
    const prevModel = searchSpacesByModel[modelId] || {};
    const prevParam = prevModel[paramName] || {};
    onChangeSearchSpaces({
      ...searchSpacesByModel,
      [modelId]: {
        ...prevModel,
        [paramName]: { ...prevParam, ...patch },
      },
    });
  };

  const resetModelSpace = (modelId) => {
    if (!onChangeSearchSpaces) return;
    const next = { ...searchSpacesByModel };
    delete next[modelId];
    onChangeSearchSpaces(next);
  };

  const isGrid = method === "grid_search";
  const perModelGridCounts = {};
  let totalGridCombos = 0;
  selectedModelIds.forEach((mid) => {
    const schema = schemasByModel[mid];
    if (schema) {
      const count = countValidGridCombinations(schema, searchSpacesByModel[mid]);
      perModelGridCounts[mid] = count;
      totalGridCombos += count;
    }
  });

  const gridExceedsLimit = isGrid && totalGridCombos > Number(maxGridCombinations || 0);

  return (
    <div className="stack">
      {isGrid ? (
        <div className={gridExceedsLimit ? "eda-warning-box" : "eda-note-box"}>
          <strong>Grid Search Valid Combinations:</strong>{" "}
          <strong>{totalGridCombos}</strong> combination(s) across {selectedModelIds.length}{" "}
          selected model(s) (limit: {maxGridCombinations}).
          {gridExceedsLimit && (
            <span>
              {" "}
              Exceeds configured max grid combinations — narrow grid values or switch to Random
              Search.
            </span>
          )}
        </div>
      ) : (
        <div className="eda-note-box">
          <strong>Configured Trial Budget ({method.replaceAll("_", " ")}):</strong> Up to{" "}
          <strong>{maxTrials}</strong> total trials (up to <strong>{maxTrialsPerModel}</strong>{" "}
          per model). Continuous search spaces have uncountably many points, so execution is
          governed strictly by your trial and time budgets.
        </div>
      )}

      {selectedModelIds.map((mid) => {
        const schema = schemasByModel[mid];
        const isLoading = loadingModels[mid];
        const errMsg = loadErrors[mid];
        const modelOverrides = searchSpacesByModel[mid] || {};

        return (
          <div key={mid} className="opt-space-panel">
            <div className="opt-param-header">
              <div>
                <strong>{schema?.display_name || mid}</strong>
                {isGrid && schema && (
                  <span className="format-pill" style={{ marginLeft: "0.5rem" }}>
                    {perModelGridCounts[mid]} grid combo(s)
                  </span>
                )}
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => resetModelSpace(mid)}
              >
                Reset to Recommended
              </button>
            </div>

            {isLoading && <p className="muted">Loading search space schema…</p>}
            {errMsg && (
              <p className="error-text" role="alert">
                {errMsg}
              </p>
            )}

            {schema?.conditional_notes?.length > 0 && (
              <ul className="muted" style={{ margin: 0, paddingLeft: "1.2rem", fontSize: "0.82rem" }}>
                {schema.conditional_notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            )}

            {schema &&
              (schema.params || []).map((param) => {
                const ov = modelOverrides[param.name] || {};
                const enabled =
                  ov.enabled !== undefined ? Boolean(ov.enabled) : Boolean(param.enabled_by_default);
                const distribution = ov.distribution || param.distribution;
                const isChoiceParam =
                  param.param_type === "choice" ||
                  param.param_type === "bool" ||
                  (Array.isArray(param.choices) && param.choices.length > 0);
                const activeChoices = Array.isArray(ov.choices)
                  ? ov.choices
                  : Array.isArray(ov.grid_values) && isGrid && isChoiceParam
                    ? ov.grid_values
                    : isGrid && Array.isArray(param.grid_values) && param.grid_values.length > 0
                      ? param.grid_values
                      : param.choices || [];
                const activeGridValues =
                  Array.isArray(ov.grid_values) && ov.grid_values.length > 0
                    ? ov.grid_values
                    : param.grid_values || [];

                const toggleChoice = (choiceVal) => {
                  const key = normalizeChoiceValue(choiceVal);
                  const exists = activeChoices.some((c) => normalizeChoiceValue(c) === key);
                  const next = exists
                    ? activeChoices.filter((c) => normalizeChoiceValue(c) !== key)
                    : [...activeChoices, choiceVal];
                  if (next.length === 0) return; // keep at least 1 choice selected
                  updateParamOverride(mid, param.name, {
                    choices: next,
                    grid_values: next,
                  });
                };

                return (
                  <div
                    key={param.name}
                    className={`opt-param-row ${enabled ? "" : "disabled"}`}
                  >
                    <div className="opt-param-header">
                      <label style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                        <input
                          type="checkbox"
                          checked={enabled}
                          onChange={(e) =>
                            updateParamOverride(mid, param.name, { enabled: e.target.checked })
                          }
                        />
                        <code>{param.name}</code>
                      </label>
                      <div className="train-tag-row">
                        <span className="format-pill">
                          Default: {formatDisplayValue(param.default)}
                        </span>
                        <span className="format-pill">Type: {param.param_type}</span>
                        {param.low !== null && param.high !== null && (
                          <span className="format-pill">
                            Range: [{param.low}, {param.high}]
                          </span>
                        )}
                        {param.conditional_on && (
                          <span className="format-pill">
                            Active when {param.conditional_on} in [
                            {(param.conditional_values || []).map(formatDisplayValue).join(", ")}]
                          </span>
                        )}
                      </div>
                    </div>

                    <p className="muted" style={{ margin: 0, fontSize: "0.82rem" }}>
                      {param.description}
                    </p>

                    {enabled && isChoiceParam && (
                      <div className="train-tag-row" role="group" aria-label={`${mid} ${param.name} choices`}>
                        {(param.choices || []).map((c) => {
                          const key = normalizeChoiceValue(c);
                          const isChecked = activeChoices.some(
                            (x) => normalizeChoiceValue(x) === key
                          );
                          return (
                            <label key={key} className="prep-col-chip">
                              <input
                                type="checkbox"
                                checked={isChecked}
                                onChange={() => toggleChoice(c)}
                              />
                              {formatDisplayValue(c)}
                            </label>
                          );
                        })}
                      </div>
                    )}

                    {enabled && !isChoiceParam && (
                      <div className="opt-param-controls">
                        {isGrid ? (
                          <div className="eda-control-group">
                            <label htmlFor={`grid-${mid}-${param.name}`}>
                              Grid Values (comma-separated)
                            </label>
                            <input
                              id={`grid-${mid}-${param.name}`}
                              type="text"
                              defaultValue={activeGridValues.map(formatDisplayValue).join(", ")}
                              onBlur={(e) => {
                                const parsed = parseGridValuesString(e.target.value, param);
                                if (parsed.length > 0) {
                                  updateParamOverride(mid, param.name, { grid_values: parsed });
                                }
                              }}
                            />
                          </div>
                        ) : (
                          <>
                            <div className="eda-control-group">
                              <label htmlFor={`dist-${mid}-${param.name}`}>Distribution</label>
                              <select
                                id={`dist-${mid}-${param.name}`}
                                value={distribution}
                                onChange={(e) =>
                                  updateParamOverride(mid, param.name, {
                                    distribution: e.target.value,
                                  })
                                }
                              >
                                <option value="linear">Linear</option>
                                {(param.low ?? 0) > 0 && <option value="log">Logarithmic</option>}
                              </select>
                            </div>
                            <div className="eda-control-group">
                              <label htmlFor={`low-${mid}-${param.name}`}>Low</label>
                              <input
                                id={`low-${mid}-${param.name}`}
                                type="number"
                                step={param.param_type === "float" ? "any" : "1"}
                                min={param.low ?? undefined}
                                max={param.high ?? undefined}
                                value={ov.low ?? param.low ?? ""}
                                onChange={(e) =>
                                  updateParamOverride(mid, param.name, {
                                    low:
                                      param.param_type === "float"
                                        ? Number.parseFloat(e.target.value)
                                        : Number.parseInt(e.target.value, 10),
                                  })
                                }
                              />
                            </div>
                            <div className="eda-control-group">
                              <label htmlFor={`high-${mid}-${param.name}`}>High</label>
                              <input
                                id={`high-${mid}-${param.name}`}
                                type="number"
                                step={param.param_type === "float" ? "any" : "1"}
                                min={param.low ?? undefined}
                                max={param.high ?? undefined}
                                value={ov.high ?? param.high ?? ""}
                                onChange={(e) =>
                                  updateParamOverride(mid, param.name, {
                                    high:
                                      param.param_type === "float"
                                        ? Number.parseFloat(e.target.value)
                                        : Number.parseInt(e.target.value, 10),
                                  })
                                }
                              />
                            </div>
                          </>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
          </div>
        );
      })}
    </div>
  );
}

export default SearchSpaceEditor;
