/**
 * Pure frontend utilities for hyperparameter optimization setup & search spaces.
 */

export const REUSE_OPT_CONFIG_STORAGE_KEY = "openautoml_reuse_opt_config";

/**
 * Exact conditional-aware valid Grid Search combination counter mirroring backend DFS.
 */
export function countValidGridCombinations(space, overrideMap = {}, maxCap = 5000) {
  if (!space || !Array.isArray(space.params)) return 0;

  const effectiveParams = space.params
    .map((p) => {
      const ov = overrideMap?.[p.name] || {};
      const enabled = ov.enabled !== undefined ? Boolean(ov.enabled) : Boolean(p.enabled_by_default);
      if (!enabled) return null;
      const values =
        Array.isArray(ov.grid_values) && ov.grid_values.length > 0
          ? ov.grid_values
          : Array.isArray(ov.choices) && ov.choices.length > 0
            ? ov.choices
            : Array.isArray(p.grid_values) && p.grid_values.length > 0
              ? p.grid_values
              : Array.isArray(p.choices) && p.choices.length > 0
                ? p.choices
                : [p.default];
      return {
        name: p.name,
        values,
        conditional_on: p.conditional_on || null,
        conditional_values: p.conditional_values || [],
      };
    })
    .filter(Boolean);

  if (effectiveParams.length === 0) return 1;

  const ordered = [
    ...effectiveParams.filter((p) => !p.conditional_on),
    ...effectiveParams.filter((p) => p.conditional_on),
  ];

  let total = 0;
  function dfs(index, assigned) {
    if (total > maxCap) return;
    if (index === ordered.length) {
      total += 1;
      return;
    }
    const spec = ordered[index];
    if (spec.conditional_on && spec.conditional_on in assigned) {
      if (!spec.conditional_values.includes(assigned[spec.conditional_on])) {
        dfs(index + 1, assigned);
        return;
      }
    }
    for (const val of spec.values) {
      assigned[spec.name] = val;
      dfs(index + 1, assigned);
      delete assigned[spec.name];
      if (total > maxCap) return;
    }
  }
  dfs(0, {});
  return total;
}
