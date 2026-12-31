import { useEffect, useMemo, useState } from "react";

import { getExperimentLineage, getModelVersionLineage } from "../../services/lifecycleApi.js";
import "./lifecycle.css";

const DEFAULT_API = {
  getExperimentLineage,
  getModelVersionLineage,
};

const NODE_W = 165;
const NODE_H = 56;
const COL_GAP = 54;
const ROW_GAP = 22;
const PAD = 24;

function truncate(text, max = 22) {
  const s = String(text || "");
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

function LineageGraphPanel({
  mode = "experiment",
  entityId,
  api = DEFAULT_API,
}) {
  const [graph, setGraph] = useState(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [viewMode, setViewMode] = useState("graph");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!entityId) return undefined;
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError("");
      try {
        const data =
          mode === "model_version"
            ? await api.getModelVersionLineage(entityId, 120, { signal: controller.signal })
            : await api.getExperimentLineage(entityId, 120, { signal: controller.signal });
        if (!controller.signal.aborted) {
          setGraph(data);
          setSelectedNode(data?.nodes?.[0] || null);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setError(err?.message || "Failed to load lineage graph.");
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    load();
    return () => controller.abort();
  }, [api, entityId, mode]);

  const layout = useMemo(() => {
    const nodes = graph?.nodes || [];
    const edges = graph?.edges || [];
    const stageBuckets = new Map();
    for (const node of nodes) {
      const stage = Number.isFinite(node.stage_order) ? node.stage_order : 0;
      if (!stageBuckets.has(stage)) stageBuckets.set(stage, []);
      stageBuckets.get(stage).push(node);
    }
    const sortedStages = Array.from(stageBuckets.keys()).sort((a, b) => a - b);
    const positions = new Map();
    let maxRows = 1;
    sortedStages.forEach((stage, colIdx) => {
      const bucket = stageBuckets.get(stage);
      maxRows = Math.max(maxRows, bucket.length);
      bucket.forEach((node, rowIdx) => {
        positions.set(node.node_id, {
          x: PAD + colIdx * (NODE_W + COL_GAP),
          y: PAD + rowIdx * (NODE_H + ROW_GAP),
          node,
        });
      });
    });
    const width = Math.max(540, PAD * 2 + sortedStages.length * (NODE_W + COL_GAP));
    const height = Math.max(220, PAD * 2 + maxRows * (NODE_H + ROW_GAP));
    return { positions, edges, width, height, nodes };
  }, [graph]);

  if (loading) {
    return <p className="muted">Loading provenance lineage graph...</p>;
  }
  if (error) {
    return (
      <div className="alert alert-error" role="alert">
        {error}
      </div>
    );
  }
  if (!graph || layout.nodes.length === 0) {
    return <p className="muted">No provenance nodes available for this entity.</p>;
  }

  return (
    <div>
      <div className="lifecycle-form-row">
        <h3 style={{ margin: 0, flex: 1 }}>
          Artifact & Experiment Lineage ({layout.nodes.length} nodes, {layout.edges.length} edges)
        </h3>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => setViewMode((m) => (m === "graph" ? "table" : "graph"))}
        >
          {viewMode === "graph" ? "Switch to Table View" : "Switch to SVG Graph View"}
        </button>
      </div>

      {graph.truncated && (
        <div className="lifecycle-notice">
          Graph bounded at {layout.nodes.length} nodes to maintain responsive rendering.
        </div>
      )}

      {(graph.missing_references || []).length > 0 && (
        <div className="lifecycle-notice" role="status">
          <strong>Missing / Broken References Detected:</strong>
          <ul>
            {graph.missing_references.map((ref, idx) => (
              <li key={`${ref.entity_type}-${ref.entity_id}-${idx}`}>
                <code>{ref.entity_type}</code> ({ref.entity_id}): {ref.reason || "missing"}
              </li>
            ))}
          </ul>
        </div>
      )}

      {viewMode === "graph" ? (
        <div className="lineage-svg-container">
          <svg
            width={layout.width}
            height={layout.height}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            role="img"
            aria-label="Provenance lineage directed acyclic graph"
          >
            <title>OpenAutoML Provenance Lineage Graph</title>
            <desc>
              Directed acyclic graph linking dataset versions, preprocessing, experiments, splits,
              runs, fitted artifacts, registered model versions, evaluations, and explainability.
            </desc>
            <defs>
              <marker
                id="lineage-arrow"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b" />
              </marker>
            </defs>

            {layout.edges.map((edge, idx) => {
              const src = layout.positions.get(edge.source);
              const dst = layout.positions.get(edge.target);
              if (!src || !dst) return null;
              const x1 = src.x + NODE_W;
              const y1 = src.y + NODE_H / 2;
              const x2 = dst.x;
              const y2 = dst.y + NODE_H / 2;
              return (
                <line
                  key={`${edge.source}-${edge.target}-${idx}`}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="#94a3b8"
                  strokeWidth="1.5"
                  markerEnd="url(#lineage-arrow)"
                />
              );
            })}

            {Array.from(layout.positions.values()).map(({ x, y, node }) => {
              const isSelected = selectedNode?.node_id === node.node_id;
              const isMissing = node.status === "missing";
              return (
                <g
                  key={node.node_id}
                  transform={`translate(${x}, ${y})`}
                  tabIndex={0}
                  role="button"
                  aria-label={`${node.entity_type}: ${node.label} (${node.status || "recorded"})`}
                  onClick={() => setSelectedNode(node)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setSelectedNode(node);
                    }
                  }}
                >
                  <rect
                    className="lineage-node-rect"
                    width={NODE_W}
                    height={NODE_H}
                    rx="8"
                    fill={isMissing ? "#fef2f2" : isSelected ? "#eff6ff" : "#f8fafc"}
                    stroke={isMissing ? "#dc2626" : isSelected ? "#2563eb" : "#cbd5e1"}
                    strokeWidth={isSelected ? "2.2" : "1.2"}
                  />
                  <text x="10" y="20" fontSize="10" fontWeight="700" fill="#475569">
                    {truncate(node.entity_type.replaceAll("_", " ").toUpperCase(), 20)}
                  </text>
                  <text x="10" y="38" fontSize="12" fontWeight="600" fill="#0f172a">
                    {truncate(node.label, 21)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Stage</th>
                <th scope="col">Type</th>
                <th scope="col">Label</th>
                <th scope="col">Status</th>
                <th scope="col">Link</th>
              </tr>
            </thead>
            <tbody>
              {layout.nodes.map((node) => (
                <tr key={node.node_id}>
                  <td>{node.stage_order}</td>
                  <td>{node.entity_type}</td>
                  <td>{node.label}</td>
                  <td>{node.status || "—"}</td>
                  <td>
                    {node.route ? (
                      <a href={node.route} className="btn btn-secondary btn-sm">
                        Open
                      </a>
                    ) : (
                      "—"
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selectedNode && (
        <div className="lifecycle-notice" style={{ marginTop: "0.75rem" }}>
          <div>
            <strong>Selected Node:</strong> {selectedNode.label}{" "}
            <span className="format-pill">{selectedNode.entity_type}</span>{" "}
            {selectedNode.status && <span className="format-pill">{selectedNode.status}</span>}
            {selectedNode.route && (
              <>
                {" "}
                <a href={selectedNode.route} className="btn btn-secondary btn-sm">
                  Navigate to Entity →
                </a>
              </>
            )}
          </div>
          {selectedNode.metadata && Object.keys(selectedNode.metadata).length > 0 && (
            <pre className="lifecycle-pre" style={{ marginTop: "0.5rem" }}>
              {JSON.stringify(selectedNode.metadata, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

export default LineageGraphPanel;
