import { Flask, GitBranch } from '@phosphor-icons/react';
import { useMemo, useState } from 'react';
import type { DagNodeKind, LemmaNote, ProofDagEdge, ProofDagNode, ToolCallEvent } from '@shared/types';
import { MathFormula } from '../lib/katex';

interface ProofDAGProps {
  nodes: ProofDagNode[];
  edges: ProofDagEdge[];
  lemmas?: LemmaNote[];
  toolCalls?: ToolCallEvent[];
  onCounterfactualAblate?: (node: ProofDagNode) => void;
}

const KIND_STYLE: Record<
  DagNodeKind,
  { badge: string; border: string; fill: string; text: string; label: string }
> = {
  prerequisite: {
    badge: 'bg-surface-subtle text-ink-soft',
    border: '#CBD5E1',
    fill: '#FFFFFF',
    text: '#111318',
    label: 'Prerequisite',
  },
  dead_end: {
    badge: 'bg-danger/10 text-danger',
    border: '#FCA5A5',
    fill: '#FEF2F2',
    text: '#991B1B',
    label: 'Dead End',
  },
  pivot: {
    badge: 'bg-accent/10 text-accent',
    border: '#1E3A8A',
    fill: '#EFF6FF',
    text: '#1E3A8A',
    label: 'Cognitive Pivot',
  },
  theorem: {
    badge: 'bg-verified/10 text-verified',
    border: '#15803D',
    fill: '#F0FDF4',
    text: '#14532D',
    label: 'Breakthrough',
  },
  rigor: {
    badge: 'bg-surface-subtle text-ink-soft',
    border: '#94A3B8',
    fill: '#F8FAFC',
    text: '#334155',
    label: 'Later Rigor',
  },
};

export function ProofDAG({
  nodes,
  edges,
  lemmas = [],
  toolCalls = [],
  onCounterfactualAblate,
}: ProofDAGProps) {
  const [selectedId, setSelectedId] = useState<string>(
    () => nodes.find((n) => n.kind === 'pivot')?.id ?? nodes[0]?.id ?? '',
  );
  const [showOverlay, setShowOverlay] = useState(true);

  // Compute which historical DAG nodes the agent's session trace independently hit!
  const matchedNodeIds = useMemo(() => {
    const traceBlob = [
      ...lemmas.map((l) => `${l.title} ${l.statementLatex} ${l.justification}`),
      ...toolCalls.map((t) => `${t.toolName} ${JSON.stringify(t.args)} ${JSON.stringify(t.result)}`),
    ]
      .join(' ')
      .toLowerCase();

    const matched = new Set<string>();
    if (!traceBlob.trim()) return matched;

    for (const node of nodes) {
      if (node.kind === 'dead_end' || node.kind === 'rigor') continue;
      const keywords = `${node.label} ${node.summary}`
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((w) => w.length >= 4);
      const hits = keywords.filter((kw) => traceBlob.includes(kw)).length;
      if (hits >= 2 || (node.kind === 'theorem' && toolCalls.some((t) => t.toolName === 'submit_solution'))) {
        matched.add(node.id);
      }
    }
    return matched;
  }, [nodes, lemmas, toolCalls]);

  const coreHistoricalCount = nodes.filter((n) => n.kind !== 'dead_end' && n.kind !== 'rigor').length;
  const alignmentPct =
    coreHistoricalCount > 0 ? Math.round((matchedNodeIds.size / coreHistoricalCount) * 100) : 0;

  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const selectedNode = nodeMap.get(selectedId) ?? nodes[0];

  return (
    <div className="rounded-md border border-line bg-surface">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3">
        <div>
          <h3 className="text-sm font-medium text-ink">
            Causal Proof Reconstruction DAG &amp; Agent Trajectory Overlay
          </h3>
          <p className="text-xs text-muted">
            Click any node to inspect mathematical details or run a counterfactual lemma ablation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          {toolCalls.length > 0 && (
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className={`flex items-center gap-1.5 rounded border px-2.5 py-1 transition-colors ${
                showOverlay
                  ? 'border-verified/40 bg-verified/10 text-verified'
                  : 'border-line bg-bg text-muted'
              }`}
            >
              <GitBranch size={13} />
              <span>Agent Alignment: {alignmentPct}%</span>
            </button>
          )}
          {(['prerequisite', 'dead_end', 'pivot', 'theorem'] as DagNodeKind[]).map((k) => (
            <span key={k} className={`rounded px-2 py-0.5 ${KIND_STYLE[k].badge}`}>
              {KIND_STYLE[k].label}
            </span>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto bg-bg/50 p-4">
        <svg
          viewBox="0 0 860 310"
          className="h-auto min-w-[680px] w-full"
          role="img"
          aria-label="Causal proof dependency graph"
        >
          <defs>
            <marker id="dag-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
            </marker>
            <marker id="dag-arrow-stall" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626" />
            </marker>
          </defs>

          {edges.map((edge, idx) => {
            const from = nodeMap.get(edge.from);
            const to = nodeMap.get(edge.to);
            if (!from || !to) return null;
            const isStall = edge.relation === 'stalls';
            const agentTraversed = showOverlay && matchedNodeIds.has(edge.from) && matchedNodeIds.has(edge.to);
            const x1 = from.x + 156;
            const y1 = from.y + 29;
            const x2 = to.x;
            const y2 = to.y + 29;
            const midX = (x1 + x2) / 2;

            return (
              <path
                key={`${edge.from}-${edge.to}-${idx}`}
                d={`M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`}
                fill="none"
                stroke={isStall ? '#DC2626' : agentTraversed ? '#15803D' : '#64748B'}
                strokeWidth={agentTraversed ? 2.4 : isStall ? 1.4 : 1.75}
                strokeDasharray={isStall ? '4 4' : undefined}
                markerEnd={isStall ? 'url(#dag-arrow-stall)' : 'url(#dag-arrow)'}
              />
            );
          })}

          {nodes.map((node) => {
            const st = KIND_STYLE[node.kind];
            const isSelected = node.id === selectedNode?.id;
            const agentHit = showOverlay && matchedNodeIds.has(node.id);
            return (
              <g
                key={node.id}
                transform={`translate(${node.x}, ${node.y})`}
                onClick={() => setSelectedId(node.id)}
                className="cursor-pointer"
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedId(node.id);
                  }
                }}
              >
                <rect
                  width={158}
                  height={62}
                  rx={6}
                  fill={st.fill}
                  stroke={isSelected ? '#111318' : agentHit ? '#15803D' : st.border}
                  strokeWidth={isSelected ? 2.4 : agentHit ? 2 : 1.2}
                />
                <text x={10} y={18} fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="#6B7280">
                  {node.yearLabel} · {st.label.toUpperCase()}
                </text>
                <text x={10} y={37} fontSize="11.5" fontWeight="600" fontFamily="Geist Sans, sans-serif" fill={st.text}>
                  {node.label.length > 22 ? `${node.label.slice(0, 21)}…` : node.label}
                </text>
                {agentHit && (
                  <text x={10} y={53} fontSize="9" fontFamily="JetBrains Mono, monospace" fill="#15803D">
                    ● AGENT MATCHED
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {selectedNode && (
        <div className="border-t border-line bg-surface px-4 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className={`rounded px-2 py-0.5 font-mono text-xs ${KIND_STYLE[selectedNode.kind].badge}`}>
                {KIND_STYLE[selectedNode.kind].label}
              </span>
              <span className="text-sm font-medium text-ink">{selectedNode.label}</span>
              {matchedNodeIds.has(selectedNode.id) && (
                <span className="rounded bg-verified/10 px-2 py-0.5 font-mono text-[10px] text-verified">
                  MATCHED BY AGENT
                </span>
              )}
            </div>

            {onCounterfactualAblate && selectedNode.kind === 'prerequisite' && (
              <button
                type="button"
                onClick={() => onCounterfactualAblate(selectedNode)}
                className="flex h-7 items-center gap-1.5 rounded border border-amber/40 bg-amber/10 px-2.5 font-mono text-[11px] font-medium text-amber hover:bg-amber/20"
              >
                <Flask size={12} />
                <span>Counterfactual: Disable This Lemma</span>
              </button>
            )}
          </div>
          <p className="mt-1.5 text-sm text-ink-soft">{selectedNode.summary}</p>
          {selectedNode.equationLatex && (
            <div className="mt-2.5 overflow-x-auto rounded-md border border-line bg-bg px-3 py-2">
              <MathFormula latex={selectedNode.equationLatex} className="text-sm text-ink" />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
