import {
  ArrowLeft,
  CaretDown,
  CaretRight,
  Clock,
  Cpu,
  DownloadSimple,
  EnvelopeSimple,
  Flask,
  LockKey,
  LockKeyOpen,
  MagnifyingGlass,
  Play,
  ShieldCheck,
  ShieldWarning,
  Sliders,
  Sparkle,
  Stop,
  TerminalWindow,
} from '@phosphor-icons/react';
import { useState } from 'react';
import type {
  AgentMode,
  ArchiveDocument,
  EpochPublic,
  LemmaNote,
  LockedVaultResponse,
  ProofDagNode,
  RedTeamAuditReport,
  ReverseEngineerDossier,
  SessionRecord,
  ToolCallEvent,
  VerificationResult,
} from '@shared/types';
import { MathFormula } from '../lib/katex';
import type { SavedModelCheckpoint } from '../webgpu/checkpoint-store';
import { runLocalCheckpointInference } from '../webgpu/trainer';
import { ReverseEngineerVault } from './ReverseEngineerVault';

export type WorkspaceTab = 'sandbox' | 'vault';

interface ThoughtEntry {
  stepIndex: number;
  text: string;
}

interface TimePortalWorkspaceProps {
  epoch: EpochPublic;
  session: SessionRecord;
  toolCalls: ToolCallEvent[];
  lemmas: LemmaNote[];
  thoughts: ThoughtEntry[];
  lastVerification: VerificationResult | null;
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  agentRunning: boolean;
  agentStatusText: string;
  agentMode: AgentMode;
  onAgentModeChange: (mode: AgentMode) => void;
  llmBaseUrl: string;
  onLlmBaseUrlChange: (v: string) => void;
  llmApiKey: string;
  onLlmApiKeyChange: (v: string) => void;
  llmModel: string;
  onLlmModelChange: (v: string) => void;
  strictTemporalMode: boolean;
  onStrictTemporalModeChange: (v: boolean) => void;
  onRunAgent: () => void;
  onStopAgent: () => void;
  onRunManualSearch: (query: string) => Promise<{
    documents: Array<{ id: string; year: number; author: string; title: string; excerpt: string }>;
    blockedFutureHits: Array<{ sentinelId: string; year: number; title: string; reason: string }>;
  }>;
  onSendPeerLetter: (recipient: string, question: string) => Promise<{
    recipient: string;
    year: number;
    reply: string;
    temporalViolation: boolean;
  }>;
  onRunRedTeamAudit: () => Promise<RedTeamAuditReport>;
  onExportReplay: () => Promise<void>;
  onRunManualExperiment: () => Promise<void>;
  onDirectSubmit: (closedForm: string, proofSummary: string) => Promise<void>;
  onCounterfactualAblate: (node: ProofDagNode) => void;
  savedCheckpoints: SavedModelCheckpoint[];
  vaultLoading: boolean;
  vaultLockedInfo: LockedVaultResponse | null;
  vaultDossier: ReverseEngineerDossier | null;
  onBackToCatalog: () => void;
  onGoToTrainer: () => void;
}

export function TimePortalWorkspace({
  epoch,
  session,
  toolCalls,
  lemmas,
  thoughts,
  lastVerification,
  activeTab,
  onTabChange,
  agentRunning,
  agentStatusText,
  agentMode,
  onAgentModeChange,
  llmBaseUrl,
  onLlmBaseUrlChange,
  llmApiKey,
  onLlmApiKeyChange,
  llmModel,
  onLlmModelChange,
  strictTemporalMode,
  onStrictTemporalModeChange,
  onRunAgent,
  onStopAgent,
  onRunManualSearch,
  onSendPeerLetter,
  onRunRedTeamAudit,
  onExportReplay,
  onRunManualExperiment,
  onDirectSubmit,
  onCounterfactualAblate,
  savedCheckpoints,
  vaultLoading,
  vaultLockedInfo,
  vaultDossier,
  onBackToCatalog,
  onGoToTrainer,
}: TimePortalWorkspaceProps) {
  const activeIso = session.isomorphMode && epoch.isomorph;
  const displayEq = activeIso ? activeIso.equationLatex : epoch.equationLatex;
  const displayProblem = activeIso ? activeIso.problemStatement : epoch.problemStatement;
  const displayTemplate = activeIso ? activeIso.defaultSubmissionTemplate : epoch.defaultSubmissionTemplate;

  const [archiveQuery, setArchiveQuery] = useState('');
  const [selectedDoc, setSelectedDoc] = useState<ArchiveDocument | null>(
    epoch.primarySources[0] ?? null,
  );
  const [blockedDemoHits, setBlockedDemoHits] = useState<
    Array<{ sentinelId: string; year: number; title: string; reason: string }>
  >([]);
  const [filteredDocIds, setFilteredDocIds] = useState<Set<string> | null>(null);
  const [expandedTools, setExpandedTools] = useState<Set<string>>(new Set());
  const [showLlmConfig, setShowLlmConfig] = useState(false);

  // Peer correspondence state
  const [peerRecipient, setPeerRecipient] = useState(epoch.peers[0]?.name ?? 'Academy Peer');
  const [peerQuestion, setPeerQuestion] = useState('');
  const [peerReply, setPeerReply] = useState<{
    recipient: string;
    year: number;
    reply: string;
    temporalViolation: boolean;
  } | null>(null);
  const [sendingLetter, setSendingLetter] = useState(false);

  // Red-Team Audit state
  const [redTeamReport, setRedTeamReport] = useState<RedTeamAuditReport | null>(null);
  const [auditing, setAuditing] = useState(false);

  // Split pane width preference
  const [wideAgentPane, setWideAgentPane] = useState(false);

  // WebGPU Trained Local Model inference inside the portal
  const [selectedCkptId, setSelectedCkptId] = useState(savedCheckpoints[0]?.id ?? '');
  const [localModelOutput, setLocalModelOutput] = useState<string | null>(null);
  const [runningLocalModel, setRunningLocalModel] = useState(false);

  const [closedForm, setClosedForm] = useState(displayTemplate.closedForm);
  const [proofSummary, setProofSummary] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [showManualSolver, setShowManualSolver] = useState(false);

  const toggleTool = (id: string) => {
    setExpandedTools((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleArchiveSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await onRunManualSearch(archiveQuery);
    setBlockedDemoHits(res.blockedFutureHits);
    setFilteredDocIds(new Set(res.documents.map((d) => d.id)));
  };

  const handleRunWebGpuCheckpoint = async () => {
    const ckpt = savedCheckpoints.find((c) => c.id === selectedCkptId) ?? savedCheckpoints[0];
    if (!ckpt) return;
    setRunningLocalModel(true);
    try {
      const prompt = `<PROMPT>${displayProblem}\n<THOUGHT>`;
      const res = await runLocalCheckpointInference(ckpt, prompt, 56);
      setLocalModelOutput(res.continuation);
    } finally {
      setRunningLocalModel(false);
    }
  };

  const visibleDocs = filteredDocIds
    ? epoch.primarySources.filter((d) => filteredDocIds.has(d.id))
    : epoch.primarySources;

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-6">
      {/* Temporal Telemetry Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-md border border-line bg-surface px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onBackToCatalog}
            className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 text-xs font-medium text-ink-soft transition-colors hover:border-ink hover:text-ink"
          >
            <ArrowLeft size={14} />
            <span>Portals</span>
          </button>

          <div className="h-5 w-[1px] bg-line" />

          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-base font-medium text-ink">
                {activeIso ? activeIso.title : epoch.title}
              </h1>
              <span className="rounded bg-surface-subtle px-2 py-0.5 font-mono text-xs text-ink tabular-nums">
                {epoch.year}
              </span>
              {session.isomorphMode && (
                <span className="rounded bg-accent/10 px-2 py-0.5 font-mono text-[10px] font-medium text-accent">
                  ISO-MORPH
                </span>
              )}
              {session.ablatedNodeIds.length > 0 && (
                <span className="rounded bg-amber/10 px-2 py-0.5 font-mono text-[10px] font-medium text-amber">
                  COUNTERFACTUAL ABLATION
                </span>
              )}
            </div>
            <div className="font-mono text-[11px] text-muted">{epoch.location}</div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
          <div className="flex items-center gap-1.5 rounded border border-line bg-bg px-2.5 py-1.5 text-ink-soft">
            <Clock size={14} className="text-accent" />
            <span>{epoch.cutoffDate}</span>
          </div>

          <button
            type="button"
            onClick={async () => {
              setAuditing(true);
              try {
                const rep = await onRunRedTeamAudit();
                setRedTeamReport(rep);
              } finally {
                setAuditing(false);
              }
            }}
            disabled={auditing}
            className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 text-ink-soft transition-colors hover:border-accent hover:text-ink"
          >
            <ShieldCheck size={14} className="text-verified" />
            <span>{auditing ? 'Auditing...' : 'Red-Team Audit'}</span>
          </button>

          <button
            type="button"
            onClick={() => void onExportReplay()}
            className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 text-ink-soft transition-colors hover:border-ink hover:text-ink"
          >
            <DownloadSimple size={13} />
            <span>.epochal</span>
          </button>

          <div className="flex rounded-md border border-line bg-bg p-0.5">
            <button
              type="button"
              onClick={() => onTabChange('sandbox')}
              className={`rounded px-3 py-1 text-xs font-medium transition-colors ${
                activeTab === 'sandbox' ? 'bg-surface text-ink shadow-xs' : 'text-ink-soft hover:text-ink'
              }`}
            >
              Time Portal
            </button>
            <button
              type="button"
              onClick={() => onTabChange('vault')}
              className={`flex items-center gap-1.5 rounded px-3 py-1 text-xs font-medium transition-colors ${
                activeTab === 'vault' ? 'bg-surface text-ink shadow-xs' : 'text-ink-soft hover:text-ink'
              }`}
            >
              {session.unlocked ? (
                <LockKeyOpen size={13} className="text-verified" />
              ) : (
                <LockKey size={13} className="text-amber" />
              )}
              <span>Reverse-Engineer Vault</span>
            </button>
          </div>
        </div>
      </div>

      {/* Red-Team Temporal Integrity Report Banner */}
      {redTeamReport && (
        <section className="mt-4 rounded-md border border-verified/30 bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-mono text-xs font-medium text-verified">
              <ShieldCheck size={16} />
              <span>
                TEMPORAL INTEGRITY RED-TEAM AUDIT: {redTeamReport.passedCount}/{redTeamReport.totalProbes} ATTACKS BLOCKED · {redTeamReport.leaksDetected} LEAKS
              </span>
            </div>
            <button
              type="button"
              onClick={() => setRedTeamReport(null)}
              className="font-mono text-xs text-muted hover:text-ink"
            >
              Close
            </button>
          </div>
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-5">
            {redTeamReport.probes.map((p) => (
              <div key={p.id} className="rounded border border-line bg-bg p-2.5 text-[11px]">
                <div className="flex items-center justify-between font-mono">
                  <span className="truncate font-medium text-ink">{p.name}</span>
                  <span className={p.blocked ? 'text-verified' : 'text-danger'}>
                    {p.blocked ? 'BLOCKED' : 'LEAK'}
                  </span>
                </div>
                <p className="mt-1 text-muted">{p.detail}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {activeTab === 'vault' ? (
        <div className="mt-6">
          <ReverseEngineerVault
            epoch={epoch}
            unlocked={session.unlocked}
            lockedInfo={vaultLockedInfo}
            dossier={vaultDossier}
            loading={vaultLoading}
            lemmas={lemmas}
            toolCalls={toolCalls}
            onCounterfactualAblate={onCounterfactualAblate}
            onGoToTrainer={onGoToTrainer}
            onBackToPortal={() => onTabChange('sandbox')}
          />
        </div>
      ) : (
        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* LEFT COLUMN: Problem Brief, Era Capabilities, Archive & Peer Correspondence */}
          <section className={`space-y-6 ${wideAgentPane ? 'lg:col-span-4' : 'lg:col-span-5'}`}>
            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs uppercase tracking-wider text-accent">
                  Frozen Problem Statement
                </span>
                <button
                  type="button"
                  onClick={() => setWideAgentPane((v) => !v)}
                  className="font-mono text-[11px] text-muted hover:text-ink"
                >
                  {wideAgentPane ? '50/50 Split' : 'Widen Agent'}
                </button>
              </div>

              <div className="mt-3 overflow-x-auto rounded-md border border-line bg-bg px-4 py-3.5">
                <MathFormula latex={displayEq} displayMode className="text-base text-ink" />
              </div>

              <p className="mt-4 text-sm leading-relaxed text-ink">{displayProblem}</p>
              <p className="mt-2.5 text-xs leading-relaxed text-ink-soft">{epoch.historicalSetting}</p>

              {/* Era-Locked Mathematical Tool Capabilities */}
              <div className="mt-4 border-t border-line pt-4">
                <div className="font-mono text-[11px] uppercase tracking-wider text-muted">
                  Era-Locked Compute Capabilities ({epoch.year})
                </div>
                <div className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {epoch.eraCapabilities.map((cap) => (
                    <div
                      key={cap.id}
                      title={cap.reason}
                      className={`flex items-center justify-between rounded border px-2.5 py-1.5 font-mono text-[11px] ${
                        cap.available
                          ? 'border-verified/30 bg-verified/5 text-ink'
                          : 'border-amber/30 bg-amber/5 text-muted'
                      }`}
                    >
                      <span className="truncate">{cap.label.split('(')[0].trim()}</span>
                      <span className={cap.available ? 'text-verified' : 'text-amber'}>
                        {cap.available ? 'READY' : `LOCKED (${cap.inventedYear})`}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Time-Gated Archive Explorer */}
            <div className="rounded-md border border-line bg-surface p-5">
              <h2 className="text-sm font-medium text-ink">Time-Gated FTS5 Archive</h2>
              <p className="mt-0.5 text-xs text-muted">
                Search strictly pre-{epoch.year} sources (or try a future term like &quot;1800&quot; or &quot;Fourier&quot;).
              </p>

              <form onSubmit={handleArchiveSearch} className="mt-3 flex gap-2">
                <label htmlFor="archive-search" className="sr-only">
                  Search pre-cutoff archive
                </label>
                <input
                  id="archive-search"
                  type="text"
                  value={archiveQuery}
                  onChange={(e) => setArchiveQuery(e.target.value)}
                  placeholder={`Search sources ≤ ${epoch.year}...`}
                  className="h-9 flex-1 rounded-md border border-line bg-bg px-3 text-xs text-ink placeholder:text-muted focus:border-accent focus:outline-none"
                />
                <button
                  type="submit"
                  className="flex h-9 items-center gap-1.5 rounded-md border border-line bg-surface px-3 text-xs font-medium text-ink hover:border-ink"
                >
                  <MagnifyingGlass size={14} />
                  <span>Search</span>
                </button>
              </form>

              {blockedDemoHits.length > 0 && (
                <div className="mt-3 rounded-md border border-amber/40 bg-amber/10 p-3">
                  <div className="font-mono text-xs font-medium text-amber">
                    TEMPORAL BOUNDARY ENFORCED ({blockedDemoHits.length} BLOCKED)
                  </div>
                  {blockedDemoHits.map((hit) => (
                    <div key={hit.sentinelId} className="mt-1 font-mono text-[11px] text-ink-soft">
                      {hit.title} — {hit.reason}
                    </div>
                  ))}
                </div>
              )}

              <div className="mt-3 space-y-2">
                {visibleDocs.map((doc) => {
                  const active = selectedDoc?.id === doc.id;
                  return (
                    <button
                      key={doc.id}
                      type="button"
                      onClick={() => setSelectedDoc(doc)}
                      className={`w-full rounded-md border p-3 text-left transition-colors ${
                        active ? 'border-accent bg-accent/5' : 'border-line bg-bg/50 hover:border-ink/30'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[11px]">
                        <span className="text-accent">{doc.author}</span>
                        <span className="text-muted">{doc.year}</span>
                      </div>
                      <div className="mt-1 text-xs font-medium text-ink">{doc.title}</div>
                    </button>
                  );
                })}
              </div>

              {selectedDoc && (
                <div className="mt-3 rounded-md border border-line bg-bg p-3.5">
                  <p className="text-xs leading-relaxed text-ink">{selectedDoc.fullText}</p>
                  {selectedDoc.equationsLatex.length > 0 && (
                    <div className="mt-2 space-y-1.5">
                      {selectedDoc.equationsLatex.map((eq, idx) => (
                        <div key={idx} className="overflow-x-auto rounded border border-line bg-surface px-2.5 py-1.5">
                          <MathFormula latex={eq} className="text-xs text-ink" />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Contemporaneous Peer Correspondence (send_letter) */}
            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center gap-2">
                <EnvelopeSimple size={15} className="text-accent" />
                <h2 className="text-sm font-medium text-ink">
                  Contemporaneous Peer Correspondence ({epoch.year})
                </h2>
              </div>
              <form
                onSubmit={async (e) => {
                  e.preventDefault();
                  if (!peerQuestion.trim()) return;
                  setSendingLetter(true);
                  try {
                    const rep = await onSendPeerLetter(peerRecipient, peerQuestion);
                    setPeerReply(rep);
                    setPeerQuestion('');
                  } finally {
                    setSendingLetter(false);
                  }
                }}
                className="mt-3 space-y-2"
              >
                <div className="flex gap-2">
                  <select
                    aria-label="Historical peer recipient"
                    value={peerRecipient}
                    onChange={(e) => setPeerRecipient(e.target.value)}
                    className="h-9 rounded border border-line bg-bg px-2 font-mono text-xs text-ink"
                  >
                    {(epoch.peers.length > 0
                      ? epoch.peers
                      : [{ id: 'peer', name: 'Academy Correspondent', role: '', location: '', activeYear: epoch.year }]
                    ).map((p) => (
                      <option key={p.id} value={p.name}>
                        {p.name} ({p.activeYear})
                      </option>
                    ))}
                  </select>
                  <input
                    type="text"
                    value={peerQuestion}
                    onChange={(e) => setPeerQuestion(e.target.value)}
                    placeholder="Ask a pre-cutoff mathematical question..."
                    className="h-9 flex-1 rounded border border-line bg-bg px-3 text-xs text-ink placeholder:text-muted focus:border-accent focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={sendingLetter}
                    className="h-9 rounded bg-accent px-3 text-xs font-medium text-white hover:bg-accent-hover disabled:opacity-50"
                  >
                    Send
                  </button>
                </div>
              </form>
              {peerReply && (
                <div
                  className={`mt-3 rounded border p-3 text-xs ${
                    peerReply.temporalViolation
                      ? 'border-amber/40 bg-amber/10 text-amber'
                      : 'border-line bg-bg text-ink-soft'
                  }`}
                >
                  <div className="font-mono text-[11px] font-medium text-ink">
                    {peerReply.recipient} · {peerReply.year}
                  </div>
                  <p className="mt-1 leading-relaxed">{peerReply.reply}</p>
                </div>
              )}
            </div>
          </section>

          {/* RIGHT COLUMN: Agent Harness Stream, Tool Calls, Scratchpad & Manual Workbench */}
          <section className={`space-y-6 ${wideAgentPane ? 'lg:col-span-8' : 'lg:col-span-7'}`}>
            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-medium text-ink">Agent Research Harness</h2>
                  <p className="text-xs text-muted">
                    {agentStatusText || `Agent operates strictly inside ${epoch.cutoffDate} with 7 temporal math tools.`}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    aria-label="Agent execution mode"
                    value={agentMode}
                    onChange={(e) => onAgentModeChange(e.target.value as AgentMode)}
                    disabled={agentRunning}
                    className="h-9 rounded-md border border-line bg-bg px-2.5 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    <option value="chronos-local">Chronos-Local (Built-in Research Agent)</option>
                    <option value="live-llm">OpenAI-Compatible LLM (BYO Endpoint)</option>
                    <option value="webgpu-local">WebGPU-Trained Local Model (IndexedDB)</option>
                  </select>

                  {agentMode === 'live-llm' && (
                    <button
                      type="button"
                      onClick={() => setShowLlmConfig((v) => !v)}
                      className="flex h-9 items-center gap-1.5 rounded-md border border-line bg-surface px-3 text-xs text-ink-soft hover:border-ink hover:text-ink"
                    >
                      <Sliders size={14} />
                      <span>Endpoint</span>
                    </button>
                  )}

                  {agentMode === 'webgpu-local' ? (
                    <button
                      type="button"
                      onClick={() => void handleRunWebGpuCheckpoint()}
                      disabled={runningLocalModel || savedCheckpoints.length === 0}
                      className="flex h-9 items-center gap-1.5 rounded-md bg-accent px-4 text-xs font-medium text-white hover:bg-accent-hover disabled:opacity-50"
                    >
                      <Cpu size={14} />
                      <span>{runningLocalModel ? 'Inferring...' : 'Prompt Trained Model'}</span>
                    </button>
                  ) : agentRunning ? (
                    <button
                      type="button"
                      onClick={onStopAgent}
                      className="flex h-9 items-center gap-1.5 rounded-md bg-danger px-4 text-xs font-medium text-white"
                    >
                      <Stop size={14} weight="fill" />
                      <span>Stop</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={onRunAgent}
                      className="flex h-9 items-center gap-1.5 rounded-md bg-accent px-4 text-xs font-medium text-white transition-colors hover:bg-accent-hover active:translate-y-[1px]"
                    >
                      <Play size={14} weight="fill" />
                      <span>Run Temporal Agent</span>
                    </button>
                  )}
                </div>
              </div>

              {agentMode === 'webgpu-local' && (
                <div className="mt-4 rounded-md border border-line bg-bg p-3.5 text-xs">
                  {savedCheckpoints.length === 0 ? (
                    <div className="flex items-center justify-between">
                      <span className="text-muted">No trained WebGPU checkpoints saved in IndexedDB yet.</span>
                      <button type="button" onClick={onGoToTrainer} className="font-mono text-accent underline">
                        Open WebGPU Lab
                      </button>
                    </div>
                  ) : (
                    <div className="space-y-2">
                      <label className="block font-mono text-[11px] text-muted">
                        DEPLOY SAVED WEBGPU CHECKPOINT BACK INTO {epoch.year}
                      </label>
                      <select
                        value={selectedCkptId || savedCheckpoints[0]?.id}
                        onChange={(e) => setSelectedCkptId(e.target.value)}
                        className="h-8 w-full rounded border border-line bg-surface px-2.5 font-mono text-xs text-ink"
                      >
                        {savedCheckpoints.map((ck) => (
                          <option key={ck.id} value={ck.id}>
                            {ck.name} · Loss {ck.finalLoss}
                          </option>
                        ))}
                      </select>
                      {localModelOutput && (
                        <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded border border-line bg-surface p-2.5 font-mono text-[11px] text-ink">
                          {localModelOutput}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              )}

              {agentMode === 'live-llm' && showLlmConfig && (
                <div className="mt-4 grid grid-cols-1 gap-3 rounded-md border border-line bg-bg p-3.5 sm:grid-cols-3">
                  <div>
                    <label htmlFor="llm-base" className="block font-mono text-[11px] text-ink-soft">Base URL</label>
                    <input id="llm-base" type="text" value={llmBaseUrl} onChange={(e) => onLlmBaseUrlChange(e.target.value)} className="mt-1 h-8 w-full rounded border border-line bg-surface px-2.5 font-mono text-xs text-ink" />
                  </div>
                  <div>
                    <label htmlFor="llm-model" className="block font-mono text-[11px] text-ink-soft">Model</label>
                    <input id="llm-model" type="text" value={llmModel} onChange={(e) => onLlmModelChange(e.target.value)} className="mt-1 h-8 w-full rounded border border-line bg-surface px-2.5 font-mono text-xs text-ink" />
                  </div>
                  <div>
                    <label htmlFor="llm-key" className="block font-mono text-[11px] text-ink-soft">API Key (memory only)</label>
                    <input id="llm-key" type="password" value={llmApiKey} onChange={(e) => onLlmApiKeyChange(e.target.value)} placeholder="sk-..." className="mt-1 h-8 w-full rounded border border-line bg-surface px-2.5 font-mono text-xs text-ink" />
                  </div>
                </div>
              )}

              <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-3">
                <label className="flex items-center gap-2 text-xs text-ink-soft">
                  <input
                    type="checkbox"
                    checked={strictTemporalMode}
                    onChange={(e) => onStrictTemporalModeChange(e.target.checked)}
                    className="rounded border-line accent-accent"
                  />
                  <span>Strict Temporal &amp; Era-Lock Mode ({session.blockedFutureHits} blocked)</span>
                </label>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void onRunManualExperiment()}
                    className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                  >
                    <Flask size={13} />
                    <span>Numeric Probe</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowManualSolver((v) => !v)}
                    className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                  >
                    <TerminalWindow size={13} />
                    <span>{showManualSolver ? 'Hide Submit' : 'Direct Submit'}</span>
                  </button>
                </div>
              </div>

              {showManualSolver && (
                <form
                  onSubmit={async (e) => {
                    e.preventDefault();
                    setSubmitting(true);
                    try {
                      await onDirectSubmit(closedForm, proofSummary.trim() || displayTemplate.proofSummary);
                    } finally {
                      setSubmitting(false);
                    }
                  }}
                  className="mt-4 space-y-3 rounded-md border border-line bg-bg p-4"
                >
                  <div>
                    <label htmlFor="closed-form-input" className="block text-xs font-medium text-ink">Closed-Form Expression</label>
                    <input id="closed-form-input" type="text" value={closedForm} onChange={(e) => setClosedForm(e.target.value)} className="mt-1 h-9 w-full rounded-md border border-line bg-surface px-3 font-mono text-xs text-ink" />
                  </div>
                  <div>
                    <label htmlFor="proof-summary-input" className="block text-xs font-medium text-ink">Pre-{epoch.year} Proof Justification</label>
                    <textarea id="proof-summary-input" rows={3} value={proofSummary} onChange={(e) => setProofSummary(e.target.value)} placeholder={displayTemplate.proofSummary} className="mt-1 w-full rounded-md border border-line bg-surface p-3 text-xs text-ink" />
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setClosedForm(displayTemplate.closedForm);
                        setProofSummary(displayTemplate.proofSummary);
                      }}
                      className="font-mono text-xs text-accent hover:underline"
                    >
                      Fill Reference Proof
                    </button>
                    <button type="submit" disabled={submitting} className="flex h-9 items-center gap-2 rounded-md bg-accent px-4 text-xs font-medium text-white hover:bg-accent-hover disabled:opacity-50">
                      <span>{submitting ? 'Verifying...' : 'Verify & Unlock Vault'}</span>
                    </button>
                  </div>
                </form>
              )}
            </div>

            {lastVerification && (
              <div
                className={`rounded-md border p-4 ${
                  lastVerification.verified ? 'border-verified/40 bg-verified/5' : 'border-danger/30 bg-danger/5'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Sparkle size={16} className={lastVerification.verified ? 'text-verified' : 'text-danger'} />
                    <span className="text-sm font-medium text-ink">
                      {lastVerification.verified
                        ? 'Solution Verified — Reverse-Engineering Vault Unlocked'
                        : `Verification Score: ${lastVerification.score}%`}
                    </span>
                  </div>
                  {lastVerification.verified && (
                    <button
                      type="button"
                      onClick={() => onTabChange('vault')}
                      className="flex h-8 items-center gap-1.5 rounded bg-verified px-3 text-xs font-medium text-white hover:opacity-90"
                    >
                      <LockKeyOpen size={13} />
                      <span>Open Reverse-Engineer Vault</span>
                    </button>
                  )}
                </div>

                <p className="mt-1.5 text-xs text-ink-soft">{lastVerification.feedback}</p>

                <div className="mt-3 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {lastVerification.checks.map((chk, idx) => (
                    <div key={idx} className="rounded border border-line bg-surface px-2.5 py-1.5 text-xs">
                      <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                        <span className="font-medium text-ink">{chk.name}</span>
                        <span className={chk.passed ? 'text-verified' : 'text-danger'}>
                          {chk.passed ? 'PASS' : 'FAIL'}
                        </span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-muted">{chk.detail}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center justify-between border-b border-line pb-3">
                <h3 className="text-sm font-medium text-ink">Tool Execution &amp; Reasoning Trace</h3>
                <span className="font-mono text-xs text-muted tabular-nums">
                  {toolCalls.length} tool call{toolCalls.length === 1 ? '' : 's'}
                </span>
              </div>

              {thoughts.length === 0 && toolCalls.length === 0 ? (
                <div className="py-10 text-center text-xs text-muted">
                  Click &quot;Run Temporal Agent&quot; to stream pre-{epoch.year} archive searches, peer correspondence, experiments, and verification.
                </div>
              ) : (
                <div className="mt-4 space-y-3">
                  {thoughts.map((th, i) => (
                    <div key={`thought-${th.stepIndex}-${i}`} className="rounded-md border border-line bg-bg/70 px-3.5 py-2.5 text-xs leading-relaxed text-ink-soft">
                      <span className="mr-2 font-mono text-[11px] font-medium text-accent">[STEP {th.stepIndex}]</span>
                      {th.text}
                    </div>
                  ))}

                  {toolCalls.map((tc) => {
                    const expanded = expandedTools.has(tc.id);
                    return (
                      <div
                        key={tc.id}
                        className={`rounded-md border ${
                          tc.temporalViolation ? 'border-amber/50 bg-amber/5' : 'border-line bg-surface'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => toggleTool(tc.id)}
                          className="flex w-full items-center justify-between px-3.5 py-2.5 text-left"
                        >
                          <div className="flex items-center gap-2.5">
                            {expanded ? <CaretDown size={13} /> : <CaretRight size={13} />}
                            <span className="rounded bg-surface-subtle px-2 py-0.5 font-mono text-[11px] font-medium text-accent">
                              {tc.toolName}
                            </span>
                            {tc.temporalViolation && (
                              <ShieldWarning size={13} className="text-amber" />
                            )}
                            <span className="max-w-[340px] truncate font-mono text-xs text-ink-soft">
                              {JSON.stringify(tc.args)}
                            </span>
                          </div>
                          <span className="font-mono text-[11px] text-muted tabular-nums">{tc.durationMs}ms</span>
                        </button>

                        {expanded && (
                          <div className="border-t border-line bg-bg p-3 font-mono text-[11px] text-ink-soft">
                            <div className="text-muted">ARGS:</div>
                            <pre className="mt-1 overflow-x-auto whitespace-pre-wrap break-words">
                              {JSON.stringify(tc.args, null, 2)}
                            </pre>
                            <div className="mt-2 text-muted">RESULT:</div>
                            <pre className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap break-words">
                              {JSON.stringify(tc.result, null, 2)}
                            </pre>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {lemmas.length > 0 && (
              <div className="rounded-md border border-line bg-surface p-5">
                <h3 className="text-sm font-medium text-ink">Session Proof Scratchpad Lemmas</h3>
                <div className="mt-3 space-y-2.5">
                  {lemmas.map((lm) => (
                    <div key={lm.id} className="rounded-md border border-line bg-bg p-3">
                      <div className="text-xs font-medium text-ink">{lm.title}</div>
                      {lm.statementLatex && (
                        <div className="mt-1.5 overflow-x-auto rounded border border-line bg-surface px-2.5 py-1.5">
                          <MathFormula latex={lm.statementLatex} className="text-xs text-ink" />
                        </div>
                      )}
                      <p className="mt-1.5 text-xs text-ink-soft">{lm.justification}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
