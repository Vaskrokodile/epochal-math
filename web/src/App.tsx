import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AgentMode,
  EpochId,
  EpochPublic,
  LemmaNote,
  LlmProviderKind,
  LockedVaultResponse,
  ProofDagNode,
  ReverseEngineerDossier,
  SessionRecord,
  ToolCallEvent,
  TreeBranchSummary,
  VerificationResult,
} from '@shared/types';
import { ArenaView, CommandPalette, CustomEpochModal } from './components/ArenaAndCustomModal';
import { EpochCatalog } from './components/EpochCatalog';
import { Navbar, type TopView } from './components/Navbar';
import { TimePortalWorkspace, type WorkspaceTab } from './components/TimePortalWorkspace';
import { WebGPUTrainerStudio } from './components/WebGPUTrainerStudio';
import {
  createCustomEpoch,
  createSession,
  fetchEpochs,
  fetchReplayBundle,
  fetchReverseEngineerVault,
  fetchSessionDetail,
  fetchSessions,
  forkSessionAtStep,
  runRedTeamAuditApi,
  runSessionTool,
  streamAgentRun,
  submitSolution,
} from './lib/api';
import { listCheckpointsFromIdb, type SavedModelCheckpoint } from './webgpu/checkpoint-store';
import { ComputeBackend, type GpuDeviceTelemetry } from './webgpu/gpu-context';

function getNumericExperimentForEpoch(epochId: EpochId): Record<string, unknown> {
  switch (epochId) {
    case 'basel-1734':
      return { kind: 'partial_sum', termExpression: '1 / n^2', nValues: [10, 100, 1000, 10000] };
    case 'depressed-cubic-1535':
      return {
        kind: 'cubic_test',
        candidateExpression: 'cbrt(q/2 + sqrt((q/2)^2 + (p/3)^3)) + cbrt(q/2 - sqrt((q/2)^2 + (p/3)^3))',
      };
    case 'konigsberg-1735':
      return { kind: 'graph_parity' };
    case 'gaussian-integral-1778':
      return { kind: 'integral_quadrature', integrandExpression: 'exp(-x^2)', limit: 8, subdivisions: 1000 };
    case 'brachistochrone-1696':
      return { kind: 'brachistochrone_time', endX: 3.14159265, endY: 2 };
    case 'prime-density-1792':
      return { kind: 'prime_chiliads', maxN: 100000 };
    default:
      return { kind: 'partial_sum', termExpression: '1 / n^2', nValues: [10, 100, 1000] };
  }
}

export function App() {
  const [activeView, setActiveView] = useState<TopView>('catalog');
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>('sandbox');

  const [epochs, setEpochs] = useState<EpochPublic[]>([]);
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [loadingCatalog, setLoadingCatalog] = useState(true);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [isomorphMode, setIsomorphMode] = useState(false);

  const [customModalOpen, setCustomModalOpen] = useState(false);
  const [cmdPaletteOpen, setCmdPaletteOpen] = useState(false);

  const [gpuTelemetry, setGpuTelemetry] = useState<GpuDeviceTelemetry | null>(null);
  const [savedCheckpoints, setSavedCheckpoints] = useState<SavedModelCheckpoint[]>([]);

  const [activeEpoch, setActiveEpoch] = useState<EpochPublic | null>(null);
  const [activeSession, setActiveSession] = useState<SessionRecord | null>(null);
  const [toolCalls, setToolCalls] = useState<ToolCallEvent[]>([]);
  const [lemmas, setLemmas] = useState<LemmaNote[]>([]);
  const [casVariables, setCasVariables] = useState<Record<string, { expression: string; numericValue: number | null }>>({});
  const [branches, setBranches] = useState<TreeBranchSummary[]>([]);
  const [thoughts, setThoughts] = useState<Array<{ stepIndex: number; text: string; reasoning?: string }>>([]);
  const [lastVerification, setLastVerification] = useState<VerificationResult | null>(null);

  const [agentMode, setAgentMode] = useState<AgentMode>('tree-search');
  const [providerKind, setProviderKind] = useState<LlmProviderKind>('openai');
  const [llmBaseUrl, setLlmBaseUrl] = useState('https://api.openai.com/v1');
  const [llmApiKey, setLlmApiKey] = useState('');
  const [llmModel, setLlmModel] = useState('gpt-4o-mini');
  const [maxTurns, setMaxTurns] = useState(12);
  const [strictTemporalMode, setStrictTemporalMode] = useState(true);
  const [agentRunning, setAgentRunning] = useState(false);
  const [agentStatusText, setAgentStatusText] = useState('');
  const agentAbortRef = useRef<AbortController | null>(null);

  const [vaultLoading, setVaultLoading] = useState(false);
  const [vaultLockedInfo, setVaultLockedInfo] = useState<LockedVaultResponse | null>(null);
  const [vaultDossier, setVaultDossier] = useState<ReverseEngineerDossier | null>(null);

  const refreshCatalog = useCallback(async () => {
    try {
      const [epList, sessList] = await Promise.all([fetchEpochs(), fetchSessions()]);
      setEpochs(epList);
      setSessions(sessList);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to load server catalog');
    } finally {
      setLoadingCatalog(false);
    }
  }, []);

  useEffect(() => {
    void refreshCatalog();
    const backend = new ComputeBackend();
    void backend.init().then(setGpuTelemetry);
    void listCheckpointsFromIdb().then(setSavedCheckpoints);
  }, [refreshCatalog]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdPaletteOpen((v) => !v);
      } else if (e.key === 'Escape') {
        setCmdPaletteOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const loadVaultForSession = useCallback(async (sessionId: string) => {
    setVaultLoading(true);
    try {
      const res = await fetchReverseEngineerVault(sessionId);
      if (res.locked) {
        setVaultLockedInfo(res.info);
        setVaultDossier(null);
      } else {
        setVaultLockedInfo(null);
        setVaultDossier(res.dossier);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Failed to inspect vault');
    } finally {
      setVaultLoading(false);
    }
  }, []);

  const openSession = useCallback(
    async (sessionId: string) => {
      try {
        const detail = await fetchSessionDetail(sessionId);
        setActiveSession(detail.session);
        setActiveEpoch(detail.epoch);
        setToolCalls(detail.toolCalls);
        setLemmas(detail.lemmas);
        setCasVariables(detail.casVariables ?? {});
        setBranches([]);
        setLastVerification(detail.lastVerification);
        setThoughts([]);
        setAgentStatusText('');
        setWorkspaceTab('sandbox');
        setActiveView('portal');
        void loadVaultForSession(sessionId);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : 'Could not open session');
      }
    },
    [loadVaultForSession],
  );

  const handleEnterEpoch = async (epoch: EpochPublic, ablatedNodeIds: string[] = []) => {
    setErrorBanner(null);
    try {
      const created = await createSession({
        epochId: epoch.id,
        agentMode,
        isomorphMode,
        ablatedNodeIds,
      });
      setActiveSession(created.session);
      setActiveEpoch(created.epoch);
      setToolCalls([]);
      setLemmas([]);
      setCasVariables({});
      setBranches([]);
      setThoughts([]);
      setLastVerification(null);
      setAgentStatusText(
        ablatedNodeIds.length > 0
          ? `Counterfactual ablation active: disabled prerequisite node(s) ${ablatedNodeIds.join(', ')}.`
          : '',
      );
      setWorkspaceTab('sandbox');
      setActiveView('portal');
      await Promise.all([refreshCatalog(), loadVaultForSession(created.session.id)]);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Could not create Time Portal session');
    }
  };

  const handleForkAtStep = async (stepIndex: number) => {
    if (!activeSession) return;
    const forked = await forkSessionAtStep(activeSession.id, stepIndex);
    setActiveSession(forked.session);
    setActiveEpoch(forked.epoch);
    setToolCalls(forked.toolCalls);
    setLemmas(forked.lemmas);
    setCasVariables(forked.casVariables ?? {});
    setBranches([]);
    setLastVerification(null);
    setThoughts([]);
    setAgentStatusText(`Forked new timeline from step ${stepIndex}.`);
    await Promise.all([refreshCatalog(), loadVaultForSession(forked.session.id)]);
  };

  const handleRunAgent = async () => {
    if (!activeSession || !activeEpoch || agentMode === 'webgpu-local') return;
    agentAbortRef.current?.abort();
    const controller = new AbortController();
    agentAbortRef.current = controller;
    setAgentRunning(true);
    setBranches([]);
    setAgentStatusText('Initializing temporal discovery harness...');

    try {
      await streamAgentRun(
        activeSession.id,
        {
          mode: agentMode,
          providerKind: agentMode === 'live-llm' ? providerKind : undefined,
          llmBaseUrl: agentMode === 'live-llm' ? llmBaseUrl : undefined,
          llmApiKey: agentMode === 'live-llm' ? llmApiKey : undefined,
          llmModel: agentMode === 'live-llm' ? llmModel : undefined,
          maxTurns,
          strictTemporalMode,
        },
        (evt) => {
          if (evt.type === 'status') {
            setAgentStatusText(evt.message);
          } else if (evt.type === 'thought') {
            setThoughts((prev) => [...prev, { stepIndex: evt.stepIndex, text: evt.text, reasoning: evt.reasoning }]);
          } else if (evt.type === 'branch_update') {
            setBranches((prev) => {
              const idx = prev.findIndex((b) => b.branchId === evt.branch.branchId);
              if (idx >= 0) {
                const copy = [...prev];
                copy[idx] = evt.branch;
                return copy;
              }
              return [...prev, evt.branch];
            });
          } else if (evt.type === 'tool_result') {
            setToolCalls((prev) => [...prev, evt.event]);
            if (evt.event.toolName === 'cas_workspace' && evt.event.result.variables) {
              setCasVariables(
                evt.event.result.variables as Record<string, { expression: string; numericValue: number | null }>,
              );
            }
          } else if (evt.type === 'lemma') {
            setLemmas((prev) => [...prev, evt.lemma]);
          } else if (evt.type === 'verification') {
            setLastVerification(evt.result);
          } else if (evt.type === 'unlocked') {
            setActiveSession(evt.session);
            void loadVaultForSession(evt.session.id);
            void refreshCatalog();
          } else if (evt.type === 'error') {
            setErrorBanner(evt.message);
          } else if (evt.type === 'done') {
            setAgentStatusText(`Harness run completed (${evt.status}).`);
          }
        },
        controller.signal,
      );
      const detail = await fetchSessionDetail(activeSession.id);
      setActiveSession(detail.session);
      setCasVariables(detail.casVariables ?? {});
      void refreshCatalog();
    } catch (err) {
      if (!controller.signal.aborted) {
        setErrorBanner(err instanceof Error ? err.message : 'Agent execution error');
      }
    } finally {
      setAgentRunning(false);
    }
  };

  const handleManualSearch = async (query: string) => {
    if (!activeSession) return { documents: [], blockedFutureHits: [] };
    const res = await runSessionTool(activeSession.id, 'archive_search', { query });
    setToolCalls((prev) => [...prev, res.event]);
    setActiveSession(res.session);
    const resultObj = res.event.result as {
      documents?: Array<{ id: string; year: number; author: string; title: string; excerpt: string }>;
      blockedFutureHits?: Array<{ sentinelId: string; year: number; title: string; reason: string }>;
    };
    return { documents: resultObj.documents ?? [], blockedFutureHits: resultObj.blockedFutureHits ?? [] };
  };

  const handleSendPeerLetter = async (recipient: string, question: string) => {
    if (!activeSession) return { recipient, year: 1700, reply: 'No active session.', temporalViolation: false };
    const res = await runSessionTool(activeSession.id, 'send_letter', { recipient, question });
    setToolCalls((prev) => [...prev, res.event]);
    setActiveSession(res.session);
    return res.event.result as { recipient: string; year: number; reply: string; temporalViolation: boolean };
  };

  const handleRunPslqProbe = async (val: number) => {
    if (!activeSession) return {};
    const res = await runSessionTool(activeSession.id, 'find_relation', { value: val, tolerance: 1e-6, maxCoeff: 16 });
    setToolCalls((prev) => [...prev, res.event]);
    setActiveSession(res.session);
    return res.event.result;
  };

  const handleExportReplay = async () => {
    if (!activeSession) return;
    const replay = await fetchReplayBundle(activeSession.id);
    const blob = new Blob([JSON.stringify(replay, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `epochal-replay-${activeSession.id.slice(0, 8)}.epochal.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleManualExperiment = async () => {
    if (!activeSession || !activeEpoch) return;
    const res = await runSessionTool(activeSession.id, 'numerical_experiment', getNumericExperimentForEpoch(activeEpoch.id));
    setToolCalls((prev) => [...prev, res.event]);
    setActiveSession(res.session);
  };

  const handleDirectSubmit = async (closedForm: string, proofSummary: string) => {
    if (!activeSession) return;
    const res = await submitSolution(activeSession.id, { closedForm, proofSummary, strictTemporalMode });
    setLastVerification(res.verification);
    setActiveSession(res.session);
    if (res.session.unlocked) {
      await Promise.all([loadVaultForSession(res.session.id), refreshCatalog()]);
    }
  };

  return (
    <div className="min-h-screen bg-bg text-ink">
      <Navbar
        activeView={activeView}
        onNavigate={setActiveView}
        onOpenCommandPalette={() => setCmdPaletteOpen(true)}
        activeSession={activeSession}
        gpuTelemetry={gpuTelemetry}
      />

      {errorBanner && (
        <div className="mx-auto mt-4 max-w-[1440px] px-6">
          <div className="flex items-center justify-between rounded-md border border-danger/30 bg-danger/5 px-4 py-2.5 text-xs text-danger">
            <span>{errorBanner}</span>
            <button type="button" onClick={() => setErrorBanner(null)} className="font-mono underline">Dismiss</button>
          </div>
        </div>
      )}

      {activeView === 'catalog' && (
        <EpochCatalog
          epochs={epochs}
          sessions={sessions}
          loading={loadingCatalog}
          isomorphMode={isomorphMode}
          onToggleIsomorphMode={setIsomorphMode}
          onEnterEpoch={(ep) => void handleEnterEpoch(ep)}
          onResumeSession={(sess) => void openSession(sess.id)}
          onOpenCustomModal={() => setCustomModalOpen(true)}
        />
      )}

      {activeView === 'portal' && activeEpoch && activeSession && (
        <TimePortalWorkspace
          epoch={activeEpoch}
          session={activeSession}
          toolCalls={toolCalls}
          lemmas={lemmas}
          casVariables={casVariables}
          branches={branches}
          thoughts={thoughts}
          lastVerification={lastVerification}
          activeTab={workspaceTab}
          onTabChange={(tab) => {
            setWorkspaceTab(tab);
            if (tab === 'vault') void loadVaultForSession(activeSession.id);
          }}
          agentRunning={agentRunning}
          agentStatusText={agentStatusText}
          agentMode={agentMode}
          onAgentModeChange={setAgentMode}
          providerKind={providerKind}
          onProviderKindChange={(p) => {
            setProviderKind(p);
            if (p === 'openai') { setLlmBaseUrl('https://api.openai.com/v1'); setLlmModel('gpt-4o-mini'); }
            else if (p === 'anthropic') { setLlmBaseUrl('https://api.anthropic.com/v1'); setLlmModel('claude-3-7-sonnet-20250219'); }
            else if (p === 'gemini') { setLlmBaseUrl('https://generativelanguage.googleapis.com/v1beta'); setLlmModel('gemini-2.5-flash'); }
            else { setLlmBaseUrl('http://127.0.0.1:11434/v1'); setLlmModel('qwen2.5-math:1.5b'); }
          }}
          llmBaseUrl={llmBaseUrl}
          onLlmBaseUrlChange={setLlmBaseUrl}
          llmApiKey={llmApiKey}
          onLlmApiKeyChange={setLlmApiKey}
          llmModel={llmModel}
          onLlmModelChange={setLlmModel}
          maxTurns={maxTurns}
          onMaxTurnsChange={setMaxTurns}
          strictTemporalMode={strictTemporalMode}
          onStrictTemporalModeChange={setStrictTemporalMode}
          onRunAgent={() => void handleRunAgent()}
          onStopAgent={() => { agentAbortRef.current?.abort(); setAgentRunning(false); }}
          onRunManualSearch={handleManualSearch}
          onSendPeerLetter={handleSendPeerLetter}
          onRunPslqProbe={handleRunPslqProbe}
          onForkAtStep={handleForkAtStep}
          onRunRedTeamAudit={() => runRedTeamAuditApi(activeSession.id)}
          onExportReplay={handleExportReplay}
          onRunManualExperiment={handleManualExperiment}
          onDirectSubmit={handleDirectSubmit}
          onCounterfactualAblate={(node: ProofDagNode) => void handleEnterEpoch(activeEpoch, [node.id])}
          savedCheckpoints={savedCheckpoints}
          vaultLoading={vaultLoading}
          vaultLockedInfo={vaultLockedInfo}
          vaultDossier={vaultDossier}
          onBackToCatalog={() => setActiveView('catalog')}
          onGoToTrainer={() => setActiveView('trainer')}
        />
      )}

      {activeView === 'trainer' && (
        <WebGPUTrainerStudio
          epochs={epochs}
          sessions={sessions}
          activeSession={activeSession}
          gpuTelemetry={gpuTelemetry}
          onSelectEpochToSolve={(ep) => void handleEnterEpoch(ep)}
          onCheckpointsChanged={setSavedCheckpoints}
        />
      )}

      {activeView === 'arena' && (
        <ArenaView epochs={epochs} sessions={sessions} onResumeSession={(s) => void openSession(s.id)} />
      )}

      <CustomEpochModal
        open={customModalOpen}
        onClose={() => setCustomModalOpen(false)}
        onCreate={async (payload) => {
          const created = await createCustomEpoch(payload);
          await refreshCatalog();
          await handleEnterEpoch(created);
        }}
      />

      <CommandPalette
        open={cmdPaletteOpen}
        onClose={() => setCmdPaletteOpen(false)}
        epochs={epochs}
        onSelectEpoch={(ep) => void handleEnterEpoch(ep)}
        onNavigate={setActiveView}
      />
    </div>
  );
}
