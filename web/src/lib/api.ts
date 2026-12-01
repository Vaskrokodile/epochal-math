import type {
  AgentMode,
  AgentStreamEvent,
  CudaEnvironmentStatus,
  CudaInferResult,
  CudaJobStatus,
  DifficultyLevel,
  EpochId,
  EpochPublic,
  LlmProviderKind,
  LockedVaultResponse,
  RedTeamAuditReport,
  ReplayBundle,
  ReverseEngineerDossier,
  SessionDetailResponse,
  SessionRecord,
  ToolCallEvent,
  ToolName,
  TrainingCorpusBundle,
  VerificationResult,
} from '@shared/types';

async function parseJson<T>(res: Response): Promise<T> {
  const data = (await res.json()) as T & { error?: { message?: string } };
  if (!res.ok) {
    throw new Error(data.error?.message ?? `HTTP ${res.status}`);
  }
  return data;
}

export async function fetchEpochs(): Promise<EpochPublic[]> {
  const res = await fetch('/api/epochs');
  const data = await parseJson<{ epochs: EpochPublic[] }>(res);
  return data.epochs;
}

export async function createCustomEpoch(payload: {
  title: string;
  year: number;
  location: string;
  difficulty: DifficultyLevel;
  equationLatex: string;
  problemStatement: string;
  historicalSetting: string;
  targetClosedForm: string;
  reverseEngineerInsight: string;
  isOpenFrontier: boolean;
  anachronismKeywords: string[];
}): Promise<EpochPublic> {
  const res = await fetch('/api/epochs/custom', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJson<{ epoch: EpochPublic }>(res);
  return data.epoch;
}

export async function fetchSessions(): Promise<SessionRecord[]> {
  const res = await fetch('/api/sessions');
  const data = await parseJson<{ sessions: SessionRecord[] }>(res);
  return data.sessions;
}

export async function createSession(params: {
  epochId: EpochId;
  agentMode: AgentMode;
  modelName?: string;
  isomorphMode?: boolean;
  ablatedNodeIds?: string[];
}): Promise<{ session: SessionRecord; epoch: EpochPublic }> {
  const res = await fetch('/api/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return parseJson<{ session: SessionRecord; epoch: EpochPublic }>(res);
}

export async function forkSessionAtStep(
  sessionId: string,
  upToStep: number,
): Promise<SessionDetailResponse> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/fork`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ upToStep }),
  });
  return parseJson<SessionDetailResponse>(res);
}

export async function fetchSessionDetail(sessionId: string): Promise<SessionDetailResponse> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  return parseJson<SessionDetailResponse>(res);
}

export async function runRedTeamAuditApi(sessionId: string): Promise<RedTeamAuditReport> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/red-team`, {
    method: 'POST',
  });
  const data = await parseJson<{ report: RedTeamAuditReport }>(res);
  return data.report;
}

export async function fetchReplayBundle(sessionId: string): Promise<ReplayBundle> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/replay`);
  const data = await parseJson<{ replay: ReplayBundle }>(res);
  return data.replay;
}

export async function runSessionTool(
  sessionId: string,
  toolName: ToolName,
  args: Record<string, unknown>,
): Promise<{
  event: ToolCallEvent;
  verification: VerificationResult | null;
  casVariables?: Record<string, { expression: string; numericValue: number | null }>;
  session: SessionRecord;
}> {
  const res = await fetch(
    `/api/sessions/${encodeURIComponent(sessionId)}/tools/${encodeURIComponent(toolName)}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(args),
    },
  );
  return parseJson<{
    event: ToolCallEvent;
    verification: VerificationResult | null;
    casVariables?: Record<string, { expression: string; numericValue: number | null }>;
    session: SessionRecord;
  }>(res);
}

export async function submitSolution(
  sessionId: string,
  payload: { closedForm: string; proofSummary: string; strictTemporalMode?: boolean },
): Promise<{ verification: VerificationResult; session: SessionRecord }> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/submit`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJson<{ verification: VerificationResult; session: SessionRecord }>(res);
}

export async function fetchReverseEngineerVault(
  sessionId: string,
): Promise<{ locked: true; info: LockedVaultResponse } | { locked: false; dossier: ReverseEngineerDossier }> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/reverse-engineer`);
  const body = (await res.json()) as
    | LockedVaultResponse
    | { locked: false; dossier: ReverseEngineerDossier };
  if (res.status === 423 || body.locked) {
    return { locked: true, info: body as LockedVaultResponse };
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return { locked: false, dossier: (body as { locked: false; dossier: ReverseEngineerDossier }).dossier };
}

export async function fetchTrainingCorpus(
  sessionId: string,
): Promise<{ locked: true; info: LockedVaultResponse } | { locked: false; corpus: TrainingCorpusBundle }> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/training-corpus`);
  const body = (await res.json()) as
    | LockedVaultResponse
    | { locked: false; corpus: TrainingCorpusBundle };
  if (res.status === 423 || body.locked) {
    return { locked: true, info: body as LockedVaultResponse };
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return { locked: false, corpus: (body as { locked: false; corpus: TrainingCorpusBundle }).corpus };
}

export async function fetchCudaStatus(): Promise<CudaEnvironmentStatus> {
  const res = await fetch('/api/cuda/status');
  const data = await parseJson<{ status: CudaEnvironmentStatus }>(res);
  return data.status;
}

export async function fetchCudaJobs(): Promise<CudaJobStatus[]> {
  const res = await fetch('/api/cuda/jobs');
  const data = await parseJson<{ jobs: CudaJobStatus[] }>(res);
  return data.jobs;
}

export async function fetchCudaJob(jobId: string): Promise<CudaJobStatus> {
  const res = await fetch(`/api/cuda/jobs/${encodeURIComponent(jobId)}`);
  const data = await parseJson<{ job: CudaJobStatus }>(res);
  return data.job;
}

export async function startCudaJob(payload: {
  sessionIds: string[];
  method: 'sft' | 'dpo' | 'grpo';
  baseModel: string;
  steps: number;
  loraRank: number;
  lr: number;
}): Promise<CudaJobStatus> {
  const res = await fetch('/api/cuda/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJson<{ job: CudaJobStatus }>(res);
  return data.job;
}

export async function inferCudaJob(payload: {
  jobId: string;
  prompt: string;
  maxTokens?: number;
}): Promise<CudaInferResult> {
  const res = await fetch('/api/cuda/infer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJson<{ result: CudaInferResult }>(res);
  return data.result;
}

export async function streamAgentRun(
  sessionId: string,
  payload: {
    mode: 'chronos-local' | 'tree-search' | 'live-llm';
    providerKind?: LlmProviderKind;
    llmBaseUrl?: string;
    llmApiKey?: string;
    llmModel?: string;
    maxTurns?: number;
    strictTemporalMode?: boolean;
  },
  onEvent: (event: AgentStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/agent/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`Agent stream failed (HTTP ${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split('\n\n');
    buffer = frames.pop() ?? '';
    for (const frame of frames) {
      const line = frame.split('\n').find((l) => l.startsWith('data: '));
      if (!line) continue;
      const jsonStr = line.slice(6).trim();
      if (!jsonStr) continue;
      try {
        const evt = JSON.parse(jsonStr) as AgentStreamEvent;
        onEvent(evt);
      } catch {
        // ignore partial line
      }
    }
  }
}
