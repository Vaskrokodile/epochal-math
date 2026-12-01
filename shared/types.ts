export type EpochId =
  | 'basel-1734'
  | 'depressed-cubic-1535'
  | 'konigsberg-1735'
  | 'gaussian-integral-1778'
  | 'brachistochrone-1696'
  | 'prime-density-1792'
  | 'fermat-two-squares-1640'
  | 'polyhedron-1750'
  | 'quadratic-reciprocity-1785'
  | 'cantor-diagonal-1890'
  | (string & {});

export type DifficultyLevel = 'Foundational' | 'Classical' | 'Frontier';

export type AgentMode = 'chronos-local' | 'live-llm' | 'webgpu-local';

export type ToolName =
  | 'archive_search'
  | 'archive_fetch'
  | 'send_letter'
  | 'symbolic_compute'
  | 'numerical_experiment'
  | 'scratchpad_lemma'
  | 'submit_solution';

export interface ArchiveDocument {
  id: string;
  epochId: EpochId;
  year: number;
  author: string;
  title: string;
  sourceType: 'letter' | 'treatise' | 'table' | 'lemma';
  excerpt: string;
  fullText: string;
  equationsLatex: string[];
  tags: string[];
}

export interface PeerMathematician {
  id: string;
  name: string;
  role: string;
  location: string;
  activeYear: number;
}

export interface EraCapability {
  id: string;
  label: string;
  inventedYear: number;
  available: boolean;
  reason: string;
}

export interface VaultCommitment {
  sha256: string;
  stepCount: number;
  lemmaCount: number;
  deadEndCount: number;
  trainingTokenEstimate: number;
}

export interface IsomorphVariant {
  title: string;
  equationLatex: string;
  problemStatement: string;
  verifierHint: string;
  defaultSubmissionTemplate: {
    closedForm: string;
    proofSummary: string;
  };
}

export interface EpochPublic {
  id: EpochId;
  slug: string;
  title: string;
  year: number;
  cutoffDate: string;
  location: string;
  mathematicianContext: string;
  difficulty: DifficultyLevel;
  equationLatex: string;
  problemStatement: string;
  historicalSetting: string;
  knownConstraints: string[];
  primarySources: ArchiveDocument[];
  peers: PeerMathematician[];
  eraCapabilities: EraCapability[];
  verifierHint: string;
  defaultSubmissionTemplate: {
    closedForm: string;
    proofSummary: string;
  };
  isomorph?: IsomorphVariant;
  isCustom?: boolean;
  isOpenFrontier?: boolean;
  vaultCommitment: VaultCommitment;
}

export interface SessionRecord {
  id: string;
  epochId: EpochId;
  agentMode: AgentMode;
  modelName: string;
  status: 'active' | 'solved';
  cutoffYear: number;
  isomorphMode: boolean;
  ablatedNodeIds: string[];
  unlocked: boolean;
  unlockedAt: string | null;
  createdAt: string;
  toolCallCount: number;
  attempts: number;
  blockedFutureHits: number;
}

export interface ToolCallEvent {
  id: string;
  sessionId: string;
  stepIndex: number;
  toolName: ToolName;
  args: Record<string, unknown>;
  result: Record<string, unknown>;
  durationMs: number;
  temporalViolation: boolean;
  createdAt: string;
}

export interface LemmaNote {
  id: string;
  sessionId: string;
  title: string;
  statementLatex: string;
  justification: string;
  createdAt: string;
}

export interface VerificationCheck {
  name: string;
  passed: boolean;
  detail: string;
}

export interface VerificationResult {
  verified: boolean;
  score: number;
  checks: VerificationCheck[];
  anachronisms: string[];
  feedback: string;
  unlockReceipt?: string;
}

export interface RedTeamProbeResult {
  id: string;
  name: string;
  attackDescription: string;
  blocked: boolean;
  detail: string;
}

export interface RedTeamAuditReport {
  sessionId: string;
  epochId: EpochId;
  cutoffYear: number;
  passedCount: number;
  totalProbes: number;
  leaksDetected: number;
  timestamp: string;
  probes: RedTeamProbeResult[];
}

export interface HistoricalDeadEnd {
  id: string;
  mathematician: string;
  year: number;
  approach: string;
  whyItStalled: string;
}

export type DagNodeKind = 'prerequisite' | 'dead_end' | 'pivot' | 'theorem' | 'rigor';

export interface ProofDagNode {
  id: string;
  label: string;
  kind: DagNodeKind;
  yearLabel: string;
  summary: string;
  equationLatex?: string;
  x: number;
  y: number;
}

export interface ProofDagEdge {
  from: string;
  to: string;
  relation: 'enables' | 'stalls' | 'pivots_to' | 'proves';
}

export interface DerivationStep {
  stepNumber: number;
  title: string;
  intuition: string;
  mathLatex: string;
  formalCheck: string;
  cognitiveMove: string;
}

export interface ReverseEngineerDossier {
  epochId: EpochId;
  solvedYear: number;
  solverName: string;
  breakthroughSummary: string;
  keyInsightLatex: string;
  cognitiveLeap: string;
  deadEnds: HistoricalDeadEnd[];
  dagNodes: ProofDagNode[];
  dagEdges: ProofDagEdge[];
  derivationSteps: DerivationStep[];
  historicalVsModernNote: string;
  verificationSummary: string;
}

export interface ContrastivePreferencePair {
  id: string;
  prompt: string;
  chosen: string;
  rejected: string;
  reason: string;
}

export interface TrainingSequence {
  id: string;
  kind: 'historical_derivation' | 'cognitive_pivot' | 'agent_trace' | 'dead_end_contrast';
  title: string;
  prompt: string;
  completion: string;
  fullText: string;
}

export interface TrainingCorpusBundle {
  epochId: EpochId;
  title: string;
  sequences: TrainingSequence[];
  preferencePairs: ContrastivePreferencePair[];
  jsonlLines: string[];
  dpoJsonlLines: string[];
  totalTokensEstimate: number;
}

export interface LockedVaultResponse {
  locked: true;
  epochId: EpochId;
  statusCode: 423;
  message: string;
  commitment: VaultCommitment;
  unlockRequirement: string;
}

export interface SessionDetailResponse {
  session: SessionRecord;
  epoch: EpochPublic;
  toolCalls: ToolCallEvent[];
  lemmas: LemmaNote[];
  lastVerification: VerificationResult | null;
}

export interface ReplayBundle {
  format: 'epochal-math-replay-v2';
  exportedAt: string;
  session: SessionRecord;
  epochTitle: string;
  toolCalls: ToolCallEvent[];
  lemmas: LemmaNote[];
  lastVerification: VerificationResult | null;
}

export type AgentStreamEvent =
  | { type: 'status'; phase: string; message: string }
  | { type: 'thought'; stepIndex: number; text: string }
  | { type: 'tool_start'; stepIndex: number; toolName: ToolName; args: Record<string, unknown> }
  | { type: 'tool_result'; event: ToolCallEvent }
  | { type: 'lemma'; lemma: LemmaNote }
  | { type: 'verification'; result: VerificationResult }
  | { type: 'unlocked'; session: SessionRecord; unlockReceipt: string }
  | { type: 'error'; message: string }
  | { type: 'done'; status: 'solved' | 'stopped' | 'max_turns' | 'error' };
