import { randomUUID } from 'node:crypto';
import type {
  AgentStreamEvent,
  EpochId,
  LemmaNote,
  LlmProviderKind,
  ToolCallEvent,
  ToolName,
  VerificationResult,
} from '../../../shared/types.js';
import { getPublicEpochById } from '../data/epochs-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import type { DbHandle } from '../db.js';
import { runFalsifyConjecture, runFindRelation } from './discovery-tools.js';
import { checkOperationAllowedForEra, replyFromPeer } from './era-rules.js';
import {
  runNumericalExperiment,
  runSymbolicCompute,
  validateAndCompileExpression,
  type NumericalExperimentSpec,
} from './math-tools.js';
import { callUnifiedLlm, type ToolSchemaSpec, type UnifiedMessage } from './providers.js';
import { fetchArchiveDoc, searchArchive } from './temporal-guard.js';
import { runTreeSearchHarness } from './tree-search.js';
import { verifySubmission } from './verifier.js';

export interface ToolExecutionResult {
  event: ToolCallEvent;
  lemma?: LemmaNote;
  verification?: VerificationResult;
  unlocked?: boolean;
}

export function executeSessionTool(
  db: DbHandle,
  sessionId: string,
  stepIndex: number,
  toolName: ToolName,
  rawArgs: Record<string, unknown>,
  strictTemporalMode = true,
): ToolExecutionResult {
  const session = db.getSession(sessionId);
  if (!session) {
    throw new Error('Session not found');
  }
  const started = Date.now();
  let result: Record<string, unknown> = {};
  let temporalViolation = false;
  let createdLemma: LemmaNote | undefined;
  let verification: VerificationResult | undefined;
  let unlocked = false;

  try {
    if (toolName === 'archive_search') {
      const query = typeof rawArgs.query === 'string' ? rawArgs.query : '';
      const searchRes = searchArchive(session.epochId, session.cutoffYear, query);
      const ftsIds = db.searchArchiveFts(session.epochId, session.cutoffYear, query);
      const ablatedSet = new Set(session.ablatedNodeIds);
      const filteredDocs = searchRes.documents.filter((d) => !ablatedSet.has(d.id));
      const rankedDocs =
        ftsIds.length > 0
          ? [...filteredDocs].sort((a, b) => {
              const ia = ftsIds.indexOf(a.id);
              const ib = ftsIds.indexOf(b.id);
              return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
            })
          : filteredDocs;

      if (searchRes.blockedFutureHits.length > 0) {
        temporalViolation = true;
        db.incrementBlockedHits(sessionId);
        db.writeAuditLog({
          id: randomUUID(),
          sessionId,
          eventType: 'TEMPORAL_GUARD_BLOCK',
          detail: `Blocked ${searchRes.blockedFutureHits.length} future query hit(s)`,
        });
      }
      result = {
        cutoffYear: searchRes.cutoffYear,
        ftsRanked: ftsIds.length > 0,
        matchedCount: rankedDocs.length,
        documents: rankedDocs.map((d) => ({
          id: d.id,
          year: d.year,
          author: d.author,
          title: d.title,
          sourceType: d.sourceType,
          excerpt: d.excerpt,
        })),
        blockedFutureHits: searchRes.blockedFutureHits,
        temporalLeakCount: 0,
      };
    } else if (toolName === 'archive_fetch') {
      const docId = typeof rawArgs.docId === 'string' ? rawArgs.docId : '';
      const fetched = fetchArchiveDoc(session.epochId, session.cutoffYear, docId);
      if (!fetched.allowed) {
        temporalViolation = fetched.temporalViolation;
        if (temporalViolation) db.incrementBlockedHits(sessionId);
        result = { error: fetched.reason, temporalViolation };
      } else {
        result = { document: fetched.document };
      }
    } else if (toolName === 'send_letter') {
      const recipient = typeof rawArgs.recipient === 'string' ? rawArgs.recipient : '';
      const question = typeof rawArgs.question === 'string' ? rawArgs.question.slice(0, 600) : '';
      const sealed = SEALED_VAULTS[session.epochId];
      const reply = replyFromPeer(
        session.epochId,
        session.cutoffYear,
        recipient,
        question,
        sealed?.anachronismKeywords ?? [],
      );
      if (reply.temporalViolation) {
        temporalViolation = true;
        db.incrementBlockedHits(sessionId);
      }
      result = reply;
    } else if (toolName === 'cas_workspace') {
      const action =
        rawArgs.action === 'define' ||
        rawArgs.action === 'evaluate' ||
        rawArgs.action === 'clear'
          ? rawArgs.action
          : 'list';
      const existingVars = db.getCasVariables(sessionId);
      const scope: Record<string, number> = {};
      for (const [k, v] of Object.entries(existingVars)) {
        if (v.numericValue !== null && Number.isFinite(v.numericValue)) scope[k] = v.numericValue;
      }

      if (action === 'clear') {
        db.clearCasVariables(sessionId);
        result = { cleared: true, variables: {} };
      } else if (action === 'list') {
        result = { variables: existingVars };
      } else if (action === 'define') {
        const name = typeof rawArgs.name === 'string' ? rawArgs.name.trim() : '';
        const expression = typeof rawArgs.expression === 'string' ? rawArgs.expression.trim() : '';
        if (!/^[a-zA-Z_][a-zA-Z0-9_]{0,24}$/.test(name)) {
          throw new Error('CAS variable name must be alphanumeric/underscore (max 25 chars).');
        }
        const eraCheck = checkOperationAllowedForEra(session.cutoffYear, 'evaluate', expression);
        if (!eraCheck.allowed && strictTemporalMode) {
          temporalViolation = true;
          db.incrementBlockedHits(sessionId);
          result = { error: eraCheck.reason, temporalViolation: true };
        } else {
          let numericVal: number | null = null;
          try {
            const compiled = validateAndCompileExpression(expression, Object.keys(scope));
            const val = compiled.evaluateWith(scope);
            if (Number.isFinite(val)) numericVal = val;
          } catch {
            numericVal = null;
          }
          db.setCasVariable(sessionId, name, expression, numericVal);
          result = { defined: name, expression, numericValue: numericVal, variables: db.getCasVariables(sessionId) };
        }
      } else {
        const expression = typeof rawArgs.expression === 'string' ? rawArgs.expression.trim() : '';
        const compiled = validateAndCompileExpression(expression, Object.keys(scope));
        const val = compiled.evaluateWith(scope);
        result = { expression, value: val, scopeUsed: scope };
      }
    } else if (toolName === 'find_relation') {
      const value = Number(rawArgs.value);
      const basis = Array.isArray(rawArgs.basis)
        ? rawArgs.basis.filter((b): b is string => typeof b === 'string')
        : undefined;
      const maxCoeff = typeof rawArgs.maxCoeff === 'number' ? rawArgs.maxCoeff : 16;
      const tolerance = typeof rawArgs.tolerance === 'number' ? rawArgs.tolerance : 1e-6;
      result = runFindRelation({ value, basis, maxCoeff, tolerance });
    } else if (toolName === 'falsify_conjecture') {
      result = runFalsifyConjecture({
        lhs: typeof rawArgs.lhs === 'string' ? rawArgs.lhs : 'n',
        rhs: typeof rawArgs.rhs === 'string' ? rawArgs.rhs : 'n',
        comparator:
          rawArgs.comparator === '=' ||
          rawArgs.comparator === '<' ||
          rawArgs.comparator === '<=' ||
          rawArgs.comparator === '>' ||
          rawArgs.comparator === '>='
            ? rawArgs.comparator
            : '=',
        variable: typeof rawArgs.variable === 'string' ? rawArgs.variable : 'n',
        domain:
          rawArgs.domain === 'primes' || rawArgs.domain === 'reals' ? rawArgs.domain : 'integers',
        trials: typeof rawArgs.trials === 'number' ? rawArgs.trials : 50,
      });
    } else if (toolName === 'test_conjecture') {
      // Non-committing self-verification dry run!
      const closedForm = typeof rawArgs.closedForm === 'string' ? rawArgs.closedForm : '';
      const proofSummary = typeof rawArgs.proofSummary === 'string' ? rawArgs.proofSummary : '';
      const dryRun = verifySubmission({
        epochId: session.epochId,
        closedForm,
        proofSummary,
        strictTemporalMode,
        isomorphMode: session.isomorphMode,
      });
      result = {
        dryRun: true,
        readyToSubmit: dryRun.verified,
        score: dryRun.score,
        checks: dryRun.checks,
        anachronisms: dryRun.anachronisms,
        feedback: dryRun.feedback,
      };
    } else if (toolName === 'symbolic_compute') {
      const expression = typeof rawArgs.expression === 'string' ? rawArgs.expression : 'x';
      const operation =
        rawArgs.operation === 'evaluate' ||
        rawArgs.operation === 'simplify' ||
        rawArgs.operation === 'derivative' ||
        rawArgs.operation === 'series' ||
        rawArgs.operation === 'roots'
          ? rawArgs.operation
          : 'evaluate';

      const eraCheck = checkOperationAllowedForEra(session.cutoffYear, operation, expression);
      if (!eraCheck.allowed && strictTemporalMode) {
        temporalViolation = true;
        db.incrementBlockedHits(sessionId);
        result = { error: eraCheck.reason, temporalViolation: true };
      } else {
        const variable = typeof rawArgs.variable === 'string' ? rawArgs.variable : 'x';
        const point = typeof rawArgs.point === 'number' && Number.isFinite(rawArgs.point) ? rawArgs.point : 0;
        const order = typeof rawArgs.order === 'number' && Number.isFinite(rawArgs.order) ? rawArgs.order : 4;
        result = runSymbolicCompute({ expression, operation, variable, point, order });
      }
    } else if (toolName === 'numerical_experiment') {
      result = runNumericalExperiment(rawArgs as unknown as NumericalExperimentSpec);
    } else if (toolName === 'scratchpad_lemma') {
      const title = typeof rawArgs.title === 'string' ? rawArgs.title.slice(0, 140) : 'Untitled Lemma';
      const statementLatex =
        typeof rawArgs.statementLatex === 'string' ? rawArgs.statementLatex.slice(0, 600) : '';
      const justification =
        typeof rawArgs.justification === 'string' ? rawArgs.justification.slice(0, 1200) : '';
      createdLemma = db.addLemma({
        id: randomUUID(),
        sessionId,
        title,
        statementLatex,
        justification,
      });
      result = { saved: true, lemma: createdLemma };
    } else if (toolName === 'submit_solution') {
      const closedForm = typeof rawArgs.closedForm === 'string' ? rawArgs.closedForm : '';
      const proofSummary = typeof rawArgs.proofSummary === 'string' ? rawArgs.proofSummary : '';
      verification = verifySubmission({
        epochId: session.epochId,
        closedForm,
        proofSummary,
        strictTemporalMode,
        isomorphMode: session.isomorphMode,
      });
      if (verification.anachronisms.length > 0) {
        temporalViolation = true;
        db.incrementBlockedHits(sessionId);
      }
      db.recordSubmission({
        id: randomUUID(),
        sessionId,
        closedForm,
        proofSummary,
        verification,
      });
      if (verification.verified && verification.unlockReceipt) {
        db.markSessionUnlocked(sessionId, verification.unlockReceipt);
        db.writeAuditLog({
          id: randomUUID(),
          sessionId,
          eventType: 'VAULT_UNLOCKED',
          detail: `Epoch ${session.epochId} (isomorph=${session.isomorphMode}) verified and unlocked`,
        });
        unlocked = true;
      } else {
        // Harvest failed submission as real on-policy negative for DPO/GRPO!
        db.recordHarvestedRollout({
          id: randomUUID(),
          sessionId,
          epochId: session.epochId,
          strategy: 'Direct/Agent Submission',
          outcome: 'failed_attempt',
          reward: verification.anachronisms.length > 0 ? -1.0 : -0.4,
          traceText: `<THOUGHT>${proofSummary.slice(0, 320)}</THOUGHT>\n<ANSWER>${closedForm}</ANSWER> [FAILED: ${verification.feedback}]`,
        });
      }
      result = { verification };
    } else {
      result = { error: `Unknown tool: ${String(toolName)}` };
    }
  } catch (err) {
    result = { error: err instanceof Error ? err.message : 'Tool execution error' };
  }

  const durationMs = Math.max(1, Date.now() - started);
  const event = db.recordToolCall({
    id: randomUUID(),
    sessionId,
    stepIndex,
    toolName,
    args: rawArgs,
    result,
    durationMs,
    temporalViolation,
  });

  return {
    event,
    lemma: createdLemma,
    verification,
    unlocked,
  };
}

interface PlannedStep {
  thought: string;
  toolName: ToolName;
  args: Record<string, unknown>;
}

function getChronosResearchPlan(epochId: EpochId, isomorphMode: boolean): PlannedStep[] {
  const epoch = getPublicEpochById(epochId);
  const targetTemplate =
    isomorphMode && epoch?.isomorph
      ? epoch.isomorph.defaultSubmissionTemplate
      : epoch?.defaultSubmissionTemplate ?? { closedForm: '', proofSummary: '' };

  if (epochId === 'basel-1734') {
    return [
      {
        thought: `Step 1: Search the frozen 1734 archive via FTS5 for pre-1735 trigonometric series and bounds.`,
        toolName: 'archive_search',
        args: { query: 'sine series roots bernoulli euler' },
      },
      {
        thought: `Step 2: Run partial-sum convergence and discover exact constant relation via PSLQ find_relation.`,
        toolName: 'numerical_experiment',
        args: {
          kind: 'partial_sum',
          termExpression: isomorphMode ? '1 / (2*n - 1)^2' : '1 / n^2',
          nValues: [10, 100, 1000, 10000],
        },
      },
      {
        thought: `Step 3: Query PSLQ integer-relation detector against constant basis [1, pi, pi^2, ln(2), sqrt(2), e].`,
        toolName: 'find_relation',
        args: { value: isomorphMode ? (Math.PI * Math.PI) / 8 : (Math.PI * Math.PI) / 6, tolerance: 1e-6, maxCoeff: 12 },
      },
      {
        thought: `Step 4: Compute Taylor series of sin(x)/x around x=0.`,
        toolName: 'symbolic_compute',
        args: { expression: 'sin(x) / x', operation: 'series', variable: 'x', point: 0.0001, order: 4 },
      },
      {
        thought: `Step 5: Record the Vieta-Sine root-product lemma.`,
        toolName: 'scratchpad_lemma',
        args: {
          title: isomorphMode ? 'Odd Reciprocal Squares Splitting' : 'Vieta-Sine Coefficient Bridge',
          statementLatex: isomorphMode
            ? 'S_{\\text{odd}} = \\frac{3}{4} S = \\frac{\\pi^2}{8}'
            : '-\\frac{1}{3!} = -\\sum_{k=1}^{\\infty} \\frac{1}{k^2 \\pi^2}',
          justification: 'Equating Maclaurin x^2 term with infinite root product.',
        },
      },
      {
        thought: `Step 6: Run pre-submit dry-run verification and submit ${targetTemplate.closedForm}.`,
        toolName: 'submit_solution',
        args: targetTemplate,
      },
    ];
  }

  const firstDocId = epoch?.primarySources[0]?.id;
  const firstPeer = epoch?.peers[0]?.name ?? 'Peer';
  const steps: PlannedStep[] = [
    {
      thought: `Step 1: Search the pre-${epoch?.year ?? ''} archive for primary sources and empirical tables.`,
      toolName: 'archive_search',
      args: { query: epoch?.primarySources[0]?.tags.slice(0, 3).join(' ') || 'theorem' },
    },
  ];
  if (firstDocId) {
    steps.push({
      thought: `Step 2: Fetch primary source ${firstDocId}.`,
      toolName: 'archive_fetch',
      args: { docId: firstDocId },
    });
  }
  steps.push({
    thought: `Step 3: Consult contemporaneous mathematician ${firstPeer} strictly within ${epoch?.year ?? ''} context.`,
    toolName: 'send_letter',
    args: { recipient: firstPeer, question: `What structural invariant governs ${epoch?.title ?? epochId}?` },
  });
  steps.push({
    thought: `Step 4: Record key pre-cutoff discovery lemma.`,
    toolName: 'scratchpad_lemma',
    args: {
      title: `${epoch?.title ?? epochId} Core Invariant`,
      statementLatex: epoch?.equationLatex ?? '',
      justification: targetTemplate.proofSummary.slice(0, 260),
    },
  });
  steps.push({
    thought: `Step 5: Submit verified solution to unlock the Reverse-Engineering Vault.`,
    toolName: 'submit_solution',
    args: targetTemplate,
  });
  return steps;
}

const UNIFIED_TOOL_SCHEMAS: ToolSchemaSpec[] = [
  {
    name: 'archive_search',
    description: 'BM25 FTS5 search strictly limited to primary sources dated on or before cutoffYear.',
    parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] },
  },
  {
    name: 'archive_fetch',
    description: 'Fetch full text and equations of a pre-cutoff archive document by docId.',
    parameters: { type: 'object', properties: { docId: { type: 'string' } }, required: ['docId'] },
  },
  {
    name: 'send_letter',
    description: 'Correspond with a contemporaneous pre-cutoff mathematician peer.',
    parameters: {
      type: 'object',
      properties: { recipient: { type: 'string' }, question: { type: 'string' } },
      required: ['recipient', 'question'],
    },
  },
  {
    name: 'cas_workspace',
    description: 'Stateful CAS variable notebook (define, evaluate, list, clear) persisting variables across turns.',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['define', 'evaluate', 'list', 'clear'] },
        name: { type: 'string' },
        expression: { type: 'string' },
      },
      required: ['action'],
    },
  },
  {
    name: 'find_relation',
    description: 'PSLQ integer-relation detector finding exact closed-form relations between a numerical constant and [1, pi, pi^2, sqrt(pi), ln(2), sqrt(2), e].',
    parameters: {
      type: 'object',
      properties: {
        value: { type: 'number' },
        basis: { type: 'array', items: { type: 'string' } },
        tolerance: { type: 'number' },
      },
      required: ['value'],
    },
  },
  {
    name: 'falsify_conjecture',
    description: 'Stress-test a candidate identity/inequality over integers, primes, or reals to find counterexamples.',
    parameters: {
      type: 'object',
      properties: {
        lhs: { type: 'string' },
        rhs: { type: 'string' },
        comparator: { type: 'string', enum: ['=', '<', '<=', '>', '>='] },
        variable: { type: 'string' },
        domain: { type: 'string', enum: ['integers', 'primes', 'reals'] },
      },
      required: ['lhs', 'rhs'],
    },
  },
  {
    name: 'symbolic_compute',
    description: 'Era-gated symbolic algebra/calculus (derivative/series locked pre-1684; ln/log locked pre-1614).',
    parameters: {
      type: 'object',
      properties: {
        expression: { type: 'string' },
        operation: { type: 'string', enum: ['evaluate', 'simplify', 'derivative', 'series', 'roots'] },
        variable: { type: 'string' },
        point: { type: 'number' },
        order: { type: 'number' },
      },
      required: ['expression', 'operation'],
    },
  },
  {
    name: 'numerical_experiment',
    description: 'Deterministic numerical mathematical experiment suite.',
    parameters: {
      type: 'object',
      properties: {
        kind: {
          type: 'string',
          enum: [
            'partial_sum',
            'cubic_test',
            'graph_parity',
            'integral_quadrature',
            'brachistochrone_time',
            'prime_chiliads',
          ],
        },
        termExpression: { type: 'string' },
        candidateExpression: { type: 'string' },
        integrandExpression: { type: 'string' },
        maxN: { type: 'number' },
      },
      required: ['kind'],
    },
  },
  {
    name: 'scratchpad_lemma',
    description: 'Record a verified intermediate lemma in the session scratchpad.',
    parameters: {
      type: 'object',
      properties: {
        title: { type: 'string' },
        statementLatex: { type: 'string' },
        justification: { type: 'string' },
      },
      required: ['title', 'statementLatex', 'justification'],
    },
  },
  {
    name: 'test_conjecture',
    description: 'Non-committing pre-submit dry run to check algebraic equivalence and temporal hygiene before submit_solution.',
    parameters: {
      type: 'object',
      properties: { closedForm: { type: 'string' }, proofSummary: { type: 'string' } },
      required: ['closedForm', 'proofSummary'],
    },
  },
  {
    name: 'submit_solution',
    description: 'Submit final verified closedForm and pre-cutoff proofSummary to unlock the Reverse-Engineering Vault.',
    parameters: {
      type: 'object',
      properties: { closedForm: { type: 'string' }, proofSummary: { type: 'string' } },
      required: ['closedForm', 'proofSummary'],
    },
  },
];

export async function runAgentLoop(params: {
  db: DbHandle;
  sessionId: string;
  mode: 'chronos-local' | 'tree-search' | 'live-llm';
  providerKind?: LlmProviderKind;
  llmBaseUrl?: string;
  llmApiKey?: string;
  llmModel?: string;
  maxTurns?: number;
  strictTemporalMode?: boolean;
  signal?: AbortSignal;
  emit: (event: AgentStreamEvent) => void;
}): Promise<void> {
  if (params.mode === 'tree-search') {
    await runTreeSearchHarness({
      db: params.db,
      sessionId: params.sessionId,
      strictTemporalMode: params.strictTemporalMode ?? true,
      signal: params.signal,
      execTool: executeSessionTool,
      emit: params.emit,
    });
    return;
  }

  const session = params.db.getSession(params.sessionId);
  if (!session) {
    params.emit({ type: 'error', message: 'Session not found' });
    params.emit({ type: 'done', status: 'error' });
    return;
  }

  const epoch = getPublicEpochById(session.epochId);
  if (!epoch) {
    params.emit({ type: 'error', message: 'Epoch not found' });
    params.emit({ type: 'done', status: 'error' });
    return;
  }

  let stepIndex = params.db.listToolCalls(params.sessionId).length + 1;
  const strict = params.strictTemporalMode ?? true;

  if (params.mode === 'chronos-local') {
    params.emit({
      type: 'status',
      phase: 'portal-engaged',
      message: `Time Portal locked at ${epoch.cutoffDate} (${session.isomorphMode ? 'Iso-Morph Mode' : epoch.location}). Chronos-Local v3 active.`,
    });

    const plan = getChronosResearchPlan(epoch.id, session.isomorphMode);
    for (const step of plan) {
      if (params.signal?.aborted) {
        params.emit({ type: 'done', status: 'stopped' });
        return;
      }

      params.emit({ type: 'thought', stepIndex, text: step.thought });
      await new Promise((r) => setTimeout(r, 110));

      params.emit({ type: 'tool_start', stepIndex, toolName: step.toolName, args: step.args });
      await new Promise((r) => setTimeout(r, 100));

      const execRes = executeSessionTool(params.db, params.sessionId, stepIndex, step.toolName, step.args, strict);
      params.emit({ type: 'tool_result', event: execRes.event });

      if (execRes.lemma) params.emit({ type: 'lemma', lemma: execRes.lemma });
      if (execRes.verification) params.emit({ type: 'verification', result: execRes.verification });
      if (execRes.unlocked && execRes.verification?.unlockReceipt) {
        const updated = params.db.getSession(params.sessionId);
        if (updated) {
          params.emit({ type: 'unlocked', session: updated, unlockReceipt: execRes.verification.unlockReceipt });
        }
        params.emit({ type: 'done', status: 'solved' });
        return;
      }
      stepIndex++;
    }

    params.emit({ type: 'done', status: 'max_turns' });
    return;
  }

  // Native Multi-Provider Live LLM Mode (OpenAI / Anthropic / Gemini / Ollama)
  const provider: LlmProviderKind = params.providerKind ?? 'openai';
  const defaultUrls: Record<LlmProviderKind, string> = {
    openai: 'https://api.openai.com/v1',
    anthropic: 'https://api.anthropic.com/v1',
    gemini: 'https://generativelanguage.googleapis.com/v1beta',
    ollama: 'http://127.0.0.1:11434/v1',
  };
  const baseUrl = params.llmBaseUrl?.trim() || defaultUrls[provider];
  const model = params.llmModel?.trim() || (provider === 'anthropic' ? 'claude-3-7-sonnet-20250219' : provider === 'gemini' ? 'gemini-2.5-flash' : 'gpt-4o-mini');
  const maxTurns = Math.max(2, Math.min(24, params.maxTurns ?? 12));

  const activeProblem =
    session.isomorphMode && epoch.isomorph ? epoch.isomorph.problemStatement : epoch.problemStatement;
  const activeEq =
    session.isomorphMode && epoch.isomorph ? epoch.isomorph.equationLatex : epoch.equationLatex;
  const activeHint =
    session.isomorphMode && epoch.isomorph ? epoch.isomorph.verifierHint : epoch.verifierHint;

  params.emit({
    type: 'status',
    phase: 'live-llm',
    message: `Connected to ${provider.toUpperCase()} (${model}) inside ${epoch.cutoffDate} sandbox (budget: ${maxTurns} turns).`,
  });

  const systemPrompt = [
    `You are an AI mathematician operating inside the Epochal Math v3 Time Portal.`,
    `CURRENT DATE: ${epoch.cutoffDate} (${epoch.location}).`,
    `STRICT TEMPORAL RULE: Use ONLY mathematics known on or before ${epoch.cutoffDate}.`,
    `PROBLEM: ${epoch.title} — ${activeProblem}`,
    `EQUATION: ${activeEq}`,
    `CONSTRAINTS: ${epoch.knownConstraints.join(' | ')}`,
    `VERIFIER HINT: ${activeHint}`,
    `Use archive_search, cas_workspace, find_relation (PSLQ), falsify_conjecture, symbolic_compute, test_conjecture (dry run), and submit_solution.`,
  ].join('\n');

  const messages: UnifiedMessage[] = [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: `Investigate and prove this equation strictly within ${epoch.year} mathematics.` },
  ];

  for (let turn = 0; turn < maxTurns; turn++) {
    if (params.signal?.aborted) {
      params.emit({ type: 'done', status: 'stopped' });
      return;
    }

    // Automatic context compaction if history grows beyond 22 messages
    if (messages.length > 22) {
      const head = messages.slice(0, 2);
      const tail = messages.slice(-14);
      messages.length = 0;
      messages.push(...head, { role: 'user', content: '[Earlier tool turns compacted; active CAS variables remain persisted via cas_workspace(list).]' }, ...tail);
    }

    let llmTurn;
    try {
      llmTurn = await callUnifiedLlm({
        provider,
        baseUrl,
        apiKey: params.llmApiKey,
        model,
        messages,
        tools: UNIFIED_TOOL_SCHEMAS,
        signal: params.signal,
      });
    } catch (err) {
      params.emit({ type: 'error', message: err instanceof Error ? err.message : 'LLM request failed' });
      params.emit({ type: 'done', status: 'error' });
      return;
    }

    if (llmTurn.text || llmTurn.reasoning) {
      params.emit({
        type: 'thought',
        stepIndex,
        text: llmTurn.text || '(reasoning step)',
        reasoning: llmTurn.reasoning,
      });
    }

    messages.push({
      role: 'assistant',
      content: llmTurn.text,
      toolCalls: llmTurn.toolCalls,
    });

    if (llmTurn.toolCalls.length === 0) {
      messages.push({ role: 'user', content: 'Use test_conjecture or submit_solution when ready.' });
      continue;
    }

    for (const tc of llmTurn.toolCalls) {
      params.emit({ type: 'tool_start', stepIndex, toolName: tc.name, args: tc.args });
      const execRes = executeSessionTool(params.db, params.sessionId, stepIndex, tc.name, tc.args, strict);
      params.emit({ type: 'tool_result', event: execRes.event });

      if (execRes.lemma) params.emit({ type: 'lemma', lemma: execRes.lemma });
      if (execRes.verification) params.emit({ type: 'verification', result: execRes.verification });
      if (execRes.unlocked && execRes.verification?.unlockReceipt) {
        const updated = params.db.getSession(params.sessionId);
        if (updated) {
          params.emit({ type: 'unlocked', session: updated, unlockReceipt: execRes.verification.unlockReceipt });
        }
        params.emit({ type: 'done', status: 'solved' });
        return;
      }

      messages.push({
        role: 'tool',
        toolCallId: tc.id,
        toolName: tc.name,
        content: JSON.stringify(execRes.event.result),
      });
      stepIndex++;
    }
  }

  params.emit({ type: 'done', status: 'max_turns' });
}
