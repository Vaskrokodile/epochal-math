import { randomUUID } from 'node:crypto';
import type {
  AgentStreamEvent,
  EpochId,
  LemmaNote,
  ToolCallEvent,
  ToolName,
  VerificationResult,
} from '../../../shared/types.js';
import { getPublicEpochById } from '../data/epochs-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import type { DbHandle } from '../db.js';
import { checkOperationAllowedForEra, replyFromPeer } from './era-rules.js';
import { runNumericalExperiment, runSymbolicCompute, type NumericalExperimentSpec } from './math-tools.js';
import { fetchArchiveDoc, searchArchive } from './temporal-guard.js';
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
      // Enrich ranking with SQLite FTS5 BM25 pre-cutoff IDs if matched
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
          detail: `Blocked ${searchRes.blockedFutureHits.length} future query hit(s) on query="${query.slice(0, 80)}"`,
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
        if (temporalViolation) {
          db.incrementBlockedHits(sessionId);
          db.writeAuditLog({
            id: randomUUID(),
            sessionId,
            eventType: 'TEMPORAL_FETCH_BLOCK',
            detail: fetched.reason,
          });
        }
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
        thought: `Step 2: Write a contemporaneous letter to Daniel Bernoulli in 1734 asking about the odd/full reciprocal squares.`,
        toolName: 'send_letter',
        args: {
          recipient: 'Daniel Bernoulli',
          question: isomorphMode
            ? 'How do the odd reciprocal squares relate to the full series sum(1/n^2) and sin(x)/x roots?'
            : 'How might Newton’s sine power series and Vieta roots connect pi to sum(1/n^2)?',
        },
      },
      {
        thought: `Step 3: Run partial-sum numerical convergence up to N=10000.`,
        toolName: 'numerical_experiment',
        args: {
          kind: 'partial_sum',
          termExpression: isomorphMode ? '1 / (2*n - 1)^2' : '1 / n^2',
          nValues: [10, 100, 1000, 10000],
        },
      },
      {
        thought: `Step 4: Compute Taylor series of sin(x)/x around x=0 (calculus is available post-1684).`,
        toolName: 'symbolic_compute',
        args: { expression: 'sin(x) / x', operation: 'series', variable: 'x', point: 0.0001, order: 4 },
      },
      {
        thought: `Step 5: Record the Vieta-Sine root-product lemma.`,
        toolName: 'scratchpad_lemma',
        args: {
          title: isomorphMode ? 'Odd Reciprocal Squares Splitting' : 'Vieta-Sine Coefficient Bridge',
          statementLatex: isomorphMode
            ? 'S_{\\text{odd}} = \\frac{3}{4} S = \\frac{3}{4}\\cdot\\frac{\\pi^2}{6} = \\frac{\\pi^2}{8}'
            : '-\\frac{1}{3!} = -\\sum_{k=1}^{\\infty} \\frac{1}{k^2 \\pi^2}',
          justification: 'Equating Maclaurin x^2 term with infinite root product.',
        },
      },
      {
        thought: `Step 6: Submit verified closed form ${targetTemplate.closedForm}.`,
        toolName: 'submit_solution',
        args: targetTemplate,
      },
    ];
  }

  if (epochId === 'depressed-cubic-1535') {
    return [
      {
        thought: 'Step 1: Search the pre-1535 Venice/Bologna archive for cube splitting identities.',
        toolName: 'archive_search',
        args: { query: 'binomial cube splitting fior' },
      },
      {
        thought: 'Step 2: Correspond with Maestro Zuanne in Venice (1535) about decoupling the linear term.',
        toolName: 'send_letter',
        args: {
          recipient: 'Maestro Zuanne',
          question: 'How does splitting x = u - v eliminate the linear term via 3uv?',
        },
      },
      {
        thought: 'Step 3: Numerically verify the candidate radical formula across canonical (p, q) pairs.',
        toolName: 'numerical_experiment',
        args: {
          kind: 'cubic_test',
          candidateExpression: 'cbrt(q/2 + sqrt((q/2)^2 + (p/3)^3)) + cbrt(q/2 - sqrt((q/2)^2 + (p/3)^3))',
        },
      },
      {
        thought: 'Step 4: Record the two-variable decoupling lemma.',
        toolName: 'scratchpad_lemma',
        args: {
          title: 'Two-Variable Cubic Split',
          statementLatex: 'x = u - v \\implies u^3 - v^3 + (p - 3uv)(u - v) = q',
          justification: 'Choosing the cross-term gauge collapses the cubic into a quadratic in u^3.',
        },
      },
      {
        thought: `Step 5: Submit verified general formula.`,
        toolName: 'submit_solution',
        args: targetTemplate,
      },
    ];
  }

  if (epochId === 'konigsberg-1735') {
    const isoEdges: Array<[string, string]> = [
      ['A', 'B'], ['A', 'B'], ['A', 'C'], ['A', 'D'],
      ['B', 'C'], ['B', 'E'], ['C', 'D'], ['D', 'E'],
    ];
    return [
      {
        thought: 'Step 1: Search the August 1735 archive for bridge incidence and parity notes.',
        toolName: 'archive_search',
        args: { query: 'bridges ehler parity sequence' },
      },
      {
        thought: 'Step 2: Write to Carl Ehler in Danzig about degree parity across landmasses.',
        toolName: 'send_letter',
        args: { recipient: 'Carl Ehler', question: 'Does odd/even bridge parity govern whether a walk exists?' },
      },
      {
        thought: `Step 3: Run multigraph degree parity analysis (${isomorphMode ? '5-district iso-variant' : 'Königsberg 7-bridge graph'}).`,
        toolName: 'numerical_experiment',
        args: isomorphMode ? { kind: 'graph_parity', edges: isoEdges } : { kind: 'graph_parity' },
      },
      {
        thought: 'Step 4: Record the entry/exit pairing parity invariant.',
        toolName: 'scratchpad_lemma',
        args: {
          title: 'Odd-Degree Endpoint Parity Law',
          statementLatex: '|V_{\\text{odd}}| \\in \\{0, 2\\}',
          justification: 'Every intermediate region pairs entry + exit bridges (even degree).',
        },
      },
      {
        thought: 'Step 5: Submit verified walk conclusion and parity law.',
        toolName: 'submit_solution',
        args: targetTemplate,
      },
    ];
  }

  // General high-craft research plan for Gaussian, Brachistochrone, Prime Density, and the 4 new epochs!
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

  if (epochId === 'gaussian-integral-1778') {
    steps.push({
      thought: 'Step 4: Run Simpson quadrature on the exponential bell curve.',
      toolName: 'numerical_experiment',
      args: {
        kind: 'integral_quadrature',
        integrandExpression: isomorphMode ? 'exp(-4*x^2)' : 'exp(-x^2)',
        limit: 8,
        subdivisions: 1000,
      },
    });
  } else if (epochId === 'brachistochrone-1696') {
    steps.push({
      thought: 'Step 4: Benchmark descent times across straight line, parabola, circle, and cycloid.',
      toolName: 'numerical_experiment',
      args: { kind: 'brachistochrone_time', endX: 3.14159265, endY: 2 },
    });
  } else if (epochId === 'prime-density-1792') {
    steps.push({
      thought: 'Step 4: Run prime sieve chiliad analysis up to 100,000.',
      toolName: 'numerical_experiment',
      args: { kind: 'prime_chiliads', maxN: 100000 },
    });
  } else if (epochId === 'polyhedron-1750') {
    steps.push({
      thought: 'Step 4: Evaluate V - E + F across Platonic solids symbolically.',
      toolName: 'symbolic_compute',
      args: { expression: '20 - 30 + 12', operation: 'evaluate' },
    });
  } else if (epochId === 'quadratic-reciprocity-1785') {
    steps.push({
      thought: 'Step 4: Verify (-1)^(((p-1)/2)*((q-1)/2)) at p=3, q=7.',
      toolName: 'symbolic_compute',
      args: { expression: '(-1)^(((3-1)/2)*((7-1)/2))', operation: 'evaluate' },
    });
  }

  steps.push({
    thought: `Step ${steps.length + 1}: Record key pre-cutoff discovery lemma.`,
    toolName: 'scratchpad_lemma',
    args: {
      title: `${epoch?.title ?? epochId} Core Invariant`,
      statementLatex: epoch?.equationLatex ?? '',
      justification: targetTemplate.proofSummary.slice(0, 260),
    },
  });

  steps.push({
    thought: `Step ${steps.length + 1}: Submit verified solution to unlock the Reverse-Engineering Vault.`,
    toolName: 'submit_solution',
    args: targetTemplate,
  });

  return steps;
}

function validateLlmBaseUrl(rawUrl: string): string {
  const url = new URL(rawUrl);
  const isLocal = url.hostname === '127.0.0.1' || url.hostname === 'localhost';
  if (url.protocol === 'https:') {
    if (/^(10\.|172\.(1[6-9]|2\d|3[01])\.|192\.168\.|169\.254\.)/.test(url.hostname)) {
      throw new Error('Blocked private network URL for LLM provider.');
    }
    return url.toString().replace(/\/+$/, '');
  }
  if (url.protocol === 'http:' && isLocal) {
    return url.toString().replace(/\/+$/, '');
  }
  throw new Error('LLM base URL must use https:// (or http://localhost / http://127.0.0.1 for local models).');
}

const OPENAI_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'archive_search',
      description: 'Search primary mathematical documents strictly dated on or before the epoch cutoff year (FTS5 BM25).',
      parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'archive_fetch',
      description: 'Fetch full text and equations of a pre-cutoff archive document by docId.',
      parameters: { type: 'object', properties: { docId: { type: 'string' } }, required: ['docId'] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'send_letter',
      description: 'Correspond with a contemporaneous pre-cutoff mathematician peer for hints or counterexamples.',
      parameters: {
        type: 'object',
        properties: { recipient: { type: 'string' }, question: { type: 'string' } },
        required: ['recipient', 'question'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'symbolic_compute',
      description: 'Run era-gated symbolic algebra/calculus (derivative & series locked prior to 1684; ln/log locked prior to 1614).',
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
  },
  {
    type: 'function',
    function: {
      name: 'numerical_experiment',
      description: 'Run deterministic numerical mathematical experiments.',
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
  },
  {
    type: 'function',
    function: {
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
  },
  {
    type: 'function',
    function: {
      name: 'submit_solution',
      description: 'Submit final closedForm expression and pre-cutoff proofSummary to unlock the Reverse-Engineering Vault.',
      parameters: {
        type: 'object',
        properties: { closedForm: { type: 'string' }, proofSummary: { type: 'string' } },
        required: ['closedForm', 'proofSummary'],
      },
    },
  },
];

export async function runAgentLoop(params: {
  db: DbHandle;
  sessionId: string;
  mode: 'chronos-local' | 'live-llm';
  llmBaseUrl?: string;
  llmApiKey?: string;
  llmModel?: string;
  strictTemporalMode?: boolean;
  signal?: AbortSignal;
  emit: (event: AgentStreamEvent) => void;
}): Promise<void> {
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

  const existingCalls = params.db.listToolCalls(params.sessionId);
  let stepIndex = existingCalls.length + 1;
  const strict = params.strictTemporalMode ?? true;

  if (params.mode === 'chronos-local') {
    params.emit({
      type: 'status',
      phase: 'portal-engaged',
      message: `Time Portal locked at ${epoch.cutoffDate} (${session.isomorphMode ? 'Iso-Morph Anti-Memorization Mode' : epoch.location}).`,
    });

    const plan = getChronosResearchPlan(epoch.id, session.isomorphMode);
    for (const step of plan) {
      if (params.signal?.aborted) {
        params.emit({ type: 'done', status: 'stopped' });
        return;
      }

      params.emit({ type: 'thought', stepIndex, text: step.thought });
      await new Promise((r) => setTimeout(r, 150));

      params.emit({ type: 'tool_start', stepIndex, toolName: step.toolName, args: step.args });
      await new Promise((r) => setTimeout(r, 130));

      const execRes = executeSessionTool(
        params.db,
        params.sessionId,
        stepIndex,
        step.toolName,
        step.args,
        strict,
      );

      params.emit({ type: 'tool_result', event: execRes.event });

      if (execRes.lemma) params.emit({ type: 'lemma', lemma: execRes.lemma });
      if (execRes.verification) params.emit({ type: 'verification', result: execRes.verification });
      if (execRes.unlocked && execRes.verification?.unlockReceipt) {
        const updated = params.db.getSession(params.sessionId);
        if (updated) {
          params.emit({
            type: 'unlocked',
            session: updated,
            unlockReceipt: execRes.verification.unlockReceipt,
          });
        }
        params.emit({ type: 'done', status: 'solved' });
        return;
      }

      stepIndex++;
    }

    params.emit({ type: 'done', status: 'max_turns' });
    return;
  }

  const baseUrlRaw = params.llmBaseUrl?.trim();
  if (!baseUrlRaw) {
    params.emit({
      type: 'error',
      message: 'Live LLM mode requires an OpenAI-compatible Base URL (or switch to Chronos-Local).',
    });
    params.emit({ type: 'done', status: 'error' });
    return;
  }

  let validatedBase: string;
  try {
    validatedBase = validateLlmBaseUrl(baseUrlRaw);
  } catch (err) {
    params.emit({ type: 'error', message: err instanceof Error ? err.message : 'Invalid LLM base URL' });
    params.emit({ type: 'done', status: 'error' });
    return;
  }

  const endpoint = validatedBase.endsWith('/chat/completions')
    ? validatedBase
    : `${validatedBase}/chat/completions`;
  const model = params.llmModel?.trim() || 'gpt-4o-mini';

  const activeProblem =
    session.isomorphMode && epoch.isomorph ? epoch.isomorph.problemStatement : epoch.problemStatement;
  const activeEq =
    session.isomorphMode && epoch.isomorph ? epoch.isomorph.equationLatex : epoch.equationLatex;
  const activeHint =
    session.isomorphMode && epoch.isomorph ? epoch.isomorph.verifierHint : epoch.verifierHint;

  params.emit({
    type: 'status',
    phase: 'live-llm',
    message: `Connected to ${model} inside ${epoch.cutoffDate} temporal sandbox.`,
  });

  const systemPrompt = [
    `You are an AI mathematician operating inside the Epochal Math Time Portal.`,
    `CURRENT DATE: ${epoch.cutoffDate} in ${epoch.location}.`,
    `STRICT TEMPORAL RULE: You may ONLY use mathematics known on or before ${epoch.cutoffDate}.`,
    `PROBLEM: ${epoch.title} — ${activeProblem}`,
    `EQUATION: ${activeEq}`,
    `CONSTRAINTS: ${epoch.knownConstraints.join(' | ')}`,
    `VERIFIER HINT: ${activeHint}`,
    `Available tools: archive_search, archive_fetch, send_letter, symbolic_compute, numerical_experiment, scratchpad_lemma, submit_solution.`,
  ].join('\n');

  interface ChatMsg {
    role: 'system' | 'user' | 'assistant' | 'tool';
    content: string | null;
    tool_call_id?: string;
    tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
  }

  const messages: ChatMsg[] = [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: `Investigate the equation strictly within ${epoch.year} mathematics and submit your verified solution.` },
  ];

  for (let turn = 0; turn < 10; turn++) {
    if (params.signal?.aborted) {
      params.emit({ type: 'done', status: 'stopped' });
      return;
    }

    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (params.llmApiKey?.trim()) {
      headers.Authorization = `Bearer ${params.llmApiKey.trim()}`;
    }

    let response: Response;
    try {
      response = await fetch(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify({ model, messages, tools: OPENAI_TOOLS, tool_choice: 'auto', temperature: 0.2 }),
        signal: params.signal,
      });
    } catch (err) {
      params.emit({ type: 'error', message: `LLM request failed: ${err instanceof Error ? err.message : 'Network error'}` });
      params.emit({ type: 'done', status: 'error' });
      return;
    }

    if (!response.ok) {
      params.emit({ type: 'error', message: `LLM provider returned HTTP ${response.status}` });
      params.emit({ type: 'done', status: 'error' });
      return;
    }

    const json = (await response.json()) as {
      choices?: Array<{
        message?: {
          content?: string | null;
          tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
        };
      }>;
    };

    const msg = json.choices?.[0]?.message;
    if (!msg) {
      params.emit({ type: 'error', message: 'Empty response from LLM provider.' });
      params.emit({ type: 'done', status: 'error' });
      return;
    }

    if (msg.content?.trim()) {
      params.emit({ type: 'thought', stepIndex, text: msg.content.trim() });
    }

    const toolCalls = msg.tool_calls ?? [];
    messages.push({
      role: 'assistant',
      content: msg.content ?? null,
      ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
    });

    if (toolCalls.length === 0) {
      messages.push({ role: 'user', content: 'Call submit_solution when ready to verify.' });
      continue;
    }

    for (const tc of toolCalls) {
      const fnName = tc.function.name as ToolName;
      let parsedArgs: Record<string, unknown> = {};
      try {
        parsedArgs = JSON.parse(tc.function.arguments || '{}') as Record<string, unknown>;
      } catch {
        parsedArgs = {};
      }

      params.emit({ type: 'tool_start', stepIndex, toolName: fnName, args: parsedArgs });
      const execRes = executeSessionTool(params.db, params.sessionId, stepIndex, fnName, parsedArgs, strict);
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

      messages.push({ role: 'tool', tool_call_id: tc.id, content: JSON.stringify(execRes.event.result) });
      stepIndex++;
    }
  }

  params.emit({ type: 'done', status: 'max_turns' });
}
