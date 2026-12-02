import { randomUUID } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import cors from '@fastify/cors';
import rateLimit from '@fastify/rate-limit';
import Fastify, { type FastifyInstance } from 'fastify';
import { z } from 'zod';
import type { EpochId, EpochPublic, ReplayBundle, ToolName, TrainingCorpusBundle } from '../../shared/types.js';
import { loadConfig, type AppConfig } from './config.js';
import {
  getAllPublicEpochs,
  getPublicEpochById,
  registerCustomEpoch,
} from './data/epochs-public.js';
import { registerCustomVault } from './data/vaults-sealed.js';
import { createDatabase, type DbHandle } from './db.js';
import { executeSessionTool, runAgentLoop } from './engine/agent-harness.js';
import {
  getCudaJob,
  inferCudaCheckpoint,
  listCudaJobs,
  probeCudaEnvironment,
  startCudaTrainingJob,
} from './engine/cuda-bridge.js';
import { getRustEngineStatus, rustWorker } from './engine/rust-accel.js';
import { synthesizeMathSimulationDataset } from './engine/dataset-synthesizer.js';
import { runRedTeamAudit } from './engine/red-team.js';
import { VaultManager } from './engine/vault.js';
import { verifySubmission } from './engine/verifier.js';

const CreateSessionSchema = z
  .object({
    epochId: z.string().min(2).max(80),
    agentMode: z.enum(['chronos-local', 'tree-search', 'live-llm', 'webgpu-local']).default('tree-search'),
    modelName: z.string().min(1).max(120).optional(),
    isomorphMode: z.boolean().optional(),
    ablatedNodeIds: z.array(z.string().max(80)).max(10).optional(),
  })
  .strict();

const ForkSessionSchema = z
  .object({
    upToStep: z.coerce.number().int().min(0).max(200),
  })
  .strict();

const ToolNameSchema = z.enum([
  'archive_search',
  'archive_fetch',
  'send_letter',
  'symbolic_compute',
  'cas_workspace',
  'find_relation',
  'falsify_conjecture',
  'test_conjecture',
  'numerical_experiment',
  'scratchpad_lemma',
  'submit_solution',
]);

const SubmitSolutionSchema = z
  .object({
    closedForm: z.string().min(1).max(400),
    proofSummary: z.string().min(10).max(4000),
    strictTemporalMode: z.boolean().optional(),
  })
  .strict();

const AgentRunSchema = z
  .object({
    mode: z.enum(['chronos-local', 'tree-search', 'live-llm']).default('tree-search'),
    providerKind: z.enum(['openai', 'anthropic', 'gemini', 'ollama']).optional(),
    llmBaseUrl: z.string().max(400).optional(),
    llmApiKey: z.string().max(400).optional(),
    llmModel: z.string().max(120).optional(),
    maxTurns: z.coerce.number().int().min(2).max(24).optional(),
    strictTemporalMode: z.boolean().optional(),
  })
  .strict();

const CudaTrainSchema = z
  .object({
    sessionIds: z.array(z.string().min(4).max(80)).min(1).max(12),
    method: z.enum(['sft', 'dpo', 'grpo']).default('dpo'),
    baseModel: z.string().min(3).max(120).default('epochal-local-cuda'),
    steps: z.coerce.number().int().min(5).max(200).default(30),
    loraRank: z.coerce.number().int().min(0).max(32).default(8),
    lr: z.coerce.number().min(1e-5).max(0.05).default(0.003),
  })
  .strict();

const CreateCustomEpochSchema = z
  .object({
    title: z.string().min(3).max(100),
    year: z.coerce.number().int().min(1000).max(2030),
    location: z.string().min(2).max(100).default('Custom Research Sandbox'),
    difficulty: z.enum(['Foundational', 'Classical', 'Frontier']).default('Frontier'),
    equationLatex: z.string().min(2).max(300),
    problemStatement: z.string().min(10).max(1200),
    historicalSetting: z.string().min(10).max(1200),
    targetClosedForm: z.string().min(1).max(200),
    reverseEngineerInsight: z.string().min(10).max(1500),
    isOpenFrontier: z.boolean().default(false),
    anachronismKeywords: z.array(z.string().max(60)).max(12).default([]),
  })
  .strict();

export interface ServerBundle {
  app: FastifyInstance;
  db: DbHandle;
  vault: VaultManager;
  config: AppConfig;
}

export async function buildApp(overrides?: Partial<AppConfig>): Promise<ServerBundle> {
  const baseConfig = loadConfig();
  const config: AppConfig = { ...baseConfig, ...overrides };
  const db = createDatabase(config.dbPath);
  const vault = new VaultManager(config.vaultSecret);

  const app = Fastify({
    logger: false,
    bodyLimit: 256 * 1024,
  });

  const isOriginAllowed = (origin: string | undefined): boolean => {
    if (!origin) return true;
    if (config.allowedOrigins.includes(origin)) return true;
    if (config.nodeEnv !== 'production' && /^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(origin)) {
      return true;
    }
    return false;
  };

  await app.register(cors, {
    origin: (origin, cb) => cb(null, isOriginAllowed(origin)),
    credentials: false,
  });

  await app.register(rateLimit, {
    max: 300,
    timeWindow: '1 minute',
  });

  app.addHook('onSend', async (_req, reply, payload) => {
    reply.header('X-Content-Type-Options', 'nosniff');
    reply.header('X-Frame-Options', 'DENY');
    reply.header('Referrer-Policy', 'strict-origin-when-cross-origin');
    reply.header('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    return payload;
  });

  app.setErrorHandler((err, _req, reply) => {
    const status = (err as { statusCode?: number }).statusCode;
    const message = err instanceof Error ? err.message : 'Bad request';
    if (status && status >= 400 && status < 500) {
      return reply.status(status).send({ error: { code: 'bad_request', message } });
    }
    return reply.status(500).send({ error: { code: 'internal_error', message: 'Internal server error' } });
  });

  function hydrateEpoch(def: ReturnType<typeof getAllPublicEpochs>[number]): EpochPublic {
    return { ...def, vaultCommitment: vault.getCommitment(def.id) };
  }

  // Re-hydrate persisted custom epochs from SQLite on boot
  for (const row of db.listCustomEpochs()) {
    try {
      const pubDef = JSON.parse(row.publicDefJson) as Parameters<typeof registerCustomEpoch>[0];
      const vDef = JSON.parse(row.vaultJson) as Parameters<typeof registerCustomVault>[1];
      registerCustomEpoch(pubDef);
      registerCustomVault(row.epochId as EpochId, vDef);
      vault.sealEpoch(row.epochId as EpochId);
      for (const doc of pubDef.primarySources ?? []) {
        db.indexArchiveDoc(doc);
      }
    } catch {
      // skip malformed persisted row
    }
  }

  app.get('/api/health', async () => {
    return {
      ok: true,
      service: 'epochal-math-server',
      version: '3.2.0',
      epochs: getAllPublicEpochs().length,
      rustNativeReady: rustWorker.isAvailable(),
      timestamp: new Date().toISOString(),
    };
  });

  app.get('/api/engine/rust-status', async (req) => {
    const bench = (req.query as { bench?: string }).bench === 'true';
    return getRustEngineStatus(bench);
  });

  app.get('/api/epochs', async () => {
    return { epochs: getAllPublicEpochs().map(hydrateEpoch) };
  });

  app.post('/api/epochs/custom', async (req, reply) => {
    const parsed = CreateCustomEpochSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.status(400).send({
        error: { code: 'invalid_input', message: 'Invalid custom epoch definition', issues: parsed.error.issues },
      });
    }
    const d = parsed.data;
    const slug = `${d.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 32)}-${d.year}-${randomUUID().slice(0, 4)}`;
    const epochId = slug as EpochId;

    const primaryDoc = {
      id: `${slug}-doc-brief`,
      epochId,
      year: d.year,
      author: 'Custom Temporal Archive',
      title: `${d.title} — Contemporaneous Problem Brief`,
      sourceType: 'treatise' as const,
      excerpt: d.problemStatement.slice(0, 140),
      fullText: `${d.historicalSetting}\n\n${d.problemStatement}`,
      equationsLatex: [d.equationLatex],
      tags: ['custom', String(d.year)],
    };

    const customDef = registerCustomEpoch({
      id: epochId,
      slug,
      title: d.title,
      year: d.year,
      cutoffDate: `${d.year}-12-31`,
      location: d.location,
      mathematicianContext: 'User-Authored Temporal Epoch',
      difficulty: d.difficulty,
      equationLatex: d.equationLatex,
      problemStatement: d.problemStatement,
      historicalSetting: d.historicalSetting,
      knownConstraints: [
        `Custom epoch frozen at ${d.year}.`,
        d.isOpenFrontier
          ? 'Open Frontier Mode: No sealed ground-truth solution exists yet.'
          : 'Sealed custom reverse-engineering dossier unlocks upon verified submission.',
      ],
      primarySources: [primaryDoc],
      verifierHint: d.isOpenFrontier
        ? 'Open Frontier mode accepts structured derivations for research recording.'
        : `Submit closedForm matching ${d.targetClosedForm} with pre-${d.year} reasoning.`,
      defaultSubmissionTemplate: {
        closedForm: d.targetClosedForm,
        proofSummary: d.reverseEngineerInsight,
      },
      isOpenFrontier: d.isOpenFrontier,
    });

    const vaultPayload = {
      anachronismKeywords: d.anachronismKeywords,
      dossier: {
        epochId,
        solvedYear: d.year,
        solverName: d.isOpenFrontier ? 'Open Research Frontier' : 'Custom Epoch Author',
        breakthroughSummary: d.reverseEngineerInsight,
        keyInsightLatex: d.equationLatex,
        cognitiveLeap: d.reverseEngineerInsight,
        deadEnds: [
          {
            id: `${slug}-de-1`,
            mathematician: 'Naive Direct Attempt',
            year: d.year,
            approach: 'Direct unguided manipulation',
            whyItStalled: 'Requires the structural insight documented in the reverse-engineered dossier.',
          },
        ],
        dagNodes: [
          { id: 'n1', label: 'Pre-Cutoff Problem Brief', kind: 'prerequisite' as const, yearLabel: String(d.year), summary: d.problemStatement.slice(0, 120), x: 80, y: 110 },
          { id: 'n2', label: 'Custom Breakthrough Pivot', kind: 'pivot' as const, yearLabel: String(d.year), summary: d.reverseEngineerInsight.slice(0, 120), x: 340, y: 110 },
          { id: 'n3', label: 'Verified Target', kind: 'theorem' as const, yearLabel: String(d.year), summary: d.targetClosedForm, equationLatex: d.equationLatex, x: 580, y: 110 },
        ],
        dagEdges: [
          { from: 'n1', to: 'n2', relation: 'enables' as const },
          { from: 'n2', to: 'n3', relation: 'proves' as const },
        ],
        derivationSteps: [
          {
            stepNumber: 1,
            title: 'Core Custom Insight',
            intuition: d.reverseEngineerInsight,
            mathLatex: d.equationLatex,
            formalCheck: `Target closed form: ${d.targetClosedForm}`,
            cognitiveMove: 'Apply the custom epoch breakthrough.',
          },
        ],
        historicalVsModernNote: 'Custom user-authored temporal epoch.',
        verificationSummary: `Verified against target ${d.targetClosedForm}.`,
      },
      baseTrainingSequences: [
        {
          id: `${slug}-seq-1`,
          kind: 'historical_derivation' as const,
          title: `${d.title} Custom Derivation`,
          prompt: d.problemStatement,
          completion: `<THOUGHT>${d.reverseEngineerInsight}</THOUGHT>\n<ANSWER>${d.targetClosedForm}</ANSWER>`,
          fullText: '',
        },
      ],
    };

    registerCustomVault(epochId, vaultPayload);
    vault.sealEpoch(epochId);
    db.indexArchiveDoc(primaryDoc);
    db.saveCustomEpoch(epochId, JSON.stringify(customDef), JSON.stringify(vaultPayload));

    return reply.status(201).send({ epoch: hydrateEpoch(customDef) });
  });

  app.get('/api/epochs/:id', async (req, reply) => {
    const rawId = (req.params as { id?: string }).id ?? '';
    const def = getPublicEpochById(rawId as EpochId);
    if (!def) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Epoch not found' } });
    }
    return { epoch: hydrateEpoch(def) };
  });

  app.get('/api/sessions', async () => {
    return { sessions: db.listSessions(60) };
  });

  app.post('/api/sessions', async (req, reply) => {
    const parsed = CreateSessionSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.status(400).send({
        error: { code: 'invalid_input', message: 'Invalid session parameters', issues: parsed.error.issues },
      });
    }

    const epoch = getPublicEpochById(parsed.data.epochId as EpochId);
    if (!epoch) {
      return reply.status(400).send({ error: { code: 'invalid_epoch', message: 'Unknown epochId' } });
    }

    const modelName =
      parsed.data.modelName ??
      (parsed.data.agentMode === 'tree-search'
        ? 'Tree-Search + PSLQ v3'
        : parsed.data.agentMode === 'chronos-local'
          ? 'Chronos-Local Symbolic v3'
          : parsed.data.agentMode === 'webgpu-local'
            ? 'WebGPU-Trained Local Transformer'
            : config.llmModel);

    const session = db.createSession({
      id: randomUUID(),
      epochId: epoch.id,
      agentMode: parsed.data.agentMode,
      modelName,
      cutoffYear: epoch.year,
      isomorphMode: parsed.data.isomorphMode ?? false,
      ablatedNodeIds: parsed.data.ablatedNodeIds ?? [],
    });

    db.writeAuditLog({
      id: randomUUID(),
      sessionId: session.id,
      eventType: 'SESSION_CREATED',
      detail: `Created portal for ${epoch.id} (cutoff ${epoch.year}, isomorph=${session.isomorphMode})`,
    });

    return reply.status(201).send({ session, epoch: hydrateEpoch(epoch) });
  });

  app.post('/api/sessions/:id/fork', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const parsed = ForkSessionSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      return reply.status(400).send({ error: { code: 'invalid_input', message: 'Invalid upToStep' } });
    }
    const forked = db.forkSessionAtStep(id, randomUUID(), parsed.data.upToStep);
    if (!forked) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Source session not found' } });
    }
    const def = getPublicEpochById(forked.epochId);
    if (!def) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Epoch not found' } });
    }
    return reply.status(201).send({
      session: forked,
      epoch: hydrateEpoch(def),
      toolCalls: db.listToolCalls(forked.id),
      lemmas: db.listLemmas(forked.id),
      casVariables: db.getCasVariables(forked.id),
    });
  });

  app.get('/api/sessions/:id', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const session = db.getSession(id);
    if (!session) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    }
    const def = getPublicEpochById(session.epochId);
    if (!def) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Epoch not found' } });
    }

    return {
      session,
      epoch: hydrateEpoch(def),
      toolCalls: db.listToolCalls(id),
      lemmas: db.listLemmas(id),
      casVariables: db.getCasVariables(id),
      lastVerification: db.getLastVerification(id),
    };
  });

  app.post('/api/sessions/:id/red-team', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const session = db.getSession(id);
    if (!session) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    }
    const report = runRedTeamAudit(db, vault, id);
    return { report };
  });

  app.get('/api/sessions/:id/replay', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const session = db.getSession(id);
    if (!session) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    }
    const epoch = getPublicEpochById(session.epochId);
    const replay: ReplayBundle = {
      format: 'epochal-math-replay-v3',
      exportedAt: new Date().toISOString(),
      session,
      epochTitle: epoch?.title ?? session.epochId,
      toolCalls: db.listToolCalls(id),
      lemmas: db.listLemmas(id),
      lastVerification: db.getLastVerification(id),
    };
    return { replay };
  });

  app.post('/api/sessions/:id/tools/:toolName', async (req, reply) => {
    const params = req.params as { id?: string; toolName?: string };
    const session = db.getSession(params.id ?? '');
    if (!session) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    }
    const parsedTool = ToolNameSchema.safeParse(params.toolName);
    if (!parsedTool.success) {
      return reply.status(400).send({ error: { code: 'invalid_tool', message: 'Unknown tool name' } });
    }

    const body =
      req.body && typeof req.body === 'object' && !Array.isArray(req.body)
        ? (req.body as Record<string, unknown>)
        : {};
    const stepIndex = db.listToolCalls(session.id).length + 1;
    const strict = typeof body.strictTemporalMode === 'boolean' ? body.strictTemporalMode : true;

    const execRes = executeSessionTool(
      db,
      session.id,
      stepIndex,
      parsedTool.data as ToolName,
      body,
      strict,
    );

    return {
      event: execRes.event,
      lemma: execRes.lemma ?? null,
      verification: execRes.verification ?? null,
      casVariables: db.getCasVariables(session.id),
      session: db.getSession(session.id),
    };
  });

  app.post('/api/sessions/:id/submit', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const session = db.getSession(id);
    if (!session) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    }

    const parsed = SubmitSolutionSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.status(400).send({
        error: { code: 'invalid_input', message: 'Invalid submission payload', issues: parsed.error.issues },
      });
    }

    const verification = verifySubmission({
      epochId: session.epochId,
      closedForm: parsed.data.closedForm,
      proofSummary: parsed.data.proofSummary,
      strictTemporalMode: parsed.data.strictTemporalMode ?? true,
      isomorphMode: session.isomorphMode,
    });

    if (verification.anachronisms.length > 0) db.incrementBlockedHits(id);

    db.recordSubmission({
      id: randomUUID(),
      sessionId: id,
      closedForm: parsed.data.closedForm,
      proofSummary: parsed.data.proofSummary,
      verification,
    });

    let updatedSession = db.getSession(id);
    if (verification.verified && verification.unlockReceipt) {
      updatedSession = db.markSessionUnlocked(id, verification.unlockReceipt);
    } else {
      db.recordHarvestedRollout({
        id: randomUUID(),
        sessionId: id,
        epochId: session.epochId,
        strategy: 'Direct Submission',
        outcome: 'failed_attempt',
        reward: verification.anachronisms.length > 0 ? -1.0 : -0.4,
        traceText: `<THOUGHT>${parsed.data.proofSummary.slice(0, 320)}</THOUGHT>\n<ANSWER>${parsed.data.closedForm}</ANSWER>`,
      });
    }

    return { verification, session: updatedSession };
  });

  app.post('/api/sessions/:id/agent/run', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const session = db.getSession(id);
    if (!session) {
      return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    }

    const parsed = AgentRunSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      return reply.status(400).send({
        error: { code: 'invalid_input', message: 'Invalid agent run request', issues: parsed.error.issues },
      });
    }

    const origin = req.headers.origin;
    if (origin && isOriginAllowed(origin)) {
      reply.raw.setHeader('Access-Control-Allow-Origin', origin);
    }
    reply.raw.setHeader('Content-Type', 'text/event-stream');
    reply.raw.setHeader('Cache-Control', 'no-cache, no-transform');
    reply.raw.setHeader('Connection', 'keep-alive');
    reply.raw.flushHeaders();

    const abortController = new AbortController();
    reply.raw.on('close', () => {
      if (!reply.raw.writableEnded) abortController.abort();
    });

    const sendEvent = (data: unknown) => {
      if (!reply.raw.writableEnded) {
        reply.raw.write(`data: ${JSON.stringify(data)}\n\n`);
      }
    };

    await runAgentLoop({
      db,
      sessionId: id,
      mode: parsed.data.mode,
      providerKind: parsed.data.providerKind,
      llmBaseUrl: parsed.data.llmBaseUrl || config.llmBaseUrl,
      llmApiKey: parsed.data.llmApiKey || config.llmApiKey,
      llmModel: parsed.data.llmModel || config.llmModel,
      maxTurns: parsed.data.maxTurns,
      strictTemporalMode: parsed.data.strictTemporalMode ?? true,
      signal: abortController.signal,
      emit: sendEvent,
    });

    if (!reply.raw.writableEnded) reply.raw.end();
    return reply;
  });

  app.get('/api/sessions/:id/reverse-engineer', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const res = vault.unlockDossierForSession(db, id);
    if (!res.ok) {
      if (res.statusCode === 423 && res.locked) return reply.status(423).send(res.locked);
      return reply.status(404).send({ error: { code: 'not_found', message: res.error ?? 'Not found' } });
    }
    return { locked: false, dossier: res.dossier };
  });

  app.get('/api/sessions/:id/training-corpus', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const res = vault.buildTrainingCorpus(db, id);
    if (!res.ok) {
      if (res.statusCode === 423 && res.locked) return reply.status(423).send(res.locked);
      return reply.status(404).send({ error: { code: 'not_found', message: res.error ?? 'Not found' } });
    }
    return { locked: false, corpus: res.corpus };
  });

  // Frontier Simulation-to-Dataset Export (Agentic Multi-Turn SFT, Contrastive DPO, PRM, GRPO)
  app.get('/api/sessions/:id/dataset-export', async (req, reply) => {
    const id = (req.params as { id?: string }).id ?? '';
    const format = String((req.query as { format?: string }).format ?? 'bundle');
    const session = db.getSession(id);
    if (!session) return reply.status(404).send({ error: { code: 'not_found', message: 'Session not found' } });
    if (!session.unlocked) {
      return reply.status(423).send({
        locked: true,
        error: { code: 'vault_locked', message: 'Session must be solved & unlocked before exporting its simulation dataset.' },
      });
    }
    const dataset = synthesizeMathSimulationDataset(db, vault, id);
    if (format === 'agentic-sft') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.agenticSft.map((row) => JSON.stringify(row)).join('\n');
    }
    if (format === 'dpo') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.dpoPairs.map((row) => JSON.stringify(row)).join('\n');
    }
    if (format === 'prm') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.prmSteps.map((row) => JSON.stringify(row)).join('\n');
    }
    if (format === 'grpo') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.grpoTasks.map((row) => JSON.stringify(row)).join('\n');
    }
    return { dataset };
  });

  // Local CUDA PyTorch / PEFT / TRL Trainer Endpoints
  app.get('/api/cuda/status', async () => {
    const status = await probeCudaEnvironment();
    return { status };
  });

  app.get('/api/cuda/jobs', async () => {
    return { jobs: listCudaJobs() };
  });

  app.get('/api/cuda/jobs/:jobId', async (req, reply) => {
    const jobId = (req.params as { jobId?: string }).jobId ?? '';
    const job = getCudaJob(jobId);
    if (!job) return reply.status(404).send({ error: { code: 'not_found', message: 'CUDA job not found' } });
    return { job };
  });

  app.post('/api/cuda/train', async (req, reply) => {
    const parsed = CudaTrainSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.status(400).send({
        error: { code: 'invalid_input', message: 'Invalid CUDA training request', issues: parsed.error.issues },
      });
    }

    const corpora: TrainingCorpusBundle[] = [];
    for (const sid of parsed.data.sessionIds) {
      const res = vault.buildTrainingCorpus(db, sid);
      if (!res.ok) {
        return reply.status(423).send({
          error: {
            code: 'vault_locked',
            message: `Session ${sid} must be solved & unlocked before training on its Reverse-Engineering Dossier.`,
          },
        });
      }
      corpora.push(res.corpus);
    }

    const job = await startCudaTrainingJob({
      corpora,
      method: parsed.data.method,
      baseModel: parsed.data.baseModel,
      steps: parsed.data.steps,
      loraRank: parsed.data.loraRank,
      lr: parsed.data.lr,
    });
    return reply.status(202).send({ job });
  });

  const CudaInferSchema = z.object({
    jobId: z.string().regex(/^cuda-[a-f0-9]{8}$/),
    prompt: z.string().min(2).max(600),
    maxTokens: z.number().int().min(8).max(96).optional(),
  });

  app.post('/api/cuda/infer', async (req, reply) => {
    const parsed = CudaInferSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.status(400).send({ error: { code: 'invalid_input', message: 'Invalid CUDA inference payload' } });
    }
    const result = await inferCudaCheckpoint(parsed.data);
    return { result };
  });

  app.addHook('onClose', async () => {
    rustWorker.shutdown();
    db.close();
  });

  return { app, db, vault, config };
}

const isEntrypoint =
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;

if (isEntrypoint) {
  const { app, config } = await buildApp();
  const shutdown = async () => {
    await app.close();
    process.exit(0);
  };
  process.on('SIGINT', () => void shutdown());
  process.on('SIGTERM', () => void shutdown());
  await app.listen({ port: config.port, host: config.host });
  process.stdout.write(`Epochal Math v3.0 server listening on http://${config.host}:${config.port}\n`);
}
