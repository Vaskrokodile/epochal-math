import { createCipheriv, createDecipheriv, createHash, randomBytes } from 'node:crypto';
import type {
  ContrastivePreferencePair,
  EpochId,
  LockedVaultResponse,
  ReverseEngineerDossier,
  ToolCallEvent,
  TrainingCorpusBundle,
  TrainingSequence,
  VaultCommitment,
} from '../../../shared/types.js';
import { getPublicEpochById } from '../data/epochs-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import type { DbHandle } from '../db.js';

interface EncryptedBlob {
  ivHex: string;
  tagHex: string;
  ciphertextHex: string;
  commitment: VaultCommitment;
}

export class VaultManager {
  private readonly secret: Buffer;
  private readonly encryptedVaults = new Map<EpochId, EncryptedBlob>();

  constructor(secret: Buffer) {
    this.secret = secret;
    for (const epochId of Object.keys(SEALED_VAULTS)) {
      this.sealEpoch(epochId);
    }
  }

  sealEpoch(epochId: EpochId): VaultCommitment {
    const sealed = SEALED_VAULTS[epochId];
    if (!sealed) {
      throw new Error(`No sealed vault data for epoch ${epochId}`);
    }
    const plaintext = JSON.stringify(sealed.dossier);
    const sha256 = createHash('sha256').update(plaintext).digest('hex');
    const iv = randomBytes(12);
    const cipher = createCipheriv('aes-256-gcm', this.secret, iv);
    const encrypted = Buffer.concat([cipher.update(plaintext, 'utf8'), cipher.final()]);
    const tag = cipher.getAuthTag();

    const baseTokens = sealed.baseTrainingSequences.reduce(
      (acc, seq) => acc + Math.ceil((seq.prompt.length + seq.completion.length) / 3.8),
      0,
    );

    const commitment: VaultCommitment = {
      sha256,
      stepCount: sealed.dossier.derivationSteps.length,
      lemmaCount: sealed.dossier.dagNodes.length,
      deadEndCount: sealed.dossier.deadEnds.length,
      trainingTokenEstimate: baseTokens + sealed.dossier.derivationSteps.length * 65,
    };

    this.encryptedVaults.set(epochId, {
      ivHex: iv.toString('hex'),
      tagHex: tag.toString('hex'),
      ciphertextHex: encrypted.toString('hex'),
      commitment,
    });
    return commitment;
  }

  getCommitment(epochId: EpochId): VaultCommitment {
    const blob = this.encryptedVaults.get(epochId);
    if (!blob) {
      if (SEALED_VAULTS[epochId]) {
        return this.sealEpoch(epochId);
      }
      throw new Error(`No vault commitment found for epoch ${epochId}`);
    }
    return blob.commitment;
  }

  getLockedResponse(epochId: EpochId): LockedVaultResponse {
    return {
      locked: true,
      epochId,
      statusCode: 423,
      message:
        'Reverse-Engineering Vault is cryptographically sealed until this session verifies a valid pre-cutoff solution.',
      commitment: this.getCommitment(epochId),
      unlockRequirement:
        'Submit a verified closed-form expression and pre-cutoff proof via submit_solution or /api/sessions/:id/submit.',
    };
  }

  unlockDossierForSession(
    db: DbHandle,
    sessionId: string,
  ):
    | { ok: true; dossier: ReverseEngineerDossier }
    | { ok: false; statusCode: 404 | 423; locked?: LockedVaultResponse; error?: string } {
    const session = db.getSession(sessionId);
    if (!session) {
      return { ok: false, statusCode: 404, error: 'Session not found' };
    }
    if (!session.unlocked) {
      return {
        ok: false,
        statusCode: 423,
        locked: this.getLockedResponse(session.epochId),
      };
    }

    const blob = this.encryptedVaults.get(session.epochId);
    if (!blob) {
      return { ok: false, statusCode: 404, error: 'Vault not found for epoch' };
    }

    const decipher = createDecipheriv(
      'aes-256-gcm',
      this.secret,
      Buffer.from(blob.ivHex, 'hex'),
    );
    decipher.setAuthTag(Buffer.from(blob.tagHex, 'hex'));
    const decrypted = Buffer.concat([
      decipher.update(Buffer.from(blob.ciphertextHex, 'hex')),
      decipher.final(),
    ]).toString('utf8');

    const dossier = JSON.parse(decrypted) as ReverseEngineerDossier;
    return { ok: true, dossier };
  }

  buildTrainingCorpus(
    db: DbHandle,
    sessionId: string,
  ):
    | { ok: true; corpus: TrainingCorpusBundle }
    | { ok: false; statusCode: 404 | 423; locked?: LockedVaultResponse; error?: string } {
    const unlocked = this.unlockDossierForSession(db, sessionId);
    if (!unlocked.ok) return unlocked;

    const session = db.getSession(sessionId);
    if (!session) {
      return { ok: false, statusCode: 404, error: 'Session not found' };
    }
    const epoch = getPublicEpochById(session.epochId);
    const sealed = SEALED_VAULTS[session.epochId];
    const dossier = unlocked.dossier;
    const toolCalls = db.listToolCalls(sessionId);

    const sequences: TrainingSequence[] = [];
    for (const seq of sealed.baseTrainingSequences) {
      sequences.push({
        ...seq,
        fullText: `<PROMPT>${seq.prompt}\n${seq.completion}`,
      });
    }

    const stepLines = dossier.derivationSteps
      .map(
        (s) =>
          `Step ${s.stepNumber} (${s.title}): ${s.intuition} | Math: ${s.mathLatex} | Cognitive move: ${s.cognitiveMove}`,
      )
      .join('\n');
    const dossierPrompt = `Reverse-engineer the cognitive leap and complete derivation for ${epoch?.title ?? session.epochId} (cutoff ${session.cutoffYear}).`;
    const dossierCompletion = `<THOUGHT>${dossier.cognitiveLeap}</THOUGHT>\n<PROOF>\n${stepLines}\n</PROOF>\n<ANSWER>${dossier.keyInsightLatex}</ANSWER>`;
    sequences.push({
      id: `${session.epochId}-reverse-steps`,
      kind: 'cognitive_pivot',
      title: `Causal Reverse-Engineering Steps (${dossier.solverName})`,
      prompt: dossierPrompt,
      completion: dossierCompletion,
      fullText: `<PROMPT>${dossierPrompt}\n${dossierCompletion}`,
    });

    if (toolCalls.length > 0) {
      const traceSummary = toolCalls
        .slice(0, 8)
        .map(
          (tc: ToolCallEvent) =>
            `<TOOL>${tc.toolName}(${JSON.stringify(tc.args).slice(0, 120)}) -> ${JSON.stringify(tc.result).slice(0, 160)}`,
        )
        .join('\n');
      const tracePrompt = `Solve ${epoch?.title ?? session.epochId} inside the ${session.cutoffYear} temporal sandbox using available tools.`;
      const traceCompletion = `${traceSummary}\n<PROOF>${dossier.breakthroughSummary}</PROOF>`;
      sequences.push({
        id: `${session.epochId}-agent-trace`,
        kind: 'agent_trace',
        title: `Verified Agent Tool-Use Trajectory (${toolCalls.length} calls)`,
        prompt: tracePrompt,
        completion: traceCompletion,
        fullText: `<PROMPT>${tracePrompt}\n${traceCompletion}`,
      });
    }

    // Build DPO pairs from BOTH Historical Dead Ends AND On-Policy Harvested Rejected Branches!
    const preferencePairs: ContrastivePreferencePair[] = dossier.deadEnds.map((de) => ({
      id: `${session.epochId}-dpo-${de.id}`,
      source: 'historical_dead_end',
      prompt: `Solve ${epoch?.title ?? session.epochId} strictly before ${session.cutoffYear}.`,
      chosen: `<THOUGHT>${dossier.cognitiveLeap}</THOUGHT>\n<ANSWER>${dossier.keyInsightLatex}</ANSWER>`,
      rejected: `<THOUGHT>Attempting ${de.mathematician} (${de.year}): ${de.approach}. This stalls because ${de.whyItStalled}</THOUGHT>`,
      reason: `Prefers ${dossier.solverName} pivot over ${de.mathematician} (${de.year}) dead end.`,
    }));

    const harvestedNegatives = db
      .listHarvestedRollouts(session.epochId)
      .filter((r) => r.outcome === 'rejected_branch' || r.outcome === 'failed_attempt')
      .slice(0, 6);

    for (const neg of harvestedNegatives) {
      preferencePairs.push({
        id: `${session.epochId}-dpo-onpolicy-${neg.id.slice(0, 8)}`,
        source: 'on_policy_branch',
        prompt: `Solve ${epoch?.title ?? session.epochId} strictly before ${session.cutoffYear}.`,
        chosen: `<THOUGHT>${dossier.cognitiveLeap}</THOUGHT>\n<ANSWER>${dossier.keyInsightLatex}</ANSWER>`,
        rejected: neg.traceText,
        reason: `On-policy negative harvested from pruned branch (${neg.strategy}, reward ${neg.reward}).`,
      });
    }

    // Step-Level Process Reward Model (PRM) pairs
    const prmSteps: TrainingCorpusBundle['prmSteps'] = [
      ...dossier.derivationSteps.map((s) => ({
        stepId: `${session.epochId}-prm-pos-${s.stepNumber}`,
        statePrompt: `Epoch ${epoch?.title ?? session.epochId} (${session.cutoffYear}) · Step ${s.stepNumber}`,
        candidateStep: `${s.title}: ${s.intuition} (${s.mathLatex})`,
        label: 1 as const,
        rationale: s.formalCheck,
      })),
      ...dossier.deadEnds.map((de) => ({
        stepId: `${session.epochId}-prm-neg-${de.id}`,
        statePrompt: `Epoch ${epoch?.title ?? session.epochId} (${session.cutoffYear}) · Candidate Branch`,
        candidateStep: `${de.approach}`,
        label: 0 as const,
        rationale: de.whyItStalled,
      })),
    ];

    const jsonlLines = sequences.map((seq) =>
      JSON.stringify({
        messages: [
          {
            role: 'system',
            content: `You are an Epochal Math temporal research agent operating strictly before ${session.cutoffYear}.`,
          },
          { role: 'user', content: seq.prompt },
          { role: 'assistant', content: seq.completion },
        ],
        metadata: {
          epochId: session.epochId,
          kind: seq.kind,
          commitmentSha256: this.getCommitment(session.epochId).sha256,
        },
      }),
    );

    const dpoJsonlLines = preferencePairs.map((pair) =>
      JSON.stringify({
        prompt: pair.prompt,
        chosen: pair.chosen,
        rejected: pair.rejected,
        metadata: { epochId: session.epochId, source: pair.source, reason: pair.reason },
      }),
    );

    const grpoPrompts = [
      {
        epochId: session.epochId,
        cutoffYear: session.cutoffYear,
        prompt: `You are operating strictly on or before ${session.cutoffYear}. ${epoch?.problemStatement ?? ''} Equation: ${epoch?.equationLatex ?? ''}`,
        verifierHint: epoch?.verifierHint ?? '',
      },
    ];

    const totalTokensEstimate = sequences.reduce(
      (sum, seq) => sum + Math.ceil(seq.fullText.length / 3.8),
      0,
    );

    return {
      ok: true,
      corpus: {
        epochId: session.epochId,
        title: `${epoch?.title ?? session.epochId} — SFT, DPO, PRM & GRPO Corpus`,
        cutoffYear: session.cutoffYear,
        sequences,
        preferencePairs,
        prmSteps,
        jsonlLines,
        dpoJsonlLines,
        grpoPrompts,
        totalTokensEstimate,
      },
    };
  }
}
