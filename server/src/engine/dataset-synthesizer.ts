import type { DbHandle } from '../db.js';
import { getPublicEpochById } from '../data/epochs-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import type { VaultManager } from './vault.js';

export interface SynthesizedMathSimDataset {
  schema: 'epochal-math-sim-dataset-v2';
  sessionId: string;
  epochId: string;
  cutoffYear: number;
  stats: {
    agenticSftCount: number;
    dpoPairCount: number;
    prmStepCount: number;
    grpoTaskCount: number;
  };
  agenticSft: Array<{
    messages: Array<{ role: 'system' | 'user' | 'assistant' | 'tool'; content: string; name?: string }>;
    metadata: { epochId: string; cutoffYear: number; mode: string; isomorphMode: boolean };
  }>;
  dpoPairs: Array<{
    prompt: string;
    chosen: string;
    rejected: string;
    source: string;
    reason: string;
  }>;
  prmSteps: Array<{
    step: number;
    tool: string;
    input: string;
    output: string;
    label: 'good' | 'bad';
    score: number;
    rationale: string;
  }>;
  grpoTasks: Array<{
    prompt: string;
    referenceClosedForm: string;
    cutoffYear: number;
    anachronismKeywords: string[];
  }>;
}

export function synthesizeMathSimulationDataset(
  db: DbHandle,
  vaultManager: VaultManager,
  sessionId: string,
): SynthesizedMathSimDataset {
  const session = db.getSession(sessionId);
  if (!session) throw new Error('Session not found');
  if (!session.unlocked) {
    throw new Error('Session must be solved & unlocked before exporting its synthesized simulation dataset.');
  }

  const epoch = getPublicEpochById(session.epochId);
  const sealed = SEALED_VAULTS[session.epochId];
  const corpusRes = vaultManager.buildTrainingCorpus(db, sessionId);
  if (!epoch || !sealed || !corpusRes.ok) {
    throw new Error('Unable to synthesize dataset for this epoch.');
  }

  const toolCalls = db.listToolCalls(sessionId);
  const lemmas = db.listLemmas(sessionId);
  const rollouts = db.listHarvestedRollouts(session.epochId);

  const systemMsg = `You are a mathematical researcher transported to ${epoch.year} (${epoch.location}). Solve "${epoch.title}" strictly using tools and knowledge from <= ${epoch.year}.`;
  const userMsg = epoch.problemStatement;

  const trajectoryMessages: Array<{ role: 'system' | 'user' | 'assistant' | 'tool'; content: string; name?: string }> = [
    { role: 'system', content: systemMsg },
    { role: 'user', content: userMsg },
  ];

  for (const tc of toolCalls) {
    trajectoryMessages.push({
      role: 'assistant',
      content: `<THOUGHT>Step ${tc.stepIndex}: invoke ${tc.toolName} within pre-${epoch.year} constraints.</THOUGHT>\n<TOOL_CALL name="${tc.toolName}">${JSON.stringify(tc.args)}</TOOL_CALL>`,
    });
    trajectoryMessages.push({
      role: 'tool',
      name: tc.toolName,
      content: JSON.stringify(tc.result).slice(0, 1200),
    });
  }

  if (lemmas.length > 0) {
    trajectoryMessages.push({
      role: 'assistant',
      content: `<LEMMA_SUMMARY>${lemmas.map((l) => `${l.title}: ${l.statementLatex}`).join(' | ')}</LEMMA_SUMMARY>`,
    });
  }

  trajectoryMessages.push({
    role: 'assistant',
    content: `<THOUGHT>${sealed.dossier.cognitiveLeap}</THOUGHT>\n<ANSWER>${epoch.defaultSubmissionTemplate.closedForm}</ANSWER>\n<PROOF>${epoch.defaultSubmissionTemplate.proofSummary}</PROOF>`,
  });

  const agenticSft: SynthesizedMathSimDataset['agenticSft'] = [
    {
      messages: trajectoryMessages,
      metadata: {
        epochId: epoch.id,
        cutoffYear: epoch.year,
        mode: session.agentMode,
        isomorphMode: session.isomorphMode,
      },
    },
  ];

  if (epoch.isomorph) {
    agenticSft.push({
      messages: [
        { role: 'system', content: `Anti-memorization isomorphic mathematical problem (cutoff ${epoch.year}).` },
        { role: 'user', content: epoch.isomorph.problemStatement },
        {
          role: 'assistant',
          content: `<THOUGHT>${sealed.dossier.cognitiveLeap}</THOUGHT>\n<ANSWER>${epoch.isomorph.defaultSubmissionTemplate.closedForm}</ANSWER>\n<PROOF>${epoch.isomorph.defaultSubmissionTemplate.proofSummary}</PROOF>`,
        },
      ],
      metadata: {
        epochId: epoch.id,
        cutoffYear: epoch.year,
        mode: 'isomorph-augmented',
        isomorphMode: true,
      },
    });
  }

  const dpoPairs = [
    ...corpusRes.corpus.preferencePairs.map((p) => ({
      prompt: p.prompt,
      chosen: p.chosen,
      rejected: p.rejected,
      source: p.source,
      reason: p.reason || 'Contrastive preference pair',
    })),
    ...rollouts
      .filter((r) => r.outcome === 'rejected_branch' || r.outcome === 'failed_attempt')
      .slice(0, 4)
      .map((r) => ({
        prompt: userMsg,
        chosen: `<THOUGHT>${sealed.dossier.cognitiveLeap}</THOUGHT>\n<ANSWER>${epoch.defaultSubmissionTemplate.closedForm}</ANSWER>`,
        rejected: r.traceText,
        source: 'simulation-harvested-rollout',
        reason: `Harvested ${r.outcome} (${r.strategy}, reward=${r.reward})`,
      })),
  ];

  const prmSteps: SynthesizedMathSimDataset['prmSteps'] = toolCalls.map((tc) => {
    const bad = tc.temporalViolation || (tc.result as { error?: unknown })?.error !== undefined;
    return {
      step: tc.stepIndex,
      tool: tc.toolName,
      input: JSON.stringify(tc.args),
      output: JSON.stringify(tc.result).slice(0, 600),
      label: bad ? 'bad' : 'good',
      score: bad ? 0.1 : tc.toolName === 'submit_solution' ? 1.0 : 0.9,
      rationale: tc.temporalViolation
        ? 'Violated temporal cutoff boundary'
        : bad
          ? 'Tool call failed or flagged'
          : `Valid pre-${epoch.year} ${tc.toolName} discovery step`,
    };
  });

  const grpoTasks = [
    {
      prompt: userMsg,
      referenceClosedForm: epoch.defaultSubmissionTemplate.closedForm,
      cutoffYear: epoch.year,
      anachronismKeywords: sealed.anachronismKeywords,
    },
  ];

  return {
    schema: 'epochal-math-sim-dataset-v2',
    sessionId,
    epochId: epoch.id,
    cutoffYear: epoch.year,
    stats: {
      agenticSftCount: agenticSft.length,
      dpoPairCount: dpoPairs.length,
      prmStepCount: prmSteps.length,
      grpoTaskCount: grpoTasks.length,
    },
    agenticSft,
    dpoPairs,
    prmSteps,
    grpoTasks,
  };
}
