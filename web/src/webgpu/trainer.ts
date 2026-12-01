import type { TrainingCorpusBundle } from '@shared/types';
import {
  saveCheckpointToIdb,
  type SavedModelCheckpoint,
} from './checkpoint-store';
import { ComputeBackend, type GpuDeviceTelemetry } from './gpu-context';
import { MathTokenizer } from './tokenizer';
import { type TokenInspection, WebGPUMathTransformer } from './transformer';

export interface TrainingConfig {
  steps: number;
  learningRate: number;
  loraRank: 0 | 4 | 8 | 16;
  dModel: number;
  nHeads: number;
  nLayers: number;
  maxSeqLen: number;
  enableDpoContrastive?: boolean;
  dpoBeta?: number;
  promptMasked?: boolean;
  cosineSchedule?: boolean;
}

export interface TrainingStepMetric {
  step: number;
  totalSteps: number;
  loss: number;
  valLoss: number;
  dpoLoss: number;
  dpoMargin: number;
  dpoWinRate: number;
  lr: number;
  perplexity: number;
  gradNorm: number;
  stepMs: number;
  tokensPerSec: number;
  backend: 'webgpu' | 'cpu-fallback';
  heatmap: Array<{ label: string; deltaNorm: number }>;
}

export interface TransferEvalMetrics {
  mode: 'chronological_future_split' | 'heldout_sequence_split';
  trainLabels: string[];
  valLabels: string[];
  valInitialLoss: number;
  valFinalLoss: number;
  valInitialPerplexity: number;
  valFinalPerplexity: number;
  perplexityReductionPct: number;
}

export interface TrainingSummary {
  telemetry: GpuDeviceTelemetry;
  vocabSize: number;
  trainableParams: number;
  totalParams: number;
  initialLoss: number;
  finalLoss: number;
  initialPerplexity: number;
  finalPerplexity: number;
  finalDpoWinRate: number;
  finalDpoMargin: number;
  transferEval: TransferEvalMetrics;
  baselineGeneration: string;
  trainedGeneration: string;
  trainedContinuation: string;
  tokenInspections: TokenInspection[];
  probePrompt: string;
  checkpoint: Record<string, unknown>;
  savedCheckpoint: SavedModelCheckpoint;
}

export interface LrFinderPoint {
  lr: number;
  loss: number;
}

interface MaskedExample {
  inp: number[];
  tgt: number[];
}

function makePromptMaskedExample(
  tokenizer: MathTokenizer,
  prompt: string,
  fullText: string,
  maxSeqLen: number,
  promptMasked: boolean,
): MaskedExample | null {
  const fullIds = tokenizer.encode(fullText, true, true);
  if (fullIds.length < 3) return null;
  const inp = fullIds.slice(0, maxSeqLen - 1);
  const tgt = fullIds.slice(1, inp.length + 1);
  if (promptMasked) {
    const promptLen = Math.max(1, tokenizer.encode(`<PROMPT>${prompt}\n`, true, false).length - 1);
    const maskEnd = Math.min(promptLen, tgt.length - 1);
    for (let i = 0; i < maskEnd; i++) {
      tgt[i] = tokenizer.padId;
    }
  }
  return { inp, tgt };
}

async function avgMaskedLoss(
  model: WebGPUMathTransformer,
  examples: MaskedExample[],
  padId: number,
): Promise<{ avgLoss: number; perplexity: number }> {
  let total = 0;
  let count = 0;
  for (const ex of examples) {
    const { loss } = await model.forwardAndLoss(ex.inp, ex.tgt, padId);
    if (Number.isFinite(loss)) {
      total += loss;
      count++;
    }
  }
  const avgLoss = count > 0 ? total / count : 0;
  return { avgLoss, perplexity: Math.exp(Math.min(18, avgLoss)) };
}

export async function runAutoLrFinder(
  corpora: TrainingCorpusBundle[],
  baseConfig: TrainingConfig,
): Promise<{ points: LrFinderPoint[]; recommendedLr: number }> {
  const backend = new ComputeBackend();
  await backend.init();

  const seqs = corpora.flatMap((c) => c.sequences);
  const tokenizer = new MathTokenizer(seqs.map((s) => s.fullText));
  const examples = seqs
    .map((s) => makePromptMaskedExample(tokenizer, s.prompt, s.fullText, baseConfig.maxSeqLen, true))
    .filter((x): x is MaskedExample => x !== null);

  const candidateLrs = [0.003, 0.006, 0.012, 0.02, 0.03, 0.045, 0.065];
  const points: LrFinderPoint[] = [];

  for (const lr of candidateLrs) {
    const model = new WebGPUMathTransformer(
      {
        vocabSize: tokenizer.vocabSize,
        dModel: baseConfig.dModel,
        nHeads: baseConfig.nHeads,
        dFF: baseConfig.dModel * 2,
        nLayers: baseConfig.nLayers,
        maxSeqLen: baseConfig.maxSeqLen,
        loraRank: baseConfig.loraRank,
        loraAlpha: Math.max(8, baseConfig.loraRank * 2),
      },
      backend,
      1735,
    );

    for (let s = 0; s < 3; s++) {
      model.zeroGrad();
      const ex = examples[0];
      if (ex) {
        const { runBackward } = await model.forwardAndLoss(ex.inp, ex.tgt, tokenizer.padId);
        await runBackward();
        await model.optimizerStep(lr, 0.01);
      }
    }
    const ev = await avgMaskedLoss(model, examples.slice(0, 2), tokenizer.padId);
    points.push({ lr, loss: Number(ev.avgLoss.toFixed(4)) });
  }

  let best = points[0];
  for (const pt of points) {
    if (Number.isFinite(pt.loss) && pt.loss < best.loss) best = pt;
  }
  return { points, recommendedLr: best?.lr ?? 0.03 };
}

export async function runWebGPUTraining(params: {
  corpus?: TrainingCorpusBundle;
  corpora?: TrainingCorpusBundle[];
  config: TrainingConfig;
  signal?: AbortSignal;
  onInit?: (info: {
    telemetry: GpuDeviceTelemetry;
    vocabSize: number;
    trainableParams: number;
    totalParams: number;
    baselineGeneration: string;
    probePrompt: string;
    initialLoss: number;
    initialPerplexity: number;
  }) => void;
  onStep?: (metric: TrainingStepMetric) => void;
}): Promise<TrainingSummary> {
  const rawCorpora =
    params.corpora && params.corpora.length > 0
      ? params.corpora
      : params.corpus
        ? [params.corpus]
        : [];
  if (rawCorpora.length === 0) {
    throw new Error('At least one unlocked corpus is required for training.');
  }

  // Sort chronologically for "Train on Past -> Evaluate on Held-Out Future" transfer split!
  const sortedCorpora = [...rawCorpora].sort((a, b) => (a.cutoffYear ?? 0) - (b.cutoffYear ?? 0));
  const useChronoSplit = sortedCorpora.length >= 2;
  const trainCorpora = useChronoSplit ? sortedCorpora.slice(0, -1) : sortedCorpora;
  const valCorpora = useChronoSplit ? sortedCorpora.slice(-1) : sortedCorpora;

  const backend = new ComputeBackend();
  const telemetry = await backend.init();

  const allSeqs = sortedCorpora.flatMap((c) => c.sequences);
  const allPairs = sortedCorpora.flatMap((c) => c.preferencePairs ?? []);
  const dpoTexts = allPairs.flatMap((p) => [
    `<PROMPT>${p.prompt}\n${p.chosen}`,
    `<PROMPT>${p.prompt}\n${p.rejected}`,
  ]);

  const tokenizer = new MathTokenizer([...allSeqs.map((s) => s.fullText), ...dpoTexts]);
  const promptMasked = params.config.promptMasked ?? true;

  const trainSeqs = useChronoSplit
    ? trainCorpora.flatMap((c) => c.sequences)
    : allSeqs.length > 1
      ? allSeqs.slice(0, -1)
      : allSeqs;
  const valSeqs = useChronoSplit
    ? valCorpora.flatMap((c) => c.sequences)
    : allSeqs.length > 1
      ? allSeqs.slice(-1)
      : allSeqs;

  const trainExamples = trainSeqs
    .map((s) => makePromptMaskedExample(tokenizer, s.prompt, s.fullText, params.config.maxSeqLen, promptMasked))
    .filter((x): x is MaskedExample => x !== null);
  const valExamples = valSeqs
    .map((s) => makePromptMaskedExample(tokenizer, s.prompt, s.fullText, params.config.maxSeqLen, promptMasked))
    .filter((x): x is MaskedExample => x !== null);

  const dpoTrainPairs = trainCorpora
    .flatMap((c) => c.preferencePairs ?? [])
    .map((p) => {
      const chosen = makePromptMaskedExample(
        tokenizer,
        p.prompt,
        `<PROMPT>${p.prompt}\n${p.chosen}`,
        params.config.maxSeqLen,
        promptMasked,
      );
      const rejected = makePromptMaskedExample(
        tokenizer,
        p.prompt,
        `<PROMPT>${p.prompt}\n${p.rejected}`,
        params.config.maxSeqLen,
        promptMasked,
      );
      return chosen && rejected ? { chosen, rejected } : null;
    })
    .filter((x): x is { chosen: MaskedExample; rejected: MaskedExample } => x !== null);

  const modelCfg = {
    vocabSize: tokenizer.vocabSize,
    dModel: params.config.dModel,
    nHeads: params.config.nHeads,
    dFF: params.config.dModel * 2,
    nLayers: params.config.nLayers,
    maxSeqLen: params.config.maxSeqLen,
    loraRank: params.config.loraRank,
    loraAlpha: Math.max(8, params.config.loraRank * 2),
  };

  const model = new WebGPUMathTransformer(modelCfg, backend, 1735);
  // Frozen reference policy pi_ref for exact Bradley-Terry DPO!
  const refModel = new WebGPUMathTransformer(modelCfg, backend, 1735);

  // Precompute frozen reference log-probabilities (log_pi_ref = -loss)
  const refPairLogProbs: Array<{ refChosenLp: number; refRejectedLp: number }> = [];
  for (const pair of dpoTrainPairs) {
    const cRef = await refModel.forwardAndLoss(pair.chosen.inp, pair.chosen.tgt, tokenizer.padId);
    const rRef = await refModel.forwardAndLoss(pair.rejected.inp, pair.rejected.tgt, tokenizer.padId);
    refPairLogProbs.push({ refChosenLp: -cRef.loss, refRejectedLp: -rRef.loss });
  }

  const paramStats = model.getTrainableParamCount();
  const firstSeq = trainSeqs[0] ?? allSeqs[0];
  const probePrompt = `<PROMPT>${firstSeq?.prompt ?? 'Derive the theorem.'}\n<THOUGHT>`;
  const baselineEval = await avgMaskedLoss(model, trainExamples, tokenizer.padId);
  const valBaselineEval = await avgMaskedLoss(model, valExamples, tokenizer.padId);
  const baselineGeneration = await model.generate(tokenizer, probePrompt, 36, 0.08);

  params.onInit?.({
    telemetry,
    vocabSize: tokenizer.vocabSize,
    trainableParams: paramStats.trainable,
    totalParams: paramStats.total,
    baselineGeneration,
    probePrompt,
    initialLoss: baselineEval.avgLoss,
    initialPerplexity: baselineEval.perplexity,
  });

  const useCosine = params.config.cosineSchedule ?? true;
  const useDpo = (params.config.enableDpoContrastive ?? true) && dpoTrainPairs.length > 0;
  const beta = params.config.dpoBeta ?? 0.25;

  let latestLoss = baselineEval.avgLoss;
  let latestDpoWinRate = 0.5;
  let latestDpoMargin = 0;

  for (let step = 1; step <= params.config.steps; step++) {
    if (params.signal?.aborted) break;
    const t0 = performance.now();

    const warmupSteps = Math.max(2, Math.floor(params.config.steps * 0.1));
    let stepLr = params.config.learningRate;
    if (useCosine) {
      if (step <= warmupSteps) {
        stepLr = params.config.learningRate * (step / warmupSteps);
      } else {
        const progress = (step - warmupSteps) / Math.max(1, params.config.steps - warmupSteps);
        stepLr = params.config.learningRate * (0.15 + 0.85 * 0.5 * (1 + Math.cos(Math.PI * progress)));
      }
    }

    model.zeroGrad();
    let tokensProcessed = 0;

    // 1. Prompt-masked SFT gradient accumulation
    const sftWeight = useDpo ? 0.7 / Math.max(1, trainExamples.length) : 1.0 / Math.max(1, trainExamples.length);
    for (const ex of trainExamples) {
      const { runBackward } = await model.forwardAndLoss(ex.inp, ex.tgt, tokenizer.padId, sftWeight);
      await runBackward();
      tokensProcessed += ex.inp.length;
    }

    // 2. Exact Bradley-Terry DPO with frozen pi_ref
    let dpoLossSum = 0;
    let dpoMarginSum = 0;
    let dpoWins = 0;
    if (useDpo) {
      const dpoWeight = 0.3 / dpoTrainPairs.length;
      for (let i = 0; i < dpoTrainPairs.length; i++) {
        const pair = dpoTrainPairs[i];
        const ref = refPairLogProbs[i];

        const cFwd = await model.forwardAndLoss(pair.chosen.inp, pair.chosen.tgt, tokenizer.padId, 1.0);
        const rFwd = await model.forwardAndLoss(pair.rejected.inp, pair.rejected.tgt, tokenizer.padId, 1.0);
        const piChosenLp = -cFwd.loss;
        const piRejectedLp = -rFwd.loss;

        const delta = (piChosenLp - ref.refChosenLp) - (piRejectedLp - ref.refRejectedLp);
        const z = beta * delta;
        const sigZ = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
        const dpoL = -Math.log(Math.max(1e-12, sigZ));
        dpoLossSum += dpoL;
        dpoMarginSum += delta;
        if (delta > 0) dpoWins++;

        // Exact DPO gradient coefficient: d/dtheta (-log sigma(z)) = -(1 - sigma(z)) * beta * (grad log pi_w - grad log pi_l)
        // Since forwardAndLoss minimizes NLL (-log pi), scaling chosen by +coeff and rejected by -coeff applies exact DPO!
        const coeff = dpoWeight * beta * (1 - sigZ);
        const cGradFwd = await model.forwardAndLoss(pair.chosen.inp, pair.chosen.tgt, tokenizer.padId, coeff);
        await cGradFwd.runBackward();
        const rGradFwd = await model.forwardAndLoss(pair.rejected.inp, pair.rejected.tgt, tokenizer.padId, -coeff);
        await rGradFwd.runBackward();
        tokensProcessed += pair.chosen.inp.length + pair.rejected.inp.length;
      }
      latestDpoWinRate = dpoWins / dpoTrainPairs.length;
      latestDpoMargin = dpoMarginSum / dpoTrainPairs.length;
    }

    const gradNorm = await model.optimizerStep(stepLr, 0.01);
    const evalRes = await avgMaskedLoss(model, trainExamples, tokenizer.padId);
    const valRes = await avgMaskedLoss(model, valExamples, tokenizer.padId);
    latestLoss = evalRes.avgLoss;

    const dt = Math.max(1, performance.now() - t0);
    params.onStep?.({
      step,
      totalSteps: params.config.steps,
      loss: evalRes.avgLoss,
      valLoss: valRes.avgLoss,
      dpoLoss: useDpo ? dpoLossSum / dpoTrainPairs.length : 0,
      dpoMargin: latestDpoMargin,
      dpoWinRate: latestDpoWinRate,
      lr: stepLr,
      perplexity: evalRes.perplexity,
      gradNorm,
      stepMs: Math.round(dt),
      tokensPerSec: Math.round((tokensProcessed / dt) * 1000),
      backend: telemetry.backend,
      heatmap: model.getWeightDeltaHeatmap(),
    });

    if (typeof requestAnimationFrame !== 'undefined') {
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    } else {
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
  }

  const finalEval = await avgMaskedLoss(model, trainExamples, tokenizer.padId);
  const valFinalEval = await avgMaskedLoss(model, valExamples, tokenizer.padId);
  const inspected = await model.generateWithInspection(tokenizer, probePrompt, 54, 0.02);

  const pplDropPct =
    valBaselineEval.perplexity > 0
      ? Number(
          (((valBaselineEval.perplexity - valFinalEval.perplexity) / valBaselineEval.perplexity) * 100).toFixed(1),
        )
      : 0;

  const transferEval: TransferEvalMetrics = {
    mode: useChronoSplit ? 'chronological_future_split' : 'heldout_sequence_split',
    trainLabels: trainCorpora.map((c) => `${c.epochId} (${c.cutoffYear ?? ''})`),
    valLabels: valCorpora.map((c) => `${c.epochId} (${c.cutoffYear ?? ''})`),
    valInitialLoss: Number(valBaselineEval.avgLoss.toFixed(4)),
    valFinalLoss: Number(valFinalEval.avgLoss.toFixed(4)),
    valInitialPerplexity: Number(valBaselineEval.perplexity.toFixed(2)),
    valFinalPerplexity: Number(valFinalEval.perplexity.toFixed(2)),
    perplexityReductionPct: pplDropPct,
  };

  const savedCheckpoint: SavedModelCheckpoint = {
    id: `ckpt-${Date.now()}`,
    name: `${sortedCorpora.map((c) => c.epochId).join(' + ')} (${params.config.loraRank === 0 ? 'Full FT + DPO' : `LoRA r=${params.config.loraRank} + DPO`})`,
    createdAt: new Date().toISOString(),
    trainedEpochs: sortedCorpora.map((c) => c.epochId),
    finalLoss: Number((finalEval.avgLoss || latestLoss).toFixed(4)),
    finalPerplexity: Number(finalEval.perplexity.toFixed(2)),
    vocab: [...tokenizer.idToToken],
    config: model.config,
    tensors: model.serializeTensors(),
  };

  await saveCheckpointToIdb(savedCheckpoint);

  return {
    telemetry,
    vocabSize: tokenizer.vocabSize,
    trainableParams: paramStats.trainable,
    totalParams: paramStats.total,
    initialLoss: baselineEval.avgLoss,
    finalLoss: finalEval.avgLoss || latestLoss,
    initialPerplexity: baselineEval.perplexity,
    finalPerplexity: finalEval.perplexity,
    finalDpoWinRate: latestDpoWinRate,
    finalDpoMargin: latestDpoMargin,
    transferEval,
    baselineGeneration,
    trainedGeneration: inspected.text,
    trainedContinuation: inspected.continuation,
    tokenInspections: inspected.inspections,
    probePrompt,
    checkpoint: model.exportCheckpoint(),
    savedCheckpoint,
  };
}

export async function runLocalCheckpointInference(
  ckpt: SavedModelCheckpoint,
  prompt: string,
  maxTokens = 48,
): Promise<{ continuation: string; inspections: TokenInspection[] }> {
  const backend = new ComputeBackend();
  await backend.init();
  const tokenizer = MathTokenizer.fromVocab(ckpt.vocab);
  const model = new WebGPUMathTransformer(ckpt.config, backend, 42);
  model.loadTensors(ckpt.tensors);
  const res = await model.generateWithInspection(tokenizer, prompt, maxTokens, 0.04);
  return { continuation: res.continuation, inspections: res.inspections };
}
