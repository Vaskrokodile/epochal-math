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
  cosineSchedule?: boolean;
}

export interface TrainingStepMetric {
  step: number;
  totalSteps: number;
  loss: number;
  dpoMarginLoss: number;
  lr: number;
  perplexity: number;
  gradNorm: number;
  stepMs: number;
  tokensPerSec: number;
  backend: 'webgpu' | 'cpu-fallback';
  heatmap: Array<{ label: string; deltaNorm: number }>;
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

export async function runAutoLrFinder(
  corpora: TrainingCorpusBundle[],
  baseConfig: TrainingConfig,
): Promise<{ points: LrFinderPoint[]; recommendedLr: number }> {
  const backend = new ComputeBackend();
  await backend.init();

  const texts = corpora.flatMap((c) => c.sequences.map((s) => s.fullText));
  const tokenizer = new MathTokenizer(texts);
  const encodedSeqs = texts.map((t) => tokenizer.encode(t, true, true));

  const candidateLrs = [0.002, 0.004, 0.008, 0.015, 0.025, 0.04, 0.06, 0.09];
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

    // Run 3 steps at candidate lr
    for (let s = 0; s < 3; s++) {
      model.zeroGrad();
      const seq = encodedSeqs[0];
      if (seq && seq.length >= 2) {
        const inp = seq.slice(0, baseConfig.maxSeqLen - 1);
        const tgt = seq.slice(1, inp.length + 1);
        const { runBackward } = await model.forwardAndLoss(inp, tgt, tokenizer.padId);
        await runBackward();
        await model.optimizerStep(lr, 0.01);
      }
    }
    const ev = await model.evaluatePerplexity(encodedSeqs.slice(0, 2), tokenizer.padId);
    points.push({ lr, loss: Number(ev.avgLoss.toFixed(4)) });
  }

  let best = points[0];
  for (const pt of points) {
    if (Number.isFinite(pt.loss) && pt.loss < best.loss) best = pt;
  }
  return { points, recommendedLr: best?.lr ?? 0.025 };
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
  const corporaList = params.corpora && params.corpora.length > 0
    ? params.corpora
    : params.corpus
      ? [params.corpus]
      : [];
  if (corporaList.length === 0) {
    throw new Error('At least one unlocked corpus is required for training.');
  }

  const backend = new ComputeBackend();
  const telemetry = await backend.init();

  const texts = corporaList.flatMap((c) => c.sequences.map((s) => s.fullText));
  const preferencePairs = corporaList.flatMap((c) => c.preferencePairs ?? []);
  const dpoTexts = preferencePairs.flatMap((p) => [
    `<PROMPT>${p.prompt}\n${p.chosen}`,
    `<PROMPT>${p.prompt}\n${p.rejected}`,
  ]);

  const tokenizer = new MathTokenizer([...texts, ...dpoTexts]);
  const encodedSeqs = texts.map((t) => tokenizer.encode(t, true, true));
  const encodedRejected = preferencePairs.map((p) =>
    tokenizer.encode(`<PROMPT>${p.prompt}\n${p.rejected}`, true, true),
  );

  const model = new WebGPUMathTransformer(
    {
      vocabSize: tokenizer.vocabSize,
      dModel: params.config.dModel,
      nHeads: params.config.nHeads,
      dFF: params.config.dModel * 2,
      nLayers: params.config.nLayers,
      maxSeqLen: params.config.maxSeqLen,
      loraRank: params.config.loraRank,
      loraAlpha: Math.max(8, params.config.loraRank * 2),
    },
    backend,
    1735,
  );

  const paramStats = model.getTrainableParamCount();
  const firstSeq = corporaList[0].sequences[0];
  const probePrompt = `<PROMPT>${firstSeq?.prompt ?? 'Derive the theorem.'}\n<THOUGHT>`;
  const baselineEval = await model.evaluatePerplexity(encodedSeqs, tokenizer.padId);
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
  const useDpo = params.config.enableDpoContrastive ?? true;
  let latestLoss = baselineEval.avgLoss;

  for (let step = 1; step <= params.config.steps; step++) {
    if (params.signal?.aborted) break;
    const t0 = performance.now();

    // Linear warmup (10%) + cosine annealing down to 15% of peak LR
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

    for (const seq of encodedSeqs) {
      if (seq.length < 2) continue;
      const chunkLen = params.config.maxSeqLen - 1;
      for (let start = 0; start < seq.length - 1; start += Math.max(24, Math.floor(chunkLen * 0.75))) {
        const inp = seq.slice(start, start + chunkLen);
        const tgt = seq.slice(start + 1, start + 1 + inp.length);
        if (inp.length < 2) continue;
        const { runBackward } = await model.forwardAndLoss(inp, tgt, tokenizer.padId, 1.0);
        await runBackward();
        tokensProcessed += inp.length;
      }
    }

    // DPO / Contrastive Dead-End Push-Away term (mild negative gradient on rejected dead-end continuations)
    let dpoMarginLoss = 0;
    if (useDpo && encodedRejected.length > 0) {
      const rejSeq = encodedRejected[(step - 1) % encodedRejected.length];
      if (rejSeq && rejSeq.length >= 4) {
        const inp = rejSeq.slice(0, params.config.maxSeqLen - 1);
        const tgt = rejSeq.slice(1, inp.length + 1);
        const { loss: rejLoss, runBackward } = await model.forwardAndLoss(inp, tgt, tokenizer.padId, -0.05);
        await runBackward();
        dpoMarginLoss = Math.max(0, 3.0 - rejLoss);
      }
    }

    const gradNorm = await model.optimizerStep(stepLr, 0.01);
    const evalRes = await model.evaluatePerplexity(encodedSeqs, tokenizer.padId);
    latestLoss = evalRes.avgLoss;

    const dt = Math.max(1, performance.now() - t0);
    params.onStep?.({
      step,
      totalSteps: params.config.steps,
      loss: evalRes.avgLoss,
      dpoMarginLoss,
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

  const finalEval = await model.evaluatePerplexity(encodedSeqs, tokenizer.padId);
  const inspected = await model.generateWithInspection(tokenizer, probePrompt, 54, 0.02);

  const savedCheckpoint: SavedModelCheckpoint = {
    id: `ckpt-${Date.now()}`,
    name: `${corporaList.map((c) => c.epochId).join(' + ')} (${params.config.loraRank === 0 ? 'Full FT' : `LoRA r=${params.config.loraRank}`})`,
    createdAt: new Date().toISOString(),
    trainedEpochs: corporaList.map((c) => c.epochId),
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
