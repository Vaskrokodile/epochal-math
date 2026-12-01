import { describe, expect, it } from 'vitest';
import { ComputeBackend } from '../webgpu/gpu-context';
import { MathTokenizer } from '../webgpu/tokenizer';
import { runAutoLrFinder, runLocalCheckpointInference, runWebGPUTraining } from '../webgpu/trainer';
import { WebGPUMathTransformer } from '../webgpu/transformer';

describe('WebGPU Math Transformer, LoRA, DPO & Attention Inspector v2', () => {
  it('tokenizes and detokenizes mathematical LaTeX and special tags cleanly', () => {
    const sample = '<PROMPT>Solve \\sum_{n=1}^{\\infty} \\frac{1}{n^2}\n<ANSWER>pi^2 / 6</ANSWER>';
    const tok = new MathTokenizer([sample]);
    const ids = tok.encode(sample, true, true);
    expect(ids[0]).toBe(tok.bosId);
    expect(ids[ids.length - 1]).toBe(tok.eosId);
    expect(tok.decode(ids)).toBe(sample);
    const cloned = MathTokenizer.fromVocab(tok.idToToken);
    expect(cloned.decode(ids)).toBe(sample);
  });

  it('passes finite-difference gradient check on attention + LoRA + LM head', async () => {
    const backend = new ComputeBackend();
    await backend.init();
    const model = new WebGPUMathTransformer(
      {
        vocabSize: 16,
        dModel: 8,
        nHeads: 2,
        dFF: 16,
        nLayers: 1,
        maxSeqLen: 12,
        loraRank: 2,
        loraAlpha: 4,
      },
      backend,
      7,
    );

    const inp = [1, 4, 5, 6, 7];
    const tgt = [4, 5, 6, 7, 2];

    model.zeroGrad();
    const { runBackward } = await model.forwardAndLoss(inp, tgt, 0);
    await runBackward();

    const eps = 1e-3;
    const tensor = (model as unknown as {
      blocks: Array<{ wq: { loraA: { data: Float32Array; grad: Float32Array } } }>;
    }).blocks[0].wq.loraA;

    const analytical = tensor.grad[0];
    const orig = tensor.data[0];

    tensor.data[0] = orig + eps;
    const lossPlus = (await model.forwardAndLoss(inp, tgt, 0)).loss;

    tensor.data[0] = orig - eps;
    const lossMinus = (await model.forwardAndLoss(inp, tgt, 0)).loss;

    tensor.data[0] = orig;
    const numerical = (lossPlus - lossMinus) / (2 * eps);

    expect(Math.abs(analytical - numerical)).toBeLessThan(5e-3);
  });

  it('trains with Cosine LR + DPO, outputs token inspections, and reloads checkpoint cleanly', async () => {
    const corpusText =
      '<PROMPT>Derive the Basel sum.\n<THOUGHT>Expand sin(x)/x and match x^2 coefficients.\n<ANSWER>pi^2 / 6</ANSWER>';
    const corpus = {
      epochId: 'basel-1734' as const,
      title: 'Basel Test Corpus',
      cutoffYear: 1734,
      sequences: [
        {
          id: 'seq-1',
          kind: 'historical_derivation' as const,
          title: 'Basel Derivation',
          prompt: 'Derive the Basel sum.',
          completion: '<THOUGHT>Expand sin(x)/x and match x^2 coefficients.\n<ANSWER>pi^2 / 6</ANSWER>',
          fullText: corpusText,
        },
      ],
      preferencePairs: [
        {
          id: 'dpo-1',
          source: 'historical_dead_end' as const,
          prompt: 'Derive the Basel sum.',
          chosen: '<THOUGHT>Expand sin(x)/x and match x^2 coefficients.</THOUGHT>',
          rejected: '<THOUGHT>Try telescoping rational fractions indefinitely.</THOUGHT>',
          reason: 'Prefers root product over telescoping dead end',
        },
      ],
      prmSteps: [],
      jsonlLines: [],
      dpoJsonlLines: [],
      grpoPrompts: [],
      totalTokensEstimate: 40,
    };

    const lrSweep = await runAutoLrFinder([corpus], {
      steps: 20,
      learningRate: 0.025,
      loraRank: 4,
      dModel: 24,
      nHeads: 4,
      nLayers: 1,
      maxSeqLen: 48,
    });
    expect(lrSweep.points.length).toBeGreaterThanOrEqual(5);
    expect(lrSweep.recommendedLr).toBeGreaterThan(0);

    const summary = await runWebGPUTraining({
      corpora: [corpus],
      config: {
        steps: 35,
        learningRate: 0.03,
        loraRank: 4,
        dModel: 24,
        nHeads: 4,
        nLayers: 1,
        maxSeqLen: 48,
        enableDpoContrastive: true,
        cosineSchedule: true,
      },
    });

    expect(summary.finalLoss).toBeLessThan(summary.initialLoss * 0.35);
    expect(summary.trainedContinuation.length).toBeGreaterThan(3);
    expect(summary.tokenInspections.length).toBeGreaterThan(3);
    expect(summary.tokenInspections[0].topK.length).toBe(5);

    const inferred = await runLocalCheckpointInference(summary.savedCheckpoint, summary.probePrompt, 24);
    expect(inferred.continuation.length).toBeGreaterThan(3);
  });
});
