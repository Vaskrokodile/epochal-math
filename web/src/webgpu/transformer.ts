import type { ComputeBackend } from './gpu-context';
import { MathTokenizer } from './tokenizer';

export interface TransformerConfig {
  vocabSize: number;
  dModel: number;
  nHeads: number;
  dFF: number;
  nLayers: number;
  maxSeqLen: number;
  loraRank: number; // 0 = full fine-tune, >0 = LoRA adapters + unfrozen embeddings
  loraAlpha: number;
}

export interface TokenInspection {
  token: string;
  tokenId: number;
  prob: number;
  topK: Array<{ token: string; prob: number }>;
  contextTokens: string[];
  headAttentions: number[][]; // [head][contextIdx]
}

interface ParamTensor {
  name: string;
  data: Float32Array;
  initial: Float32Array;
  grad: Float32Array;
  m: Float32Array;
  v: Float32Array;
  trainable: boolean;
}

interface LinearLayer {
  W: ParamTensor;
  b: ParamTensor;
  loraA?: ParamTensor;
  loraB?: ParamTensor;
  inDim: number;
  outDim: number;
  scale: number;
}

interface LayerNormParams {
  gamma: ParamTensor;
  beta: ParamTensor;
}

interface TransformerBlock {
  ln1: LayerNormParams;
  wq: LinearLayer;
  wk: LinearLayer;
  wv: LinearLayer;
  wo: LinearLayer;
  ln2: LayerNormParams;
  ff1: LinearLayer;
  ff2: LinearLayer;
}

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function gaussianInit(len: number, std: number, rand: () => number): Float32Array {
  const arr = new Float32Array(len);
  for (let i = 0; i < len; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const mag = std * Math.sqrt(-2 * Math.log(u1));
    arr[i] = mag * Math.cos(2 * Math.PI * u2);
    if (i + 1 < len) {
      arr[i + 1] = mag * Math.sin(2 * Math.PI * u2);
    }
  }
  return arr;
}

function makeParam(name: string, data: Float32Array, trainable: boolean): ParamTensor {
  return {
    name,
    data,
    initial: data.slice(),
    grad: new Float32Array(data.length),
    m: new Float32Array(data.length),
    v: new Float32Array(data.length),
    trainable,
  };
}

function gelu(x: number): number {
  const c = Math.sqrt(2 / Math.PI);
  return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
}

function geluGrad(x: number): number {
  const c = Math.sqrt(2 / Math.PI);
  const inner = c * (x + 0.044715 * x * x * x);
  const th = Math.tanh(inner);
  const sech2 = 1 - th * th;
  const dInner = c * (1 + 3 * 0.044715 * x * x);
  return 0.5 * (1 + th) + 0.5 * x * sech2 * dInner;
}

export class WebGPUMathTransformer {
  public readonly config: TransformerConfig;
  private readonly backend: ComputeBackend;
  private readonly tokenEmb: ParamTensor;
  private readonly posEmb: ParamTensor;
  private readonly blocks: TransformerBlock[] = [];
  private readonly lnFinal: LayerNormParams;
  private readonly lmHead: LinearLayer;
  private readonly allParams: ParamTensor[] = [];
  private adamStepCount = 0;

  constructor(config: TransformerConfig, backend: ComputeBackend, seed = 42) {
    this.config = config;
    this.backend = backend;
    const rand = createRng(seed);
    const fullTrain = config.loraRank === 0;

    // Embeddings remain trainable in both Full FT and LoRA-from-scratch so proof tokens converge sharply
    this.tokenEmb = makeParam(
      'tokenEmb',
      gaussianInit(config.vocabSize * config.dModel, 0.05, rand),
      true,
    );
    this.posEmb = makeParam(
      'posEmb',
      gaussianInit(config.maxSeqLen * config.dModel, 0.05, rand),
      true,
    );
    this.allParams.push(this.tokenEmb, this.posEmb);

    const makeLinear = (
      name: string,
      inDim: number,
      outDim: number,
      allowLora: boolean,
    ): LinearLayer => {
      const std = Math.sqrt(1 / inDim) * 0.6;
      const W = makeParam(`${name}.W`, gaussianInit(inDim * outDim, std, rand), fullTrain || !allowLora);
      const b = makeParam(`${name}.b`, new Float32Array(outDim), true);
      this.allParams.push(W, b);

      if (!fullTrain && allowLora) {
        const r = config.loraRank;
        const loraA = makeParam(`${name}.loraA`, gaussianInit(inDim * r, 0.08, rand), true);
        const loraB = makeParam(`${name}.loraB`, new Float32Array(r * outDim), true);
        this.allParams.push(loraA, loraB);
        return { W, b, loraA, loraB, inDim, outDim, scale: config.loraAlpha / r };
      }

      return { W, b, inDim, outDim, scale: 1 };
    };

    const makeLn = (name: string): LayerNormParams => {
      const gamma = makeParam(`${name}.gamma`, new Float32Array(config.dModel).fill(1), true);
      const beta = makeParam(`${name}.beta`, new Float32Array(config.dModel), true);
      this.allParams.push(gamma, beta);
      return { gamma, beta };
    };

    for (let l = 0; l < config.nLayers; l++) {
      this.blocks.push({
        ln1: makeLn(`block${l}.ln1`),
        wq: makeLinear(`block${l}.wq`, config.dModel, config.dModel, true),
        wk: makeLinear(`block${l}.wk`, config.dModel, config.dModel, true),
        wv: makeLinear(`block${l}.wv`, config.dModel, config.dModel, true),
        wo: makeLinear(`block${l}.wo`, config.dModel, config.dModel, true),
        ln2: makeLn(`block${l}.ln2`),
        ff1: makeLinear(`block${l}.ff1`, config.dModel, config.dFF, false),
        ff2: makeLinear(`block${l}.ff2`, config.dFF, config.dModel, false),
      });
    }

    this.lnFinal = makeLn('lnFinal');
    this.lmHead = makeLinear('lmHead', config.dModel, config.vocabSize, true);
  }

  getTrainableParamCount(): { trainable: number; total: number } {
    let trainable = 0;
    let total = 0;
    for (const p of this.allParams) {
      total += p.data.length;
      if (p.trainable) trainable += p.data.length;
    }
    return { trainable, total };
  }

  zeroGrad(): void {
    for (const p of this.allParams) {
      p.grad.fill(0);
    }
  }

  private async linearForward(
    layer: LinearLayer,
    X: Float32Array,
    T: number,
  ): Promise<{ Y: Float32Array; loraH?: Float32Array }> {
    const base = await this.backend.matmul(X, layer.W.data, T, layer.inDim, layer.outDim);
    for (let t = 0; t < T; t++) {
      const row = t * layer.outDim;
      for (let j = 0; j < layer.outDim; j++) {
        base[row + j] += layer.b.data[j];
      }
    }

    if (layer.loraA && layer.loraB) {
      const r = this.config.loraRank;
      const loraH = await this.backend.matmul(X, layer.loraA.data, T, layer.inDim, r);
      const loraDelta = await this.backend.matmul(loraH, layer.loraB.data, T, r, layer.outDim);
      for (let i = 0; i < base.length; i++) {
        base[i] += layer.scale * loraDelta[i];
      }
      return { Y: base, loraH };
    }

    return { Y: base };
  }

  private async linearBackward(
    layer: LinearLayer,
    X: Float32Array,
    dY: Float32Array,
    T: number,
    loraH?: Float32Array,
  ): Promise<Float32Array> {
    if (layer.b.trainable) {
      for (let t = 0; t < T; t++) {
        const row = t * layer.outDim;
        for (let j = 0; j < layer.outDim; j++) {
          layer.b.grad[j] += dY[row + j];
        }
      }
    }

    if (layer.W.trainable) {
      const dW = await this.backend.matmulTransA(X, dY, T, layer.inDim, layer.outDim);
      for (let i = 0; i < dW.length; i++) {
        layer.W.grad[i] += dW[i];
      }
    }

    const dX = await this.backend.matmulTransB(dY, layer.W.data, T, layer.inDim, layer.outDim);

    if (layer.loraA && layer.loraB && loraH) {
      const r = this.config.loraRank;
      const scaledDY = new Float32Array(dY.length);
      for (let i = 0; i < dY.length; i++) scaledDY[i] = layer.scale * dY[i];
      if (layer.loraB.trainable) {
        const dB = await this.backend.matmulTransA(loraH, scaledDY, T, r, layer.outDim);
        for (let i = 0; i < dB.length; i++) layer.loraB.grad[i] += dB[i];
      }
      const dH = await this.backend.matmulTransB(scaledDY, layer.loraB.data, T, r, layer.outDim);
      if (layer.loraA.trainable) {
        const dA = await this.backend.matmulTransA(X, dH, T, layer.inDim, r);
        for (let i = 0; i < dA.length; i++) layer.loraA.grad[i] += dA[i];
      }
      const dXLora = await this.backend.matmulTransB(dH, layer.loraA.data, T, layer.inDim, r);
      for (let i = 0; i < dX.length; i++) dX[i] += dXLora[i];
    }

    return dX;
  }

  private layerNormForward(
    ln: LayerNormParams,
    X: Float32Array,
    T: number,
  ): { Y: Float32Array; xHat: Float32Array; invStd: Float32Array } {
    const D = this.config.dModel;
    const Y = new Float32Array(T * D);
    const xHat = new Float32Array(T * D);
    const invStd = new Float32Array(T);
    const eps = 1e-5;

    for (let t = 0; t < T; t++) {
      const off = t * D;
      let mean = 0;
      for (let d = 0; d < D; d++) mean += X[off + d];
      mean /= D;

      let variance = 0;
      for (let d = 0; d < D; d++) {
        const diff = X[off + d] - mean;
        variance += diff * diff;
      }
      variance /= D;
      const istd = 1 / Math.sqrt(variance + eps);
      invStd[t] = istd;

      for (let d = 0; d < D; d++) {
        const xh = (X[off + d] - mean) * istd;
        xHat[off + d] = xh;
        Y[off + d] = xh * ln.gamma.data[d] + ln.beta.data[d];
      }
    }
    return { Y, xHat, invStd };
  }

  private layerNormBackward(
    ln: LayerNormParams,
    dY: Float32Array,
    xHat: Float32Array,
    invStd: Float32Array,
    T: number,
  ): Float32Array {
    const D = this.config.dModel;
    const dX = new Float32Array(T * D);

    for (let t = 0; t < T; t++) {
      const off = t * D;
      let sumDXHat = 0;
      let sumDXHatXHat = 0;

      for (let d = 0; d < D; d++) {
        const dy = dY[off + d];
        if (ln.gamma.trainable) ln.gamma.grad[d] += dy * xHat[off + d];
        if (ln.beta.trainable) ln.beta.grad[d] += dy;
        const dxHat = dy * ln.gamma.data[d];
        sumDXHat += dxHat;
        sumDXHatXHat += dxHat * xHat[off + d];
      }

      const istd = invStd[t];
      for (let d = 0; d < D; d++) {
        const dxHat = dY[off + d] * ln.gamma.data[d];
        dX[off + d] = (istd / D) * (D * dxHat - sumDXHat - xHat[off + d] * sumDXHatXHat);
      }
    }
    return dX;
  }

  async forwardAndLoss(
    inputIds: number[],
    targetIds?: number[],
    padId = 0,
    lossScale = 1.0,
  ): Promise<{
    logits: Float32Array;
    loss: number;
    lastLayerAttn: Float32Array;
    runBackward: () => Promise<void>;
  }> {
    const T = Math.min(inputIds.length, this.config.maxSeqLen);
    const D = this.config.dModel;
    const H = this.config.nHeads;
    const dHead = D / H;
    const V = this.config.vocabSize;

    let x = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const tok = Math.max(0, Math.min(V - 1, inputIds[t]));
      const tokOff = tok * D;
      const posOff = t * D;
      const outOff = t * D;
      for (let d = 0; d < D; d++) {
        x[outOff + d] = this.tokenEmb.data[tokOff + d] + this.posEmb.data[posOff + d];
      }
    }

    interface BlockCache {
      xIn: Float32Array;
      ln1Out: { Y: Float32Array; xHat: Float32Array; invStd: Float32Array };
      qProj: { Y: Float32Array; loraH?: Float32Array };
      kProj: { Y: Float32Array; loraH?: Float32Array };
      vProj: { Y: Float32Array; loraH?: Float32Array };
      attnWeights: Float32Array;
      attnContext: Float32Array;
      oProj: { Y: Float32Array; loraH?: Float32Array };
      xMid: Float32Array;
      ln2Out: { Y: Float32Array; xHat: Float32Array; invStd: Float32Array };
      ff1Proj: { Y: Float32Array; loraH?: Float32Array };
      ffAct: Float32Array;
      ff2Proj: { Y: Float32Array; loraH?: Float32Array };
    }

    const blockCaches: BlockCache[] = [];

    for (const block of this.blocks) {
      const xIn = x;
      const ln1Out = this.layerNormForward(block.ln1, xIn, T);
      const qProj = await this.linearForward(block.wq, ln1Out.Y, T);
      const kProj = await this.linearForward(block.wk, ln1Out.Y, T);
      const vProj = await this.linearForward(block.wv, ln1Out.Y, T);

      const attnWeights = new Float32Array(H * T * T);
      const attnContext = new Float32Array(T * D);
      const invSqrtD = 1 / Math.sqrt(dHead);

      for (let h = 0; h < H; h++) {
        const hOff = h * dHead;
        for (let i = 0; i < T; i++) {
          let maxScore = -Infinity;
          const scores = new Float32Array(i + 1);
          for (let j = 0; j <= i; j++) {
            let dot = 0;
            const qRow = i * D + hOff;
            const kRow = j * D + hOff;
            for (let d = 0; d < dHead; d++) dot += qProj.Y[qRow + d] * kProj.Y[kRow + d];
            const s = dot * invSqrtD;
            scores[j] = s;
            if (s > maxScore) maxScore = s;
          }
          let sumExp = 0;
          for (let j = 0; j <= i; j++) {
            const e = Math.exp(scores[j] - maxScore);
            scores[j] = e;
            sumExp += e;
          }
          const wBase = (h * T + i) * T;
          for (let j = 0; j <= i; j++) {
            const p = scores[j] / sumExp;
            attnWeights[wBase + j] = p;
            const vRow = j * D + hOff;
            const outRow = i * D + hOff;
            for (let d = 0; d < dHead; d++) attnContext[outRow + d] += p * vProj.Y[vRow + d];
          }
        }
      }

      const oProj = await this.linearForward(block.wo, attnContext, T);
      const xMid = new Float32Array(T * D);
      for (let i = 0; i < T * D; i++) xMid[i] = xIn[i] + oProj.Y[i];

      const ln2Out = this.layerNormForward(block.ln2, xMid, T);
      const ff1Proj = await this.linearForward(block.ff1, ln2Out.Y, T);
      const ffAct = new Float32Array(ff1Proj.Y.length);
      for (let i = 0; i < ff1Proj.Y.length; i++) ffAct[i] = gelu(ff1Proj.Y[i]);
      const ff2Proj = await this.linearForward(block.ff2, ffAct, T);

      const xNext = new Float32Array(T * D);
      for (let i = 0; i < T * D; i++) xNext[i] = xMid[i] + ff2Proj.Y[i];

      blockCaches.push({
        xIn,
        ln1Out,
        qProj,
        kProj,
        vProj,
        attnWeights,
        attnContext,
        oProj,
        xMid,
        ln2Out,
        ff1Proj,
        ffAct,
        ff2Proj,
      });
      x = xNext;
    }

    const lnFinalOut = this.layerNormForward(this.lnFinal, x, T);
    const headProj = await this.linearForward(this.lmHead, lnFinalOut.Y, T);
    const logits = headProj.Y;

    let loss = 0;
    const probs = new Float32Array(T * V);
    let validTargets = 0;

    if (targetIds) {
      for (let t = 0; t < T; t++) {
        const tgt = targetIds[t];
        const row = t * V;
        let maxL = -Infinity;
        for (let v = 0; v < V; v++) if (logits[row + v] > maxL) maxL = logits[row + v];
        let sumExp = 0;
        for (let v = 0; v < V; v++) {
          const e = Math.exp(logits[row + v] - maxL);
          probs[row + v] = e;
          sumExp += e;
        }
        for (let v = 0; v < V; v++) probs[row + v] /= sumExp;
        if (tgt !== padId && tgt >= 0 && tgt < V) {
          loss += -Math.log(Math.max(1e-12, probs[row + tgt]));
          validTargets++;
        }
      }
      if (validTargets > 0) loss /= validTargets;
    }

    const lastLayerAttn =
      blockCaches[blockCaches.length - 1]?.attnWeights ?? new Float32Array(0);

    const runBackward = async () => {
      if (!targetIds || validTargets === 0) return;

      const dLogits = new Float32Array(T * V);
      const scale = lossScale / validTargets;
      for (let t = 0; t < T; t++) {
        const tgt = targetIds[t];
        if (tgt === padId || tgt < 0 || tgt >= V) continue;
        const row = t * V;
        for (let v = 0; v < V; v++) {
          dLogits[row + v] = (probs[row + v] - (v === tgt ? 1 : 0)) * scale;
        }
      }

      let dx = await this.linearBackward(this.lmHead, lnFinalOut.Y, dLogits, T, headProj.loraH);
      dx = this.layerNormBackward(this.lnFinal, dx, lnFinalOut.xHat, lnFinalOut.invStd, T);

      for (let l = this.blocks.length - 1; l >= 0; l--) {
        const block = this.blocks[l];
        const c = blockCaches[l];

        const dFFAct = await this.linearBackward(block.ff2, c.ffAct, dx, T, c.ff2Proj.loraH);
        const dFFPre = new Float32Array(dFFAct.length);
        for (let i = 0; i < dFFAct.length; i++) dFFPre[i] = dFFAct[i] * geluGrad(c.ff1Proj.Y[i]);
        const dLn2Y = await this.linearBackward(block.ff1, c.ln2Out.Y, dFFPre, T, c.ff1Proj.loraH);
        const dXMidFromFF = this.layerNormBackward(block.ln2, dLn2Y, c.ln2Out.xHat, c.ln2Out.invStd, T);

        const dXMid = new Float32Array(T * D);
        for (let i = 0; i < T * D; i++) dXMid[i] = dx[i] + dXMidFromFF[i];

        const dAttnContext = await this.linearBackward(block.wo, c.attnContext, dXMid, T, c.oProj.loraH);
        const dQ = new Float32Array(T * D);
        const dK = new Float32Array(T * D);
        const dV = new Float32Array(T * D);
        const invSqrtD = 1 / Math.sqrt(dHead);

        for (let h = 0; h < H; h++) {
          const hOff = h * dHead;
          for (let i = 0; i < T; i++) {
            const wBase = (h * T + i) * T;
            const dP = new Float32Array(i + 1);
            let sumP_dP = 0;

            for (let j = 0; j <= i; j++) {
              const p = c.attnWeights[wBase + j];
              let dp = 0;
              for (let d = 0; d < dHead; d++) {
                const dc = dAttnContext[i * D + hOff + d];
                dp += dc * c.vProj.Y[j * D + hOff + d];
                dV[j * D + hOff + d] += p * dc;
              }
              dP[j] = dp;
              sumP_dP += p * dp;
            }

            for (let j = 0; j <= i; j++) {
              const p = c.attnWeights[wBase + j];
              const dScore = p * (dP[j] - sumP_dP) * invSqrtD;
              for (let d = 0; d < dHead; d++) {
                dQ[i * D + hOff + d] += dScore * c.kProj.Y[j * D + hOff + d];
                dK[j * D + hOff + d] += dScore * c.qProj.Y[i * D + hOff + d];
              }
            }
          }
        }

        const dLn1FromQ = await this.linearBackward(block.wq, c.ln1Out.Y, dQ, T, c.qProj.loraH);
        const dLn1FromK = await this.linearBackward(block.wk, c.ln1Out.Y, dK, T, c.kProj.loraH);
        const dLn1FromV = await this.linearBackward(block.wv, c.ln1Out.Y, dV, T, c.vProj.loraH);
        const dLn1Y = new Float32Array(T * D);
        for (let i = 0; i < T * D; i++) dLn1Y[i] = dLn1FromQ[i] + dLn1FromK[i] + dLn1FromV[i];
        const dXInFromAttn = this.layerNormBackward(block.ln1, dLn1Y, c.ln1Out.xHat, c.ln1Out.invStd, T);

        const dXIn = new Float32Array(T * D);
        for (let i = 0; i < T * D; i++) dXIn[i] = dXMid[i] + dXInFromAttn[i];
        dx = dXIn;
      }

      for (let t = 0; t < T; t++) {
        const tok = Math.max(0, Math.min(V - 1, inputIds[t]));
        const tokOff = tok * D;
        const posOff = t * D;
        const gOff = t * D;
        for (let d = 0; d < D; d++) {
          if (this.tokenEmb.trainable) this.tokenEmb.grad[tokOff + d] += dx[gOff + d];
          if (this.posEmb.trainable) this.posEmb.grad[posOff + d] += dx[gOff + d];
        }
      }
    };

    return { logits, loss, lastLayerAttn, runBackward };
  }

  async optimizerStep(lr: number, weightDecay = 0.01): Promise<number> {
    this.adamStepCount++;
    let sqNorm = 0;
    for (const p of this.allParams) {
      if (!p.trainable) continue;
      for (let i = 0; i < p.grad.length; i++) sqNorm += p.grad[i] * p.grad[i];
    }
    const gradNorm = Math.sqrt(sqNorm);
    const maxClip = 1.5;
    const clipScale = gradNorm > maxClip ? maxClip / gradNorm : 1.0;

    for (const p of this.allParams) {
      if (!p.trainable) continue;
      if (clipScale < 1.0) {
        for (let i = 0; i < p.grad.length; i++) p.grad[i] *= clipScale;
      }
      await this.backend.adamwStep(p.data, p.grad, p.m, p.v, {
        lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weightDecay,
        step: this.adamStepCount,
      });
    }

    return gradNorm;
  }

  async evaluatePerplexity(tokenSequences: number[][], padId = 0): Promise<{ avgLoss: number; perplexity: number }> {
    let totalLoss = 0;
    let count = 0;
    for (const seq of tokenSequences) {
      if (seq.length < 2) continue;
      const inp = seq.slice(0, this.config.maxSeqLen - 1);
      const tgt = seq.slice(1, inp.length + 1);
      const { loss } = await this.forwardAndLoss(inp, tgt, padId);
      totalLoss += loss;
      count++;
    }
    const avgLoss = count > 0 ? totalLoss / count : 0;
    return { avgLoss, perplexity: Math.exp(Math.min(18, avgLoss)) };
  }

  async generateWithInspection(
    tokenizer: MathTokenizer,
    prompt: string,
    maxNewTokens = 52,
    temperature = 0.02,
  ): Promise<{ text: string; continuation: string; inspections: TokenInspection[] }> {
    const ids = tokenizer.encode(prompt, true, false);
    const promptLen = ids.length;
    const V = this.config.vocabSize;
    const H = this.config.nHeads;
    const inspections: TokenInspection[] = [];

    for (let step = 0; step < maxNewTokens; step++) {
      const window = ids.slice(-this.config.maxSeqLen);
      const T = window.length;
      const { logits, lastLayerAttn } = await this.forwardAndLoss(window);
      const lastOff = (T - 1) * V;

      let maxL = -Infinity;
      for (let v = 0; v < V; v++) if (logits[lastOff + v] > maxL) maxL = logits[lastOff + v];
      const probs = new Float32Array(V);
      let sum = 0;
      const temp = Math.max(0.05, temperature);
      for (let v = 0; v < V; v++) {
        const e = Math.exp((logits[lastOff + v] - maxL) / temp);
        probs[v] = e;
        sum += e;
      }
      for (let v = 0; v < V; v++) probs[v] /= sum;

      // Top-5 candidates
      const ranked: Array<{ id: number; prob: number }> = [];
      for (let v = 0; v < V; v++) {
        if (ranked.length < 5 || probs[v] > ranked[ranked.length - 1].prob) {
          ranked.push({ id: v, prob: probs[v] });
          ranked.sort((a, b) => b.prob - a.prob);
          if (ranked.length > 5) ranked.pop();
        }
      }

      let nextId = ranked[0].id;
      // Avoid instant degenerate <EOS> on the first 4 tokens if another strong candidate exists
      if (nextId === tokenizer.eosId && step < 4 && ranked.length > 1) {
        nextId = ranked[1].id;
      }
      if (nextId === tokenizer.eosId) break;

      const headAttentions: number[][] = [];
      for (let h = 0; h < H; h++) {
        const wBase = (h * T + (T - 1)) * T;
        const arr: number[] = [];
        for (let j = 0; j < T; j++) arr.push(lastLayerAttn[wBase + j] ?? 0);
        headAttentions.push(arr);
      }

      inspections.push({
        token: tokenizer.idToToken[nextId] ?? '',
        tokenId: nextId,
        prob: probs[nextId],
        topK: ranked.map((r) => ({
          token: tokenizer.idToToken[r.id] ?? '',
          prob: r.prob,
        })),
        contextTokens: window.map((id) => tokenizer.idToToken[id] ?? ''),
        headAttentions,
      });

      ids.push(nextId);
    }

    return {
      text: tokenizer.decode(ids),
      continuation: tokenizer.decode(ids.slice(promptLen)),
      inspections,
    };
  }

  async generate(
    tokenizer: MathTokenizer,
    prompt: string,
    maxNewTokens = 44,
    temperature = 0.05,
  ): Promise<string> {
    const res = await this.generateWithInspection(tokenizer, prompt, maxNewTokens, temperature);
    return res.text;
  }

  getWeightDeltaHeatmap(): Array<{ label: string; deltaNorm: number }> {
    return this.allParams
      .filter((p) => p.trainable)
      .map((p) => {
        let sumSq = 0;
        for (let i = 0; i < p.data.length; i++) {
          const d = p.data[i] - p.initial[i];
          sumSq += d * d;
        }
        return {
          label: p.name,
          deltaNorm: Math.sqrt(sumSq / Math.max(1, p.data.length)),
        };
      });
  }

  serializeTensors(): Array<{ name: string; values: number[] }> {
    return this.allParams.map((p) => ({
      name: p.name,
      values: Array.from(p.data),
    }));
  }

  loadTensors(tensors: Array<{ name: string; values: number[] }>): void {
    const byName = new Map(tensors.map((t) => [t.name, t.values]));
    for (const p of this.allParams) {
      const vals = byName.get(p.name);
      if (vals && vals.length === p.data.length) {
        p.data.set(vals);
        p.initial.set(vals);
      }
    }
  }

  exportCheckpoint(): Record<string, unknown> {
    return {
      format: 'epochal-math-webgpu-checkpoint-v2',
      config: this.config,
      steps: this.adamStepCount,
      trainableWeights: this.allParams
        .filter((p) => p.trainable)
        .map((p) => ({
          name: p.name,
          length: p.data.length,
          values: Array.from(p.data.slice(0, 64)),
          l2Norm: Math.sqrt(p.data.reduce((a, b) => a + b * b, 0)),
        })),
    };
  }
}
