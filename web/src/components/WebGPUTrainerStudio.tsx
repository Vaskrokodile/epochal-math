import {
  Cpu,
  DownloadSimple,
  Gauge,
  Lightning,
  LockKey,
  Play,
  Stop,
  Trash,
} from '@phosphor-icons/react';
import { useEffect, useRef, useState } from 'react';
import type { EpochPublic, SessionRecord, TrainingCorpusBundle } from '@shared/types';
import { fetchTrainingCorpus } from '../lib/api';
import {
  deleteCheckpointFromIdb,
  listCheckpointsFromIdb,
  type SavedModelCheckpoint,
} from '../webgpu/checkpoint-store';
import {
  ComputeBackend,
  type GpuDeviceTelemetry,
  type WebGPUBenchmarkResult,
} from '../webgpu/gpu-context';
import {
  runAutoLrFinder,
  runWebGPUTraining,
  type LrFinderPoint,
  type TrainingConfig,
  type TrainingStepMetric,
  type TrainingSummary,
} from '../webgpu/trainer';

interface WebGPUTrainerStudioProps {
  epochs: EpochPublic[];
  sessions: SessionRecord[];
  activeSession: SessionRecord | null;
  gpuTelemetry: GpuDeviceTelemetry | null;
  onSelectEpochToSolve: (epoch: EpochPublic) => void;
  onCheckpointsChanged?: (ckpts: SavedModelCheckpoint[]) => void;
}

export function WebGPUTrainerStudio({
  epochs,
  sessions,
  activeSession,
  gpuTelemetry,
  onSelectEpochToSolve,
  onCheckpointsChanged,
}: WebGPUTrainerStudioProps) {
  const solvedSessions = sessions.filter((s) => s.unlocked);
  const [selectedSessionIds, setSelectedSessionIds] = useState<string[]>(() =>
    activeSession?.unlocked
      ? [activeSession.id]
      : solvedSessions[0]
        ? [solvedSessions[0].id]
        : [],
  );
  const [corpora, setCorpora] = useState<TrainingCorpusBundle[]>([]);
  const [corpusError, setCorpusError] = useState<string | null>(null);
  const [loadingCorpus, setLoadingCorpus] = useState(false);

  const [loraRank, setLoraRank] = useState<0 | 4 | 8 | 16>(0); // Full FT default for fast crisp convergence
  const [steps, setSteps] = useState<number>(40);
  const [learningRate, setLearningRate] = useState<number>(0.03);
  const [enableDpo, setEnableDpo] = useState<boolean>(true);
  const [cosineSchedule, setCosineSchedule] = useState<boolean>(true);

  const [training, setTraining] = useState(false);
  const [metrics, setMetrics] = useState<TrainingStepMetric[]>([]);
  const [baselineGen, setBaselineGen] = useState<string>('');
  const [probePrompt, setProbePrompt] = useState<string>('');
  const [paramStats, setParamStats] = useState<{
    trainable: number;
    total: number;
    vocabSize: number;
  } | null>(null);
  const [summary, setSummary] = useState<TrainingSummary | null>(null);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number>(0);

  const [benchmark, setBenchmark] = useState<WebGPUBenchmarkResult | null>(null);
  const [benchmarking, setBenchmarking] = useState(false);

  const [lrPoints, setLrPoints] = useState<LrFinderPoint[]>([]);
  const [findingLr, setFindingLr] = useState(false);

  const [savedCheckpoints, setSavedCheckpoints] = useState<SavedModelCheckpoint[]>([]);
  const abortRef = useRef<AbortController | null>(null);

  const refreshSaved = async () => {
    const list = await listCheckpointsFromIdb();
    setSavedCheckpoints(list);
    onCheckpointsChanged?.(list);
  };

  useEffect(() => {
    void refreshSaved();
  }, []);

  useEffect(() => {
    if (activeSession?.unlocked && !selectedSessionIds.includes(activeSession.id)) {
      setSelectedSessionIds([activeSession.id]);
    } else if (selectedSessionIds.length === 0 && solvedSessions[0]) {
      setSelectedSessionIds([solvedSessions[0].id]);
    }
  }, [activeSession?.id, activeSession?.unlocked]);

  useEffect(() => {
    if (selectedSessionIds.length === 0) {
      setCorpora([]);
      return;
    }
    let cancelled = false;
    setLoadingCorpus(true);
    setCorpusError(null);
    Promise.all(selectedSessionIds.map((id) => fetchTrainingCorpus(id)))
      .then((results) => {
        if (cancelled) return;
        const loaded: TrainingCorpusBundle[] = [];
        for (const r of results) {
          if (!r.locked) loaded.push(r.corpus);
        }
        setCorpora(loaded);
        if (loaded.length === 0) setCorpusError('Selected sessions are locked.');
      })
      .catch((err) => {
        if (!cancelled) setCorpusError(err instanceof Error ? err.message : 'Failed to load corpus');
      })
      .finally(() => {
        if (!cancelled) setLoadingCorpus(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSessionIds.join(',')]);

  const toggleSessionSelection = (id: string) => {
    setSelectedSessionIds((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev, id],
    );
  };

  const runGemmBench = async () => {
    setBenchmarking(true);
    try {
      const backend = new ComputeBackend();
      await backend.init();
      const res = await backend.benchmarkGemm(512, 16);
      setBenchmark(res);
    } finally {
      setBenchmarking(false);
    }
  };

  const runLrFinder = async () => {
    if (corpora.length === 0) return;
    setFindingLr(true);
    try {
      const res = await runAutoLrFinder(corpora, {
        steps,
        learningRate,
        loraRank,
        dModel: 48,
        nHeads: 4,
        nLayers: 2,
        maxSeqLen: 96,
      });
      setLrPoints(res.points);
      setLearningRate(res.recommendedLr);
    } finally {
      setFindingLr(false);
    }
  };

  const startTraining = async () => {
    if (corpora.length === 0) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setTraining(true);
    setMetrics([]);
    setSummary(null);
    setBaselineGen('');
    setSelectedTokenIdx(0);

    const cfg: TrainingConfig = {
      steps,
      learningRate,
      loraRank,
      dModel: 48,
      nHeads: 4,
      nLayers: 2,
      maxSeqLen: 96,
      enableDpoContrastive: enableDpo,
      cosineSchedule,
    };

    try {
      const result = await runWebGPUTraining({
        corpora,
        config: cfg,
        signal: controller.signal,
        onInit: (info) => {
          setParamStats({
            trainable: info.trainableParams,
            total: info.totalParams,
            vocabSize: info.vocabSize,
          });
          setBaselineGen(info.baselineGeneration);
          setProbePrompt(info.probePrompt);
        },
        onStep: (metric) => {
          setMetrics((prev) => [...prev, metric]);
        },
      });
      setSummary(result);
      await refreshSaved();
    } finally {
      setTraining(false);
    }
  };

  const downloadFile = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const latestMetric = metrics[metrics.length - 1];
  const maxLoss = Math.max(0.5, ...metrics.map((m) => m.loss), summary?.initialLoss ?? 3);
  const allSequences = corpora.flatMap((c) => c.sequences);
  const allPreferencePairs = corpora.flatMap((c) => c.preferencePairs ?? []);
  const inspectedTok = summary?.tokenInspections[selectedTokenIdx];

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-accent">
            Tiled 16×16 WGSL Compute + IndexedDB Checkpoints
          </p>
          <h1 className="mt-2 text-3xl font-medium tracking-tight text-ink">
            WebGPU Transformer, DPO &amp; Attention Lab
          </h1>
          <p className="mt-1.5 max-w-[65ch] text-sm text-ink-soft">
            Train multi-epoch curricula on unlocked SFT + DPO dead-end contrast pairs, benchmark your GPU’s tiled GEMM throughput, inspect per-token attention heads, and deploy checkpoints back into any Time Portal.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => void runGemmBench()}
            disabled={benchmarking}
            className="flex h-10 items-center gap-2 rounded-md border border-line bg-surface px-3.5 font-mono text-xs text-ink hover:border-accent disabled:opacity-50"
          >
            <Gauge size={15} className="text-accent" />
            <span>
              {benchmarking
                ? 'Running 512³ GEMM...'
                : benchmark
                  ? `${benchmark.gflops} GFLOP/s (${benchmark.avgMs}ms)`
                  : 'Benchmark GPU GFLOP/s'}
            </span>
          </button>

          <div className="rounded-md border border-line bg-surface px-3.5 py-2 font-mono text-xs">
            <div className="text-[10px] text-muted">ADAPTER</div>
            <div className="flex items-center gap-2 font-medium text-ink">
              <span
                className={`h-2 w-2 rounded-full ${
                  gpuTelemetry?.backend === 'webgpu' ? 'bg-verified' : 'bg-amber'
                }`}
              />
              <span>{gpuTelemetry?.adapterLabel ?? 'Probing...'}</span>
            </div>
          </div>
        </div>
      </div>

      {solvedSessions.length === 0 ? (
        <section className="mt-8 rounded-md border border-line bg-surface p-8">
          <div className="flex items-start gap-4">
            <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-md border border-amber/30 bg-amber/10 text-amber">
              <LockKey size={22} />
            </div>
            <div>
              <h2 className="text-lg font-medium text-ink">No Unlocked Training Corpora Yet</h2>
              <p className="mt-1.5 max-w-xl text-sm text-ink-soft">
                Training sequences and DPO dead-end pairs stay cryptographically sealed until an epoch is solved inside its Time Portal. Pick an epoch below to unlock it first.
              </p>
              <div className="mt-5 flex flex-wrap gap-2">
                {epochs.map((ep) => (
                  <button
                    key={ep.id}
                    type="button"
                    onClick={() => onSelectEpochToSolve(ep)}
                    className="flex h-9 items-center gap-2 rounded-md border border-line bg-bg px-3 text-xs font-medium text-ink hover:border-accent"
                  >
                    <span className="font-mono text-accent">{ep.year}</span>
                    <span>{ep.title}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>
      ) : (
        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Config, Multi-Epoch Curriculum, Auto-LR & Saved Checkpoints */}
          <section className="space-y-6 lg:col-span-4">
            <div className="space-y-4 rounded-md border border-line bg-surface p-5">
              <div>
                <div className="font-mono text-xs uppercase tracking-wider text-muted">
                  Multi-Epoch Unlocked Curriculum ({selectedSessionIds.length} selected)
                </div>
                <div className="mt-2 max-h-36 space-y-1.5 overflow-y-auto rounded border border-line bg-bg p-2">
                  {solvedSessions.map((s) => {
                    const ep = epochs.find((e) => e.id === s.epochId);
                    const checked = selectedSessionIds.includes(s.id);
                    return (
                      <label
                        key={s.id}
                        className="flex cursor-pointer items-center justify-between gap-2 rounded px-2 py-1 text-xs hover:bg-surface"
                      >
                        <span className="flex items-center gap-2">
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={training}
                            onChange={() => toggleSessionSelection(s.id)}
                            className="accent-accent"
                          />
                          <span className="font-medium text-ink">{ep?.title ?? s.epochId}</span>
                        </span>
                        <span className="font-mono text-[10px] text-muted">{s.cutoffYear}</span>
                      </label>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label htmlFor="lora-rank" className="block font-mono text-[11px] text-ink-soft">
                    Mode
                  </label>
                  <select
                    id="lora-rank"
                    value={loraRank}
                    onChange={(e) => setLoraRank(Number(e.target.value) as 0 | 4 | 8 | 16)}
                    disabled={training}
                    className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink"
                  >
                    <option value={0}>Full FT</option>
                    <option value={4}>LoRA r=4</option>
                    <option value={8}>LoRA r=8</option>
                    <option value={16}>LoRA r=16</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="train-steps" className="block font-mono text-[11px] text-ink-soft">
                    Steps
                  </label>
                  <input
                    id="train-steps"
                    type="number"
                    min={10}
                    max={120}
                    value={steps}
                    disabled={training}
                    onChange={(e) => setSteps(Math.max(10, Math.min(120, Number(e.target.value) || 40)))}
                    className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink tabular-nums"
                  />
                </div>

                <div>
                  <label htmlFor="train-lr" className="block font-mono text-[11px] text-ink-soft">
                    Peak LR
                  </label>
                  <input
                    id="train-lr"
                    type="number"
                    step={0.005}
                    min={0.001}
                    max={0.12}
                    value={learningRate}
                    disabled={training}
                    onChange={(e) => setLearningRate(Number(e.target.value) || 0.03)}
                    className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink tabular-nums"
                  />
                </div>
              </div>

              <div className="space-y-1.5 text-xs text-ink-soft">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={enableDpo} onChange={(e) => setEnableDpo(e.target.checked)} disabled={training} className="accent-accent" />
                  <span>DPO Dead-End Contrastive Loss ({allPreferencePairs.length} pairs)</span>
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={cosineSchedule} onChange={(e) => setCosineSchedule(e.target.checked)} disabled={training} className="accent-accent" />
                  <span>Cosine LR Annealing + 10% Linear Warmup</span>
                </label>
              </div>

              <div className="flex gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => void runLrFinder()}
                  disabled={training || findingLr || corpora.length === 0}
                  className="flex h-10 items-center gap-1.5 rounded-md border border-line bg-bg px-3 font-mono text-xs text-ink hover:border-accent disabled:opacity-50"
                >
                  <Lightning size={14} className="text-accent" />
                  <span>{findingLr ? 'Sweeping...' : 'Auto-LR'}</span>
                </button>

                {training ? (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    className="flex h-10 flex-1 items-center justify-center gap-2 rounded-md bg-danger px-4 text-sm font-medium text-white"
                  >
                    <Stop size={15} weight="fill" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void startTraining()}
                    disabled={corpora.length === 0 || loadingCorpus}
                    className="flex h-10 flex-1 items-center justify-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-white transition-colors hover:bg-accent-hover disabled:opacity-50"
                  >
                    <Play size={15} weight="fill" />
                    <span>Train &amp; Save Model</span>
                  </button>
                )}
              </div>

              {lrPoints.length > 0 && (
                <div className="rounded border border-line bg-bg p-2.5 font-mono text-[11px]">
                  <div className="text-muted">Auto-LR Sweep (selected LR = {learningRate})</div>
                  <div className="mt-1 flex flex-wrap gap-1.5 tabular-nums">
                    {lrPoints.map((pt) => (
                      <span
                        key={pt.lr}
                        className={`rounded px-1.5 py-0.5 ${
                          pt.lr === learningRate ? 'bg-accent text-white' : 'bg-surface text-ink-soft'
                        }`}
                      >
                        {pt.lr}: {pt.loss}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {corpusError && (
                <div className="rounded border border-danger/30 bg-danger/5 p-2.5 text-xs text-danger">
                  {corpusError}
                </div>
              )}

              {paramStats && (
                <div className="grid grid-cols-3 gap-2 border-t border-line pt-3 font-mono text-xs tabular-nums">
                  <div>
                    <div className="text-[10px] text-muted">TRAINABLE</div>
                    <div className="font-medium text-ink">{paramStats.trainable.toLocaleString()}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-muted">TOTAL</div>
                    <div className="font-medium text-ink">{paramStats.total.toLocaleString()}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-muted">VOCAB</div>
                    <div className="font-medium text-ink">{paramStats.vocabSize}</div>
                  </div>
                </div>
              )}
            </div>

            {/* SFT + DPO Exports */}
            {corpora.length > 0 && (
              <div className="rounded-md border border-line bg-surface p-5">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-medium text-ink">SFT &amp; DPO Contrastive Corpus</h2>
                  <span className="font-mono text-xs text-muted tabular-nums">
                    {allSequences.length} SFT · {allPreferencePairs.length} DPO
                  </span>
                </div>

                {allPreferencePairs.length > 0 && (
                  <div className="mt-3 max-h-40 space-y-2 overflow-y-auto">
                    {allPreferencePairs.slice(0, 3).map((pair) => (
                      <div key={pair.id} className="rounded border border-line bg-bg p-2.5 text-[11px]">
                        <div className="font-mono text-verified">CHOSEN: {pair.chosen.slice(0, 90)}…</div>
                        <div className="mt-1 font-mono text-danger">REJECTED: {pair.rejected.slice(0, 90)}…</div>
                      </div>
                    ))}
                  </div>
                )}

                <div className="mt-3 flex flex-wrap gap-2 border-t border-line pt-3">
                  <button
                    type="button"
                    onClick={() =>
                      downloadFile(
                        `epochal-sft.jsonl`,
                        corpora.flatMap((c) => c.jsonlLines).join('\n'),
                        'application/jsonl',
                      )
                    }
                    className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                  >
                    <DownloadSimple size={13} />
                    <span>SFT .jsonl</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadFile(
                        `epochal-dpo.jsonl`,
                        corpora.flatMap((c) => c.dpoJsonlLines).join('\n'),
                        'application/jsonl',
                      )
                    }
                    className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                  >
                    <DownloadSimple size={13} />
                    <span>DPO .jsonl</span>
                  </button>
                  {summary && (
                    <button
                      type="button"
                      onClick={() =>
                        downloadFile(
                          `epochal-checkpoint.json`,
                          JSON.stringify(summary.checkpoint, null, 2),
                          'application/json',
                        )
                      }
                      className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                    >
                      <DownloadSimple size={13} />
                      <span>Weights</span>
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Persistent IndexedDB Checkpoints */}
            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-medium text-ink">Saved IndexedDB Models</h2>
                <span className="font-mono text-xs text-muted">{savedCheckpoints.length} saved</span>
              </div>
              {savedCheckpoints.length === 0 ? (
                <p className="mt-2 text-xs text-muted">
                  Trained models automatically save to IndexedDB and can be deployed back inside any Time Portal.
                </p>
              ) : (
                <div className="mt-3 space-y-2">
                  {savedCheckpoints.slice(0, 5).map((ck) => (
                    <div key={ck.id} className="flex items-center justify-between gap-2 rounded border border-line bg-bg px-3 py-2 text-xs">
                      <div className="min-w-0">
                        <div className="truncate font-medium text-ink">{ck.name}</div>
                        <div className="font-mono text-[10px] text-muted tabular-nums">
                          Loss {ck.finalLoss} · PPL {ck.finalPerplexity} · {ck.trainedEpochs.length} epoch(s)
                        </div>
                      </div>
                      <button
                        type="button"
                        aria-label="Delete checkpoint"
                        onClick={async () => {
                          await deleteCheckpointFromIdb(ck.id);
                          await refreshSaved();
                        }}
                        className="p-1 text-muted hover:text-danger"
                      >
                        <Trash size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* Right Live Telemetry, Loss Curve, Attention Inspector & Generation */}
          <section className="space-y-6 lg:col-span-8">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-md border border-line bg-surface p-4">
                <div className="font-mono text-[11px] text-muted">STEP</div>
                <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                  {latestMetric ? `${latestMetric.step}/${latestMetric.totalSteps}` : `0/${steps}`}
                </div>
              </div>
              <div className="rounded-md border border-line bg-surface p-4">
                <div className="font-mono text-[11px] text-muted">LOSS</div>
                <div className="mt-1 font-mono text-2xl font-medium text-accent tabular-nums">
                  {latestMetric ? latestMetric.loss.toFixed(4) : '—'}
                </div>
              </div>
              <div className="rounded-md border border-line bg-surface p-4">
                <div className="font-mono text-[11px] text-muted">PERPLEXITY</div>
                <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                  {latestMetric ? latestMetric.perplexity.toFixed(2) : '—'}
                </div>
              </div>
              <div className="rounded-md border border-line bg-surface p-4">
                <div className="font-mono text-[11px] text-muted">THROUGHPUT</div>
                <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                  {latestMetric ? `${latestMetric.tokensPerSec.toLocaleString()} t/s` : '—'}
                </div>
              </div>
            </div>

            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-medium text-ink">Training Loss Trajectory</h3>
                  <p className="text-xs text-muted">
                    {latestMetric ? `Current Cosine LR: ${latestMetric.lr.toFixed(4)} · Grad Norm: ${latestMetric.gradNorm.toFixed(3)}` : 'Cross-entropy + DPO contrastive loss per update'}
                  </p>
                </div>
                {summary && (
                  <span className="rounded bg-verified/10 px-2.5 py-1 font-mono text-xs text-verified tabular-nums">
                    {summary.initialLoss.toFixed(3)} → {summary.finalLoss.toFixed(3)}
                  </span>
                )}
              </div>

              <div className="mt-4 h-44 w-full rounded border border-line bg-bg p-3">
                {metrics.length < 2 ? (
                  <div className="flex h-full items-center justify-center font-mono text-xs text-muted">
                    <Cpu size={16} className="mr-2" />
                    Press &quot;Train &amp; Save Model&quot; to stream real-time gradient descent metrics.
                  </div>
                ) : (
                  <svg viewBox="0 0 640 150" className="h-full w-full" role="img" aria-label="Training loss line chart">
                    {[0.25, 0.5, 0.75].map((frac) => (
                      <line key={frac} x1={32} x2={624} y1={14 + frac * 118} y2={14 + frac * 118} stroke="#DFE3EA" strokeDasharray="3 3" />
                    ))}
                    <polyline
                      fill="none"
                      stroke="#1E3A8A"
                      strokeWidth="2.2"
                      points={metrics
                        .map((m, i) => {
                          const x = 32 + (i / Math.max(1, metrics.length - 1)) * 590;
                          const y = 134 - Math.min(1, m.loss / maxLoss) * 118;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ')}
                    />
                    {latestMetric && (
                      <text x={560} y={Math.max(22, 128 - Math.min(1, latestMetric.loss / maxLoss) * 118)} fontSize="11" fontFamily="JetBrains Mono, monospace" fill="#1E3A8A">
                        {latestMetric.loss.toFixed(3)}
                      </text>
                    )}
                  </svg>
                )}
              </div>
            </div>

            {/* Before vs. After Generation + Interactive Token & Attention Inspector */}
            {(baselineGen || summary) && (
              <div className="space-y-4 rounded-md border border-line bg-surface p-5">
                <h3 className="text-sm font-medium text-ink">
                  Autoregressive Mathematical Generation: Before vs. After Training
                </h3>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <div className="rounded-md border border-line bg-bg p-3.5">
                    <div className="font-mono text-[11px] uppercase tracking-wider text-muted">
                      Before Training (Untrained)
                    </div>
                    <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-ink-soft">
                      {baselineGen}
                    </pre>
                  </div>

                  <div className="rounded-md border border-verified/40 bg-verified/5 p-3.5">
                    <div className="font-mono text-[11px] uppercase tracking-wider text-verified">
                      After Training ({loraRank === 0 ? 'Full FT' : `LoRA r=${loraRank}`})
                    </div>
                    <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-ink">
                      {summary ? summary.trainedGeneration : 'Training in progress...'}
                    </pre>
                  </div>
                </div>

                {/* Clickable Token-Probability & Attention-Head Inspector */}
                {summary && summary.tokenInspections.length > 0 && (
                  <div className="rounded-md border border-line bg-bg p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-xs font-medium text-ink">
                        Interactive Token Probability &amp; Attention-Head Inspector
                      </span>
                      <span className="font-mono text-[11px] text-muted">
                        Click any generated token below
                      </span>
                    </div>

                    <div className="mt-2.5 flex flex-wrap gap-1 font-mono text-xs">
                      {summary.tokenInspections.map((ti, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setSelectedTokenIdx(idx)}
                          className={`rounded border px-1.5 py-0.5 transition-colors ${
                            idx === selectedTokenIdx
                              ? 'border-accent bg-accent text-white'
                              : 'border-line bg-surface text-ink hover:border-accent'
                          }`}
                        >
                          {ti.token.trim() === '' ? '␠' : ti.token}
                        </button>
                      ))}
                    </div>

                    {inspectedTok && (
                      <div className="mt-3 grid grid-cols-1 gap-4 border-t border-line pt-3 md:grid-cols-2">
                        <div>
                          <div className="font-mono text-[11px] text-muted">
                            TOP-5 NEXT-TOKEN PROBABILITIES
                          </div>
                          <div className="mt-1.5 space-y-1">
                            {inspectedTok.topK.map((cand, cIdx) => (
                              <div key={cIdx} className="flex items-center gap-2 font-mono text-[11px]">
                                <span className="w-24 truncate text-ink">
                                  {cand.token.trim() === '' ? '␠' : cand.token}
                                </span>
                                <div className="h-2 flex-1 rounded bg-surface">
                                  <div
                                    className="h-2 rounded bg-accent"
                                    style={{ width: `${Math.round(cand.prob * 100)}%` }}
                                  />
                                </div>
                                <span className="w-12 text-right text-ink-soft tabular-nums">
                                  {(cand.prob * 100).toFixed(1)}%
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>

                        <div>
                          <div className="font-mono text-[11px] text-muted">
                            HEAD-0 ATTENTION HEATMAP OVER CONTEXT
                          </div>
                          <div className="mt-1.5 flex flex-wrap gap-1 font-mono text-[10px]">
                            {inspectedTok.contextTokens.slice(-24).map((ctxTok, ci, arr) => {
                              const realIdx = inspectedTok.contextTokens.length - arr.length + ci;
                              const weight = inspectedTok.headAttentions[0]?.[realIdx] ?? 0;
                              return (
                                <span
                                  key={ci}
                                  className="rounded px-1 py-0.5 text-ink"
                                  style={{
                                    backgroundColor: `rgba(30, 58, 138, ${Math.min(0.85, weight * 4).toFixed(2)})`,
                                    color: weight * 4 > 0.45 ? '#FFFFFF' : '#111318',
                                  }}
                                >
                                  {ctxTok.trim() === '' ? '␠' : ctxTok}
                                </span>
                              );
                            })}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
