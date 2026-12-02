import {
  Cpu,
  DownloadSimple,
  Gauge,
  Lightning,
  LockKey,
  Play,
  Stop,
  TerminalWindow,
  Trash,
} from '@phosphor-icons/react';
import { useEffect, useRef, useState } from 'react';
import type {
  CudaEnvironmentStatus,
  CudaInferResult,
  CudaJobStatus,
  EpochPublic,
  SessionRecord,
  TrainingCorpusBundle,
} from '@shared/types';
import {
  fetchCudaJob,
  fetchCudaJobs,
  fetchCudaStatus,
  fetchTrainingCorpus,
  inferCudaJob,
  startCudaJob,
} from '../lib/api';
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
  // Deduplicate solved sessions per epoch (keep latest solved session per epoch so list stays clean!)
  const latestSolvedByEpoch = new Map<string, SessionRecord>();
  for (const s of sessions) {
    if (s.unlocked && !latestSolvedByEpoch.has(s.epochId)) {
      latestSolvedByEpoch.set(s.epochId, s);
    }
  }
  const solvedSessions = [...latestSolvedByEpoch.values()];

  const [computeEngine, setComputeEngine] = useState<'webgpu' | 'cuda'>('webgpu');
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

  // WebGPU params
  const [loraRank, setLoraRank] = useState<0 | 4 | 8 | 16>(0);
  const [steps, setSteps] = useState<number>(40);
  const [learningRate, setLearningRate] = useState<number>(0.03);
  const [enableDpo, setEnableDpo] = useState<boolean>(true);
  const [promptMasked, setPromptMasked] = useState<boolean>(true);
  const [cosineSchedule, setCosineSchedule] = useState<boolean>(true);

  const [training, setTraining] = useState(false);
  const [metrics, setMetrics] = useState<TrainingStepMetric[]>([]);
  const [baselineGen, setBaselineGen] = useState<string>('');
  const [paramStats, setParamStats] = useState<{ trainable: number; total: number; vocabSize: number } | null>(null);
  const [summary, setSummary] = useState<TrainingSummary | null>(null);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number>(0);

  const [benchmark, setBenchmark] = useState<WebGPUBenchmarkResult | null>(null);
  const [benchmarking, setBenchmarking] = useState(false);
  const [lrPoints, setLrPoints] = useState<LrFinderPoint[]>([]);
  const [findingLr, setFindingLr] = useState(false);
  const [savedCheckpoints, setSavedCheckpoints] = useState<SavedModelCheckpoint[]>([]);

  // Local CUDA PyTorch Bridge state
  const [cudaStatus, setCudaStatus] = useState<CudaEnvironmentStatus | null>(null);
  const [cudaJobs, setCudaJobs] = useState<CudaJobStatus[]>([]);
  const [activeCudaJob, setActiveCudaJob] = useState<CudaJobStatus | null>(null);
  const [cudaMethod, setCudaMethod] = useState<'sft' | 'dpo' | 'grpo'>('dpo');
  const [cudaBaseModel, setCudaBaseModel] = useState<string>('epochal-local-cuda');
  const [cudaSteps, setCudaSteps] = useState<number>(30);
  const [cudaLoraRank, setCudaLoraRank] = useState<number>(8);
  const [cudaLaunching, setCudaLaunching] = useState(false);
  const [cudaInferPrompt, setCudaInferPrompt] = useState<string>('Derive the exact closed form using pre-cutoff tools:');
  const [cudaInferring, setCudaInferring] = useState(false);
  const [cudaInferResult, setCudaInferResult] = useState<CudaInferResult | null>(null);
  const [cudaInferError, setCudaInferError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const refreshSaved = async () => {
    const list = await listCheckpointsFromIdb();
    setSavedCheckpoints(list);
    onCheckpointsChanged?.(list);
  };

  useEffect(() => {
    void refreshSaved();
    void fetchCudaStatus().then(setCudaStatus).catch(() => {});
    void fetchCudaJobs().then(setCudaJobs).catch(() => {});
  }, []);

  // Poll active CUDA job while running
  useEffect(() => {
    if (!activeCudaJob || activeCudaJob.status !== 'running') return;
    const timer = setInterval(async () => {
      try {
        const updated = await fetchCudaJob(activeCudaJob.id);
        setActiveCudaJob(updated);
        if (updated.status !== 'running') {
          const all = await fetchCudaJobs();
          setCudaJobs(all);
        }
      } catch {
        // ignore transient
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [activeCudaJob?.id, activeCudaJob?.status]);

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
      setBenchmark(await backend.benchmarkGemm(512, 16));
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

  const startWebGpuTraining = async () => {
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
      promptMasked,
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

  const launchCudaTraining = async () => {
    if (selectedSessionIds.length === 0) return;
    setCudaLaunching(true);
    setCorpusError(null);
    try {
      const job = await startCudaJob({
        sessionIds: selectedSessionIds,
        method: cudaMethod,
        baseModel: cudaBaseModel,
        steps: cudaSteps,
        loraRank: cudaLoraRank,
        lr: cudaBaseModel === 'epochal-local-cuda' ? 0.003 : 0.0002,
      });
      setActiveCudaJob(job);
      setCudaJobs((prev) => [job, ...prev]);
    } catch (err) {
      setCorpusError(err instanceof Error ? err.message : 'Failed to start CUDA training');
    } finally {
      setCudaLaunching(false);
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
  const allPrmSteps = corpora.flatMap((c) => c.prmSteps ?? []);
  const inspectedTok = summary?.tokenInspections[selectedTokenIdx];

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-accent">
            WebGPU WGSL + Local NVIDIA CUDA PyTorch / PEFT / TRL Bridge
          </p>
          <h1 className="mt-2 text-3xl font-medium tracking-tight text-ink">
            Training Studio: Prompt-Masked SFT, Exact DPO &amp; GRPO
          </h1>
          <p className="mt-1.5 max-w-[65ch] text-sm text-ink-soft">
            Train in-browser via WebGPU (exact Bradley-Terry DPO with frozen π_ref + Chronological Transfer Eval) or dispatch real PyTorch CUDA LoRA / DPO / GRPO jobs directly on your local NVIDIA GPU.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex rounded-md border border-line bg-surface p-0.5 font-mono text-xs">
            <button
              type="button"
              onClick={() => setComputeEngine('webgpu')}
              className={`rounded px-3 py-1.5 font-medium transition-colors ${
                computeEngine === 'webgpu' ? 'bg-accent text-white' : 'text-ink-soft hover:text-ink'
              }`}
            >
              Browser WebGPU
            </button>
            <button
              type="button"
              onClick={() => setComputeEngine('cuda')}
              className={`flex items-center gap-1.5 rounded px-3 py-1.5 font-medium transition-colors ${
                computeEngine === 'cuda' ? 'bg-accent text-white' : 'text-ink-soft hover:text-ink'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  cudaStatus?.cudaAvailable ? 'bg-verified' : 'bg-amber'
                }`}
              />
              <span>Local CUDA PyTorch</span>
            </button>
          </div>

          <button
            type="button"
            onClick={() => void runGemmBench()}
            disabled={benchmarking}
            className="flex h-9 items-center gap-2 rounded-md border border-line bg-surface px-3 font-mono text-xs text-ink hover:border-accent disabled:opacity-50"
          >
            <Gauge size={14} className="text-accent" />
            <span>
              {benchmarking
                ? 'Running 512³...'
                : benchmark
                  ? `${benchmark.gflops} GFLOP/s`
                  : 'Benchmark GPU'}
            </span>
          </button>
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
                Training sequences, DPO pairs, and PRM steps stay cryptographically sealed until solved. Select an epoch below to enter its Time Portal and unlock it.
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
          {/* LEFT: Curriculum Selector, Engine Controls & Corpus Exports */}
          <section className="space-y-6 lg:col-span-4">
            <div className="space-y-4 rounded-md border border-line bg-surface p-5">
              <div>
                <div className="font-mono text-xs uppercase tracking-wider text-muted">
                  Unlocked Curriculum ({selectedSessionIds.length} epoch{selectedSessionIds.length === 1 ? '' : 's'} selected)
                </div>
                <div className="mt-2 max-h-36 space-y-1.5 overflow-y-auto rounded border border-line bg-bg p-2">
                  {solvedSessions.map((s) => {
                    const ep = epochs.find((e) => e.id === s.epochId);
                    const checked = selectedSessionIds.includes(s.id);
                    return (
                      <label key={s.id} className="flex cursor-pointer items-center justify-between gap-2 rounded px-2 py-1 text-xs hover:bg-surface">
                        <span className="flex items-center gap-2">
                          <input type="checkbox" checked={checked} disabled={training} onChange={() => toggleSessionSelection(s.id)} className="accent-accent" />
                          <span className="font-medium text-ink">{ep?.title ?? s.epochId}</span>
                        </span>
                        <span className="font-mono text-[10px] text-muted">{s.cutoffYear}</span>
                      </label>
                    );
                  })}
                </div>
              </div>

              {computeEngine === 'webgpu' ? (
                <>
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <label htmlFor="lora-rank" className="block font-mono text-[11px] text-ink-soft">Mode</label>
                      <select id="lora-rank" value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value) as 0 | 4 | 8 | 16)} disabled={training} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink">
                        <option value={0}>Full FT</option>
                        <option value={4}>LoRA r=4</option>
                        <option value={8}>LoRA r=8</option>
                        <option value={16}>LoRA r=16</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="train-steps" className="block font-mono text-[11px] text-ink-soft">Steps</label>
                      <input id="train-steps" type="number" min={10} max={120} value={steps} disabled={training} onChange={(e) => setSteps(Math.max(10, Math.min(120, Number(e.target.value) || 40)))} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink tabular-nums" />
                    </div>
                    <div>
                      <label htmlFor="train-lr" className="block font-mono text-[11px] text-ink-soft">Peak LR</label>
                      <input id="train-lr" type="number" step={0.005} min={0.001} max={0.12} value={learningRate} disabled={training} onChange={(e) => setLearningRate(Number(e.target.value) || 0.03)} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink tabular-nums" />
                    </div>
                  </div>

                  <div className="space-y-1.5 text-xs text-ink-soft">
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={promptMasked} onChange={(e) => setPromptMasked(e.target.checked)} disabled={training} className="accent-accent" />
                      <span>Prompt-Masked Loss (100% grad on reasoning)</span>
                    </label>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={enableDpo} onChange={(e) => setEnableDpo(e.target.checked)} disabled={training} className="accent-accent" />
                      <span>Exact Bradley-Terry DPO (frozen π_ref · {allPreferencePairs.length} pairs)</span>
                    </label>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={cosineSchedule} onChange={(e) => setCosineSchedule(e.target.checked)} disabled={training} className="accent-accent" />
                      <span>Cosine LR Annealing + 10% Warmup</span>
                    </label>
                  </div>

                  <div className="flex gap-2 pt-1">
                    <button type="button" onClick={() => void runLrFinder()} disabled={training || findingLr || corpora.length === 0} className="flex h-10 items-center gap-1.5 rounded-md border border-line bg-bg px-3 font-mono text-xs text-ink hover:border-accent disabled:opacity-50">
                      <Lightning size={14} className="text-accent" />
                      <span>{findingLr ? 'Sweeping...' : 'Auto-LR'}</span>
                    </button>
                    {training ? (
                      <button type="button" onClick={() => abortRef.current?.abort()} className="flex h-10 flex-1 items-center justify-center gap-2 rounded-md bg-danger px-4 text-sm font-medium text-white">
                        <Stop size={15} weight="fill" />
                        <span>Stop</span>
                      </button>
                    ) : (
                      <button type="button" onClick={() => void startWebGpuTraining()} disabled={corpora.length === 0 || loadingCorpus} className="flex h-10 flex-1 items-center justify-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50">
                        <Play size={15} weight="fill" />
                        <span>Train WebGPU</span>
                      </button>
                    )}
                  </div>
                </>
              ) : (
                /* Local NVIDIA CUDA PyTorch / PEFT / TRL Controls */
                <div className="space-y-3">
                  <div className="rounded border border-line bg-bg p-3 font-mono text-[11px]">
                    <div className="flex items-center justify-between">
                      <span className="text-muted">LOCAL CUDA GPU</span>
                      <span className={cudaStatus?.cudaAvailable ? 'text-verified' : 'text-amber'}>
                        {cudaStatus?.cudaAvailable ? 'CUDA READY' : 'CPU / NOT DETECTED'}
                      </span>
                    </div>
                    <div className="mt-1 font-medium text-ink">
                      {cudaStatus?.gpuName ?? 'Probing local PyTorch...'}
                    </div>
                    <div className="mt-0.5 text-[10px] text-muted">
                      Python {cudaStatus?.pythonVersion ?? '—'} · PEFT {cudaStatus?.peftAvailable ? '✓' : '✗'} · TRL {cudaStatus?.trlAvailable ? '✓' : '✗'} · SymPy {cudaStatus?.sympyAvailable ? '✓' : '✗'}
                    </div>
                  </div>

                  <div>
                    <label htmlFor="cuda-model" className="block font-mono text-[11px] text-ink-soft">Base Model</label>
                    <select id="cuda-model" value={cudaBaseModel} onChange={(e) => setCudaBaseModel(e.target.value)} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink">
                      <option value="mathfactory-microlooped-25m">MathFactory-MicroLooped-25M (25M V4 · OLDE + Cayley + JEPA + PTO)</option>
                      <option value="epochal-local-cuda">epochal-local-cuda (2M CUDA Transformer · Instant)</option>
                      <option value="HuggingFaceTB/SmolLM2-135M-Instruct">SmolLM2-135M-Instruct (PEFT LoRA)</option>
                      <option value="Qwen/Qwen2.5-0.5B-Instruct">Qwen2.5-0.5B-Instruct (PEFT LoRA)</option>
                      <option value="Qwen/Qwen2.5-Math-1.5B-Instruct">Qwen2.5-Math-1.5B-Instruct (PEFT LoRA)</option>
                      <option value="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B">DeepSeek-R1-Distill-Qwen-1.5B (PEFT LoRA)</option>
                    </select>
                  </div>

                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <label htmlFor="cuda-method" className="block font-mono text-[11px] text-ink-soft">Objective</label>
                      <select id="cuda-method" value={cudaMethod} onChange={(e) => setCudaMethod(e.target.value as 'sft' | 'dpo' | 'grpo')} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink">
                        <option value="sft">SFT (Masked)</option>
                        <option value="dpo">Exact DPO</option>
                        <option value="grpo">Online GRPO</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="cuda-steps" className="block font-mono text-[11px] text-ink-soft">Steps</label>
                      <input id="cuda-steps" type="number" min={5} max={200} value={cudaSteps} onChange={(e) => setCudaSteps(Number(e.target.value) || 30)} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink" />
                    </div>
                    <div>
                      <label htmlFor="cuda-rank" className="block font-mono text-[11px] text-ink-soft">LoRA r</label>
                      <input id="cuda-rank" type="number" min={0} max={32} value={cudaLoraRank} onChange={(e) => setCudaLoraRank(Number(e.target.value) || 8)} className="mt-1 h-9 w-full rounded border border-line bg-bg px-2 font-mono text-xs text-ink" />
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={() => void launchCudaTraining()}
                    disabled={cudaLaunching || selectedSessionIds.length === 0}
                    className="flex h-10 w-full items-center justify-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50"
                  >
                    <TerminalWindow size={15} />
                    <span>
                      {cudaLaunching
                        ? 'Launching CUDA Subprocess...'
                        : `Launch ${cudaMethod.toUpperCase()} on ${cudaStatus?.gpuName ?? 'Local CUDA'}`}
                    </span>
                  </button>
                </div>
              )}

              {lrPoints.length > 0 && computeEngine === 'webgpu' && (
                <div className="rounded border border-line bg-bg p-2.5 font-mono text-[11px]">
                  <div className="text-muted">Auto-LR Sweep (selected = {learningRate})</div>
                  <div className="mt-1 flex flex-wrap gap-1 tabular-nums">
                    {lrPoints.map((pt) => (
                      <span key={pt.lr} className={`rounded px-1.5 py-0.5 ${pt.lr === learningRate ? 'bg-accent text-white' : 'bg-surface text-ink-soft'}`}>
                        {pt.lr}: {pt.loss}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {corpusError && <div className="rounded border border-danger/30 bg-danger/5 p-2.5 text-xs text-danger">{corpusError}</div>}

              {paramStats && computeEngine === 'webgpu' && (
                <div className="grid grid-cols-3 gap-2 border-t border-line pt-3 font-mono text-xs tabular-nums">
                  <div><div className="text-[10px] text-muted">TRAINABLE</div><div className="font-medium text-ink">{paramStats.trainable.toLocaleString()}</div></div>
                  <div><div className="text-[10px] text-muted">TOTAL</div><div className="font-medium text-ink">{paramStats.total.toLocaleString()}</div></div>
                  <div><div className="text-[10px] text-muted">VOCAB</div><div className="font-medium text-ink">{paramStats.vocabSize}</div></div>
                </div>
              )}
            </div>

            {/* SFT, DPO & PRM Exports */}
            {corpora.length > 0 && (
              <div className="rounded-md border border-line bg-surface p-5">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-medium text-ink">SFT · DPO · PRM Dataset</h2>
                  <span className="font-mono text-xs text-muted tabular-nums">
                    {allSequences.length} SFT · {allPreferencePairs.length} DPO · {allPrmSteps.length} PRM
                  </span>
                </div>
                {allPreferencePairs.length > 0 && (
                  <div className="mt-3 max-h-36 space-y-2 overflow-y-auto">
                    {allPreferencePairs.slice(0, 3).map((pair) => (
                      <div key={pair.id} className="rounded border border-line bg-bg p-2.5 text-[11px]">
                        <div className="font-mono text-[10px] text-accent">{pair.source.toUpperCase()}</div>
                        <div className="mt-0.5 font-mono text-verified">CHOSEN: {pair.chosen.slice(0, 80)}…</div>
                        <div className="mt-0.5 font-mono text-danger">REJECTED: {pair.rejected.slice(0, 80)}…</div>
                      </div>
                    ))}
                  </div>
                )}
                <div className="mt-3 flex flex-wrap gap-2 border-t border-line pt-3">
                  <button type="button" onClick={() => downloadFile('epochal-sft.jsonl', corpora.flatMap((c) => c.jsonlLines).join('\n'), 'application/jsonl')} className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink">
                    <DownloadSimple size={13} />
                    <span>SFT .jsonl</span>
                  </button>
                  <button type="button" onClick={() => downloadFile('epochal-dpo.jsonl', corpora.flatMap((c) => c.dpoJsonlLines).join('\n'), 'application/jsonl')} className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink">
                    <DownloadSimple size={13} />
                    <span>DPO .jsonl</span>
                  </button>
                  {selectedSessionIds[0] && (
                    <>
                      <a
                        href={`/api/sessions/${encodeURIComponent(selectedSessionIds[0])}/dataset-export?format=agentic-sft`}
                        download="epochal-agentic-sft.jsonl"
                        className="flex h-8 items-center gap-1.5 rounded border border-accent/40 bg-accent/5 px-2.5 font-mono text-xs text-accent hover:border-accent"
                      >
                        <DownloadSimple size={13} />
                        <span>Agentic SFT</span>
                      </a>
                      <a
                        href={`/api/sessions/${encodeURIComponent(selectedSessionIds[0])}/dataset-export?format=prm`}
                        download="epochal-sim-prm.jsonl"
                        className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                      >
                        <DownloadSimple size={13} />
                        <span>Sim PRM</span>
                      </a>
                      <a
                        href={`/api/sessions/${encodeURIComponent(selectedSessionIds[0])}/dataset-export?format=grpo`}
                        download="epochal-grpo-tasks.jsonl"
                        className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                      >
                        <DownloadSimple size={13} />
                        <span>GRPO Tasks</span>
                      </a>
                    </>
                  )}
                  {summary && (
                    <button type="button" onClick={() => downloadFile('epochal-checkpoint.json', JSON.stringify(summary.checkpoint, null, 2), 'application/json')} className="flex h-8 items-center gap-1.5 rounded border border-line bg-bg px-2.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink">
                      <DownloadSimple size={13} />
                      <span>Weights</span>
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Saved IndexedDB Models */}
            <div className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-medium text-ink">Saved IndexedDB Models</h2>
                <span className="font-mono text-xs text-muted">{savedCheckpoints.length} saved</span>
              </div>
              {savedCheckpoints.length === 0 ? (
                <p className="mt-2 text-xs text-muted">WebGPU checkpoints auto-save here for deployment inside Time Portals.</p>
              ) : (
                <div className="mt-3 space-y-2">
                  {savedCheckpoints.slice(0, 4).map((ck) => (
                    <div key={ck.id} className="flex items-center justify-between gap-2 rounded border border-line bg-bg px-3 py-2 text-xs">
                      <div className="min-w-0">
                        <div className="truncate font-medium text-ink">{ck.name}</div>
                        <div className="font-mono text-[10px] text-muted tabular-nums">Loss {ck.finalLoss} · PPL {ck.finalPerplexity}</div>
                      </div>
                      <button type="button" aria-label="Delete checkpoint" onClick={async () => { await deleteCheckpointFromIdb(ck.id); await refreshSaved(); }} className="p-1 text-muted hover:text-danger">
                        <Trash size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* RIGHT COLUMN: Live Telemetry for WebGPU OR Local CUDA PyTorch */}
          <section className="space-y-6 lg:col-span-8">
            {computeEngine === 'cuda' ? (
              <div className="space-y-6">
                <div className="rounded-md border border-line bg-surface p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
                    <div>
                      <h3 className="text-sm font-medium text-ink">
                        Local NVIDIA CUDA PyTorch / PEFT / TRL Live Console
                      </h3>
                      <p className="text-xs text-muted">
                        Executes real `trainer-cuda/train_cuda.py` subprocess on {cudaStatus?.gpuName ?? 'local PyTorch'}.
                      </p>
                    </div>
                    {activeCudaJob && (
                      <span
                        className={`rounded px-2.5 py-1 font-mono text-xs font-medium ${
                          activeCudaJob.status === 'completed'
                            ? 'bg-verified/10 text-verified'
                            : activeCudaJob.status === 'running'
                              ? 'bg-accent/10 text-accent'
                              : 'bg-danger/10 text-danger'
                        }`}
                      >
                        {activeCudaJob.status.toUpperCase()}
                      </span>
                    )}
                  </div>

                  {activeCudaJob ? (
                    <div className="mt-4 space-y-4">
                      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono text-xs tabular-nums">
                        <div className="rounded border border-line bg-bg p-3">
                          <div className="text-[10px] text-muted">STEP</div>
                          <div className="mt-0.5 text-xl font-medium text-ink">
                            {activeCudaJob.metrics.step ?? 0}/{activeCudaJob.metrics.totalSteps ?? cudaSteps}
                          </div>
                        </div>
                        <div className="rounded border border-line bg-bg p-3">
                          <div className="text-[10px] text-muted">CUDA LOSS / VAL</div>
                          <div className="mt-0.5 text-xl font-medium text-accent">
                            {activeCudaJob.metrics.loss !== undefined ? activeCudaJob.metrics.loss.toFixed(4) : '—'}
                          </div>
                          {activeCudaJob.metrics.valLoss !== undefined && (
                            <div className="text-[10px] text-muted">Val: {activeCudaJob.metrics.valLoss.toFixed(3)}</div>
                          )}
                        </div>
                        <div className="rounded border border-line bg-bg p-3">
                          <div className="text-[10px] text-muted">WIN RATE / REWARD</div>
                          <div className="mt-0.5 text-xl font-medium text-verified">
                            {activeCudaJob.metrics.dpoWinRate !== undefined
                              ? `${activeCudaJob.metrics.dpoWinRate}%`
                              : activeCudaJob.metrics.rewardMean !== undefined
                                ? `${(activeCudaJob.metrics.rewardMean * 100).toFixed(1)}%`
                                : '—'}
                          </div>
                          {activeCudaJob.metrics.dpoMargin !== undefined && (
                            <div className="text-[10px] text-muted">
                              Margin: {activeCudaJob.metrics.dpoMargin >= 0 ? '+' : ''}{activeCudaJob.metrics.dpoMargin}
                            </div>
                          )}
                        </div>
                        <div className="rounded border border-line bg-bg p-3">
                          <div className="text-[10px] text-muted">METHOD / MODEL</div>
                          <div className="mt-0.5 truncate text-sm font-medium text-ink">
                            {activeCudaJob.method.toUpperCase()}
                          </div>
                          <div className="truncate text-[10px] text-muted">{activeCudaJob.baseModel}</div>
                        </div>
                      </div>

                      {activeCudaJob.status === 'completed' &&
                        (activeCudaJob.baseModel === 'epochal-local-cuda' ||
                          activeCudaJob.baseModel === 'mathfactory-microlooped-25m') && (
                        <div className="rounded border border-accent/30 bg-bg p-3.5 space-y-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="font-mono text-[11px] font-semibold uppercase text-accent">
                              Live GPU A/B Inference · Base Untrained vs Trained CUDA LoRA
                            </div>
                            <button
                              type="button"
                              disabled={cudaInferring}
                              onClick={async () => {
                                setCudaInferring(true);
                                setCudaInferError(null);
                                try {
                                  const res = await inferCudaJob({
                                    jobId: activeCudaJob.id,
                                    prompt: cudaInferPrompt,
                                    maxTokens: 44,
                                  });
                                  setCudaInferResult(res);
                                } catch (err) {
                                  setCudaInferError(err instanceof Error ? err.message : 'CUDA inference failed');
                                } finally {
                                  setCudaInferring(false);
                                }
                              }}
                              className="rounded bg-accent px-3 py-1 font-mono text-[11px] font-medium text-white hover:bg-accent-hover disabled:opacity-50"
                            >
                              {cudaInferring ? 'Running on GPU...' : 'Run A/B Eval on RTX 3060'}
                            </button>
                          </div>
                          <input
                            type="text"
                            value={cudaInferPrompt}
                            onChange={(e) => setCudaInferPrompt(e.target.value)}
                            className="w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                          />
                          {cudaInferError && <div className="font-mono text-xs text-danger">{cudaInferError}</div>}
                          {cudaInferResult && (
                            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 font-mono text-[11px]">
                              <div className="rounded border border-line bg-surface p-2.5">
                                <div className="flex justify-between text-[10px] text-muted">
                                  <span>BASE UNTRAINED (BEFORE)</span>
                                  <span>Conf {(cudaInferResult.baseAvgProb * 100).toFixed(1)}%</span>
                                </div>
                                <div className="mt-1 whitespace-pre-wrap break-words text-ink-soft">
                                  {cudaInferResult.baseOutput}
                                </div>
                              </div>
                              <div className="rounded border border-verified/40 bg-verified/5 p-2.5">
                                <div className="flex justify-between text-[10px] text-verified">
                                  <span>TRAINED CUDA LORA ({cudaInferResult.method.toUpperCase()})</span>
                                  <span>Conf {(cudaInferResult.tunedAvgProb * 100).toFixed(1)}% · {cudaInferResult.elapsedMs}ms</span>
                                </div>
                                <div className="mt-1 whitespace-pre-wrap break-words text-ink">
                                  {cudaInferResult.tunedOutput}
                                </div>
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      <div className="rounded border border-line bg-bg p-3 font-mono text-[11px] text-ink-soft">
                        <div className="text-muted">OUTPUT CHECKPOINT: {activeCudaJob.outputDir}</div>
                        <pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap break-words text-ink">
                          {activeCudaJob.logs.join('\n')}
                        </pre>
                      </div>
                    </div>
                  ) : (
                    <div className="py-14 text-center font-mono text-xs text-muted">
                      Select your objective (`SFT`, `Exact DPO`, or `Online GRPO`) and click &quot;Launch on {cudaStatus?.gpuName ?? 'Local CUDA'}&quot; to run native PyTorch CUDA training.
                    </div>
                  )}
                </div>

                {cudaJobs.length > 0 && (
                  <div className="rounded-md border border-line bg-surface p-5">
                    <h3 className="text-sm font-medium text-ink">Recent CUDA Runs</h3>
                    <div className="mt-3 space-y-2">
                      {cudaJobs.map((j) => (
                        <button
                          key={j.id}
                          type="button"
                          onClick={() => setActiveCudaJob(j)}
                          className="flex w-full items-center justify-between rounded border border-line bg-bg px-3 py-2 text-left font-mono text-xs hover:border-accent"
                        >
                          <span className="text-ink">{j.id} · {j.method.toUpperCase()} · {j.baseModel}</span>
                          <span className={j.status === 'completed' ? 'text-verified' : 'text-accent'}>
                            {j.status.toUpperCase()} {j.metrics.loss !== undefined ? `(loss ${j.metrics.loss})` : ''}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                  <div className="rounded-md border border-line bg-surface p-3.5">
                    <div className="font-mono text-[10px] text-muted">STEP</div>
                    <div className="mt-1 font-mono text-xl font-medium text-ink tabular-nums">
                      {latestMetric ? `${latestMetric.step}/${latestMetric.totalSteps}` : `0/${steps}`}
                    </div>
                  </div>
                  <div className="rounded-md border border-line bg-surface p-3.5">
                    <div className="font-mono text-[10px] text-muted">MASKED LOSS</div>
                    <div className="mt-1 font-mono text-xl font-medium text-accent tabular-nums">
                      {latestMetric ? latestMetric.loss.toFixed(4) : '—'}
                    </div>
                  </div>
                  <div className="rounded-md border border-line bg-surface p-3.5">
                    <div className="font-mono text-[10px] text-muted">VAL LOSS</div>
                    <div className="mt-1 font-mono text-xl font-medium text-ink tabular-nums">
                      {latestMetric ? latestMetric.valLoss.toFixed(4) : '—'}
                    </div>
                  </div>
                  <div className="rounded-md border border-line bg-surface p-3.5">
                    <div className="font-mono text-[10px] text-muted">DPO WIN RATE</div>
                    <div className="mt-1 font-mono text-xl font-medium text-verified tabular-nums">
                      {latestMetric ? `${Math.round(latestMetric.dpoWinRate * 100)}%` : '—'}
                    </div>
                  </div>
                  <div className="rounded-md border border-line bg-surface p-3.5">
                    <div className="font-mono text-[10px] text-muted">THROUGHPUT</div>
                    <div className="mt-1 font-mono text-xl font-medium text-ink tabular-nums">
                      {latestMetric ? `${latestMetric.tokensPerSec.toLocaleString()} t/s` : '—'}
                    </div>
                  </div>
                </div>

                {/* Chronological Transfer Evaluation Card */}
                {summary && (
                  <div className="rounded-md border border-verified/30 bg-surface p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-mono text-xs font-medium text-verified">
                        {summary.transferEval.mode === 'chronological_future_split'
                          ? 'CHRONOLOGICAL TRANSFER EVAL (TRAIN ON PAST → EVAL ON HELD-OUT FUTURE)'
                          : 'HELD-OUT GENERALIZATION EVAL'}
                      </div>
                      <span className="rounded bg-verified/10 px-2 py-0.5 font-mono text-xs text-verified tabular-nums">
                        DPO Margin: {summary.finalDpoMargin >= 0 ? '+' : ''}{summary.finalDpoMargin.toFixed(3)} · Val PPL Δ {summary.transferEval.perplexityReductionPct}%
                      </span>
                    </div>
                    <div className="mt-2 grid grid-cols-1 gap-2 font-mono text-[11px] text-ink-soft sm:grid-cols-3">
                      <div>Train: {summary.transferEval.trainLabels.join(', ')}</div>
                      <div>Held-Out Eval: {summary.transferEval.valLabels.join(', ')}</div>
                      <div>Val PPL: {summary.transferEval.valInitialPerplexity} → <strong className="text-ink">{summary.transferEval.valFinalPerplexity}</strong></div>
                    </div>
                  </div>
                )}

                <div className="rounded-md border border-line bg-surface p-5">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-sm font-medium text-ink">Prompt-Masked SFT + Exact DPO Loss Trajectory</h3>
                      <p className="text-xs text-muted">
                        {latestMetric
                          ? `Cosine LR: ${latestMetric.lr.toFixed(4)} · DPO Loss: ${latestMetric.dpoLoss.toFixed(3)} · Grad Norm: ${latestMetric.gradNorm.toFixed(3)}`
                          : 'Solid: Train Loss · Dashed: Held-Out Validation Loss'}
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
                        Press &quot;Train WebGPU&quot; to run Prompt-Masked SFT + Exact Bradley-Terry DPO.
                      </div>
                    ) : (
                      <svg viewBox="0 0 640 150" className="h-full w-full" role="img" aria-label="Training and validation loss chart">
                        {[0.25, 0.5, 0.75].map((frac) => (
                          <line key={frac} x1={32} x2={624} y1={14 + frac * 118} y2={14 + frac * 118} stroke="#DFE3EA" strokeDasharray="3 3" />
                        ))}
                        <polyline
                          fill="none"
                          stroke="#94A3B8"
                          strokeWidth="1.6"
                          strokeDasharray="4 4"
                          points={metrics
                            .map((m, i) => {
                              const x = 32 + (i / Math.max(1, metrics.length - 1)) * 590;
                              const y = 134 - Math.min(1, m.valLoss / maxLoss) * 118;
                              return `${x.toFixed(1)},${y.toFixed(1)}`;
                            })
                            .join(' ')}
                        />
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
                          <text x={556} y={Math.max(22, 128 - Math.min(1, latestMetric.loss / maxLoss) * 118)} fontSize="11" fontFamily="JetBrains Mono, monospace" fill="#1E3A8A">
                            {latestMetric.loss.toFixed(3)}
                          </text>
                        )}
                      </svg>
                    )}
                  </div>
                </div>

                {(baselineGen || summary) && (
                  <div className="space-y-4 rounded-md border border-line bg-surface p-5">
                    <h3 className="text-sm font-medium text-ink">Autoregressive Generation &amp; Token Attention Inspector</h3>
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <div className="rounded-md border border-line bg-bg p-3.5">
                        <div className="font-mono text-[11px] uppercase tracking-wider text-muted">Before Training</div>
                        <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-ink-soft">{baselineGen}</pre>
                      </div>
                      <div className="rounded-md border border-verified/40 bg-verified/5 p-3.5">
                        <div className="font-mono text-[11px] uppercase tracking-wider text-verified">After Prompt-Masked SFT + Exact DPO</div>
                        <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-ink">
                          {summary ? summary.trainedGeneration : 'Training in progress...'}
                        </pre>
                      </div>
                    </div>

                    {summary && summary.tokenInspections.length > 0 && (
                      <div className="rounded-md border border-line bg-bg p-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-mono text-xs font-medium text-ink">Interactive Token Probability &amp; Attention-Head Inspector</span>
                          <span className="font-mono text-[11px] text-muted">Click any generated token</span>
                        </div>
                        <div className="mt-2.5 flex flex-wrap gap-1 font-mono text-xs">
                          {summary.tokenInspections.map((ti, idx) => (
                            <button
                              key={idx}
                              type="button"
                              onClick={() => setSelectedTokenIdx(idx)}
                              className={`rounded border px-1.5 py-0.5 ${
                                idx === selectedTokenIdx ? 'border-accent bg-accent text-white' : 'border-line bg-surface text-ink hover:border-accent'
                              }`}
                            >
                              {ti.token.trim() === '' ? '␠' : ti.token}
                            </button>
                          ))}
                        </div>
                        {inspectedTok && (
                          <div className="mt-3 grid grid-cols-1 gap-4 border-t border-line pt-3 md:grid-cols-2">
                            <div>
                              <div className="font-mono text-[11px] text-muted">TOP-5 NEXT-TOKEN PROBABILITIES</div>
                              <div className="mt-1.5 space-y-1">
                                {inspectedTok.topK.map((cand, cIdx) => (
                                  <div key={cIdx} className="flex items-center gap-2 font-mono text-[11px]">
                                    <span className="w-24 truncate text-ink">{cand.token.trim() === '' ? '␠' : cand.token}</span>
                                    <div className="h-2 flex-1 rounded bg-surface">
                                      <div className="h-2 rounded bg-accent" style={{ width: `${Math.round(cand.prob * 100)}%` }} />
                                    </div>
                                    <span className="w-12 text-right text-ink-soft tabular-nums">{(cand.prob * 100).toFixed(1)}%</span>
                                  </div>
                                ))}
                              </div>
                            </div>
                            <div>
                              <div className="font-mono text-[11px] text-muted">HEAD-0 ATTENTION HEATMAP</div>
                              <div className="mt-1.5 flex flex-wrap gap-1 font-mono text-[10px]">
                                {inspectedTok.contextTokens.slice(-24).map((ctxTok, ci, arr) => {
                                  const realIdx = inspectedTok.contextTokens.length - arr.length + ci;
                                  const weight = inspectedTok.headAttentions[0]?.[realIdx] ?? 0;
                                  return (
                                    <span
                                      key={ci}
                                      className="rounded px-1 py-0.5"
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
              </>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
