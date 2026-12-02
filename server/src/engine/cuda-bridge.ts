import { execFile, spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { CudaEnvironmentStatus, CudaInferResult, CudaJobStatus, EpochId, TrainingCorpusBundle } from '../../../shared/types.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');
const TRAIN_SCRIPT = path.join(REPO_ROOT, 'trainer-cuda', 'train_cuda.py');
const RUNS_ROOT = path.join(REPO_ROOT, 'data', 'cuda-runs');

const ALLOWED_HF_MODELS = new Set([
  'epochal-local-cuda',
  'mathfactory-microlooped-25m',
  'HuggingFaceTB/SmolLM2-135M-Instruct',
  'Qwen/Qwen2.5-Math-1.5B-Instruct',
  'Qwen/Qwen2.5-0.5B-Instruct',
  'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
]);

let cachedStatus: CudaEnvironmentStatus | null = null;
const jobs = new Map<string, CudaJobStatus>();

export async function probeCudaEnvironment(forceRefresh = false): Promise<CudaEnvironmentStatus> {
  if (cachedStatus && !forceRefresh) return cachedStatus;

  const probeCode = `
import importlib.util, json, sys
out = {"pythonAvailable": True, "pythonVersion": sys.version.split()[0], "torchAvailable": False, "cudaAvailable": False, "gpuName": None, "peftAvailable": False, "trlAvailable": False, "transformersAvailable": False, "sympyAvailable": False}
try:
  import torch
  out["torchAvailable"] = True
  out["cudaAvailable"] = bool(torch.cuda.is_available())
  if out["cudaAvailable"]:
    out["gpuName"] = torch.cuda.get_device_name(0)
except Exception:
  pass
for k, mod in [("peftAvailable","peft"),("trlAvailable","trl"),("transformersAvailable","transformers"),("sympyAvailable","sympy")]:
  try:
    out[k] = importlib.util.find_spec(mod) is not None
  except Exception:
    pass
print(json.dumps(out))
`;

  const result = await new Promise<CudaEnvironmentStatus>((resolve) => {
    execFile('python', ['-c', probeCode], { timeout: 30000 }, (err, stdout) => {
      if (err) {
        resolve({
          pythonAvailable: false,
          pythonVersion: 'unavailable',
          torchAvailable: false,
          cudaAvailable: false,
          gpuName: null,
          peftAvailable: false,
          trlAvailable: false,
          transformersAvailable: false,
          sympyAvailable: false,
          readyForLocalTraining: false,
          installHint: 'pip install torch transformers peft trl sympy mpmath',
        });
        return;
      }
      try {
        const parsed = JSON.parse(stdout.trim()) as Omit<
          CudaEnvironmentStatus,
          'readyForLocalTraining' | 'installHint'
        >;
        const ready = parsed.torchAvailable;
        resolve({
          ...parsed,
          readyForLocalTraining: ready,
          installHint: ready
            ? `Ready on ${parsed.gpuName ?? 'CPU'} (PyTorch + PEFT + TRL detected).`
            : 'pip install torch transformers peft trl sympy mpmath',
        });
      } catch {
        resolve({
          pythonAvailable: true,
          pythonVersion: 'unknown',
          torchAvailable: false,
          cudaAvailable: false,
          gpuName: null,
          peftAvailable: false,
          trlAvailable: false,
          transformersAvailable: false,
          sympyAvailable: false,
          readyForLocalTraining: false,
          installHint: 'pip install torch transformers peft trl sympy mpmath',
        });
      }
    });
  });

  if (result.pythonAvailable) {
    cachedStatus = result;
  }
  return result;
}

export function listCudaJobs(): CudaJobStatus[] {
  return [...jobs.values()].sort((a, b) => b.startedAt.localeCompare(a.startedAt));
}

export function getCudaJob(jobId: string): CudaJobStatus | null {
  return jobs.get(jobId) ?? null;
}

export async function startCudaTrainingJob(params: {
  corpora: TrainingCorpusBundle[];
  method: 'sft' | 'dpo' | 'grpo';
  baseModel: string;
  steps: number;
  loraRank: number;
  lr: number;
}): Promise<CudaJobStatus> {
  if (!ALLOWED_HF_MODELS.has(params.baseModel)) {
    throw new Error(`Unsupported base model. Allowed: ${[...ALLOWED_HF_MODELS].join(', ')}`);
  }

  const jobId = `cuda-${randomUUID().slice(0, 8)}`;
  const jobDir = path.join(RUNS_ROOT, jobId);
  const outputDir = path.join(jobDir, 'checkpoint');
  const datasetPath = path.join(jobDir, 'corpus.json');
  fs.mkdirSync(jobDir, { recursive: true });

  const mergedBundle = {
    epochIds: params.corpora.map((c) => c.epochId),
    sequences: params.corpora.flatMap((c) => c.sequences),
    preferencePairs: params.corpora.flatMap((c) => c.preferencePairs),
    grpoPrompts: params.corpora.flatMap((c) => c.grpoPrompts),
  };
  fs.writeFileSync(datasetPath, JSON.stringify(mergedBundle, null, 2), 'utf8');

  const safeSteps = Math.max(5, Math.min(200, Math.floor(params.steps)));
  const safeRank = Math.max(0, Math.min(32, Math.floor(params.loraRank)));
  const safeLr = Math.max(1e-5, Math.min(0.05, params.lr));

  const cliArgs = [
    TRAIN_SCRIPT,
    '--method',
    params.method,
    '--base-model',
    params.baseModel,
    '--dataset',
    datasetPath,
    '--output-dir',
    outputDir,
    '--steps',
    String(safeSteps),
    '--lora-rank',
    String(safeRank),
    '--lr',
    String(safeLr),
  ];

  const envStatus = await probeCudaEnvironment();
  const job: CudaJobStatus = {
    id: jobId,
    method: params.method,
    baseModel: params.baseModel,
    epochIds: params.corpora.map((c) => c.epochId as EpochId),
    status: envStatus.readyForLocalTraining ? 'running' : 'dry_run_exported',
    startedAt: new Date().toISOString(),
    finishedAt: envStatus.readyForLocalTraining ? null : new Date().toISOString(),
    outputDir,
    datasetPath,
    command: `python "${TRAIN_SCRIPT}" --method ${params.method} --base-model ${params.baseModel} --steps ${safeSteps} --lora-rank ${safeRank}`,
    logs: [
      `Exported merged dataset (${mergedBundle.sequences.length} SFT, ${mergedBundle.preferencePairs.length} DPO) to ${datasetPath}`,
    ],
    metrics: {},
  };

  jobs.set(jobId, job);

  if (!envStatus.readyForLocalTraining) {
    job.logs.push(`PyTorch unavailable — exported corpus ready for offline run: ${job.command}`);
    return job;
  }

  const child = spawn('python', cliArgs, {
    cwd: REPO_ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  const handleLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    if (trimmed.startsWith('METRIC ')) {
      try {
        const m = JSON.parse(trimmed.slice(7)) as CudaJobStatus['metrics'];
        job.metrics = { ...job.metrics, ...m };
      } catch {
        // ignore parse issue
      }
    }
    job.logs.push(trimmed);
    if (job.logs.length > 80) job.logs.shift();
  };

  child.stdout.on('data', (chunk: Buffer) => {
    for (const line of chunk.toString('utf8').split(/\r?\n/)) handleLine(line);
  });
  child.stderr.on('data', (chunk: Buffer) => {
    for (const line of chunk.toString('utf8').split(/\r?\n/)) {
      if (line.trim()) handleLine(`[stderr] ${line.trim()}`);
    }
  });
  child.on('close', (code) => {
    job.status = code === 0 ? 'completed' : 'failed';
    job.finishedAt = new Date().toISOString();
    job.logs.push(code === 0 ? 'CUDA training job finished cleanly.' : `Process exited with code ${code}`);
  });

  return job;
}

export async function inferCudaCheckpoint(params: {
  jobId: string;
  prompt: string;
  maxTokens?: number;
}): Promise<CudaInferResult> {
  if (!/^cuda-[a-f0-9]{8}$/.test(params.jobId)) {
    throw new Error('Invalid CUDA jobId format.');
  }
  const ckptPath = path.join(RUNS_ROOT, params.jobId, 'checkpoint', 'epochal_cuda_lora.pt');
  if (!fs.existsSync(ckptPath)) {
    throw new Error(`Checkpoint not found for job ${params.jobId}. Complete a local CUDA run first.`);
  }
  const safeMax = Math.max(8, Math.min(96, Math.floor(params.maxTokens ?? 44)));
  return new Promise<CudaInferResult>((resolve, reject) => {
    execFile(
      'python',
      [
        TRAIN_SCRIPT,
        '--infer',
        '--checkpoint',
        ckptPath,
        '--prompt',
        params.prompt.slice(0, 600),
        '--max-tokens',
        String(safeMax),
      ],
      { timeout: 30000, cwd: REPO_ROOT },
      (err, stdout, stderr) => {
        if (err) {
          reject(new Error(stderr?.trim() || err.message));
          return;
        }
        try {
          const lines = stdout.trim().split(/\r?\n/).filter(Boolean);
          resolve(JSON.parse(lines[lines.length - 1]) as CudaInferResult);
        } catch {
          reject(new Error('Failed to parse CUDA inference output.'));
        }
      },
    );
  });
}
