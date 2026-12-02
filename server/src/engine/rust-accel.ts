import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');

const BIN_NAME = process.platform === 'win32' ? 'epochal-math-core.exe' : 'epochal-math-core';
const BIN_PATH = path.join(REPO_ROOT, 'rust-core', 'target', 'release', BIN_NAME);

export interface RustEngineStatus {
  available: boolean;
  engine: string;
  binaryPath: string;
  benchMopsPerSec?: number;
  benchElapsedUs?: number;
  jsBaselineElapsedUs?: number;
  speedupFactor?: number;
}

class RustWorkerClient {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private buffer = '';
  private queue: Array<{ resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }> = [];

  isAvailable(): boolean {
    return fs.existsSync(BIN_PATH);
  }

  private ensureStarted(): ChildProcessWithoutNullStreams | null {
    if (!this.isAvailable()) return null;
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) return this.proc;

    const child = spawn(BIN_PATH, [], { stdio: ['pipe', 'pipe', 'pipe'] });
    child.unref();
    (child.stdin as unknown as { unref?: () => void }).unref?.();
    (child.stdout as unknown as { unref?: () => void }).unref?.();
    (child.stderr as unknown as { unref?: () => void }).unref?.();
    child.stdout.on('data', (chunk: Buffer) => {
      this.buffer += chunk.toString('utf8');
      let nl = this.buffer.indexOf('\n');
      while (nl !== -1) {
        const line = this.buffer.slice(0, nl).trim();
        this.buffer = this.buffer.slice(nl + 1);
        const pending = this.queue.shift();
        if (pending && line) {
          try {
            pending.resolve(JSON.parse(line) as Record<string, unknown>);
          } catch (e) {
            pending.reject(e instanceof Error ? e : new Error('Invalid JSON from Rust worker'));
          }
        }
        nl = this.buffer.indexOf('\n');
      }
    });
    child.on('exit', () => {
      this.proc = null;
      while (this.queue.length > 0) {
        this.queue.shift()?.reject(new Error('Rust worker exited'));
      }
    });
    this.proc = child;
    return child;
  }

  async call(payload: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    const proc = this.ensureStarted();
    if (!proc) return null;
    return new Promise((resolve, reject) => {
      this.queue.push({ resolve, reject });
      proc.stdin.write(`${JSON.stringify(payload)}\n`);
    });
  }

  shutdown(): void {
    if (this.proc && !this.proc.killed) {
      this.proc.kill();
      this.proc = null;
    }
  }
}

export const rustWorker = new RustWorkerClient();

export async function pslqSearchRust(target: number, maxDenom = 24): Promise<{
  matched: boolean;
  expression: string;
  value: number;
  error: number;
  elapsedUs: number;
} | null> {
  const res = await rustWorker.call({ op: 'pslq_search', target, maxDenom });
  if (!res || !res.ok) return null;
  return {
    matched: Boolean(res.matched),
    expression: String(res.expression ?? ''),
    value: Number(res.value ?? 0),
    error: Number(res.error ?? 1),
    elapsedUs: Number(res.elapsedUs ?? 0),
  };
}

export async function evalBatchRust(
  expression: string,
  points: Array<Record<string, number>>,
): Promise<{ values: number[]; elapsedUs: number } | null> {
  const res = await rustWorker.call({ op: 'eval_batch', expression, points });
  if (!res || !res.ok || !Array.isArray(res.values)) return null;
  return { values: res.values as number[], elapsedUs: Number(res.elapsedUs ?? 0) };
}

export async function getRustEngineStatus(runBench = false): Promise<RustEngineStatus> {
  if (!rustWorker.isAvailable()) {
    return {
      available: false,
      engine: 'typescript-fallback (run `npm run build:rust` to compile native accelerator)',
      binaryPath: BIN_PATH,
    };
  }
  const ping = await rustWorker.call({ op: 'ping' });
  const status: RustEngineStatus = {
    available: Boolean(ping?.ok),
    engine: String(ping?.engine ?? 'rust-native'),
    binaryPath: BIN_PATH,
  };
  if (runBench && status.available) {
    const iters = 25000;
    const bench = await rustWorker.call({ op: 'bench_speed', iterations: iters });
    if (bench?.ok) {
      status.benchElapsedUs = Math.max(1, Number(bench.elapsedUs ?? 1));
      status.benchMopsPerSec = Number(bench.mopsPerSec ?? 0);
    }
  }
  return status;
}
