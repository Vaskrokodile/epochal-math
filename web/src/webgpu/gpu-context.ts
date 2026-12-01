import {
  ADAMW_WGSL,
  MATMUL_TRANS_A_WGSL,
  MATMUL_TRANS_B_WGSL,
  MATMUL_WGSL,
} from './shaders';

export interface GpuDeviceTelemetry {
  backend: 'webgpu' | 'cpu-fallback';
  adapterLabel: string;
  vendor: string;
  architecture: string;
  maxStorageBufferMB: number;
  supportsF16: boolean;
  pipelinesCompiled: boolean;
}

export interface WebGPUBenchmarkResult {
  backend: 'webgpu' | 'cpu-fallback';
  matrixSize: number;
  iterations: number;
  avgMs: number;
  gflops: number;
}

export class ComputeBackend {
  private device: GPUDevice | null = null;
  private matmulPipeline: GPUComputePipeline | null = null;
  private matmulTransAPipeline: GPUComputePipeline | null = null;
  private matmulTransBPipeline: GPUComputePipeline | null = null;
  private adamwPipeline: GPUComputePipeline | null = null;
  public gpuDispatches = 0;

  public telemetry: GpuDeviceTelemetry = {
    backend: 'cpu-fallback',
    adapterLabel: 'CPU Float32 Kernel (WebGPU unavailable)',
    vendor: 'Host CPU',
    architecture: 'TypedArray-F32',
    maxStorageBufferMB: 0,
    supportsF16: false,
    pipelinesCompiled: false,
  };

  async init(): Promise<GpuDeviceTelemetry> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      return this.telemetry;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        return this.telemetry;
      }

      const supportsF16 = adapter.features.has('shader-f16');
      const device = await adapter.requestDevice();
      this.device = device;

      this.matmulPipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: MATMUL_WGSL }), entryPoint: 'main' },
      });
      this.matmulTransAPipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: MATMUL_TRANS_A_WGSL }), entryPoint: 'main' },
      });
      this.matmulTransBPipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: MATMUL_TRANS_B_WGSL }), entryPoint: 'main' },
      });
      this.adamwPipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: ADAMW_WGSL }), entryPoint: 'main' },
      });

      const info = adapter.info;
      const label = [info?.vendor, info?.architecture, info?.description]
        .filter((s) => Boolean(s && s.trim().length > 0))
        .join(' · ');

      this.telemetry = {
        backend: 'webgpu',
        adapterLabel: label || 'WebGPU Hardware Adapter',
        vendor: info?.vendor || 'WebGPU GPU',
        architecture: info?.architecture || 'WGSL Compute',
        maxStorageBufferMB: Math.round(device.limits.maxStorageBufferBindingSize / (1024 * 1024)),
        supportsF16,
        pipelinesCompiled: true,
      };
      return this.telemetry;
    } catch {
      this.device = null;
      return this.telemetry;
    }
  }

  private async dispatchMatmul(
    pipeline: GPUComputePipeline,
    A: Float32Array,
    B: Float32Array,
    M: number,
    K: number,
    N: number,
    outRows: number,
    outCols: number,
    workgroupTile: number,
  ): Promise<Float32Array> {
    const device = this.device!;
    this.gpuDispatches++;
    const outLen = outRows * outCols;
    const outBytes = Math.max(4, outLen * 4);
    const aBytes = Math.max(4, A.byteLength);
    const bBytes = Math.max(4, B.byteLength);

    const dimsBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const aBuf = device.createBuffer({
      size: aBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const bBuf = device.createBuffer({
      size: bBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const cBuf = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    try {
      device.queue.writeBuffer(dimsBuf, 0, new Uint32Array([M, K, N, 0]));
      device.queue.writeBuffer(aBuf, 0, A.buffer, A.byteOffset, A.byteLength);
      device.queue.writeBuffer(bBuf, 0, B.buffer, B.byteOffset, B.byteLength);

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dimsBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: bBuf } },
          { binding: 3, resource: { buffer: cBuf } },
        ],
      });

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(
        Math.ceil(outRows / workgroupTile),
        Math.ceil(outCols / workgroupTile),
        1,
      );
      pass.end();
      encoder.copyBufferToBuffer(cBuf, 0, readBuf, 0, outLen * 4);
      device.queue.submit([encoder.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(readBuf.getMappedRange()).slice();
      readBuf.unmap();
      return copy;
    } finally {
      dimsBuf.destroy();
      aBuf.destroy();
      bBuf.destroy();
      cBuf.destroy();
      readBuf.destroy();
    }
  }

  // Smart hybrid dispatch: heavy GEMMs (>= 262k MACs, e.g. LM head & benchmarks) execute on 16x16 tiled WebGPU;
  // tiny L1-cache micro-ops stay in-register to eliminate PCIe mapAsync stalls!
  async matmul(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<Float32Array> {
    if (this.device && this.matmulPipeline && M * K * N >= 262_144) {
      return this.dispatchMatmul(this.matmulPipeline, A, B, M, K, N, M, N, 16);
    }
    const C = new Float32Array(M * N);
    for (let i = 0; i < M; i++) {
      const aRow = i * K;
      const cRow = i * N;
      for (let k = 0; k < K; k++) {
        const aik = A[aRow + k];
        const bRow = k * N;
        for (let j = 0; j < N; j++) {
          C[cRow + j] += aik * B[bRow + j];
        }
      }
    }
    return C;
  }

  async matmulTransA(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<Float32Array> {
    if (this.device && this.matmulTransAPipeline && M * K * N >= 262_144) {
      return this.dispatchMatmul(this.matmulTransAPipeline, A, B, M, K, N, K, N, 8);
    }
    const C = new Float32Array(K * N);
    for (let m = 0; m < M; m++) {
      const aRow = m * K;
      const bRow = m * N;
      for (let k = 0; k < K; k++) {
        const amk = A[aRow + k];
        const cRow = k * N;
        for (let j = 0; j < N; j++) {
          C[cRow + j] += amk * B[bRow + j];
        }
      }
    }
    return C;
  }

  async matmulTransB(A: Float32Array, B: Float32Array, M: number, K: number, N: number): Promise<Float32Array> {
    if (this.device && this.matmulTransBPipeline && M * K * N >= 262_144) {
      return this.dispatchMatmul(this.matmulTransBPipeline, A, B, M, K, N, M, K, 8);
    }
    const C = new Float32Array(M * K);
    for (let i = 0; i < M; i++) {
      const aRow = i * N;
      const cRow = i * K;
      for (let j = 0; j < K; j++) {
        const bRow = j * N;
        let sum = 0;
        for (let n = 0; n < N; n++) {
          sum += A[aRow + n] * B[bRow + n];
        }
        C[cRow + j] = sum;
      }
    }
    return C;
  }

  async adamwStep(
    param: Float32Array,
    grad: Float32Array,
    m: Float32Array,
    v: Float32Array,
    opts: { lr: number; beta1: number; beta2: number; eps: number; weightDecay: number; step: number },
  ): Promise<void> {
    const len = param.length;
    const bc1 = 1 - Math.pow(opts.beta1, opts.step);
    const bc2 = 1 - Math.pow(opts.beta2, opts.step);

    if (this.device && this.adamwPipeline && len >= 16_384) {
      this.gpuDispatches++;
      const device = this.device;
      const bytes = Math.max(4, len * 4);
      const cfgBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const pBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const gBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const mBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const vBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const readP = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const readM = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const readV = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

      try {
        const cfgBytes = new ArrayBuffer(32);
        new Uint32Array(cfgBytes, 0, 1)[0] = len;
        new Float32Array(cfgBytes, 4, 7).set([opts.lr, opts.beta1, opts.beta2, opts.eps, opts.weightDecay, bc1, bc2]);

        device.queue.writeBuffer(cfgBuf, 0, cfgBytes);
        device.queue.writeBuffer(pBuf, 0, param.buffer, param.byteOffset, param.byteLength);
        device.queue.writeBuffer(gBuf, 0, grad.buffer, grad.byteOffset, grad.byteLength);
        device.queue.writeBuffer(mBuf, 0, m.buffer, m.byteOffset, m.byteLength);
        device.queue.writeBuffer(vBuf, 0, v.buffer, v.byteOffset, v.byteLength);

        const bg = device.createBindGroup({
          layout: this.adamwPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: cfgBuf } },
            { binding: 1, resource: { buffer: pBuf } },
            { binding: 2, resource: { buffer: gBuf } },
            { binding: 3, resource: { buffer: mBuf } },
            { binding: 4, resource: { buffer: vBuf } },
          ],
        });

        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.adamwPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(len / 64), 1, 1);
        pass.end();
        enc.copyBufferToBuffer(pBuf, 0, readP, 0, len * 4);
        enc.copyBufferToBuffer(mBuf, 0, readM, 0, len * 4);
        enc.copyBufferToBuffer(vBuf, 0, readV, 0, len * 4);
        device.queue.submit([enc.finish()]);

        await Promise.all([
          readP.mapAsync(GPUMapMode.READ),
          readM.mapAsync(GPUMapMode.READ),
          readV.mapAsync(GPUMapMode.READ),
        ]);
        param.set(new Float32Array(readP.getMappedRange()));
        m.set(new Float32Array(readM.getMappedRange()));
        v.set(new Float32Array(readV.getMappedRange()));
        readP.unmap();
        readM.unmap();
        readV.unmap();
        return;
      } finally {
        cfgBuf.destroy();
        pBuf.destroy();
        gBuf.destroy();
        mBuf.destroy();
        vBuf.destroy();
        readP.destroy();
        readM.destroy();
        readV.destroy();
      }
    }

    for (let i = 0; i < len; i++) {
      const g = grad[i];
      const mNew = opts.beta1 * m[i] + (1 - opts.beta1) * g;
      const vNew = opts.beta2 * v[i] + (1 - opts.beta2) * g * g;
      m[i] = mNew;
      v[i] = vNew;
      const mHat = mNew / bc1;
      const vHat = vNew / bc2;
      const decayed = param[i] * (1 - opts.lr * opts.weightDecay);
      param[i] = decayed - (opts.lr * mHat) / (Math.sqrt(vHat) + opts.eps);
    }
  }

  // Real GPU-resident multi-dispatch GEMM benchmark (zero per-iter readback!)
  async benchmarkGemm(matrixSize = 512, iterations = 16): Promise<WebGPUBenchmarkResult> {
    const N = matrixSize;
    const flopsPerIter = 2 * N * N * N;

    if (this.device && this.matmulPipeline) {
      const device = this.device;
      const bytes = N * N * 4;
      const dimsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const aBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const cBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

      const initData = new Float32Array(N * N);
      for (let i = 0; i < initData.length; i++) initData[i] = ((i % 13) - 6) * 0.05;
      device.queue.writeBuffer(dimsBuf, 0, new Uint32Array([N, N, N, 0]));
      device.queue.writeBuffer(aBuf, 0, initData);
      device.queue.writeBuffer(bBuf, 0, initData);

      const bg = device.createBindGroup({
        layout: this.matmulPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dimsBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: bBuf } },
          { binding: 3, resource: { buffer: cBuf } },
        ],
      });

      try {
        // Warmup
        const warm = device.createCommandEncoder();
        const wp = warm.beginComputePass();
        wp.setPipeline(this.matmulPipeline);
        wp.setBindGroup(0, bg);
        wp.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(N / 16), 1);
        wp.end();
        device.queue.submit([warm.finish()]);
        await device.queue.onSubmittedWorkDone();

        // Timed VRAM-resident batch
        const t0 = performance.now();
        const enc = device.createCommandEncoder();
        for (let iter = 0; iter < iterations; iter++) {
          const pass = enc.beginComputePass();
          pass.setPipeline(this.matmulPipeline);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(N / 16), 1);
          pass.end();
        }
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const dtMs = Math.max(0.1, performance.now() - t0);
        const avgMs = dtMs / iterations;
        const gflops = (flopsPerIter / (avgMs / 1000)) / 1e9;
        return { backend: 'webgpu', matrixSize: N, iterations, avgMs: Number(avgMs.toFixed(3)), gflops: Number(gflops.toFixed(1)) };
      } finally {
        dimsBuf.destroy();
        aBuf.destroy();
        bBuf.destroy();
        cBuf.destroy();
      }
    }

    // CPU fallback small benchmark
    const cpuN = 128;
    const A = new Float32Array(cpuN * cpuN).fill(0.1);
    const B = new Float32Array(cpuN * cpuN).fill(0.1);
    const t0 = performance.now();
    await this.matmul(A, B, cpuN, cpuN, cpuN);
    const dtMs = Math.max(0.1, performance.now() - t0);
    const gflops = ((2 * cpuN * cpuN * cpuN) / (dtMs / 1000)) / 1e9;
    return { backend: 'cpu-fallback', matrixSize: cpuN, iterations: 1, avgMs: Number(dtMs.toFixed(2)), gflops: Number(gflops.toFixed(2)) };
  }
}
