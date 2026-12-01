// Shared-Memory Tiled 16x16 WGSL Compute Shaders for Matrix Multiplication & AdamW

export const MATMUL_WGSL = /* wgsl */ `
struct Dims {
  M: u32,
  K: u32,
  N: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = gid.x;
  let col = gid.y;
  let lx = lid.x;
  let ly = lid.y;
  var acc: f32 = 0.0;
  let numTiles = (dims.K + 15u) / 16u;

  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let aCol = t * 16u + ly;
    if (row < dims.M && aCol < dims.K) {
      tileA[lx * 16u + ly] = A[row * dims.K + aCol];
    } else {
      tileA[lx * 16u + ly] = 0.0;
    }

    let bRow = t * 16u + lx;
    if (bRow < dims.K && col < dims.N) {
      tileB[lx * 16u + ly] = B[bRow * dims.N + col];
    } else {
      tileB[lx * 16u + ly] = 0.0;
    }

    workgroupBarrier();

    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      acc = acc + tileA[lx * 16u + k] * tileB[k * 16u + ly];
    }

    workgroupBarrier();
  }

  if (row < dims.M && col < dims.N) {
    C[row * dims.N + col] = acc;
  }
}
`;

export const MATMUL_TRANS_A_WGSL = /* wgsl */ `
struct Dims {
  M: u32,
  K: u32,
  N: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let col = gid.y;
  if (row >= dims.K || col >= dims.N) {
    return;
  }
  var acc: f32 = 0.0;
  for (var m: u32 = 0u; m < dims.M; m = m + 1u) {
    acc = acc + A[m * dims.K + row] * B[m * dims.N + col];
  }
  C[row * dims.N + col] = acc;
}
`;

export const MATMUL_TRANS_B_WGSL = /* wgsl */ `
struct Dims {
  M: u32,
  K: u32,
  N: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let col = gid.y;
  if (row >= dims.M || col >= dims.K) {
    return;
  }
  var acc: f32 = 0.0;
  for (var n: u32 = 0u; n < dims.N; n = n + 1u) {
    acc = acc + A[row * dims.N + n] * B[col * dims.N + n];
  }
  C[row * dims.K + col] = acc;
}
`;

export const ADAMW_WGSL = /* wgsl */ `
struct AdamParams {
  len: u32,
  lr: f32,
  beta1: f32,
  beta2: f32,
  eps: f32,
  weightDecay: f32,
  bc1: f32,
  bc2: f32,
};

@group(0) @binding(0) var<uniform> cfg: AdamParams;
@group(0) @binding(1) var<storage, read_write> param: array<f32>;
@group(0) @binding(2) var<storage, read> grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cfg.len) {
    return;
  }
  let g = grad[i];
  let m_new = cfg.beta1 * m[i] + (1.0 - cfg.beta1) * g;
  let v_new = cfg.beta2 * v[i] + (1.0 - cfg.beta2) * (g * g);
  m[i] = m_new;
  v[i] = v_new;
  let m_hat = m_new / cfg.bc1;
  let v_hat = v_new / cfg.bc2;
  let p = param[i] * (1.0 - cfg.lr * cfg.weightDecay);
  param[i] = p - cfg.lr * m_hat / (sqrt(v_hat) + cfg.eps);
}
`;
