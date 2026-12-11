/**
 * Differentiable tensor operations: matrix products, broadcasting element-wise
 * arithmetic, reductions, normalisations, activations and the language-model loss.
 */
import { Tensor, assertShape, makeOutput } from "./tensor";

const shapeStr = (t: Tensor) => `[${t.shape.join(", ")}]`;

// ---------------------------------------------------------------------------
// Matrix multiplication
// ---------------------------------------------------------------------------

/**
 * Batched matrix multiplication. The last two dimensions are multiplied; any
 * leading batch dimensions must match (or be absent on one side, in which case
 * the 2-D operand is broadcast over the batch).
 *
 * All three products (forward, dA = dC·Bᵀ, dB = Aᵀ·dC) use the cache-friendly
 * i-k-j loop order, which streams along rows.
 */
export function matmul(a: Tensor, b: Tensor): Tensor {
  assertShape(
    a.ndim >= 2 && b.ndim >= 2,
    `matmul expects tensors with at least 2 dims, got ${shapeStr(a)} and ${shapeStr(b)}`,
  );
  const M = a.rows;
  const K = a.cols;
  const K2 = b.rows;
  const N = b.cols;
  assertShape(K === K2, `matmul inner dimensions mismatch: ${shapeStr(a)} · ${shapeStr(b)}`);
  const aBatch = a.shape.slice(0, -2);
  const bBatch = b.shape.slice(0, -2);
  const aIsBatched = aBatch.length > 0;
  const bIsBatched = bBatch.length > 0;
  let batchShape: number[];
  if (aIsBatched && bIsBatched) {
    assertShape(
      aBatch.join(",") === bBatch.join(","),
      `matmul batch dimensions mismatch: ${shapeStr(a)} · ${shapeStr(b)}`,
    );
    batchShape = aBatch;
  } else {
    batchShape = aIsBatched ? aBatch : bBatch;
  }
  const B = batchShape.reduce((x, y) => x * y, 1);
  const out = new Float32Array(B * M * N);
  const ad = a.data;
  const bd = b.data;

  for (let bi = 0; bi < B; bi++) {
    ikj(ad, (aIsBatched ? bi : 0) * M * K, K, bd, (bIsBatched ? bi : 0) * K * N, N, out, bi * M * N, N, M, K, N);
  }

  const result = makeOutput(out, [...batchShape, M, N], [a, b], "matmul");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      let bt: Float32Array | null = null;
      let at: Float32Array | null = null;
      if (a.requiresGrad) {
        // Bᵀ per batch item
        bt = new Float32Array(B * N * K);
        for (let bi = 0; bi < B; bi++) {
          const bo = (bIsBatched ? bi : 0) * K * N;
          const to = bi * N * K;
          for (let k = 0; k < K; k++) for (let j = 0; j < N; j++) bt[to + j * K + k] = bd[bo + k * N + j]!;
        }
      }
      if (b.requiresGrad) {
        // Aᵀ per batch item
        at = new Float32Array(B * K * M);
        for (let bi = 0; bi < B; bi++) {
          const ao = (aIsBatched ? bi : 0) * M * K;
          const to = bi * K * M;
          for (let i = 0; i < M; i++) for (let k = 0; k < K; k++) at[to + k * M + i] = ad[ao + i * K + k]!;
        }
      }
      for (let bi = 0; bi < B; bi++) {
        const oo = bi * M * N;
        if (bt) {
          const ga = a.ensureGrad();
          // dA[M, K] += dC[M, N] · Bᵀ[N, K]
          ikj(g, oo, N, bt, bi * N * K, K, ga, (aIsBatched ? bi : 0) * M * K, K, M, N, K);
        }
        if (at) {
          const gb = b.ensureGrad();
          // dB[K, N] += Aᵀ[K, M] · dC[M, N]
          ikj(at, bi * K * M, M, g, oo, N, gb, (bIsBatched ? bi : 0) * K * N, N, K, M, N);
        }
      }
    };
  }
  return result;
}

/** out[M, N] += x[M, K] · y[K, N], i-k-j order. */
function ikj(
  x: Float32Array,
  xo: number,
  xs: number,
  y: Float32Array,
  yo: number,
  ys: number,
  out: Float32Array,
  oo: number,
  os: number,
  M: number,
  K: number,
  N: number,
): void {
  for (let i = 0; i < M; i++) {
    const xrow = xo + i * xs;
    const orow = oo + i * os;
    for (let k = 0; k < K; k++) {
      const xik = x[xrow + k]!;
      if (xik === 0) continue;
      const yrow = yo + k * ys;
      for (let j = 0; j < N; j++) {
        out[orow + j] = out[orow + j]! + xik * y[yrow + j]!;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Broadcasting element-wise ops
// ---------------------------------------------------------------------------

export function broadcastShapes(a: number[], b: number[]): number[] {
  const n = Math.max(a.length, b.length);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const da = a[a.length - n + i] ?? 1;
    const db = b[b.length - n + i] ?? 1;
    assertShape(da === db || da === 1 || db === 1, `cannot broadcast [${a.join(", ")}] with [${b.join(", ")}]`);
    out.push(Math.max(da, db));
  }
  return out;
}

function stridesFor(shape: number[], outShape: number[]): number[] {
  const strides = new Array<number>(outShape.length).fill(0);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    const oi = i + outShape.length - shape.length;
    strides[oi] = shape[i] === 1 ? 0 : acc;
    acc *= shape[i]!;
  }
  return strides;
}

type BinaryFn = (x: number, y: number) => number;

function elementwise(a: Tensor, b: Tensor, f: BinaryFn, dfda: BinaryFn, dfdb: BinaryFn, op: string): Tensor {
  const outShape = broadcastShapes(a.shape, b.shape);
  const size = outShape.reduce((x, y) => x * y, 1);
  const out = new Float32Array(size);
  const sa = stridesFor(a.shape, outShape);
  const sb = stridesFor(b.shape, outShape);
  const nd = outShape.length;
  const idx = new Array<number>(nd).fill(0);
  for (let o = 0; o < size; o++) {
    let ia = 0;
    let ib = 0;
    for (let d = 0; d < nd; d++) {
      ia += idx[d]! * sa[d]!;
      ib += idx[d]! * sb[d]!;
    }
    out[o] = f(a.data[ia]!, b.data[ib]!);
    for (let d = nd - 1; d >= 0; d--) {
      idx[d] = idx[d]! + 1;
      if (idx[d]! < outShape[d]!) break;
      idx[d] = 0;
    }
  }
  const result = makeOutput(out, outShape, [a, b], op);
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      const ga = a.requiresGrad ? a.ensureGrad() : null;
      const gb = b.requiresGrad ? b.ensureGrad() : null;
      const ix = new Array<number>(nd).fill(0);
      for (let o = 0; o < size; o++) {
        let ia = 0;
        let ib = 0;
        for (let d = 0; d < nd; d++) {
          ia += ix[d]! * sa[d]!;
          ib += ix[d]! * sb[d]!;
        }
        const go = g[o]!;
        const x = a.data[ia]!;
        const y = b.data[ib]!;
        if (ga) ga[ia] = ga[ia]! + go * dfda(x, y);
        if (gb) gb[ib] = gb[ib]! + go * dfdb(x, y);
        for (let d = nd - 1; d >= 0; d--) {
          ix[d] = ix[d]! + 1;
          if (ix[d]! < outShape[d]!) break;
          ix[d] = 0;
        }
      }
    };
  }
  return result;
}

const asTensor = (x: Tensor | number): Tensor => (typeof x === "number" ? Tensor.from([x]) : x);

export function add(a: Tensor, b: Tensor | number): Tensor {
  const bt = asTensor(b);
  return elementwise(
    a,
    bt,
    (x, y) => x + y,
    () => 1,
    () => 1,
    "add",
  );
}

export function sub(a: Tensor, b: Tensor | number): Tensor {
  const bt = asTensor(b);
  return elementwise(
    a,
    bt,
    (x, y) => x - y,
    () => 1,
    () => -1,
    "sub",
  );
}

export function mul(a: Tensor, b: Tensor | number): Tensor {
  const bt = asTensor(b);
  return elementwise(
    a,
    bt,
    (x, y) => x * y,
    (_x, y) => y,
    (x) => x,
    "mul",
  );
}

export function div(a: Tensor, b: Tensor | number): Tensor {
  const bt = asTensor(b);
  return elementwise(
    a,
    bt,
    (x, y) => x / y,
    (_x, y) => 1 / y,
    (x, y) => -x / (y * y),
    "div",
  );
}

function unary(a: Tensor, f: (x: number) => number, df: (x: number, y: number) => number, op: string): Tensor {
  const out = new Float32Array(a.size);
  for (let i = 0; i < a.size; i++) out[i] = f(a.data[i]!);
  const result = makeOutput(out, a.shape, [a], op);
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      const ga = a.ensureGrad();
      for (let i = 0; i < a.size; i++) ga[i] = ga[i]! + g[i]! * df(a.data[i]!, out[i]!);
    };
  }
  return result;
}

export const neg = (a: Tensor) =>
  unary(
    a,
    (x) => -x,
    () => -1,
    "neg",
  );
export const exp = (a: Tensor) => unary(a, Math.exp, (_x, y) => y, "exp");
export const log = (a: Tensor) => unary(a, Math.log, (x) => 1 / x, "log");
export const tanh = (a: Tensor) => unary(a, Math.tanh, (_x, y) => 1 - y * y, "tanh");
export const sigmoid = (a: Tensor) =>
  unary(
    a,
    (x) => 1 / (1 + Math.exp(-x)),
    (_x, y) => y * (1 - y),
    "sigmoid",
  );
export const relu = (a: Tensor) =>
  unary(
    a,
    (x) => (x > 0 ? x : 0),
    (x) => (x > 0 ? 1 : 0),
    "relu",
  );
export const square = (a: Tensor) =>
  unary(
    a,
    (x) => x * x,
    (x) => 2 * x,
    "square",
  );
export const sqrt = (a: Tensor) => unary(a, Math.sqrt, (_x, y) => 1 / (2 * y), "sqrt");

/** Gaussian Error Linear Unit (exact, using erf approximated to ~1e-7). */
export function gelu(a: Tensor): Tensor {
  return unary(
    a,
    (x) => 0.5 * x * (1 + erf(x / Math.SQRT2)),
    (x) => 0.5 * (1 + erf(x / Math.SQRT2)) + (x * Math.exp(-0.5 * x * x)) / Math.sqrt(2 * Math.PI),
    "gelu",
  );
}

/** Abramowitz & Stegun 7.1.26 approximation of the error function. */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

// ---------------------------------------------------------------------------
// Shape operations
// ---------------------------------------------------------------------------

export function reshape(a: Tensor, shape: number[]): Tensor {
  const size = shape.reduce((x, y) => x * y, 1);
  assertShape(size === a.size, `cannot reshape ${shapeStr(a)} to [${shape.join(", ")}]`);
  // Views share storage only when not tracking gradients; copying keeps backward simple and safe.
  const result = makeOutput(a.data.slice(), shape, [a], "reshape");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const ga = a.ensureGrad();
      const g = result.grad!;
      for (let i = 0; i < a.size; i++) ga[i] = ga[i]! + g[i]!;
    };
  }
  return result;
}

/** Transpose the last two dimensions (batched). */
export function transpose(a: Tensor): Tensor {
  assertShape(a.ndim >= 2, "transpose expects at least 2 dims");
  const M = a.rows;
  const N = a.cols;
  const B = a.size / (M * N);
  const out = new Float32Array(a.size);
  for (let b = 0; b < B; b++) {
    const off = b * M * N;
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) out[off + j * M + i] = a.data[off + i * N + j]!;
  }
  const shape = a.shape.slice();
  shape[shape.length - 2] = N;
  shape[shape.length - 1] = M;
  const result = makeOutput(out, shape, [a], "transpose");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const ga = a.ensureGrad();
      const g = result.grad!;
      for (let b = 0; b < B; b++) {
        const off = b * M * N;
        for (let i = 0; i < M; i++)
          for (let j = 0; j < N; j++) ga[off + i * N + j] = ga[off + i * N + j]! + g[off + j * M + i]!;
      }
    };
  }
  return result;
}

/** Concatenate tensors of shape [rows_i, cols] along the row axis. */
export function concatRows(parts: Tensor[]): Tensor {
  assertShape(parts.length > 0, "concatRows needs at least one tensor");
  const cols = parts[0]!.cols;
  let rows = 0;
  for (const p of parts) {
    assertShape(p.ndim === 2 && p.cols === cols, "concatRows expects 2-D tensors with equal column counts");
    rows += p.rows;
  }
  const out = new Float32Array(rows * cols);
  let off = 0;
  for (const p of parts) {
    out.set(p.data, off);
    off += p.size;
  }
  const result = makeOutput(out, [rows, cols], parts, "concat");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      let o = 0;
      for (const p of parts) {
        if (p.requiresGrad) {
          const gp = p.ensureGrad();
          for (let i = 0; i < p.size; i++) gp[i] = gp[i]! + g[o + i]!;
        }
        o += p.size;
      }
    };
  }
  return result;
}

/** Select a contiguous range of columns [start, end) from a 2-D tensor. */
export function sliceCols(a: Tensor, start: number, end: number): Tensor {
  assertShape(a.ndim === 2, "sliceCols expects a 2-D tensor");
  const cols = a.cols;
  const rows = a.rows;
  const width = end - start;
  const out = new Float32Array(rows * width);
  for (let i = 0; i < rows; i++) for (let j = 0; j < width; j++) out[i * width + j] = a.data[i * cols + start + j]!;
  const result = makeOutput(out, [rows, width], [a], "slice");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const ga = a.ensureGrad();
      const g = result.grad!;
      for (let i = 0; i < rows; i++)
        for (let j = 0; j < width; j++) ga[i * cols + start + j] = ga[i * cols + start + j]! + g[i * width + j]!;
    };
  }
  return result;
}

// ---------------------------------------------------------------------------
// Reductions, normalisation, loss
// ---------------------------------------------------------------------------

export function sum(a: Tensor): Tensor {
  let s = 0;
  for (let i = 0; i < a.size; i++) s += a.data[i]!;
  const result = makeOutput(new Float32Array([s]), [], [a], "sum");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const ga = a.ensureGrad();
      const g = result.grad![0]!;
      for (let i = 0; i < a.size; i++) ga[i] = ga[i]! + g;
    };
  }
  return result;
}

export function mean(a: Tensor): Tensor {
  return mul(sum(a), 1 / a.size);
}

/** Row-wise softmax over the last dimension, computed in a numerically stable way. */
export function softmax(a: Tensor): Tensor {
  const cols = a.cols;
  const rows = a.size / cols;
  const out = new Float32Array(a.size);
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let max = -Infinity;
    for (let j = 0; j < cols; j++) max = Math.max(max, a.data[off + j]!);
    let z = 0;
    for (let j = 0; j < cols; j++) {
      const e = Math.exp(a.data[off + j]! - max);
      out[off + j] = e;
      z += e;
    }
    for (let j = 0; j < cols; j++) out[off + j] = out[off + j]! / z;
  }
  const result = makeOutput(out, a.shape, [a], "softmax");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const ga = a.ensureGrad();
      const g = result.grad!;
      for (let r = 0; r < rows; r++) {
        const off = r * cols;
        let dot = 0;
        for (let j = 0; j < cols; j++) dot += g[off + j]! * out[off + j]!;
        for (let j = 0; j < cols; j++) ga[off + j] = ga[off + j]! + out[off + j]! * (g[off + j]! - dot);
      }
    };
  }
  return result;
}

/**
 * Layer normalisation over the last dimension: y = (x − μ) / √(σ² + ε) · γ + β.
 * Returns the normalised tensor; γ and β are optional affine parameters of length `cols`.
 */
export function layerNorm(a: Tensor, gamma?: Tensor, beta?: Tensor, eps = 1e-5): Tensor {
  const cols = a.cols;
  const rows = a.size / cols;
  if (gamma) assertShape(gamma.size === cols, "layerNorm gamma must have length equal to the last dimension");
  if (beta) assertShape(beta.size === cols, "layerNorm beta must have length equal to the last dimension");
  const out = new Float32Array(a.size);
  const xhat = new Float32Array(a.size);
  const invStd = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    let mu = 0;
    for (let j = 0; j < cols; j++) mu += a.data[off + j]!;
    mu /= cols;
    let v = 0;
    for (let j = 0; j < cols; j++) {
      const d = a.data[off + j]! - mu;
      v += d * d;
    }
    v /= cols;
    const inv = 1 / Math.sqrt(v + eps);
    invStd[r] = inv;
    for (let j = 0; j < cols; j++) {
      const xh = (a.data[off + j]! - mu) * inv;
      xhat[off + j] = xh;
      out[off + j] = xh * (gamma ? gamma.data[j]! : 1) + (beta ? beta.data[j]! : 0);
    }
  }
  const parents = [a, ...(gamma ? [gamma] : []), ...(beta ? [beta] : [])];
  const result = makeOutput(out, a.shape, parents, "layernorm");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      const ga = a.requiresGrad ? a.ensureGrad() : null;
      const gg = gamma?.requiresGrad ? gamma.ensureGrad() : null;
      const gb = beta?.requiresGrad ? beta.ensureGrad() : null;
      for (let r = 0; r < rows; r++) {
        const off = r * cols;
        let sumDx = 0;
        let sumDxXhat = 0;
        for (let j = 0; j < cols; j++) {
          const gy = g[off + j]!;
          const gm = gamma ? gamma.data[j]! : 1;
          const dx = gy * gm;
          sumDx += dx;
          sumDxXhat += dx * xhat[off + j]!;
          if (gg) gg[j] = gg[j]! + gy * xhat[off + j]!;
          if (gb) gb[j] = gb[j]! + gy;
        }
        if (ga) {
          const inv = invStd[r]!;
          for (let j = 0; j < cols; j++) {
            const gy = g[off + j]!;
            const gm = gamma ? gamma.data[j]! : 1;
            const dx = gy * gm;
            ga[off + j] = ga[off + j]! + (inv / cols) * (cols * dx - sumDx - xhat[off + j]! * sumDxXhat);
          }
        }
      }
    };
  }
  return result;
}

/** Look up rows of an embedding table: ids → tensor of shape [ids.length, dim]. */
export function embedding(table: Tensor, ids: ArrayLike<number>): Tensor {
  assertShape(table.ndim === 2, "embedding table must be 2-D");
  const dim = table.cols;
  const n = ids.length;
  const out = new Float32Array(n * dim);
  for (let i = 0; i < n; i++) {
    const id = ids[i]!;
    assertShape(id >= 0 && id < table.rows, `embedding index ${id} out of range`);
    out.set(table.data.subarray(id * dim, id * dim + dim), i * dim);
  }
  const result = makeOutput(out, [n, dim], [table], "embedding");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const gt = table.ensureGrad();
      const g = result.grad!;
      for (let i = 0; i < n; i++) {
        const id = ids[i]!;
        for (let j = 0; j < dim; j++) gt[id * dim + j] = gt[id * dim + j]! + g[i * dim + j]!;
      }
    };
  }
  return result;
}

/**
 * Mean cross-entropy between logits [N, V] and integer targets [N].
 * Implemented with the log-sum-exp trick for stability.
 */
export function crossEntropy(logits: Tensor, targets: ArrayLike<number>): Tensor {
  assertShape(logits.ndim === 2, "crossEntropy expects logits of shape [N, V]");
  const N = logits.rows;
  const V = logits.cols;
  assertShape(targets.length === N, "crossEntropy targets length must match logits rows");
  const probs = new Float32Array(N * V);
  let loss = 0;
  for (let i = 0; i < N; i++) {
    const off = i * V;
    let max = -Infinity;
    for (let j = 0; j < V; j++) max = Math.max(max, logits.data[off + j]!);
    let z = 0;
    for (let j = 0; j < V; j++) {
      const e = Math.exp(logits.data[off + j]! - max);
      probs[off + j] = e;
      z += e;
    }
    for (let j = 0; j < V; j++) probs[off + j] = probs[off + j]! / z;
    const t = targets[i]!;
    assertShape(t >= 0 && t < V, `crossEntropy target ${t} out of range`);
    loss += -(logits.data[off + t]! - max - Math.log(z));
  }
  loss /= N;
  const result = makeOutput(new Float32Array([loss]), [], [logits], "cross_entropy");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const gl = logits.ensureGrad();
      const g = result.grad![0]! / N;
      for (let i = 0; i < N; i++) {
        const off = i * V;
        const t = targets[i]!;
        for (let j = 0; j < V; j++) gl[off + j] = gl[off + j]! + g * (probs[off + j]! - (j === t ? 1 : 0));
      }
    };
  }
  return result;
}

/** Add a positional slice: out[b, t, :] = x[b, t, :] + pos[t, :] for x shaped [B, T, C] and pos [T, C]. */
export function addPositional(x: Tensor, pos: Tensor): Tensor {
  assertShape(x.ndim === 3 && pos.ndim === 2, "addPositional expects [B, T, C] and [T, C]");
  const [B, T, C] = x.shape as [number, number, number];
  assertShape(pos.rows >= T && pos.cols === C, "positional table too small");
  const out = new Float32Array(x.size);
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const off = (b * T + t) * C;
      for (let c = 0; c < C; c++) out[off + c] = x.data[off + c]! + pos.data[t * C + c]!;
    }
  }
  const result = makeOutput(out, x.shape, [x, pos], "add_positional");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      if (x.requiresGrad) {
        const gx = x.ensureGrad();
        for (let i = 0; i < x.size; i++) gx[i] = gx[i]! + g[i]!;
      }
      if (pos.requiresGrad) {
        const gp = pos.ensureGrad();
        for (let b = 0; b < B; b++) {
          for (let t = 0; t < T; t++) {
            const off = (b * T + t) * C;
            for (let c = 0; c < C; c++) gp[t * C + c] = gp[t * C + c]! + g[off + c]!;
          }
        }
      }
    };
  }
  return result;
}
