/**
 * Causal multi-head self-attention — the core of a decoder-only transformer LLM.
 *
 *   Q, K, V = x Wq, x Wk, x Wv          (each [B·T, C], split into H heads of size d = C / H)
 *   A_h     = softmax(Q_h K_hᵀ / √d + causal mask)
 *   head_h  = A_h V_h
 *   out     = concat(heads) Wo
 *
 * The causal mask forbids attending to future positions, which is what makes
 * next-token prediction a valid training objective.
 *
 * Implemented as one fused operation over a batch of equal-length sequences with
 * a hand-written backward pass, which avoids materialising hundreds of small
 * intermediate tensors per layer.
 */
import { Tensor, assertShape, makeOutput } from "../tensor/tensor";
import { matmul } from "../tensor/ops";

export interface AttentionCache {
  /** Attention weights per head, each a flat [T, T] matrix (row = query position). */
  weights: Float32Array[];
  T: number;
}

export interface AttentionParams {
  wq: Tensor;
  wk: Tensor;
  wv: Tensor;
  wo: Tensor;
}

/**
 * x: [B·T, C]; returns [B·T, C]. If `cache` is given, the attention maps of the
 * first sequence in the batch are stored in it.
 */
export function causalSelfAttention(
  x: Tensor,
  p: AttentionParams,
  heads: number,
  batch: number,
  cache?: AttentionCache,
): Tensor {
  assertShape(x.ndim === 2, "attention expects x of shape [B·T, C]");
  const C = x.cols;
  const N = x.rows;
  assertShape(C % heads === 0, `embedding dim ${C} must be divisible by heads ${heads}`);
  assertShape(N % batch === 0, "row count must be divisible by batch size");
  const T = N / batch;
  const d = C / heads;
  const scale = 1 / Math.sqrt(d);

  // Fuse the three projections into one matmul with [Wq Wk Wv].
  const qkv = matmul(x, fusedQKV(p));
  const qd = qkv.data;

  const att = new Float32Array(batch * heads * T * T);
  const ctx = new Float32Array(N * C);

  for (let b = 0; b < batch; b++) {
    for (let h = 0; h < heads; h++) {
      const qo = h * d;
      const ko = C + h * d;
      const vo = 2 * C + h * d;
      const ao = (b * heads + h) * T * T;
      for (let i = 0; i < T; i++) {
        const qi = (b * T + i) * 3 * C + qo;
        const arow = ao + i * T;
        let max = -Infinity;
        for (let j = 0; j <= i; j++) {
          const kj = (b * T + j) * 3 * C + ko;
          let s = 0;
          for (let e = 0; e < d; e++) s += qd[qi + e]! * qd[kj + e]!;
          s *= scale;
          att[arow + j] = s;
          if (s > max) max = s;
        }
        let z = 0;
        for (let j = 0; j <= i; j++) {
          const e = Math.exp(att[arow + j]! - max);
          att[arow + j] = e;
          z += e;
        }
        for (let j = 0; j <= i; j++) att[arow + j] = att[arow + j]! / z;
        const oi = (b * T + i) * C + h * d;
        for (let j = 0; j <= i; j++) {
          const a = att[arow + j]!;
          const vj = (b * T + j) * 3 * C + vo;
          for (let e = 0; e < d; e++) ctx[oi + e] = ctx[oi + e]! + a * qd[vj + e]!;
        }
      }
    }
  }

  if (cache) {
    cache.weights = [];
    cache.T = T;
    for (let h = 0; h < heads; h++) cache.weights.push(att.slice(h * T * T, (h + 1) * T * T));
  }

  const context = makeOutput(ctx, [N, C], [qkv], "attention");
  if (context.requiresGrad) {
    context.backwardFn = () => {
      const g = context.grad!;
      const gqkv = qkv.ensureGrad();
      const dAtt = new Float32Array(T);
      for (let b = 0; b < batch; b++) {
        for (let h = 0; h < heads; h++) {
          const qo = h * d;
          const ko = C + h * d;
          const vo = 2 * C + h * d;
          const ao = (b * heads + h) * T * T;
          for (let i = 0; i < T; i++) {
            const arow = ao + i * T;
            const oi = (b * T + i) * C + h * d;
            // dV_j += A_ij · dOut_i ; dA_ij = dOut_i · V_j
            for (let j = 0; j <= i; j++) {
              const vj = (b * T + j) * 3 * C + vo;
              let da = 0;
              for (let e = 0; e < d; e++) {
                const go = g[oi + e]!;
                da += go * qd[vj + e]!;
                gqkv[vj + e] = gqkv[vj + e]! + att[arow + j]! * go;
              }
              dAtt[j] = da;
            }
            // softmax backward
            let dot = 0;
            for (let j = 0; j <= i; j++) dot += dAtt[j]! * att[arow + j]!;
            const qi = (b * T + i) * 3 * C + qo;
            for (let j = 0; j <= i; j++) {
              const ds = att[arow + j]! * (dAtt[j]! - dot) * scale;
              if (ds === 0) continue;
              const kj = (b * T + j) * 3 * C + ko;
              for (let e = 0; e < d; e++) {
                gqkv[qi + e] = gqkv[qi + e]! + ds * qd[kj + e]!;
                gqkv[kj + e] = gqkv[kj + e]! + ds * qd[qi + e]!;
              }
            }
          }
        }
      }
    };
  }
  return matmul(context, p.wo);
}

/** [Wq Wk Wv] concatenated along columns, with gradients scattered back. */
function fusedQKV(p: AttentionParams): Tensor {
  const C = p.wq.rows;
  const out = new Float32Array(C * 3 * C);
  const parts = [p.wq, p.wk, p.wv];
  for (let i = 0; i < C; i++) {
    parts.forEach((w, k) => {
      for (let j = 0; j < C; j++) out[i * 3 * C + k * C + j] = w.data[i * C + j]!;
    });
  }
  const result = makeOutput(out, [C, 3 * C], parts, "fuse_qkv");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const g = result.grad!;
      parts.forEach((w, k) => {
        if (!w.requiresGrad) return;
        const gw = w.ensureGrad();
        for (let i = 0; i < C; i++)
          for (let j = 0; j < C; j++) gw[i * C + j] = gw[i * C + j]! + g[i * 3 * C + k * C + j]!;
      });
    };
  }
  return result;
}
