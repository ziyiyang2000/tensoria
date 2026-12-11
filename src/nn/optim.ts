/** AdamW optimiser with decoupled weight decay and global-norm gradient clipping. */
import type { NamedParam } from "./model";

export interface AdamWOptions {
  lr: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  weightDecay?: number;
}

export class AdamW {
  lr: number;
  readonly beta1: number;
  readonly beta2: number;
  readonly eps: number;
  readonly weightDecay: number;
  step_ = 0;
  private m: Float32Array[];
  private v: Float32Array[];

  constructor(
    readonly params: NamedParam[],
    opts: AdamWOptions,
  ) {
    this.lr = opts.lr;
    this.beta1 = opts.beta1 ?? 0.9;
    this.beta2 = opts.beta2 ?? 0.99;
    this.eps = opts.eps ?? 1e-8;
    this.weightDecay = opts.weightDecay ?? 0.01;
    this.m = params.map((p) => new Float32Array(p.tensor.size));
    this.v = params.map((p) => new Float32Array(p.tensor.size));
  }

  step(): void {
    this.step_++;
    const bc1 = 1 - Math.pow(this.beta1, this.step_);
    const bc2 = 1 - Math.pow(this.beta2, this.step_);
    this.params.forEach((p, i) => {
      const g = p.tensor.grad;
      if (!g) return;
      const m = this.m[i]!;
      const v = this.v[i]!;
      const d = p.tensor.data;
      const wd = p.decay ? this.weightDecay : 0;
      for (let j = 0; j < d.length; j++) {
        const gj = g[j]!;
        m[j] = this.beta1 * m[j]! + (1 - this.beta1) * gj;
        v[j] = this.beta2 * v[j]! + (1 - this.beta2) * gj * gj;
        const mh = m[j]! / bc1;
        const vh = v[j]! / bc2;
        d[j] = d[j]! - this.lr * (mh / (Math.sqrt(vh) + this.eps) + wd * d[j]!);
      }
    });
  }
}

/** Clip gradients so their global L2 norm is at most `maxNorm`. Returns the norm before clipping. */
export function clipGradNorm(params: NamedParam[], maxNorm: number): number {
  let sq = 0;
  for (const p of params) {
    const g = p.tensor.grad;
    if (g) for (let i = 0; i < g.length; i++) sq += g[i]! * g[i]!;
  }
  const norm = Math.sqrt(sq);
  if (norm > maxNorm && norm > 0) {
    const s = maxNorm / norm;
    for (const p of params) {
      const g = p.tensor.grad;
      if (g) for (let i = 0; i < g.length; i++) g[i] = g[i]! * s;
    }
  }
  return norm;
}

/** Linear warm-up followed by cosine decay to `minRatio` of the peak learning rate. */
export function lrSchedule(step: number, total: number, peak: number, warmup = 50, minRatio = 0.1): number {
  if (step < warmup) return (peak * (step + 1)) / warmup;
  const progress = Math.min(1, (step - warmup) / Math.max(1, total - warmup));
  return peak * (minRatio + (1 - minRatio) * 0.5 * (1 + Math.cos(Math.PI * progress)));
}
