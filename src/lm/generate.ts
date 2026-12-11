/** Autoregressive text generation with temperature, top-k and top-p sampling. */
import { Rng } from "../tensor/rng";
import { TransformerLM } from "../nn/model";
import type { ForwardTrace } from "../nn/model";

export interface SamplingOptions {
  temperature: number;
  topK: number;
  topP: number;
}

export function softmaxRow(logits: ArrayLike<number>, temperature = 1): Float64Array {
  const n = logits.length;
  const out = new Float64Array(n);
  const t = Math.max(temperature, 1e-6);
  let max = -Infinity;
  for (let i = 0; i < n; i++) max = Math.max(max, logits[i]! / t);
  let z = 0;
  for (let i = 0; i < n; i++) {
    out[i] = Math.exp(logits[i]! / t - max);
    z += out[i]!;
  }
  for (let i = 0; i < n; i++) out[i] = out[i]! / z;
  return out;
}

/** Apply temperature, top-k and nucleus (top-p) filtering; returns a normalised distribution. */
export function filteredDistribution(logits: ArrayLike<number>, opts: SamplingOptions): Float64Array {
  const probs = softmaxRow(logits, opts.temperature);
  const order = Array.from(probs.keys()).sort((a, b) => probs[b]! - probs[a]!);
  const keep = new Set<number>();
  let cum = 0;
  for (let r = 0; r < order.length; r++) {
    const id = order[r]!;
    if (opts.topK > 0 && r >= opts.topK) break;
    keep.add(id);
    cum += probs[id]!;
    if (opts.topP < 1 && cum >= opts.topP) break;
  }
  const out = new Float64Array(probs.length);
  let z = 0;
  for (const id of keep) {
    out[id] = probs[id]!;
    z += probs[id]!;
  }
  for (let i = 0; i < out.length; i++) out[i] = out[i]! / z;
  return out;
}

/** Next-token distribution for a context (cropped to the model's block size). */
export function nextTokenDistribution(
  model: TransformerLM,
  context: number[],
  trace?: ForwardTrace,
): { probs: Float64Array; trace?: ForwardTrace } {
  const T = model.config.blockSize;
  let ctx = context;
  if (ctx.length === 0) ctx = [0];
  if (ctx.length > T) ctx = ctx.slice(ctx.length - T);
  const tr: ForwardTrace | undefined = trace ?? undefined;
  const logits = model.forward([ctx], tr);
  const V = model.config.vocabSize;
  const last = logits.data.subarray((ctx.length - 1) * V, ctx.length * V);
  return { probs: softmaxRow(last, 1), trace: tr };
}

export interface GenerationStep {
  id: number;
  probs: Float64Array;
}

/** Generate tokens one at a time. */
export function* generate(
  model: TransformerLM,
  prompt: number[],
  count: number,
  opts: SamplingOptions,
  rng: Rng,
): Generator<GenerationStep> {
  const ctx = prompt.slice();
  for (let i = 0; i < count; i++) {
    const { probs } = nextTokenDistribution(model, ctx);
    // Re-apply sampling filters from the raw distribution.
    const logits = probs.map((p) => Math.log(Math.max(p, 1e-30)));
    const dist = filteredDistribution(logits, opts);
    const id = rng.categorical(dist);
    ctx.push(id);
    yield { id, probs: dist };
  }
}

/** Shannon entropy of a distribution in bits. */
export function entropyBits(p: ArrayLike<number>): number {
  let h = 0;
  for (let i = 0; i < p.length; i++) if (p[i]! > 0) h -= p[i]! * Math.log2(p[i]!);
  return h;
}
