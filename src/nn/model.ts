/**
 * A decoder-only transformer language model (GPT-style), built on the tensor engine.
 *
 *   tokens ─► token embedding + learned positional embedding
 *          ─► N × [ x + Attention(LayerNorm(x)) ; x + MLP(LayerNorm(x)) ]   (pre-norm blocks)
 *          ─► LayerNorm ─► linear head ─► logits over the vocabulary
 */
import { Tensor, makeOutput } from "../tensor/tensor";
import { add, addPositional, crossEntropy, embedding, gelu, layerNorm, matmul, reshape } from "../tensor/ops";
import { Rng } from "../tensor/rng";
import { AttentionCache, causalSelfAttention } from "./attention";

export interface ModelConfig {
  vocabSize: number;
  /** Maximum context length (tokens). */
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
}

export interface NamedParam {
  name: string;
  tensor: Tensor;
  /** Weight-decay group: matrices are decayed, embeddings / norm gains / biases are not. */
  decay: boolean;
}

interface Block {
  ln1g: Tensor;
  ln1b: Tensor;
  wq: Tensor;
  wk: Tensor;
  wv: Tensor;
  wo: Tensor;
  ln2g: Tensor;
  ln2b: Tensor;
  w1: Tensor;
  b1: Tensor;
  w2: Tensor;
  b2: Tensor;
}

export interface ForwardTrace {
  /** Attention maps: layers × heads, each flat [T, T]. */
  attention: Float32Array[][];
  T: number;
  logits: Tensor | null;
}

function param(name: string, shape: number[], fill: (i: number) => number, decay: boolean): NamedParam {
  const size = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(size);
  for (let i = 0; i < size; i++) data[i] = fill(i);
  const t = new Tensor(data, shape, true);
  t.name = name;
  return { name, tensor: t, decay };
}

export class TransformerLM {
  readonly config: ModelConfig;
  readonly params: NamedParam[] = [];
  private wte: Tensor;
  private wpe: Tensor;
  private blocks: Block[] = [];
  private lnfg: Tensor;
  private lnfb: Tensor;
  private head: Tensor;

  constructor(config: ModelConfig, seed = 1337) {
    this.config = { ...config };
    const { vocabSize, blockSize, nLayer, nHead, nEmbd } = config;
    if (nEmbd % nHead !== 0) throw new Error("nEmbd must be divisible by nHead");
    const rng = new Rng(seed);
    const normal = (std: number) => () => rng.normal(0, std);
    const zeros = () => 0;
    const ones = () => 1;
    const add_ = (p: NamedParam) => {
      this.params.push(p);
      return p.tensor;
    };
    // GPT-2 style initialisation: N(0, 0.02), residual projections scaled by 1/√(2·layers).
    const residStd = 0.02 / Math.sqrt(2 * nLayer);
    this.wte = add_(param("wte", [vocabSize, nEmbd], normal(0.02), false));
    this.wpe = add_(param("wpe", [blockSize, nEmbd], normal(0.02), false));
    for (let l = 0; l < nLayer; l++) {
      const p = `blocks.${l}.`;
      this.blocks.push({
        ln1g: add_(param(p + "ln1.weight", [nEmbd], ones, false)),
        ln1b: add_(param(p + "ln1.bias", [nEmbd], zeros, false)),
        wq: add_(param(p + "attn.wq", [nEmbd, nEmbd], normal(0.02), true)),
        wk: add_(param(p + "attn.wk", [nEmbd, nEmbd], normal(0.02), true)),
        wv: add_(param(p + "attn.wv", [nEmbd, nEmbd], normal(0.02), true)),
        wo: add_(param(p + "attn.wo", [nEmbd, nEmbd], normal(residStd), true)),
        ln2g: add_(param(p + "ln2.weight", [nEmbd], ones, false)),
        ln2b: add_(param(p + "ln2.bias", [nEmbd], zeros, false)),
        w1: add_(param(p + "mlp.w1", [nEmbd, 4 * nEmbd], normal(0.02), true)),
        b1: add_(param(p + "mlp.b1", [4 * nEmbd], zeros, false)),
        w2: add_(param(p + "mlp.w2", [4 * nEmbd, nEmbd], normal(residStd), true)),
        b2: add_(param(p + "mlp.b2", [nEmbd], zeros, false)),
      });
    }
    this.lnfg = add_(param("lnf.weight", [nEmbd], ones, false));
    this.lnfb = add_(param("lnf.bias", [nEmbd], zeros, false));
    this.head = add_(param("lm_head", [nEmbd, vocabSize], normal(0.02), true));
  }

  get numParams(): number {
    return this.params.reduce((a, p) => a + p.tensor.size, 0);
  }

  /**
   * Forward pass for a batch of sequences, each of length T ≤ blockSize.
   * Returns logits of shape [B·T, vocabSize]; rows are ordered sequence-major.
   */
  forward(batch: ArrayLike<number>[], trace?: ForwardTrace): Tensor {
    const B = batch.length;
    const T = batch[0]!.length;
    if (T > this.config.blockSize) throw new Error(`sequence length ${T} exceeds block size ${this.config.blockSize}`);
    const C = this.config.nEmbd;
    const flat = new Int32Array(B * T);
    for (let b = 0; b < B; b++) for (let t = 0; t < T; t++) flat[b * T + t] = batch[b]![t]!;

    let x = addPositional(reshape(embedding(this.wte, flat), [B, T, C]), sliceRows(this.wpe, T));
    x = reshape(x, [B * T, C]);

    if (trace) {
      trace.attention = [];
      trace.T = T;
    }

    for (const blk of this.blocks) {
      const normed = layerNorm(x, blk.ln1g, blk.ln1b);
      const cache: AttentionCache | undefined = trace ? { weights: [], T } : undefined;
      const attnOut = causalSelfAttention(normed, blk, this.config.nHead, B, cache);
      if (trace && cache) trace.attention.push(cache.weights);
      x = add(x, attnOut);
      const h = layerNorm(x, blk.ln2g, blk.ln2b);
      const mlp = add(matmul(gelu(add(matmul(h, blk.w1), blk.b1)), blk.w2), blk.b2);
      x = add(x, mlp);
    }
    x = layerNorm(x, this.lnfg, this.lnfb);
    const logits = matmul(x, this.head);
    if (trace) trace.logits = logits;
    return logits;
  }

  /** Mean next-token cross-entropy for inputs and targets, each a list of B sequences. */
  loss(inputs: ArrayLike<number>[], targets: ArrayLike<number>[]): Tensor {
    const logits = this.forward(inputs);
    const T = targets[0]!.length;
    const flat = new Int32Array(targets.length * T);
    for (let b = 0; b < targets.length; b++) for (let t = 0; t < T; t++) flat[b * T + t] = targets[b]![t]!;
    return crossEntropy(logits, flat);
  }

  zeroGrad(): void {
    for (const p of this.params) p.tensor.zeroGrad();
  }
}

/** First `n` rows of a 2-D tensor. */
export function sliceRows(a: Tensor, n: number): Tensor {
  return sliceRowsRange(a, 0, n);
}

/** Rows [start, end) of a 2-D tensor. */
export function sliceRowsRange(a: Tensor, start: number, end: number): Tensor {
  if (a.ndim !== 2) throw new Error("sliceRows expects a 2-D tensor");
  const cols = a.cols;
  const rows = end - start;
  const out = a.data.slice(start * cols, end * cols);
  return rowSliceOp(a, out, rows, cols, start);
}

function rowSliceOp(a: Tensor, out: Float32Array, rows: number, cols: number, start: number): Tensor {
  const result = makeOutput(out, [rows, cols], [a], "slice_rows");
  if (result.requiresGrad) {
    result.backwardFn = () => {
      const ga = a.ensureGrad();
      const g = result.grad!;
      for (let i = 0; i < rows * cols; i++) ga[start * cols + i] = ga[start * cols + i]! + g[i]!;
    };
  }
  return result;
}

export interface Checkpoint {
  format: "tensoria-checkpoint";
  version: 1;
  config: ModelConfig;
  vocab: string[];
  step: number;
  params: Record<string, number[]>;
}

/** Serialise weights and vocabulary to a JSON-friendly checkpoint. */
export function exportCheckpoint(model: TransformerLM, vocab: string[], step: number): Checkpoint {
  const params: Record<string, number[]> = {};
  for (const p of model.params) params[p.name] = Array.from(p.tensor.data, (v) => Math.round(v * 1e6) / 1e6);
  return { format: "tensoria-checkpoint", version: 1, config: { ...model.config }, vocab: vocab.slice(), step, params };
}

/** Restore a checkpoint, validating its structure. Returns the rebuilt model. */
export function importCheckpoint(raw: unknown): { model: TransformerLM; vocab: string[]; step: number } {
  if (typeof raw !== "object" || raw === null) throw new Error("checkpoint must be a JSON object");
  const ck = raw as Partial<Checkpoint>;
  if (ck.format !== "tensoria-checkpoint" || ck.version !== 1) throw new Error("not a Tensoria checkpoint");
  const c = ck.config;
  if (!c || ![c.vocabSize, c.blockSize, c.nLayer, c.nHead, c.nEmbd].every((v) => Number.isInteger(v) && v > 0)) {
    throw new Error("checkpoint has an invalid model configuration");
  }
  if (!Array.isArray(ck.vocab) || ck.vocab.length !== c.vocabSize || !ck.vocab.every((v) => typeof v === "string")) {
    throw new Error("checkpoint vocabulary does not match its configuration");
  }
  if (typeof ck.params !== "object" || ck.params === null) throw new Error("checkpoint has no parameters");
  const model = new TransformerLM(c);
  for (const p of model.params) {
    const values = ck.params[p.name];
    if (
      !Array.isArray(values) ||
      values.length !== p.tensor.size ||
      !values.every((v) => typeof v === "number" && Number.isFinite(v))
    ) {
      throw new Error(`checkpoint parameter "${p.name}" is missing or has the wrong shape`);
    }
    p.tensor.data.set(values);
  }
  return { model, vocab: ck.vocab, step: Number.isInteger(ck.step) ? (ck.step as number) : 0 };
}
