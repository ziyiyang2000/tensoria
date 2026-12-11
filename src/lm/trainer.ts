/** Data preparation, mini-batch sampling, training steps and evaluation. */
import { Rng } from "../tensor/rng";
import { TransformerLM } from "../nn/model";
import { AdamW, clipGradNorm, lrSchedule } from "../nn/optim";
import { CharTokenizer } from "./tokenizer";

export interface Dataset {
  tokenizer: CharTokenizer;
  train: Int32Array;
  val: Int32Array;
}

/** Tokenize text and hold out the last `valFraction` as validation data. */
export function prepareDataset(text: string, valFraction = 0.1): Dataset {
  const tokenizer = CharTokenizer.fromText(text);
  const { ids } = tokenizer.encode(text);
  const split = Math.floor(ids.length * (1 - valFraction));
  return { tokenizer, train: Int32Array.from(ids.slice(0, split)), val: Int32Array.from(ids.slice(split)) };
}

/** Sample `batchSize` random windows of length `T`; targets are inputs shifted by one token. */
export function sampleBatch(
  data: Int32Array,
  batchSize: number,
  T: number,
  rng: Rng,
): { x: number[][]; y: number[][] } {
  if (data.length < T + 2) throw new Error("dataset too small for the chosen context length");
  const x: number[][] = [];
  const y: number[][] = [];
  for (let b = 0; b < batchSize; b++) {
    const start = rng.int(data.length - T - 1);
    x.push(Array.from(data.subarray(start, start + T)));
    y.push(Array.from(data.subarray(start + 1, start + T + 1)));
  }
  return { x, y };
}

export interface TrainConfig {
  batchSize: number;
  blockSize: number;
  lr: number;
  totalSteps: number;
  warmup: number;
  weightDecay: number;
  gradClip: number;
}

export interface StepResult {
  step: number;
  loss: number;
  lr: number;
  gradNorm: number;
  ms: number;
}

export class Trainer {
  readonly rng: Rng;
  readonly opt: AdamW;
  step = 0;

  constructor(
    readonly model: TransformerLM,
    readonly data: Dataset,
    readonly cfg: TrainConfig,
    seed = 42,
  ) {
    this.rng = new Rng(seed);
    this.opt = new AdamW(model.params, { lr: cfg.lr, weightDecay: cfg.weightDecay });
  }

  trainStep(): StepResult {
    const t0 = performance.now();
    const lr = lrSchedule(this.step, this.cfg.totalSteps, this.cfg.lr, this.cfg.warmup);
    this.opt.lr = lr;
    const { x, y } = sampleBatch(this.data.train, this.cfg.batchSize, this.cfg.blockSize, this.rng);
    this.model.zeroGrad();
    const loss = this.model.loss(x, y);
    loss.backward();
    const gradNorm = clipGradNorm(this.model.params, this.cfg.gradClip);
    this.opt.step();
    this.step++;
    return { step: this.step, loss: loss.item(), lr, gradNorm, ms: performance.now() - t0 };
  }

  /** Average loss on fixed windows of the training split (does not touch gradients). */
  evaluateTrain(batches = 4): number {
    const rng = new Rng(99);
    let total = 0;
    for (let i = 0; i < batches; i++) {
      const { x, y } = sampleBatch(this.data.train, this.cfg.batchSize, this.cfg.blockSize, rng);
      total += this.model.loss(x, y).item();
    }
    return total / batches;
  }

  /** Average loss on fixed validation windows (does not touch gradients). */
  evaluate(batches = 4): number {
    if (this.data.val.length < this.cfg.blockSize + 2) return NaN;
    const rng = new Rng(1234);
    let total = 0;
    for (let i = 0; i < batches; i++) {
      const { x, y } = sampleBatch(this.data.val, this.cfg.batchSize, this.cfg.blockSize, rng);
      total += this.model.loss(x, y).item();
    }
    return total / batches;
  }
}
