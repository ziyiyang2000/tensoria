/**
 * Training worker: owns the model, runs optimisation steps in small slices so it
 * can still answer inspection / generation requests, and reports metrics.
 */
import { TransformerLM, exportCheckpoint, importCheckpoint } from "../nn/model";
import type { ForwardTrace } from "../nn/model";
import { Rng } from "../tensor/rng";
import { CharTokenizer } from "../lm/tokenizer";
import { Trainer, prepareDataset } from "../lm/trainer";
import type { Dataset } from "../lm/trainer";
import { filteredDistribution, nextTokenDistribution, softmaxRow } from "../lm/generate";
import { pca2 } from "../lm/pca";
import { PRESETS } from "../lm/protocol";
import type { MainToWorker, Metrics, WorkerToMain } from "../lm/protocol";

const post = (msg: WorkerToMain) => (self as unknown as Worker).postMessage(msg);

let model: TransformerLM | null = null;
let data: Dataset | null = null;
let tokenizer: CharTokenizer | null = null;
let trainer: Trainer | null = null;
let running = false;
let pendingSteps = 0;
let scheduled = false;
let smoothLoss: number | null = null;
let stepTimes: number[] = [];
let lastReport = 0;

function fail(e: unknown) {
  post({ type: "error", message: e instanceof Error ? e.message : String(e) });
}

function init(req: Extract<MainToWorker, { type: "init" }>) {
  const text = req.text.replace(/\r\n/g, "\n");
  if (text.length < 200) throw new Error("training text is too short (need at least 200 characters)");
  data = prepareDataset(text);
  tokenizer = data.tokenizer;
  if (tokenizer.vocabSize < 2) throw new Error("training text needs at least two distinct characters");
  const preset = PRESETS[req.preset];
  model = new TransformerLM({ ...preset, vocabSize: tokenizer.vocabSize }, req.seed);
  const totalSteps = 4000;
  trainer = new Trainer(
    model,
    data,
    {
      batchSize: req.batchSize,
      blockSize: preset.blockSize,
      lr: req.lr,
      totalSteps,
      warmup: 50,
      weightDecay: 0.05,
      gradClip: 1,
    },
    req.seed + 1,
  );
  running = false;
  pendingSteps = 0;
  smoothLoss = null;
  stepTimes = [];
  post({
    type: "ready",
    vocab: tokenizer.chars,
    params: model.numParams,
    config: model.config,
    trainChars: data.train.length,
    valChars: data.val.length,
    step: 0,
  });
}

function report(force = false) {
  if (!trainer || !model) return;
  const now = performance.now();
  if (!force && now - lastReport < 150) return;
  lastReport = now;
  const avg = stepTimes.length ? stepTimes.reduce((a, b) => a + b, 0) / stepTimes.length : 0;
  const tokens = trainer.cfg.batchSize * trainer.cfg.blockSize;
  const m: Metrics = {
    step: trainer.step,
    loss: smoothLoss ?? NaN,
    valLoss: trainer.step > 0 ? trainer.evaluate(3) : null,
    lr: trainer.opt.lr,
    gradNorm: lastGradNorm,
    msPerStep: avg,
    tokensPerSec: avg > 0 ? (tokens / avg) * 1000 : 0,
  };
  post({ type: "metrics", metrics: m });
}

let lastGradNorm = 0;

function doStep() {
  if (!trainer) return;
  const r = trainer.trainStep();
  lastGradNorm = r.gradNorm;
  smoothLoss = smoothLoss === null ? r.loss : 0.9 * smoothLoss + 0.1 * r.loss;
  stepTimes.push(r.ms);
  if (stepTimes.length > 20) stepTimes.shift();
  report();
}

function loop() {
  scheduled = false;
  if (!trainer) return;
  const sliceStart = performance.now();
  while ((running || pendingSteps > 0) && performance.now() - sliceStart < 40) {
    doStep();
    if (pendingSteps > 0) pendingSteps--;
  }
  if (running || pendingSteps > 0) schedule();
  else {
    report(true);
    post({ type: "state", running: false });
  }
}

function schedule() {
  if (scheduled) return;
  scheduled = true;
  setTimeout(loop, 0);
}

function inspect(req: Extract<MainToWorker, { type: "inspect" }>) {
  if (!model || !tokenizer) return;
  const { ids, skipped } = tokenizer.encode(req.context);
  let ctx = ids;
  const T = model.config.blockSize;
  if (ctx.length > T) ctx = ctx.slice(ctx.length - T);
  if (ctx.length === 0) ctx = [0];
  const trace: ForwardTrace = { attention: [], T: 0, logits: null };
  model.forward([ctx], trace);
  const L = trace.attention.length;
  const H = model.config.nHead;
  const layer = Math.min(Math.max(0, req.layer), L - 1);
  const head = Math.min(Math.max(0, req.head), H - 1);
  const logits = trace.logits!;
  const V = model.config.vocabSize;
  const last = logits.data.subarray((ctx.length - 1) * V, ctx.length * V);
  post({
    type: "inspect",
    data: {
      context: tokenizer.decode(ctx),
      ids: ctx,
      labels: ctx.map((id) => tokenizer!.label(id)),
      layer,
      head,
      layers: L,
      heads: H,
      attention: Array.from(trace.attention[layer]![head]!),
      probs: Array.from(softmaxRow(last)),
      skipped,
    },
  });
}

function generateText(req: Extract<MainToWorker, { type: "generate" }>) {
  if (!model || !tokenizer) return;
  const t0 = performance.now();
  const rng = new Rng(req.seed);
  const { ids, skipped } = tokenizer.encode(req.prompt);
  const fallback = ids.length === 0;
  const ctx = ids.length ? ids.slice() : [tokenizer.encode("\n").ids[0] ?? 0];
  const out: number[] = [];
  const n = Math.min(Math.max(1, req.count), 2000);
  for (let i = 0; i < n; i++) {
    const { probs } = nextTokenDistribution(model, ctx);
    const logits = Array.from(probs, (p) => Math.log(Math.max(p, 1e-30)));
    const dist = filteredDistribution(logits, { temperature: req.temperature, topK: req.topK, topP: req.topP });
    const id = rng.categorical(dist);
    ctx.push(id);
    out.push(id);
  }
  post({
    type: "generated",
    prompt: req.prompt,
    text: tokenizer.decode(out),
    ids: out,
    ms: performance.now() - t0,
    skipped,
    fallback,
  });
}

function sendTensor(name: string) {
  if (!model) return;
  const p = model.params.find((q) => q.name === name) ?? model.params[0]!;
  post({
    type: "tensor",
    name: p.name,
    shape: p.tensor.shape,
    data: Array.from(p.tensor.data),
    names: model.params.map((q) => q.name),
  });
}

function sendEmbeddings() {
  if (!model || !tokenizer) return;
  const wte = model.params.find((p) => p.name === "wte")!.tensor;
  const n = wte.rows;
  const { x, y } = pca2(wte.data, n, wte.cols);
  post({
    type: "embeddings",
    points: Array.from({ length: n }, (_, i) => ({ label: tokenizer!.label(i), x: x[i]!, y: y[i]! })),
  });
}

self.onmessage = (ev: MessageEvent<MainToWorker>) => {
  const msg = ev.data;
  try {
    switch (msg.type) {
      case "init":
        init(msg);
        break;
      case "run":
        running = true;
        post({ type: "state", running: true });
        schedule();
        break;
      case "pause":
        running = false;
        pendingSteps = 0;
        break;
      case "steps":
        pendingSteps += msg.count;
        schedule();
        break;
      case "inspect":
        inspect(msg);
        break;
      case "generate":
        generateText(msg);
        break;
      case "tensor":
        sendTensor(msg.name);
        break;
      case "embeddings":
        sendEmbeddings();
        break;
      case "export":
        if (model && tokenizer && trainer)
          post({ type: "exported", checkpoint: exportCheckpoint(model, tokenizer.chars, trainer.step) });
        break;
      case "import": {
        const restored = importCheckpoint(msg.checkpoint);
        model = restored.model;
        tokenizer = new CharTokenizer(restored.vocab);
        // Continue training on the current dataset only if the vocabulary matches.
        if (data && trainer) {
          const sameVocab = data.tokenizer.chars.join("\u0000") === restored.vocab.join("\u0000");
          if (!sameVocab) throw new Error("checkpoint vocabulary does not match the current training text");
          trainer = new Trainer(model, data, { ...trainer.cfg }, 7);
          trainer.step = restored.step;
        }
        smoothLoss = null;
        post({
          type: "ready",
          vocab: restored.vocab,
          params: model.numParams,
          config: model.config,
          trainChars: data?.train.length ?? 0,
          valChars: data?.val.length ?? 0,
          step: restored.step,
        });
        if (trainer && trainer.step > 0) {
          smoothLoss = trainer.evaluateTrain(3);
          report(true);
        }
        break;
      }
    }
  } catch (e) {
    fail(e);
  }
};
