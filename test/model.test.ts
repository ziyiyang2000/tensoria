import { describe, expect, it } from "vitest";
import { TransformerLM, exportCheckpoint, importCheckpoint } from "../src/nn/model";
import { AdamW, clipGradNorm, lrSchedule } from "../src/nn/optim";
import { Rng } from "../src/tensor/rng";
import { CharTokenizer } from "../src/lm/tokenizer";
import { CORPORA, makeNamesCorpus } from "../src/lm/data";
import { Trainer, prepareDataset, sampleBatch } from "../src/lm/trainer";
import { filteredDistribution, generate, softmaxRow } from "../src/lm/generate";
import type { ForwardTrace } from "../src/nn/model";

const tiny = { vocabSize: 11, blockSize: 8, nLayer: 2, nHead: 2, nEmbd: 8 };

describe("transformer language model", () => {
  it("counts parameters consistently", () => {
    const m = new TransformerLM(tiny);
    const C = 8;
    const perBlock = 2 * C + 4 * C * C + 2 * C + C * 4 * C + 4 * C + 4 * C * C + C;
    const expected = 11 * C + 8 * C + 2 * perBlock + 2 * C + C * 11;
    expect(m.numParams).toBe(expected);
  });

  it("produces logits of shape [B·T, V]", () => {
    const m = new TransformerLM(tiny);
    const logits = m.forward([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(logits.shape).toEqual([6, 11]);
  });

  it("is causal: changing a future token does not change earlier logits", () => {
    const m = new TransformerLM(tiny, 3);
    const a = m.forward([[1, 2, 3, 4, 5]]).data.slice();
    const b = m.forward([[1, 2, 3, 9, 8]]).data.slice();
    for (let t = 0; t < 3; t++) for (let v = 0; v < 11; v++) expect(a[t * 11 + v]).toBeCloseTo(b[t * 11 + v]!, 6);
    let changed = false;
    for (let v = 0; v < 11; v++) if (Math.abs(a[4 * 11 + v]! - b[4 * 11 + v]!) > 1e-6) changed = true;
    expect(changed).toBe(true);
  });

  it("attention rows are causal probability distributions", () => {
    const m = new TransformerLM(tiny, 4);
    const trace: ForwardTrace = { attention: [], T: 0, logits: null };
    m.forward([[1, 2, 3, 4, 5, 6]], trace);
    expect(trace.attention.length).toBe(2);
    for (const layer of trace.attention) {
      expect(layer.length).toBe(2);
      for (const att of layer) {
        for (let i = 0; i < 6; i++) {
          let s = 0;
          for (let j = 0; j < 6; j++) {
            if (j > i) expect(att[i * 6 + j]).toBe(0);
            s += att[i * 6 + j]!;
          }
          expect(s).toBeCloseTo(1, 5);
        }
      }
    }
  });

  it("matches directional finite-difference derivatives for every parameter", () => {
    const m = new TransformerLM({ vocabSize: 7, blockSize: 6, nLayer: 2, nHead: 2, nEmbd: 6 }, 5);
    const x = [
      [1, 2, 3, 4, 5],
      [2, 3, 1, 0, 6],
    ];
    const y = [
      [2, 3, 4, 5, 6],
      [3, 1, 0, 6, 2],
    ];
    m.zeroGrad();
    m.loss(x, y).backward();
    const rng = new Rng(3);
    const eps = 1e-3;
    for (const p of m.params) {
      // Project the gradient onto a random direction and compare with the directional derivative.
      const dir = Array.from({ length: p.tensor.size }, () => rng.normal());
      let analytic = 0;
      for (let i = 0; i < dir.length; i++) analytic += dir[i]! * p.tensor.grad![i]!;
      const orig = p.tensor.data.slice();
      for (let i = 0; i < dir.length; i++) p.tensor.data[i] = orig[i]! + eps * dir[i]!;
      const plus = m.loss(x, y).item();
      for (let i = 0; i < dir.length; i++) p.tensor.data[i] = orig[i]! - eps * dir[i]!;
      const minus = m.loss(x, y).item();
      p.tensor.data.set(orig);
      const numeric = (plus - minus) / (2 * eps);
      const scale = Math.max(Math.abs(analytic), Math.abs(numeric));
      if (scale < 1e-3) {
        // Derivative too small to resolve in float32; require both to be tiny.
        expect(Math.abs(analytic - numeric), p.name).toBeLessThan(1e-3);
      } else {
        expect(Math.abs(analytic - numeric) / scale, p.name).toBeLessThan(0.05);
      }
    }
  });

  it("starts near the uniform loss ln(V)", () => {
    const m = new TransformerLM(tiny);
    const loss = m.loss([[1, 2, 3, 4]], [[2, 3, 4, 5]]).item();
    expect(Math.abs(loss - Math.log(11))).toBeLessThan(0.1);
  });

  it("overfits a single repeated sequence", () => {
    const m = new TransformerLM(tiny, 8);
    const opt = new AdamW(m.params, { lr: 0.02 });
    const x = [[1, 2, 3, 1, 2, 3]];
    const y = [[2, 3, 1, 2, 3, 1]];
    let loss = Infinity;
    for (let i = 0; i < 150; i++) {
      m.zeroGrad();
      const l = m.loss(x, y);
      l.backward();
      opt.step();
      loss = l.item();
    }
    expect(loss).toBeLessThan(0.05);
  });

  it("round-trips checkpoints and rejects malformed ones", () => {
    const m = new TransformerLM(tiny, 2);
    const ck = exportCheckpoint(m, Array.from("abcdefghijk"), 12);
    const restored = importCheckpoint(JSON.parse(JSON.stringify(ck)));
    expect(restored.step).toBe(12);
    const ids = [[1, 2, 3]];
    const a = restored.model.forward(ids).data;
    const b = m.forward(ids).data;
    for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i]!, 5);
    expect(() => importCheckpoint({ format: "other" })).toThrow();
    const broken = JSON.parse(JSON.stringify(ck));
    broken.params["lm_head"] = [1, 2];
    expect(() => importCheckpoint(broken)).toThrow(/lm_head/);
  });
});

describe("optimiser", () => {
  it("clips gradients to the requested norm", () => {
    const m = new TransformerLM(tiny);
    m.loss([[1, 2, 3]], [[2, 3, 4]]).backward();
    for (const p of m.params) if (p.tensor.grad) for (let i = 0; i < p.tensor.size; i++) p.tensor.grad[i]! *= 100;
    clipGradNorm(m.params, 1);
    let sq = 0;
    for (const p of m.params) if (p.tensor.grad) for (const g of p.tensor.grad) sq += g * g;
    expect(Math.sqrt(sq)).toBeCloseTo(1, 4);
  });

  it("warms up and decays the learning rate", () => {
    expect(lrSchedule(0, 1000, 1e-3, 100)).toBeCloseTo(1e-5, 8);
    expect(lrSchedule(99, 1000, 1e-3, 100)).toBeCloseTo(1e-3, 8);
    expect(lrSchedule(1000, 1000, 1e-3, 100)).toBeCloseTo(1e-4, 8);
  });
});

describe("tokenizer and data", () => {
  it("round-trips text and skips unknown characters", () => {
    const tok = CharTokenizer.fromText("hello world\n");
    const { ids } = tok.encode("hello");
    expect(tok.decode(ids)).toBe("hello");
    expect(tok.encode("héllo").skipped).toBe(1);
    expect(tok.label(tok.encode("\n").ids[0]!)).toBe("↵");
  });

  it("builds deterministic corpora", () => {
    expect(makeNamesCorpus()).toBe(makeNamesCorpus());
    expect(CORPORA.map((c) => c.id)).toEqual(["names", "stories", "code"]);
  });

  it("samples shifted input/target windows", () => {
    const data = Int32Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    const { x, y } = sampleBatch(data, 3, 4, new Rng(1));
    for (let b = 0; b < 3; b++) for (let t = 0; t < 4; t++) expect(y[b]![t]).toBe(x[b]![t]! + 1);
  });
});

describe("sampling", () => {
  it("softmax respects temperature", () => {
    const cold = softmaxRow([1, 2, 3], 0.1);
    const hot = softmaxRow([1, 2, 3], 10);
    expect(cold[2]!).toBeGreaterThan(hot[2]!);
  });

  it("top-k keeps only the k most likely tokens", () => {
    const d = filteredDistribution([0.1, 3, 0.5, 2], { temperature: 1, topK: 2, topP: 1 });
    expect(d[0]).toBe(0);
    expect(d[2]).toBe(0);
    expect(d[1]! + d[3]!).toBeCloseTo(1, 6);
  });

  it("top-p keeps the smallest nucleus", () => {
    const d = filteredDistribution([5, 1, 0, 0], { temperature: 1, topK: 0, topP: 0.9 });
    expect(d[0]).toBeCloseTo(1, 6);
  });

  it("generates the requested number of valid tokens", () => {
    const m = new TransformerLM(tiny);
    const out = Array.from(generate(m, [1], 10, { temperature: 1, topK: 0, topP: 1 }, new Rng(2)));
    expect(out.length).toBe(10);
    for (const g of out) {
      expect(g.id).toBeGreaterThanOrEqual(0);
      expect(g.id).toBeLessThan(11);
    }
  });
});

describe("training", () => {
  it("reduces validation loss on the names corpus", () => {
    const ds = prepareDataset(CORPORA[0]!.text);
    const m = new TransformerLM({ vocabSize: ds.tokenizer.vocabSize, blockSize: 16, nLayer: 1, nHead: 2, nEmbd: 16 });
    const tr = new Trainer(m, ds, {
      batchSize: 8,
      blockSize: 16,
      lr: 5e-3,
      totalSteps: 120,
      warmup: 10,
      weightDecay: 0.01,
      gradClip: 1,
    });
    const before = tr.evaluate(2);
    for (let i = 0; i < 120; i++) tr.trainStep();
    const after = tr.evaluate(2);
    expect(after).toBeLessThan(before - 1);
  }, 120000);
});
