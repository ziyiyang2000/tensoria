import { describe, expect, it } from "vitest";
import { Tensor } from "../src/tensor/tensor";
import {
  add,
  broadcastShapes,
  concatRows,
  crossEntropy,
  div,
  embedding,
  exp,
  gelu,
  layerNorm,
  log,
  matmul,
  mean,
  mul,
  reshape,
  sliceCols,
  softmax,
  sub,
  sum,
  tanh,
  transpose,
  addPositional,
} from "../src/tensor/ops";
import { Rng } from "../src/tensor/rng";
import { gradientCheck, randomTensor } from "./helpers";

describe("tensor basics", () => {
  it("validates shape against data length", () => {
    expect(() => new Tensor(new Float32Array(3), [2, 2])).toThrow();
  });

  it("multiplies matrices", () => {
    const a = Tensor.from([1, 2, 3, 4, 5, 6], [2, 3]);
    const b = Tensor.from([7, 8, 9, 10, 11, 12], [3, 2]);
    expect(matmul(a, b).toArray()).toEqual([58, 64, 139, 154]);
  });

  it("broadcasts shapes and values", () => {
    expect(broadcastShapes([2, 3], [3])).toEqual([2, 3]);
    expect(broadcastShapes([4, 1], [1, 5])).toEqual([4, 5]);
    expect(() => broadcastShapes([2, 3], [4])).toThrow();
    const a = Tensor.from([1, 2, 3, 4, 5, 6], [2, 3]);
    const bias = Tensor.from([10, 20, 30]);
    expect(add(a, bias).toArray()).toEqual([11, 22, 33, 14, 25, 36]);
    expect(mul(a, 2).toArray()).toEqual([2, 4, 6, 8, 10, 12]);
  });

  it("computes stable softmax rows that sum to one", () => {
    const x = Tensor.from([1000, 1001, 1002, -5, 0, 5], [2, 3]);
    const y = softmax(x);
    for (let r = 0; r < 2; r++) {
      const s = y.data[r * 3]! + y.data[r * 3 + 1]! + y.data[r * 3 + 2]!;
      expect(s).toBeCloseTo(1, 6);
    }
    expect(y.data[2]!).toBeGreaterThan(y.data[1]!);
  });

  it("cross-entropy of uniform logits equals log(V)", () => {
    const logits = Tensor.zeros([4, 7]);
    expect(crossEntropy(logits, [0, 1, 2, 3]).item()).toBeCloseTo(Math.log(7), 6);
  });

  it("accumulates gradients through shared nodes", () => {
    const x = Tensor.from([3], undefined, true);
    const y = mul(x, x); // dy/dx = 2x
    const z = add(y, x); // dz/dx = 2x + 1
    z.backward();
    expect(x.grad![0]).toBeCloseTo(7, 5);
  });

  it("supports higher-order graphs only through first-order gradients", () => {
    const x = Tensor.from([1, 2, 3], undefined, true);
    mean(x).backward();
    expect(Array.from(x.grad!)).toEqual([1 / 3, 1 / 3, 1 / 3].map((v) => Math.fround(v)));
  });
});

describe("gradient checks (finite differences)", () => {
  const rng = new Rng(99);
  const fixed = (t: Tensor) => {
    const r = new Rng(7);
    const w = randomTensor(t.shape, r, false);
    return () => sum(mul(t, w));
  };
  const check = (inputs: Tensor[], f: () => Tensor) => expect(gradientCheck(inputs, f)).toBeLessThan(2e-2);

  it("matmul", () => {
    const a = randomTensor([3, 4], rng);
    const b = randomTensor([4, 2], rng);
    check([a, b], () => fixed(matmul(a, b))());
  });

  it("batched matmul with broadcast", () => {
    const a = randomTensor([2, 3, 4], rng);
    const b = randomTensor([4, 5], rng);
    check([a, b], () => fixed(matmul(a, b))());
  });

  it("broadcasting arithmetic", () => {
    const a = randomTensor([3, 4], rng);
    const b = randomTensor([4], rng);
    check([a, b], () => sum(sub(div(mul(a, b), add(b, 3)), a)));
  });

  it("unary functions", () => {
    const a = randomTensor([6], rng);
    check([a], () => sum(add(add(tanh(a), gelu(a)), log(exp(a)))));
  });

  it("softmax", () => {
    const a = randomTensor([3, 5], rng);
    check([a], () => fixed(softmax(a))());
  });

  it("layer norm", () => {
    const a = randomTensor([4, 6], rng);
    const g = randomTensor([6], rng);
    const b = randomTensor([6], rng);
    check([a, g, b], () => fixed(layerNorm(a, g, b))());
  });

  it("embedding", () => {
    const table = randomTensor([5, 3], rng);
    check([table], () => fixed(embedding(table, [0, 2, 2, 4]))());
  });

  it("reshape, transpose, concat and slices", () => {
    const a = randomTensor([3, 4], rng);
    check([a], () => fixed(transpose(reshape(a, [2, 6])))());
    const b = randomTensor([2, 4], rng);
    check([a, b], () => fixed(concatRows([a, b, concatRows([sliceCols(a, 0, 4), sliceCols(b, 0, 4)])]))());
  });

  it("positional addition", () => {
    const x = randomTensor([2, 3, 4], rng);
    const p = randomTensor([5, 4], rng);
    check([x, p], () => fixed(addPositional(x, p))());
  });

  it("cross entropy", () => {
    const logits = randomTensor([4, 5], rng);
    check([logits], () => crossEntropy(logits, [1, 0, 4, 2]));
  });
});

describe("rng", () => {
  it("is deterministic for a given seed", () => {
    const a = new Rng(5);
    const b = new Rng(5);
    for (let i = 0; i < 20; i++) expect(a.next()).toBe(b.next());
  });
  it("produces roughly standard normal samples", () => {
    const r = new Rng(1);
    let s = 0;
    let s2 = 0;
    const n = 20000;
    for (let i = 0; i < n; i++) {
      const v = r.normal();
      s += v;
      s2 += v * v;
    }
    expect(Math.abs(s / n)).toBeLessThan(0.05);
    expect(Math.abs(s2 / n - 1)).toBeLessThan(0.05);
  });
});
