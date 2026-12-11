import { Tensor } from "../src/tensor/tensor";
import { mul, sum } from "../src/tensor/ops";
import { Rng } from "../src/tensor/rng";

export function randomTensor(shape: number[], rng: Rng, requiresGrad = true): Tensor {
  const size = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(size);
  for (let i = 0; i < size; i++) data[i] = rng.normal();
  return new Tensor(data, shape, requiresGrad);
}

/** Reduce a tensor to a scalar with a fixed random linear projection. */
export function scalarize(t: Tensor, rng: Rng): Tensor {
  return sum(mul(t, randomTensor(t.shape, rng, false)));
}

/**
 * Compare analytic gradients with central finite differences for a scalar-valued
 * function of several input tensors. Returns the largest relative error.
 */
export function gradientCheck(inputs: Tensor[], f: () => Tensor, eps = 2e-3): number {
  for (const t of inputs) t.zeroGrad();
  f().backward();
  let worst = 0;
  for (const t of inputs) {
    const analytic = t.grad ? Float64Array.from(t.grad) : new Float64Array(t.size);
    for (let i = 0; i < t.size; i++) {
      const orig = t.data[i]!;
      t.data[i] = orig + eps;
      const plus = f().item();
      t.data[i] = orig - eps;
      const minus = f().item();
      t.data[i] = orig;
      const numeric = (plus - minus) / (2 * eps);
      const a = analytic[i]!;
      const rel = Math.abs(a - numeric) / Math.max(1e-3, Math.abs(a) + Math.abs(numeric));
      worst = Math.max(worst, rel);
    }
  }
  return worst;
}
