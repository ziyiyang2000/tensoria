/**
 * A small reverse-mode automatic differentiation engine over dense float32 tensors.
 *
 * Every operation records its inputs and a local backward function on the output
 * tensor. `backward()` walks the recorded graph in reverse topological order and
 * accumulates gradients with the chain rule, exactly as modern deep-learning
 * frameworks do. Tensors are stored row-major in flat `Float32Array`s.
 */

export type GradFn = () => void;

export class Tensor {
  readonly data: Float32Array;
  readonly shape: number[];
  readonly size: number;
  grad: Float32Array | null = null;
  requiresGrad: boolean;
  /** Human-readable name of the operation that produced this tensor (for debugging / visualisation). */
  readonly op: string;
  /** @internal inputs of the operation that produced this tensor */
  readonly parents: Tensor[];
  /** @internal */
  backwardFn: GradFn | null = null;
  /** Optional label, e.g. a parameter name. */
  name?: string;

  constructor(data: Float32Array, shape: number[], requiresGrad = false, op = "leaf", parents: Tensor[] = []) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (data.length !== size) {
      throw new Error(`data length ${data.length} does not match shape [${shape.join(", ")}]`);
    }
    this.data = data;
    this.shape = shape.slice();
    this.size = size;
    this.requiresGrad = requiresGrad;
    this.op = op;
    this.parents = parents;
  }

  get ndim(): number {
    return this.shape.length;
  }

  get rows(): number {
    return this.shape[this.shape.length - 2] ?? 1;
  }

  get cols(): number {
    return this.shape[this.shape.length - 1] ?? 1;
  }

  static zeros(shape: number[], requiresGrad = false): Tensor {
    return new Tensor(new Float32Array(shape.reduce((a, b) => a * b, 1)), shape, requiresGrad);
  }

  static from(values: ArrayLike<number>, shape?: number[], requiresGrad = false): Tensor {
    const data = Float32Array.from(values);
    return new Tensor(data, shape ?? [data.length], requiresGrad);
  }

  /** Fill the gradient buffer with zeros if needed and return it. */
  ensureGrad(): Float32Array {
    if (this.grad === null) this.grad = new Float32Array(this.size);
    return this.grad;
  }

  zeroGrad(): void {
    if (this.grad) this.grad.fill(0);
  }

  /** Copy of the values as a plain array (handy for tests and serialisation). */
  toArray(): number[] {
    return Array.from(this.data);
  }

  item(): number {
    if (this.size !== 1) throw new Error(`item() expects a scalar tensor, got shape [${this.shape.join(", ")}]`);
    return this.data[0]!;
  }

  /**
   * Back-propagate from this tensor (usually a scalar loss). Gradients of all
   * tensors with `requiresGrad` that contributed to it are accumulated.
   */
  backward(seed?: ArrayLike<number>): void {
    const topo: Tensor[] = [];
    const visited = new Set<Tensor>();
    const visit = (t: Tensor) => {
      if (visited.has(t)) return;
      visited.add(t);
      for (const p of t.parents) visit(p);
      topo.push(t);
    };
    visit(this);

    const g = this.ensureGrad();
    if (seed) {
      for (let i = 0; i < this.size; i++) g[i] = g[i]! + seed[i]!;
    } else {
      if (this.size !== 1) throw new Error("backward() without a seed requires a scalar tensor");
      g[0] = g[0]! + 1;
    }

    for (let i = topo.length - 1; i >= 0; i--) {
      const t = topo[i]!;
      if (t.backwardFn) t.backwardFn();
    }
  }

  /** Number of tensors in the graph that produced this tensor (including itself). */
  graphSize(): number {
    const visited = new Set<Tensor>();
    const visit = (t: Tensor) => {
      if (visited.has(t)) return;
      visited.add(t);
      for (const p of t.parents) visit(p);
    };
    visit(this);
    return visited.size;
  }
}

/** Build an output tensor that depends on `parents` if any of them needs gradients. */
export function makeOutput(data: Float32Array, shape: number[], parents: Tensor[], op: string): Tensor {
  const needs = parents.some((p) => p.requiresGrad);
  return new Tensor(data, shape, needs, op, needs ? parents : []);
}

export function assertShape(cond: boolean, message: string): asserts cond {
  if (!cond) throw new Error(message);
}
