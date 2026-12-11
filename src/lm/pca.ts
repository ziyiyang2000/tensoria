/** Principal component analysis by power iteration with deflation (for 2-D embedding maps). */
export function pca2(rows: Float32Array, n: number, d: number): { x: number[]; y: number[] } {
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] = mean[j]! + rows[i * d + j]!;
  for (let j = 0; j < d; j++) mean[j] = mean[j]! / Math.max(1, n);
  const X = new Float64Array(n * d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) X[i * d + j] = rows[i * d + j]! - mean[j]!;
  // Covariance
  const cov = new Float64Array(d * d);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < d; a++) {
      const xa = X[i * d + a]!;
      for (let b = a; b < d; b++) cov[a * d + b] = cov[a * d + b]! + xa * X[i * d + b]!;
    }
  }
  for (let a = 0; a < d; a++) for (let b = 0; b < a; b++) cov[a * d + b] = cov[b * d + a]!;

  const components: Float64Array[] = [];
  for (let c = 0; c < 2; c++) {
    let v = new Float64Array(d);
    for (let j = 0; j < d; j++) v[j] = Math.sin(j * 12.9898 + c * 78.233 + 1);
    for (let it = 0; it < 200; it++) {
      const w = new Float64Array(d);
      for (let a = 0; a < d; a++) {
        let s = 0;
        for (let b = 0; b < d; b++) s += cov[a * d + b]! * v[b]!;
        w[a] = s;
      }
      let norm = Math.sqrt(w.reduce((s, x) => s + x * x, 0));
      if (norm < 1e-12) norm = 1;
      v = w.map((x) => x / norm);
    }
    components.push(v);
    // Deflate
    let lambda = 0;
    const cv = new Float64Array(d);
    for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) cv[a] = cv[a]! + cov[a * d + b]! * v[b]!;
    for (let a = 0; a < d; a++) lambda += v[a]! * cv[a]!;
    for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) cov[a * d + b] = cov[a * d + b]! - lambda * v[a]! * v[b]!;
  }
  const project = (v: Float64Array) => {
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += X[i * d + j]! * v[j]!;
      out.push(s);
    }
    return out;
  };
  return { x: project(components[0]!), y: project(components[1]!) };
}
