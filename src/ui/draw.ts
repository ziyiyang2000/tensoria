/** Canvas helpers for charts, heatmaps and projections. */

export function fitCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height || Number(canvas.getAttribute("height")) || 200));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export interface LossPoint {
  step: number;
  train: number;
  val: number | null;
}

export function drawLossChart(canvas: HTMLCanvasElement, points: LossPoint[], baseline: number | null): void {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 40, r: 12, t: 12, b: 24 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  ctx.strokeStyle = "rgba(150,160,220,0.12)";
  ctx.fillStyle = "#7f88ad";
  ctx.font = "10px system-ui, sans-serif";
  const maxStep = Math.max(50, ...points.map((p) => p.step));
  let maxLoss = Math.max(1, baseline ?? 1, ...points.map((p) => Math.max(p.train, p.val ?? 0)));
  maxLoss = Math.ceil(maxLoss * 2) / 2;
  const X = (s: number) => pad.l + (s / maxStep) * iw;
  const Y = (l: number) => pad.t + ih - (l / maxLoss) * ih;
  for (let i = 0; i <= 4; i++) {
    const l = (maxLoss * i) / 4;
    const y = Y(l);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(l.toFixed(1), pad.l - 6, y + 3);
  }
  for (let i = 0; i <= 4; i++) {
    const s = (maxStep * i) / 4;
    ctx.textAlign = "center";
    ctx.fillText(String(Math.round(s)), X(s), h - 8);
  }
  if (baseline !== null) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(251,191,36,0.6)";
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(baseline));
    ctx.lineTo(w - pad.r, Y(baseline));
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "rgba(251,191,36,0.8)";
    ctx.textAlign = "left";
    ctx.fillText("ln|V|", pad.l + 4, Y(baseline) - 4);
  }
  const line = (key: "train" | "val", color: string) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (const p of points) {
      const v = p[key];
      if (v === null || !Number.isFinite(v)) continue;
      if (!started) {
        ctx.moveTo(X(p.step), Y(v));
        started = true;
      } else ctx.lineTo(X(p.step), Y(v));
    }
    ctx.stroke();
  };
  if (points.length) {
    // glow under the training curve
    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ih);
    grad.addColorStop(0, "rgba(167,139,250,0.25)");
    grad.addColorStop(1, "rgba(167,139,250,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(X(points[0]!.step), Y(0));
    for (const p of points) ctx.lineTo(X(p.step), Y(p.train));
    ctx.lineTo(X(points[points.length - 1]!.step), Y(0));
    ctx.closePath();
    ctx.fill();
  }
  line("train", "#a78bfa");
  line("val", "#22d3ee");
  // Mark isolated points (e.g. a freshly loaded pretrained checkpoint) so they stay visible.
  if (points.length <= 2) {
    for (const p of points) {
      ctx.fillStyle = "#a78bfa";
      ctx.beginPath();
      ctx.arc(X(p.step), Y(p.train), 4, 0, Math.PI * 2);
      ctx.fill();
      if (p.val !== null && Number.isFinite(p.val)) {
        ctx.fillStyle = "#22d3ee";
        ctx.beginPath();
        ctx.arc(X(p.step), Y(p.val), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

/** Diverging colour map: negative → cyan, zero → dark, positive → violet/pink. */
export function diverging(v: number): string {
  const a = Math.min(1, Math.abs(v));
  if (v >= 0) return `rgb(${Math.round(20 + 200 * a)}, ${Math.round(24 + 60 * a)}, ${Math.round(50 + 205 * a)})`;
  return `rgb(${Math.round(10 + 20 * a)}, ${Math.round(30 + 180 * a)}, ${Math.round(50 + 190 * a)})`;
}

/** Sequential colour map for attention weights in [0, 1]. */
export function sequential(v: number): string {
  const a = Math.max(0, Math.min(1, v));
  const stops: [number, number, number][] = [
    [8, 10, 28],
    [59, 40, 140],
    [139, 92, 246],
    [34, 211, 238],
    [236, 254, 255],
  ];
  const x = a * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const c0 = stops[i]!;
  const c1 = stops[i + 1]!;
  return `rgb(${Math.round(c0[0] + (c1[0] - c0[0]) * f)}, ${Math.round(c0[1] + (c1[1] - c0[1]) * f)}, ${Math.round(c0[2] + (c1[2] - c0[2]) * f)})`;
}

export interface HeatmapGeometry {
  left: number;
  top: number;
  cell: number;
  n: number;
}

export function drawAttention(
  canvas: HTMLCanvasElement,
  att: number[],
  labels: string[],
  hover: { i: number; j: number } | null,
): HeatmapGeometry {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const n = labels.length;
  const left = 34;
  const top = 34;
  const cell = Math.max(2, Math.min((w - left - 8) / n, (h - top - 8) / n));
  ctx.font = `${Math.min(12, Math.max(7, cell * 0.6))}px ui-monospace, Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = att[i * n + j] ?? 0;
      ctx.fillStyle = j > i ? "rgba(255,255,255,0.015)" : sequential(Math.pow(v, 0.7));
      ctx.fillRect(left + j * cell, top + i * cell, cell - 0.5, cell - 0.5);
    }
  }
  if (cell >= 9) {
    for (let k = 0; k < n; k++) {
      ctx.fillStyle = hover && hover.i === k ? "#fff" : "#9aa3cc";
      ctx.textAlign = "right";
      ctx.fillText(labels[k]!, left - 5, top + k * cell + cell / 2);
      ctx.fillStyle = hover && hover.j === k ? "#fff" : "#9aa3cc";
      ctx.save();
      ctx.translate(left + k * cell + cell / 2, top - 5);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "left";
      ctx.fillText(labels[k]!, 0, 0);
      ctx.restore();
    }
  }
  if (hover && hover.i < n && hover.j < n) {
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(left + hover.j * cell, top + hover.i * cell, cell, cell);
  }
  return { left, top, cell, n };
}

export function drawTensor(canvas: HTMLCanvasElement, data: number[], shape: number[]): void {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const rows = shape.length >= 2 ? shape[shape.length - 2]! : 1;
  const cols = shape[shape.length - 1]!;
  let max = 1e-9;
  for (const v of data) max = Math.max(max, Math.abs(v));
  const pad = 6;
  const cw = (w - 2 * pad) / cols;
  const ch = (h - 2 * pad) / rows;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      ctx.fillStyle = diverging(data[i * cols + j]! / max);
      ctx.fillRect(pad + j * cw, pad + i * ch, Math.max(cw - 0.3, cw), Math.max(ch - 0.3, ch));
    }
  }
}

export function drawEmbeddings(canvas: HTMLCanvasElement, points: { label: string; x: number; y: number }[]): void {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!points.length) return;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const pad = 22;
  const sx = (w - 2 * pad) / Math.max(1e-9, maxX - minX);
  const sy = (h - 2 * pad) / Math.max(1e-9, maxY - minY);
  const s = Math.min(sx, sy);
  const ox = (w - s * (maxX - minX)) / 2;
  const oy = (h - s * (maxY - minY)) / 2;
  ctx.strokeStyle = "rgba(150,160,220,0.1)";
  ctx.beginPath();
  ctx.moveTo(w / 2, 0);
  ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();
  ctx.font = "12px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  points.forEach((p, idx) => {
    const x = ox + (p.x - minX) * s;
    const y = h - (oy + (p.y - minY) * s);
    const hue = (idx * 47) % 360;
    ctx.fillStyle = `hsla(${hue}, 85%, 70%, 0.9)`;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#e6e9f7";
    ctx.fillText(p.label, x, y - 10);
  });
}
