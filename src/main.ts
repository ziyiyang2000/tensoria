import "./style.css";
import { CORPORA } from "./lm/data";
import type { Inspection, MainToWorker, Metrics, Preset, WorkerToMain } from "./lm/protocol";
import { applyLang, t } from "./ui/i18n";
import type { Lang } from "./ui/i18n";
import { drawAttention, drawEmbeddings, drawLossChart, drawTensor } from "./ui/draw";
import type { HeatmapGeometry, LossPoint } from "./ui/draw";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const worker = new Worker(new URL("./worker/trainer.worker.ts", import.meta.url), { type: "module" });
const send = (msg: MainToWorker) => worker.postMessage(msg);

const DEFAULT_CONTEXT: Record<string, string> = {
  names: "\nMar",
  stories: "Elena walked to the ",
  code: "def clamp_3(value, ",
  custom: "",
};

const state = {
  lang: "en" as Lang,
  corpus: "stories",
  preset: "small" as Preset,
  running: false,
  ready: false,
  vocab: [] as string[],
  params: 0,
  config: null as null | { blockSize: number; nLayer: number; nHead: number; nEmbd: number; vocabSize: number },
  history: [] as LossPoint[],
  last: null as Metrics | null,
  inspection: null as Inspection | null,
  hover: null as { i: number; j: number } | null,
  geom: null as HeatmapGeometry | null,
  tensor: null as null | { name: string; shape: number[]; data: number[] },
  embeddings: [] as { label: string; x: number; y: number }[],
  layer: 0,
  head: 0,
  genSeed: 1,
  generatedNote: null as null | { skipped: number; fallback: boolean },
  autoPretrained: true,
  expectImport: false,
  pretrainedLoaded: null as string | null,
};

async function loadPretrained(): Promise<void> {
  if (!state.autoPretrained || state.corpus === "custom") return;
  const name = `${state.corpus}-${state.preset}`;
  try {
    const res = await fetch(`./pretrained/${name}.json`);
    if (!res.ok) return;
    const checkpoint = await res.json();
    state.expectImport = true;
    send({ type: "import", checkpoint });
    state.pretrainedLoaded = name;
    $("ckpt-msg").textContent = t(
      state.lang,
      "pretrainedLoaded",
      "Pretrained demo weights loaded. Press Train to continue training.",
    );
  } catch {
    /* no pretrained weights for this combination */
  }
}

// ---------------------------------------------------------------- corpora
const corpusText = $<HTMLTextAreaElement>("corpus-text");

function renderCorpusChips() {
  const box = $("corpora");
  box.innerHTML = "";
  for (const c of CORPORA) {
    const b = document.createElement("button");
    b.className = "chip" + (state.corpus === c.id ? " active" : "");
    b.textContent = state.lang === "zh" ? c.nameZh : c.name;
    b.onclick = () => {
      state.corpus = c.id;
      corpusText.value = c.text;
      $("context").setAttribute("value", "");
      $<HTMLInputElement>("context").value = DEFAULT_CONTEXT[c.id] ?? "";
      $<HTMLInputElement>("prompt").value = DEFAULT_CONTEXT[c.id] ?? "";
      renderCorpusChips();
      updateCorpusStats();
      rebuild();
    };
    box.appendChild(b);
  }
  const custom = document.createElement("button");
  custom.className = "chip" + (state.corpus === "custom" ? " active" : "");
  custom.textContent = t(state.lang, "custom", "Custom text");
  custom.onclick = () => {
    state.corpus = "custom";
    renderCorpusChips();
    corpusText.focus();
  };
  box.appendChild(custom);
}

function updateCorpusStats() {
  const text = corpusText.value;
  const vocab = new Set(Array.from(text)).size;
  $("corpus-stats").textContent =
    state.lang === "zh"
      ? `${text.length.toLocaleString()} 个字符 · 词表 ${vocab}`
      : `${text.length.toLocaleString()} characters · vocabulary ${vocab}`;
}

corpusText.addEventListener("input", () => {
  state.corpus = "custom";
  renderCorpusChips();
  updateCorpusStats();
});

// ---------------------------------------------------------------- presets
const PRESET_INFO: Record<Preset, { en: string; zh: string }> = {
  tiny: { en: "Tiny · 1×32", zh: "微型 · 1×32" },
  small: { en: "Small · 2×32", zh: "小型 · 2×32" },
  medium: { en: "Medium · 3×48", zh: "中型 · 3×48" },
};

function renderPresets() {
  const box = $("presets");
  box.innerHTML = "";
  (Object.keys(PRESET_INFO) as Preset[]).forEach((p) => {
    const b = document.createElement("button");
    b.className = "chip" + (state.preset === p ? " active" : "");
    b.textContent = PRESET_INFO[p][state.lang];
    b.onclick = () => {
      state.preset = p;
      renderPresets();
      rebuild();
    };
    box.appendChild(b);
  });
}

function rebuild() {
  state.running = false;
  state.ready = false;
  state.history = [];
  state.last = null;
  state.pretrainedLoaded = null;
  $("ckpt-msg").textContent = "";
  $("output").textContent = "";
  send({ type: "pause" });
  send({
    type: "init",
    text: corpusText.value,
    preset: state.preset,
    seed: Number($<HTMLInputElement>("seed").value) || 0,
    lr: Number($<HTMLInputElement>("lr").value) || 0.003,
    batchSize: Math.max(1, Number($<HTMLInputElement>("batch").value) || 12),
  });
}

// ---------------------------------------------------------------- rendering
function fmt(n: number | null | undefined, digits = 3): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

function renderStats() {
  const m = state.last;
  const L = state.lang;
  const items: [string, string][] = [
    [t(L, "step", "Step"), m ? String(m.step) : "0"],
    [t(L, "trainLoss", "Train loss"), fmt(m?.loss)],
    [t(L, "valLoss", "Val loss"), fmt(m?.valLoss)],
    [t(L, "params", "Parameters"), state.params ? state.params.toLocaleString() : "—"],
    [t(L, "speed", "ms / step"), m && m.msPerStep > 0 ? fmt(m.msPerStep, 1) : "—"],
    [t(L, "toksec", "chars / sec"), m && m.tokensPerSec > 0 ? Math.round(m.tokensPerSec).toLocaleString() : "—"],
    [t(L, "lr", "Learning rate"), m ? m.lr.toExponential(2) : "—"],
    ["‖∇‖", m && m.msPerStep > 0 ? fmt(m.gradNorm, 2) : "—"],
  ];
  $("stats").innerHTML = items
    .map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");
}

function renderArch() {
  const c = state.config;
  const L = state.lang;
  if (!c) return;
  const rows: [string, string][] = [
    [t(L, "layers", "Layers"), String(c.nLayer)],
    [t(L, "heads", "Attention heads"), String(c.nHead)],
    [t(L, "embd", "Embedding dim"), String(c.nEmbd)],
    [t(L, "context", "Context length"), String(c.blockSize)],
    [t(L, "vocab", "Vocabulary"), String(c.vocabSize)],
    [t(L, "params", "Parameters"), state.params.toLocaleString()],
  ];
  $("arch-info").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

function renderSelectors() {
  const c = state.config;
  if (!c) return;
  const layer = $<HTMLSelectElement>("layer");
  const head = $<HTMLSelectElement>("head");
  layer.innerHTML = Array.from({ length: c.nLayer }, (_, i) => `<option value="${i}">${i + 1}</option>`).join("");
  head.innerHTML = Array.from({ length: c.nHead }, (_, i) => `<option value="${i}">${i + 1}</option>`).join("");
  state.layer = Math.min(state.layer, c.nLayer - 1);
  state.head = Math.min(state.head, c.nHead - 1);
  layer.value = String(state.layer);
  head.value = String(state.head);
}

function requestInspect() {
  if (!state.ready) return;
  send({ type: "inspect", context: $<HTMLInputElement>("context").value, layer: state.layer, head: state.head });
}

function skippedNote(skipped: number, fallback: boolean, inspect: boolean): string {
  const parts: string[] = [];
  if (skipped > 0) {
    parts.push(
      t(state.lang, "skippedChars", "Skipped {n} character(s) that are not in this model's vocabulary.").replace(
        "{n}",
        String(skipped),
      ),
    );
  }
  if (fallback && skipped > 0) {
    parts.push(
      inspect
        ? t(
            state.lang,
            "skippedInspectFallback",
            "None of this context is in the model's vocabulary, so the attention view uses the first vocabulary token.",
          )
        : t(
            state.lang,
            "skippedFallback",
            "The prompt has no characters in this model's vocabulary, so generation starts from a fallback token.",
          ),
    );
  }
  return parts.join(" ");
}

function showNote(id: string, text: string) {
  const el = $(id);
  el.textContent = text;
  el.hidden = text.length === 0;
}

function renderInspection() {
  const ins = state.inspection;
  const canvas = $<HTMLCanvasElement>("attn");
  if (!ins) return;
  state.geom = drawAttention(canvas, ins.attention, ins.labels, state.hover);
  const V = ins.probs.length;
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => ins.probs[b]! - ins.probs[a]!);
  const top = order.slice(0, 10);
  const label = (id: number) => {
    const c = state.vocab[id] ?? "?";
    return c === "\n" ? "↵" : c === " " ? "␣" : c.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  };
  let h = 0;
  for (const p of ins.probs) if (p > 0) h -= p * Math.log2(p);
  $("prob-bars").innerHTML =
    top
      .map(
        (id) =>
          `<div class="bar-row"><span>${label(id)}</span><div class="track"><div class="fill" style="width:${(ins.probs[id]! * 100).toFixed(1)}%"></div></div><span class="p">${(ins.probs[id]! * 100).toFixed(1)}%</span></div>`,
      )
      .join("") + `<div class="hint">${t(state.lang, "entropy", "Entropy")}: ${h.toFixed(2)} bits</div>`;
  const encoded = Array.from($<HTMLInputElement>("context").value);
  const fallback = ins.skipped > 0 && ins.ids.length === 1 && encoded.length > 0 && ins.skipped === encoded.length;
  showNote("context-note", skippedNote(ins.skipped, fallback, true));
}

function renderTensor() {
  const tv = state.tensor;
  if (!tv) return;
  drawTensor($<HTMLCanvasElement>("tensor-view"), tv.data, tv.shape);
  let mn = Infinity;
  let mx = -Infinity;
  let mean = 0;
  for (const v of tv.data) {
    mn = Math.min(mn, v);
    mx = Math.max(mx, v);
    mean += v;
  }
  mean /= tv.data.length;
  let sd = 0;
  for (const v of tv.data) sd += (v - mean) ** 2;
  sd = Math.sqrt(sd / tv.data.length);
  $("tensor-info").textContent =
    `${tv.name} · shape [${tv.shape.join(" × ")}] · min ${mn.toFixed(3)} · max ${mx.toFixed(3)} · std ${sd.toFixed(3)}`;
}

function renderAll() {
  const baseline = state.vocab.length > 1 ? Math.log(state.vocab.length) : null;
  drawLossChart($<HTMLCanvasElement>("loss-chart"), state.history, baseline);
  renderStats();
  renderInspection();
  renderTensor();
  drawEmbeddings($<HTMLCanvasElement>("embed-view"), state.embeddings);
}

function setRunning(r: boolean) {
  state.running = r;
  const btn = $("run");
  btn.textContent = r ? t(state.lang, "pause", "❚❚ Pause") : t(state.lang, "train", "▶ Train");
  btn.classList.toggle("running", r);
  const st = $("status");
  st.textContent = r
    ? t(state.lang, "training", "training")
    : state.history.length
      ? t(state.lang, "paused", "paused")
      : t(state.lang, "idle", "idle");
  st.classList.toggle("running", r);
}

// ---------------------------------------------------------------- worker messages
let lastViz = 0;
worker.onmessage = (ev: MessageEvent<WorkerToMain>) => {
  const msg = ev.data;
  switch (msg.type) {
    case "ready": {
      state.ready = true;
      const wasImport = state.expectImport;
      state.expectImport = false;
      if (wasImport) {
        // A loaded checkpoint is a different point in training; drop the old curve.
        state.history = [];
        state.last = null;
      } else {
        void loadPretrained().then(() => requestInspect());
      }
      state.vocab = msg.vocab;
      state.params = msg.params;
      state.config = msg.config;
      renderSelectors();
      renderArch();
      requestInspect();
      send({ type: "tensor", name: "wte" });
      send({ type: "embeddings" });
      renderAll();
      break;
    }
    case "metrics": {
      state.last = msg.metrics;
      const h = state.history;
      if (!h.length || h[h.length - 1]!.step !== msg.metrics.step) {
        h.push({ step: msg.metrics.step, train: msg.metrics.loss, val: msg.metrics.valLoss });
        if (h.length > 3000) h.splice(0, h.length - 3000);
      }
      renderStats();
      drawLossChart(
        $<HTMLCanvasElement>("loss-chart"),
        h,
        state.vocab.length > 1 ? Math.log(state.vocab.length) : null,
      );
      const now = performance.now();
      if (now - lastViz > 700) {
        lastViz = now;
        requestInspect();
        send({ type: "tensor", name: $<HTMLSelectElement>("tensor-select").value || "wte" });
        send({ type: "embeddings" });
      }
      break;
    }
    case "state":
      setRunning(msg.running);
      if (!msg.running) {
        requestInspect();
        send({ type: "tensor", name: $<HTMLSelectElement>("tensor-select").value || "wte" });
        send({ type: "embeddings" });
      }
      break;
    case "inspect":
      state.inspection = msg.data;
      renderInspection();
      break;
    case "generated": {
      const out = $("output");
      out.innerHTML = "";
      const p = document.createElement("span");
      p.className = "prompt";
      p.textContent = msg.prompt;
      out.appendChild(p);
      out.appendChild(document.createTextNode(msg.text));
      state.generatedNote = { skipped: msg.skipped, fallback: msg.fallback };
      showNote("gen-note", skippedNote(msg.skipped, msg.fallback, false));
      break;
    }
    case "tensor": {
      state.tensor = { name: msg.name, shape: msg.shape, data: msg.data };
      const sel = $<HTMLSelectElement>("tensor-select");
      if (sel.options.length !== msg.names.length) {
        sel.innerHTML = msg.names.map((n) => `<option value="${n}">${n}</option>`).join("");
      }
      sel.value = msg.name;
      renderTensor();
      break;
    }
    case "embeddings":
      state.embeddings = msg.points;
      drawEmbeddings($<HTMLCanvasElement>("embed-view"), state.embeddings);
      break;
    case "exported": {
      const blob = new Blob([JSON.stringify(msg.checkpoint)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `tensoria-step-${msg.checkpoint.step}.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      $("ckpt-msg").textContent = t(state.lang, "exported", "Checkpoint exported.");
      break;
    }
    case "error":
      $("ckpt-msg").textContent = msg.message;
      $("status").textContent = msg.message;
      break;
  }
};

// ---------------------------------------------------------------- controls
$("run").onclick = () => {
  if (!state.ready) return;
  send({ type: state.running ? "pause" : "run" });
};
$("step10").onclick = () => send({ type: "steps", count: 10 });
$("rebuild").onclick = () => {
  state.autoPretrained = false;
  rebuild();
};

$<HTMLSelectElement>("layer").onchange = (e) => {
  state.layer = Number((e.target as HTMLSelectElement).value);
  requestInspect();
};
$<HTMLSelectElement>("head").onchange = (e) => {
  state.head = Number((e.target as HTMLSelectElement).value);
  requestInspect();
};
$<HTMLInputElement>("context").oninput = () => requestInspect();
$<HTMLSelectElement>("tensor-select").onchange = (e) =>
  send({ type: "tensor", name: (e.target as HTMLSelectElement).value });

const attn = $<HTMLCanvasElement>("attn");
attn.addEventListener("mousemove", (e) => {
  const g = state.geom;
  const ins = state.inspection;
  if (!g || !ins) return;
  const r = attn.getBoundingClientRect();
  const x = e.clientX - r.left;
  const y = e.clientY - r.top;
  const j = Math.floor((x - g.left) / g.cell);
  const i = Math.floor((y - g.top) / g.cell);
  if (i >= 0 && j >= 0 && i < g.n && j < g.n) {
    state.hover = { i, j };
    const v = ins.attention[i * g.n + j] ?? 0;
    $("attn-tip").textContent = `${ins.labels[i]} → ${ins.labels[j]} : ${(v * 100).toFixed(1)}%`;
  } else {
    state.hover = null;
    $("attn-tip").textContent = "";
  }
  renderInspection();
});
attn.addEventListener("mouseleave", () => {
  state.hover = null;
  renderInspection();
});

const bindOut = (id: string, out: string, f: (v: number) => string) => {
  const el = $<HTMLInputElement>(id);
  const o = $(out);
  const upd = () => (o.textContent = f(Number(el.value)));
  el.addEventListener("input", upd);
  upd();
};
bindOut("temp", "temp-val", (v) => v.toFixed(2));
bindOut("topk", "topk-val", (v) => (v === 0 ? t(state.lang, "off", "off") : String(v)));
bindOut("topp", "topp-val", (v) => v.toFixed(2));
bindOut("gen-len", "gen-len-val", (v) => String(v));

$("generate").onclick = () => {
  state.genSeed = (state.genSeed * 1664525 + 1013904223) >>> 0;
  send({
    type: "generate",
    prompt: $<HTMLInputElement>("prompt").value,
    count: Number($<HTMLInputElement>("gen-len").value),
    temperature: Number($<HTMLInputElement>("temp").value),
    topK: Number($<HTMLInputElement>("topk").value),
    topP: Number($<HTMLInputElement>("topp").value),
    seed: state.genSeed,
  });
};

$("export").onclick = () => send({ type: "export" });
$<HTMLInputElement>("import").onchange = async (e) => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (!file) return;
  try {
    const json = JSON.parse(await file.text());
    send({ type: "pause" });
    state.expectImport = true;
    send({ type: "import", checkpoint: json });
    $("ckpt-msg").textContent = t(state.lang, "imported", "Checkpoint imported.");
  } catch (err) {
    $("ckpt-msg").textContent = err instanceof Error ? err.message : String(err);
  }
};

function setLang(lang: Lang) {
  state.lang = lang;
  applyLang(lang);
  $("lang").textContent = lang === "zh" ? "EN" : "中文";
  renderCorpusChips();
  renderPresets();
  updateCorpusStats();
  renderStats();
  renderArch();
  setRunning(state.running);
  renderInspection();
  if (state.generatedNote) {
    showNote("gen-note", skippedNote(state.generatedNote.skipped, state.generatedNote.fallback, false));
  }
  $<HTMLInputElement>("topk").dispatchEvent(new Event("input"));
}
$("lang").onclick = () => setLang(state.lang === "en" ? "zh" : "en");

window.addEventListener("resize", () => renderAll());

document.addEventListener("keydown", (e) => {
  const tag = (e.target as HTMLElement).tagName;
  if (tag === "TEXTAREA" || tag === "INPUT") return;
  if (e.code === "Space") {
    e.preventDefault();
    $("run").click();
  }
});

// ---------------------------------------------------------------- start
const params = new URLSearchParams(location.search);
state.corpus = CORPORA.some((c) => c.id === params.get("corpus")) ? params.get("corpus")! : "stories";
corpusText.value = CORPORA.find((c) => c.id === state.corpus)!.text;
$<HTMLInputElement>("context").value = DEFAULT_CONTEXT[state.corpus] ?? "";
$<HTMLInputElement>("prompt").value = DEFAULT_CONTEXT[state.corpus] ?? "";
setLang(params.get("lang") === "zh" ? "zh" : "en");
rebuild();

// Exposed for automated screenshots and smoke tests.
(window as unknown as { tensoria: unknown }).tensoria = {
  trainSteps: (n: number) => send({ type: "steps", count: n }),
  generate: () => $("generate").click(),
  state,
};
