// Trains the bundled demo checkpoints with this repository's own engine (run: npm run pretrain).
// Output: public/pretrained/<corpus>-<preset>.json
import { build } from "vite";
import { mkdirSync, writeFileSync } from "node:fs";

await build({
  configFile: false,
  logLevel: "error",
  build: {
    lib: { entry: "scripts/pretrain-entry.ts", formats: ["es"], fileName: "pretrain-lib" },
    outDir: "node_modules/.pretrain",
    emptyOutDir: true,
    minify: false,
  },
});
const lib = await import(`../node_modules/.pretrain/pretrain-lib.js?x=${Date.now()}`);
const {
  CORPORA,
  prepareDataset,
  Trainer,
  TransformerLM,
  PRESETS,
  exportCheckpoint,
  nextTokenDistribution,
  filteredDistribution,
  Rng,
} = lib;

mkdirSync("public/pretrained", { recursive: true });
const jobs = JSON.parse(process.env.JOBS ?? '[["stories","small",3000],["names","small",2500],["code","small",2500]]');
for (const [corpusId, preset, steps] of jobs) {
  const ds = prepareDataset(CORPORA.find((c) => c.id === corpusId).text);
  const p = PRESETS[preset];
  const model = new TransformerLM({ ...p, vocabSize: ds.tokenizer.vocabSize }, 1337);
  const tr = new Trainer(
    model,
    ds,
    { batchSize: 12, blockSize: p.blockSize, lr: 3e-3, totalSteps: 4000, warmup: 50, weightDecay: 0.05, gradClip: 1 },
    1338,
  );
  const t0 = Date.now();
  for (let i = 0; i < steps; i++) tr.trainStep();
  const val = tr.evaluate(6);
  const ck = exportCheckpoint(model, ds.tokenizer.chars, tr.step);
  const file = `public/pretrained/${corpusId}-${preset}.json`;
  writeFileSync(file, JSON.stringify(ck));
  // sample
  const rng = new Rng(3);
  const prompt = { stories: "Elena walked to the ", names: "\n", code: "def " }[corpusId];
  const ctx = ds.tokenizer.encode(prompt).ids;
  let out = "";
  for (let i = 0; i < 300; i++) {
    const { probs } = nextTokenDistribution(model, ctx);
    const dist = filteredDistribution(
      Array.from(probs, (x) => Math.log(Math.max(x, 1e-30))),
      { temperature: 0.7, topK: 0, topP: 1 },
    );
    const id = rng.categorical(dist);
    ctx.push(id);
    out += ds.tokenizer.chars[id];
  }
  console.log(
    `${corpusId}/${preset}: ${model.numParams} params, step ${tr.step}, val loss ${val.toFixed(3)}, ${((Date.now() - t0) / 1000).toFixed(0)}s`,
  );
  console.log(JSON.stringify(prompt + out));
}
