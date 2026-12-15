<div align="center">

# 🧠 TENSORIA

### In-Browser LLM Training Lab

[![CI](https://github.com/ziyiyang2000/tensoria/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/tensoria/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-success)
![License](https://img.shields.io/badge/license-MIT-green)

[中文说明](README_zh.md) · **[Open the training lab →](https://ziyiyang2000.github.io/tensoria/)**

**Train a GPT-style large language model from scratch, entirely inside your browser.** Tensoria pairs a
hand-written tensor engine with reverse-mode automatic differentiation and a decoder-only transformer
(causal multi-head self-attention, pre-norm blocks, GELU MLP, AdamW). Watch the loss fall, look inside
every attention head, inspect the raw weight tensors, and generate text — no server, no Python, no GPU.

</div>

![Tensoria training lab](docs/stories.png)

> Tensoria is a teaching-scale language model: roughly 30,000 parameters, character-level tokens and a context of
> a few dozen characters. It uses the same architecture family as modern LLMs, but it is not a frontier model.

## Highlights

- **Tensor engine from scratch** — dense float32 tensors with a tape-based reverse-mode autograd. Matrix multiplication (including batched matmul), broadcasting arithmetic, reductions, softmax, layer normalisation, GELU, embeddings and cross-entropy each carry their own backward pass.
- **Gradient-checked** — every differentiable op is compared against central finite differences, and every model parameter is checked with directional derivatives.
- **Decoder-only transformer** — token + learned positional embeddings, causal multi-head self-attention implemented as one fused kernel, residual connections, MLP with 4× expansion, final layer norm and linear language-model head.
- **Real training loop** — mini-batches of next-character prediction, AdamW with decoupled weight decay, global-norm gradient clipping, linear warm-up and cosine learning-rate decay. Training runs in a Web Worker so the interface stays responsive.
- **Attention microscope** — pick a layer and head and see the causal attention matrix for your own context, plus the next-character probability distribution and its entropy.
- **Tensor inspector & embedding map** — view any parameter tensor as a diverging-colour heatmap, and see the learned character embeddings projected onto their first two principal components (PCA by power iteration).
- **Sampling controls** — temperature, top-k and nucleus (top-p) sampling. Characters that are not in the model's vocabulary are skipped when encoding a prompt or an attention context, and the interface reports how many were skipped.
- **Corpora** — invented names, tiny stories and Python snippets (all generated procedurally in this repository), or paste your own text.
- **Pretrained demo weights** — each built-in corpus opens with weights trained by this same engine, so you can generate text immediately; press **Train** to keep training, or **Start from scratch** to watch learning from random initialisation.
- **Checkpoints** — export and import weights as validated JSON.
- **Bilingual UI** — English and 中文.
- **Zero runtime dependencies** — TypeScript + Canvas 2D, deployed to GitHub Pages by CI.

## Gallery

| Training from random initialisation        | Python snippets corpus        |
| ------------------------------------------ | ----------------------------- |
| ![Training curve](docs/training-curve.png) | ![Code corpus](docs/code.png) |

| Invented names (中文 UI)                  | Mobile layout                                               |
| ----------------------------------------- | ----------------------------------------------------------- |
| ![Names in Chinese UI](docs/names-zh.png) | <img src="docs/mobile.png" alt="Mobile layout" width="240"> |

<sub>Screenshots are captured from the production build by <code>scripts/screenshots.mjs</code>.</sub>

## Architecture

```mermaid
flowchart LR
    subgraph engine [src/tensor — tensor engine, no DOM]
        T[tensor.ts<br/>Tensor + reverse-mode tape]
        O[ops.ts<br/>matmul · broadcast · softmax<br/>layernorm · gelu · cross-entropy]
        R[rng.ts<br/>seeded PRNG]
    end
    subgraph net [src/nn — transformer]
        A[attention.ts<br/>fused causal multi-head attention]
        M[model.ts<br/>GPT-style decoder + checkpoints]
        P[optim.ts<br/>AdamW · grad clipping · LR schedule]
    end
    subgraph lm [src/lm — language modelling]
        K[tokenizer.ts<br/>character vocabulary]
        D[data.ts<br/>procedural corpora]
        TR[trainer.ts<br/>batches · train/val split]
        G[generate.ts<br/>temperature · top-k · top-p]
        PC[pca.ts<br/>embedding projection]
    end
    W[worker/trainer.worker.ts<br/>training loop off the UI thread]
    UI[main.ts + ui/<br/>charts · heatmaps · controls]
    T --> O --> A --> M
    P --> TR
    K --> TR
    D --> TR
    M --> TR
    M --> G
    TR --> W
    G --> W
    PC --> W
    W <--> UI
```

## How it works

**Automatic differentiation.** Each operation records its inputs and a local backward function. Calling
`loss.backward()` topologically sorts the graph and applies the chain rule in reverse order, accumulating
gradients into every tensor that requires them.

**Causal self-attention.** For each head with dimension `d`:

```
A = softmax(Q Kᵀ / √d + causal mask)      out = A V
```

The causal mask sets scores for future positions to −∞ so a position can only attend to itself and earlier
positions. The backward pass is derived by hand for the fused kernel.

**Transformer block (pre-norm).**

```
x ← x + Attention(LayerNorm(x))
x ← x + MLP(LayerNorm(x))          MLP(h) = GELU(h W₁ + b₁) W₂ + b₂
```

**Training objective.** Minimise the mean cross-entropy of the next character:

```
L = −(1/N) Σᵢ log p(xᵢ₊₁ | x₁ … xᵢ)
```

An untrained model predicts roughly uniformly, so its loss starts near `ln |V|` (the dashed line in the chart).

**Model sizes.**

| Preset          | Layers | Heads | Embedding dim | Context | Parameters (stories corpus) |
| --------------- | ------ | ----- | ------------- | ------- | --------------------------- |
| Tiny            | 1      | 2     | 32            | 32      | ~15k                        |
| Small (default) | 2      | 4     | 32            | 48      | ~30k                        |
| Medium          | 3      | 4     | 48            | 64      | ~90k                        |

## Correctness checks

The Vitest suite checks, among other things:

- finite-difference gradient checks for matmul (including batched and broadcast operands), broadcasting arithmetic, unary functions, softmax, layer norm, embeddings, reshape/transpose/concat/slices, positional addition and cross-entropy;
- finite-difference directional derivatives for **every** parameter of a two-layer transformer;
- causality: changing a future character never changes the logits at earlier positions;
- attention rows are probability distributions and assign zero weight to future positions;
- the initial loss is close to `ln |V|`, and the model can overfit a single sequence;
- gradient clipping, the learning-rate schedule, checkpoint round-trips and rejection of malformed checkpoints;
- temperature, top-k and top-p sampling behave as specified, and validation loss drops during training.

## Run locally

```bash
git clone https://github.com/ziyiyang2000/tensoria.git
cd tensoria
npm install
npm run dev          # http://localhost:5173
npm test             # unit tests
npm run build        # static site in dist/
npm run screenshots  # regenerate docs/*.png (needs Chrome)
npm run pretrain     # retrain public/pretrained/*.json with this engine
```

## Limitations

- Character-level, teaching-scale models (tens of thousands of parameters). They learn the style and local structure of small corpora but are far from the capability of production LLMs.
- Training runs on the CPU in JavaScript; larger presets train noticeably more slowly.
- The bundled corpora are small and synthetic, generated procedurally by `src/lm/data.ts`.

## Roadmap

- [ ] Byte-pair encoding tokenizer option
- [ ] WebGPU matrix multiplication for larger models
- [ ] Visualisation of the residual stream and MLP activations

## License

[MIT](LICENSE) © 2026 Ziyi Yang
