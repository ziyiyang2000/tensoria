/** Messages exchanged between the UI thread and the training worker. */
import type { Checkpoint, ForwardTrace, ModelConfig } from "../nn/model";
import type { TrainConfig } from "./trainer";

export type Preset = "tiny" | "small" | "medium";

export const PRESETS: Record<Preset, Omit<ModelConfig, "vocabSize">> = {
  tiny: { blockSize: 32, nLayer: 1, nHead: 2, nEmbd: 32 },
  small: { blockSize: 48, nLayer: 2, nHead: 4, nEmbd: 32 },
  medium: { blockSize: 64, nLayer: 3, nHead: 4, nEmbd: 48 },
};

export type InitRequest = {
  type: "init";
  text: string;
  preset: Preset;
  seed: number;
  lr: number;
  batchSize: number;
};

export type MainToWorker =
  | InitRequest
  | { type: "run" }
  | { type: "pause" }
  | { type: "steps"; count: number }
  | { type: "inspect"; context: string; layer: number; head: number }
  | { type: "generate"; prompt: string; count: number; temperature: number; topK: number; topP: number; seed: number }
  | { type: "tensor"; name: string }
  | { type: "embeddings" }
  | { type: "export" }
  | { type: "import"; checkpoint: unknown };

export interface Metrics {
  step: number;
  loss: number;
  valLoss: number | null;
  lr: number;
  gradNorm: number;
  msPerStep: number;
  tokensPerSec: number;
}

export interface Inspection {
  context: string;
  ids: number[];
  labels: string[];
  layer: number;
  head: number;
  layers: number;
  heads: number;
  /** [T, T] attention map of the selected layer/head. */
  attention: number[];
  /** Next-token probabilities (unfiltered). */
  probs: number[];
  skipped: number;
}

export type WorkerToMain =
  | {
      type: "ready";
      vocab: string[];
      params: number;
      config: ModelConfig;
      trainChars: number;
      valChars: number;
      step: number;
    }
  | { type: "metrics"; metrics: Metrics }
  | { type: "state"; running: boolean }
  | { type: "inspect"; data: Inspection }
  | {
      type: "generated";
      prompt: string;
      text: string;
      ids: number[];
      ms: number;
      /** Prompt characters that are not in the model vocabulary and were skipped. */
      skipped: number;
      /** True when the prompt had no in-vocabulary characters, so generation started from a fallback token. */
      fallback: boolean;
    }
  | { type: "tensor"; name: string; shape: number[]; data: number[]; names: string[] }
  | { type: "embeddings"; points: { label: string; x: number; y: number }[] }
  | { type: "exported"; checkpoint: Checkpoint }
  | { type: "error"; message: string };

export type { TrainConfig, ForwardTrace };
