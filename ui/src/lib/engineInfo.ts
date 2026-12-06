import { useMemo } from "react";
import { useStudio } from "./store";
import type { ModelCard, ModelFamily, Stats } from "./types";

/**
 * One place that answers "what is serving right now?".
 *
 * The proxy is the authority: `/api/stats` carries `external`, `engine_base` and, when the
 * engine is started outside the proxy, the engine's own `/v1/models` list. Everything the UI
 * prints about the model (header chip, message author, footer, page title, Config card) reads
 * this hook, so a hardcoded model name cannot drift from the running engine again.
 */

/** Small map of ids whose product name is not the raw id. Unknown ids print as-is. */
const MODEL_NAMES: Record<string, string> = {
  "qwen4-35b-a3b": "Qwen4 35B A3B",
};

/** Trailing quantisation tag of a GGUF file stem, e.g. `...-IQ3_M` -> `IQ3_M`. */
const QUANT_RE = /(IQ\d+_[A-Z0-9]+|Q\d+_K(?:_[A-Z0-9]+)?|Q\d+_[A-Z0-9]+|BF16|F16|F32)$/i;

export function modelDisplayName(id: string | null | undefined): string | null {
  if (!id) return null;
  const mapped = MODEL_NAMES[id.toLowerCase()];
  if (mapped) return mapped;
  if (/^inkling/i.test(id)) return "Inkling 2 Mini";
  return id;
}

export function modelQuant(id: string | null | undefined): string | null {
  if (!id) return null;
  const m = QUANT_RE.exec(id);
  return m ? m[1].toUpperCase() : null;
}

/** `D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` -> `Inkling-2-Mini-Unbound-v3.1-IQ3_M`. */
function modelIdFromPath(path: string | null | undefined): string | null {
  if (!path) return null;
  const base = path.split(/[\\/]/).pop() ?? path;
  return base.replace(/\.gguf$/i, "") || null;
}

export interface EngineInfo {
  /** Id as the engine reports it, or the managed model path's file stem when it is down. */
  modelId: string | null;
  /** Pretty name, or null when nothing is known yet. */
  displayName: string | null;
  /**
   * Which engine is serving: decides the sampling values Studio sends. The proxy's stats are
   * the authority; with nothing reported yet the Qwen4 family is assumed (the live server).
   */
  family: ModelFamily;
  /** Quantisation tag from the id (managed GGUF files), or null. */
  quant: string | null;
  /** Header chip text: `Qwen4 35B A3B` or `Inkling 2 Mini · IQ3_M`. */
  chip: string | null;
  external: boolean;
  maxContext: number | null;
  kvFormat: string | null;
  engineBase: string | null;
  enginePort: number | null;
  online: boolean;
  /** The engine reports MTP speculative drafting (the Qwen4 server's `mtp` field). */
  mtp: boolean;
  /** The status payload carries the `mtp` field at all (capability signal, not its value). */
  mtpReported: boolean;
  /** The engine keeps a reusable session cache (parked sessions / checkpoints / prefix reuse). */
  supportsSessionCache: boolean;
  models: ModelCard[];
}

export function engineInfoFrom(stats: Stats | null, rememberedId: string | null = null): EngineInfo {
  const engine = stats?.engine ?? null;
  const models = stats?.models?.data ?? [];
  const external = stats?.external === true;
  const family: ModelFamily = stats?.engine_family ?? stats?.config?.engine ?? "qwen4";
  // Qwen4 keeps its model path under `qwen4.model`; the flat `model` belongs to Inkling.
  const configPath = family === "qwen4" ? stats?.config?.qwen4?.model : stats?.config?.model;
  const modelId = models[0]?.id ?? engine?.model ?? modelIdFromPath(configPath) ?? rememberedId;
  const displayName = modelDisplayName(modelId);
  const quant = modelQuant(modelId);
  const mtp = engine?.mtp === true;
  // The Qwen4 server keeps no parked sessions, checkpoints or prefix cache; the Inkling engine
  // says it does through these fields. Absent capability fields must not become a row of zeros.
  const supportsSessionCache =
    engine != null &&
    (engine.session_reuse === true ||
      engine.zha_enabled === true ||
      (engine.parked_sessions?.length ?? 0) > 0 ||
      (engine.checkpoints?.length ?? 0) > 0 ||
      (engine.prefix_hits ?? 0) > 0 ||
      (engine.prefix_tokens_saved ?? 0) > 0);

  const configContext = family === "qwen4" ? stats?.config?.qwen4?.max_context : stats?.config?.max_context;
  const configKv = family === "qwen4" ? stats?.config?.qwen4?.kv : null;

  return {
    modelId,
    displayName,
    family,
    quant,
    chip: displayName ? (quant ? `${displayName} · ${quant}` : displayName) : null,
    external,
    maxContext: engine?.max_context ?? models[0]?.max_model_len ?? configContext ?? null,
    kvFormat: engine?.kv_format ?? configKv ?? null,
    engineBase: stats?.engine_base ?? null,
    enginePort: stats?.engine_port ?? null,
    online: stats?.engine_up === true,
    mtp,
    mtpReported: engine?.mtp !== undefined,
    supportsSessionCache,
    models,
  };
}

export function useEngineInfo(): EngineInfo {
  const stats = useStudio((s) => s.stats);
  const lastModelId = useStudio((s) => s.lastModelId);
  return useMemo(() => engineInfoFrom(stats, lastModelId), [stats, lastModelId]);
}
