import type { Effort, ModelFamily, Params } from "./types";

/**
 * Sampling as the owner asked for it (issue 111): two settings the reader chooses — the
 * reasoning effort and the temperature — and everything else fixed to the model card's
 * recommended value for the mode.
 *
 * There are no presets. `fixedSampling` is the only place the fixed numbers live, both for
 * the request body (`paramBody` in lib/api.ts) and for the one read-only line under the
 * temperature, so a value cannot drift between the panel and the wire.
 */

/** The sampler values that are not the reader's: Qwen's model-card values, or Inkling's. */
export interface FixedSampling {
  top_p: number;
  top_k: number;
  min_p: number;
  repeat_penalty: number;
  presence_penalty: number;
  frequency_penalty: number;
}

/**
 * Inkling has no reasoning and no model card list: the values Studio has always sent it
 * (the DEFAULT_PARAMS of issue #98) stay fixed.
 */
const INKLING_FIXED: FixedSampling = {
  top_p: 1,
  top_k: 1,
  min_p: 0,
  repeat_penalty: 1,
  presence_penalty: 0,
  frequency_penalty: 0,
};

const FIXED_SAMPLING: Record<ModelFamily, { thinking: FixedSampling; plain: FixedSampling }> = {
  qwen4: {
    // Qwen4-35B-A3B model card, thinking on: temperature 1.0, top_p 0.95, top_k 20.
    thinking: {
      top_p: 0.95,
      top_k: 20,
      min_p: 0,
      repeat_penalty: 1,
      presence_penalty: 0,
      frequency_penalty: 0,
    },
    // The same card without thinking: top_p 0.80, top_k 20, presence penalty 1.5.
    plain: {
      top_p: 0.8,
      top_k: 20,
      min_p: 0,
      repeat_penalty: 1,
      presence_penalty: 1.5,
      frequency_penalty: 0,
    },
  },
  inkling: { thinking: INKLING_FIXED, plain: INKLING_FIXED },
};

/** The fixed sampler values for a family and mode. A copy: callers cannot edit the table. */
export function fixedSampling(family: ModelFamily, thinking: boolean): FixedSampling {
  return { ...FIXED_SAMPLING[family][thinking ? "thinking" : "plain"] };
}

/** Thinking is a Qwen4 setting; Inkling has no reasoning, so it always counts as off. */
export function thinkingFor(family: ModelFamily, effort: Effort): boolean {
  return family === "qwen4" && effort !== "none";
}

/** The model card's temperature for the mode: 1.0 with thinking on, 0.7 with it off. */
export function defaultTemperature(family: ModelFamily, thinking: boolean): number {
  if (family !== "qwen4") return 0;
  return thinking ? 1 : 0.7;
}

/**
 * A fresh seed for every request on the Qwen4 family: at temperature 1.0 a fixed seed would
 * make Regenerate repeat the same answer. Inkling keeps today's fixed 42.
 */
export function defaultSeed(family: ModelFamily): number {
  return family === "qwen4" ? -1 : 42;
}

/** The settings a model of this family starts with: effort High, thinking on for Qwen4. */
export function defaultParamsFor(family: ModelFamily): Params {
  const thinking = family === "qwen4";
  return {
    temperature: defaultTemperature(family, thinking),
    max_tokens: 512,
    seed: defaultSeed(family),
    reasoning_effort: thinking ? "high" : "none",
    mtp: "default",
  };
}

export const EFFORT_LABEL: Record<Effort, string> = {
  none: "Off",
  low: "Low",
  high: "High",
  xhigh: "X-High",
};

/**
 * A stored effort as one of the model's four levels. `minimal` and `medium` were Studio's
 * words, not the model's; they become the nearest level the model has.
 */
const EFFORT_ALIASES: Record<string, Effort> = {
  none: "none",
  off: "none",
  minimal: "low",
  low: "low",
  medium: "high",
  high: "high",
  xhigh: "xhigh",
  "x-high": "xhigh",
};

export function normalizeEffort(value: unknown): Effort {
  if (typeof value !== "string") return "high";
  return EFFORT_ALIASES[value.trim().toLowerCase()] ?? "high";
}

/**
 * The settings after the reader picks an effort. Crossing the line between On and Off (either
 * way) brings that mode's temperature back; Low to High leaves the temperature alone.
 */
export function applyEffort(params: Params, effort: Effort, family: ModelFamily): Params {
  const next: Effort = family === "inkling" ? "none" : normalizeEffort(effort);
  const was = thinkingFor(family, params.reasoning_effort);
  const now = thinkingFor(family, next);
  return {
    ...params,
    reasoning_effort: next,
    temperature: was === now ? params.temperature : defaultTemperature(family, now),
  };
}

/** 0.80 -> "0.8", 1.50 -> "1.5": a penalty as the line prints it. */
function penaltyText(value: number): string {
  return value.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
}

/** One read-only line: what is fixed for this family and mode, read from the table above. */
export function fixedSamplingLine(family: ModelFamily, thinking: boolean): string {
  const f = fixedSampling(family, thinking);
  const parts = [`top-p ${f.top_p.toFixed(2)}`, `top-k ${f.top_k}`];
  if (f.min_p !== 0) parts.push(`min-p ${penaltyText(f.min_p)}`);
  const penalties: string[] = [];
  if (f.repeat_penalty !== 1) penalties.push(`repeat penalty ${penaltyText(f.repeat_penalty)}`);
  if (f.presence_penalty !== 0) penalties.push(`presence penalty ${penaltyText(f.presence_penalty)}`);
  if (f.frequency_penalty !== 0) penalties.push(`frequency penalty ${penaltyText(f.frequency_penalty)}`);
  const lead =
    family === "qwen4"
      ? thinking
        ? "Qwen's recommended sampling for thinking"
        : "Qwen's recommended sampling without thinking"
      : "Fixed sampling for Inkling (it does not reason)";
  return `${lead}: ${parts.join(", ")}, ${penalties.length > 0 ? penalties.join(", ") : "no penalties"}.`;
}

/** One line under the composer: the two settings the reader has, and the request choices. */
export function samplingSummary(params: Params): string {
  const mtp = `${params.mtp === "default" ? "" : ` · MTP ${params.mtp}`}${
    params.seed < 0 ? " · seed random" : ""
  }`;
  const effort = EFFORT_LABEL[params.reasoning_effort] ?? params.reasoning_effort;
  return `${effort} · temp ${params.temperature.toFixed(2)} · ${params.max_tokens.toLocaleString()} tok${mtp}`;
}

/**
 * A stored settings object as the current shape. Older saves are migrated: a set that still
 * names a preset loads as the family's defaults (the preset's sampler values go), while a
 * hand-tuned set — `custom`, or a save from before the presets — keeps the temperature and
 * seed the reader chose when they are plain numbers. Never throws.
 */
export function normalizeParams(raw: unknown, family: ModelFamily = "qwen4"): Params {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const num = (key: string, fallback: number, min: number, max: number) => {
    const v = r[key];
    const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : Number.NaN;
    return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
  };
  const base = defaultParamsFor(family);
  const effort: Effort = family === "inkling" ? "none" : normalizeEffort(r.reasoning_effort);
  const thinking = thinkingFor(family, effort);
  // `focused` / `balanced` / `creative` set the temperature and the seed themselves: discard them.
  const fromNamedPreset = typeof r.preset === "string" && r.preset.trim().toLowerCase() !== "custom";
  return {
    temperature: fromNamedPreset
      ? defaultTemperature(family, thinking)
      : num("temperature", defaultTemperature(family, thinking), 0, 2),
    max_tokens: Math.round(num("max_tokens", base.max_tokens, 1, 131072)),
    seed: fromNamedPreset ? defaultSeed(family) : Math.round(num("seed", defaultSeed(family), -1, 2147483647)),
    reasoning_effort: effort,
    mtp: r.mtp === "on" || r.mtp === "off" || r.mtp === "default" ? r.mtp : "default",
  };
}
