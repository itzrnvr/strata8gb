import type { NamedPreset, ParamPreset, Params } from "./types";
import { DEFAULT_PARAMS } from "./types";

/**
 * Sampling presets, in the spirit of LM Studio's three buttons.
 *
 * A preset sets only the sampler values (temperature, top-p, top-k, min-p and the
 * three penalties). The answer length, seed, reasoning effort and MTP are choices
 * about the request, not about how tokens are drawn, so a preset leaves them alone.
 */
export interface SamplingPreset {
  label: string;
  hint: string;
  values: Pick<
    Params,
    | "temperature"
    | "top_p"
    | "top_k"
    | "min_p"
    | "repeat_penalty"
    | "presence_penalty"
    | "frequency_penalty"
  >;
}

export const SAMPLING_PRESETS: Record<NamedPreset, SamplingPreset> = {
  focused: {
    label: "Focused",
    hint: "The same answer every time. Best for code, facts and benchmarks.",
    values: {
      temperature: 0,
      top_p: 1,
      top_k: 1,
      min_p: 0,
      repeat_penalty: 1,
      presence_penalty: 0,
      frequency_penalty: 0,
    },
  },
  balanced: {
    label: "Balanced",
    hint: "A little variety, still on task. A good everyday choice.",
    values: {
      temperature: 0.7,
      top_p: 0.95,
      top_k: 40,
      min_p: 0.02,
      repeat_penalty: 1.1,
      presence_penalty: 0,
      frequency_penalty: 0,
    },
  },
  creative: {
    label: "Creative",
    hint: "More variety and less repetition. Best for writing, not for facts.",
    values: {
      temperature: 1,
      top_p: 1,
      top_k: 80,
      min_p: 0,
      repeat_penalty: 1.05,
      presence_penalty: 0.3,
      frequency_penalty: 0.2,
    },
  },
};

export const PRESET_ORDER: NamedPreset[] = ["focused", "balanced", "creative"];

/** The sampler keys, in the order the panel shows them. */
export const SAMPLER_KEYS = [
  "temperature",
  "top_p",
  "top_k",
  "min_p",
  "repeat_penalty",
  "presence_penalty",
  "frequency_penalty",
] as const;

export type SamplerKey = (typeof SAMPLER_KEYS)[number];

export function isNamedPreset(v: unknown): v is NamedPreset {
  return v === "focused" || v === "balanced" || v === "creative";
}

/** The sampler values of a preset. */
export function presetValues(name: NamedPreset): SamplingPreset["values"] {
  return { ...SAMPLING_PRESETS[name].values };
}

/** A full Params set for a preset: the sampler values plus the request choices kept from `from`. */
export function applyPreset(from: Params, name: NamedPreset): Params {
  return { ...from, ...presetValues(name), preset: name, basePreset: undefined };
}

export function presetLabel(preset: ParamPreset): string {
  return preset === "custom" ? "Custom" : SAMPLING_PRESETS[preset].label;
}

/** Short, plain names for the summary line. */
export const SAMPLER_LABELS: Record<SamplerKey, string> = {
  temperature: "temperature",
  top_p: "top-p",
  top_k: "top-k",
  min_p: "min-p",
  repeat_penalty: "repeat penalty",
  presence_penalty: "presence penalty",
  frequency_penalty: "frequency penalty",
};

function sameNumber(a: number, b: number): boolean {
  return Math.abs(a - b) < 1e-9;
}

/**
 * The sampler values a Custom set is measured against. When the set started from a
 * preset, that preset; otherwise Balanced, so an old saved set still gets a useful line.
 */
export function baseValuesFor(params: Params): { name: NamedPreset; values: SamplingPreset["values"] } {
  const name = isNamedPreset(params.basePreset) ? params.basePreset : "balanced";
  return { name, values: SAMPLING_PRESETS[name].values };
}

/** Values that differ from the preset the set started from (empty when nothing changed). */
export function samplerDiff(params: Params): SamplerKey[] {
  const { values } = baseValuesFor(params);
  return SAMPLER_KEYS.filter((k) => !sameNumber(params[k], values[k]));
}

/** One line under the composer: what is set, and which values left the preset. */
export function samplingSummary(params: Params): string {
  const mtp = `${params.mtp === "default" ? "" : ` · MTP ${params.mtp}`}${
    params.seed < 0 ? " · seed random" : ""
  }`;
  if (params.preset !== "custom") {
    return (
      `${presetLabel(params.preset)} · ${params.temperature.toFixed(2)} temp · ` +
      `${params.top_p.toFixed(2)} top-p · ${params.top_k} top-k · ${params.max_tokens.toLocaleString()} tok${mtp}`
    );
  }
  const { name } = baseValuesFor(params);
  const changed = samplerDiff(params);
  const list = changed.map((k) => `${SAMPLER_LABELS[k]} ${formatSampler(k, params[k])}`).join(", ");
  return changed.length === 0
    ? `Custom · same values as ${SAMPLING_PRESETS[name].label}${mtp}`
    : `Custom · ${list} (not ${SAMPLING_PRESETS[name].label})${mtp}`;
}

/** A sampler value as the panel prints it. */
export function formatSampler(key: SamplerKey, value: number): string {
  if (key === "top_k") return String(Math.round(value));
  if (key === "min_p") return value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  return value.toFixed(2);
}

/**
 * Fill the fields a stored set may lack (older saved params), clamp them to the panel's
 * ranges and make sure the preset matches the values. Never throws: a bad value becomes
 * the default for that field.
 */
export function normalizeParams(raw: unknown): Params {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const num = (key: keyof Params, fallback: number, min: number, max: number) => {
    const v = r[key];
    const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : Number.NaN;
    return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
  };
  const values = {
    temperature: num("temperature", DEFAULT_PARAMS.temperature, 0, 2),
    top_p: num("top_p", DEFAULT_PARAMS.top_p, 0, 1),
    top_k: Math.round(num("top_k", DEFAULT_PARAMS.top_k, 1, 200)),
    min_p: num("min_p", DEFAULT_PARAMS.min_p, 0, 1),
    repeat_penalty: num("repeat_penalty", DEFAULT_PARAMS.repeat_penalty, 0.1, 3),
    presence_penalty: num("presence_penalty", DEFAULT_PARAMS.presence_penalty, -2, 2),
    frequency_penalty: num("frequency_penalty", DEFAULT_PARAMS.frequency_penalty, -2, 2),
  };
  const declared: ParamPreset =
    r.preset === "focused" || r.preset === "balanced" || r.preset === "creative" || r.preset === "custom"
      ? r.preset
      : "focused";
  const matches = (name: NamedPreset) =>
    SAMPLER_KEYS.every((k) => sameNumber(values[k], SAMPLING_PRESETS[name].values[k]));
  let preset: ParamPreset = declared;
  let basePreset: NamedPreset | undefined = isNamedPreset(r.basePreset) ? r.basePreset : undefined;
  if (declared === "focused" && r.preset === undefined) {
    // A save from before the presets: name the preset these values actually are.
    const match = PRESET_ORDER.find((name) => matches(name));
    preset = match ?? "custom";
    if (!match) basePreset = undefined;
  } else if (declared !== "custom" && !matches(declared)) {
    // A named preset that no longer matches its values is a Custom set that started there.
    preset = "custom";
    basePreset = declared;
  }
  return {
    ...values,
    max_tokens: Math.round(num("max_tokens", DEFAULT_PARAMS.max_tokens, 1, 131072)),
    seed: Math.round(num("seed", DEFAULT_PARAMS.seed, -1, 2147483647)),
    reasoning_effort:
      typeof r.reasoning_effort === "string" && r.reasoning_effort
        ? r.reasoning_effort
        : DEFAULT_PARAMS.reasoning_effort,
    enable_thinking: typeof r.enable_thinking === "boolean" ? r.enable_thinking : DEFAULT_PARAMS.enable_thinking,
    mtp: r.mtp === "on" || r.mtp === "off" || r.mtp === "default" ? r.mtp : "default",
    preset,
    basePreset,
  };
}
