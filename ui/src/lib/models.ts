import type {
  InklingConfig,
  ModelFamily,
  ModelsResponse,
  ProxyConfig,
  Qwen4Config,
  Stats,
  StudioModel,
} from "./types";

/* ------------------------------------------------------------------ *
 * Values and formatting
 * ------------------------------------------------------------------ */

/** The Qwen4 engine's own defaults on this PC (500K context, q8_0 cache, MTP on, 16 threads). */
export const QWEN4_DEFAULTS: Qwen4Config = {
  model: "",
  max_context: 500000,
  kv: "q8_0",
  mtp: true,
  threads: 16,
  expert_cache_gb: 0,
  host_cache_gb: 0,
  ram_limit_gb: 0,
  vram_limit_gb: 0,
  ram_keep_free_gb: 4,
  idle_ram_release_s: 120,
  idle_sleep_s: 300,
  kv_disk_dir: "",
  kv_disk_gb: 100,
  env: { QWEN4_NO_KVSTAGE: "1" },
};

/** The Inkling engine's defaults, unchanged from the Config card before this issue. */
export const INKLING_DEFAULTS: InklingConfig = {
  model: "",
  draft_model: "",
  use_df2: true,
  use_zha: true,
  zha: "",
  kv: "q8_0",
  max_context: 8192,
  zha_pool: 320,
  zha_max_sel: 16,
  vram_reserve_mib: 96,
  tail_skip: 0,
  prefill_batch: 64,
  threads: 11,
  gpu_experts: 0,
  expert_swaps: true,
  loop_bf16: false,
  attn_requant: "none",
  max_draft: 7,
  draft_conf: 0,
};

export const QWEN4_KV_FORMATS = ["f16", "fp8", "q8_0", "q4_0", "k8v4", "nvfp4c"] as const;
export const INKLING_KV_FORMATS = ["fp16", "fp8", "q8_0", "k8v4", "q4_0"] as const;
export const ATTN_REQUANT = ["none", "q8_0", "q5_0"] as const;

/** Context length buttons, in tokens. 500K is the value the owner's engine uses today. */
export const CONTEXT_PRESETS = [
  { label: "8K", value: 8192 },
  { label: "16K", value: 16384 },
  { label: "32K", value: 32768 },
  { label: "64K", value: 65536 },
  { label: "128K", value: 131072 },
  { label: "256K", value: 262144 },
  { label: "500K", value: 500000 },
  { label: "1M", value: 1048576 },
] as const;

export function formatContext(tokens: number): string {
  if (!Number.isFinite(tokens) || tokens <= 0) return "—";
  if (tokens >= 1048576) return `${(tokens / 1048576).toFixed(tokens % 1048576 === 0 ? 0 : 1)}M`;
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}K`;
  return String(tokens);
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "—";
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(1)} GB`;
  return `${Math.max(1, Math.round(bytes / (1024 * 1024)))} MB`;
}

export function familyLabel(family: ModelFamily): string {
  return family === "qwen4" ? "Qwen4" : "Inkling";
}

export function kvLabel(value: string): string {
  switch (value) {
    case "f16":
    case "fp16":
      return "f16 — full precision";
    case "fp8":
      return "fp8 — half precision";
    case "q8_0":
      return "q8_0 — 8-bit keys and values";
    case "q4_0":
      return "q4_0 — 4-bit, smallest";
    case "nvfp4c":
      return "nvfp4c — custom 5-bit float KV (fast LUT decode on this GPU)";
    case "k8v4":
      return "k8v4 — 8-bit keys, 4-bit values (smaller)";
    default:
      return value;
  }
}

/**
 * Only the full-precision f16 cache is larger than q8_0. k8v4 (8-bit keys, 4-bit
 * values) and q4_0 are smaller, so they are safe at 128K and more: the live server
 * runs k8v4 at 500K.
 */
export function kvTooLargeForLongContext(kv: string, maxContext: number): boolean {
  return (kv === "f16" || kv === "fp16") && maxContext >= 131072;
}

/* ------------------------------------------------------------------ *
 * `/api/models` normalization (tolerant: the proxy may be an older build)
 * ------------------------------------------------------------------ */

function asText(v: unknown, fallback = ""): string {
  return typeof v === "string" ? v : fallback;
}

function asNumber(v: unknown, fallback: number): number {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : Number.NaN;
  return Number.isFinite(n) ? n : fallback;
}

function asBool(v: unknown, fallback: boolean): boolean {
  return typeof v === "boolean" ? v : fallback;
}

function asOneOf<T extends string>(v: unknown, allowed: readonly T[], fallback: T): T {
  return allowed.includes(v as T) ? (v as T) : fallback;
}

/**: `/D:/models/x.gguf`-style paths compare equal to `d:\models\x.gguf`. */
export function samePath(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) return false;
  const norm = (p: string) => p.trim().replace(/\\/g, "/").replace(/^\/+/, "").toLowerCase();
  return norm(a) === norm(b);
}

function modelFrom(raw: unknown, index: number): StudioModel | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const path = asText(r.path) || asText(r.file) || asText(r.model);
  const name =
    asText(r.name) ||
    (path ? (path.split(/[\\/]/).pop() ?? "").replace(/\.gguf$/i, "") : "") ||
    asText(r.id, `model-${index}`);
  const id = asText(r.id) || path || name;
  if (!id) return null;
  const sidecarRaw = r.sidecar;
  return {
    id,
    name,
    path: path || name,
    family: r.family === "qwen4" || r.engine === "qwen4" ? "qwen4" : "inkling",
    size_bytes: asNumber(r.size_bytes ?? r.size, 0),
    modified: asNumber(r.modified ?? r.mtime, 0),
    sidecar: typeof sidecarRaw === "boolean" ? sidecarRaw : null,
  };
}

/** `{models, dirs, error}`, or a bare list, or an OpenAI-style `{data: []}`. */
export function modelsFromResponse(raw: unknown): ModelsResponse {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const list = Array.isArray(raw) ? raw : Array.isArray(r.models) ? r.models : Array.isArray(r.data) ? r.data : [];
  const models = list.map((m, i) => modelFrom(m, i)).filter((m): m is StudioModel => m !== null);
  const dirs = Array.isArray(r.dirs) ? r.dirs.filter((d): d is string => typeof d === "string") : [];
  return { models, dirs, error: typeof r.error === "string" && r.error ? r.error : null };
}

/* ------------------------------------------------------------------ *
 * Config normalization
 * ------------------------------------------------------------------ */

export function normalizeProxyConfig(raw: unknown): ProxyConfig {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const q = (r.qwen4 && typeof r.qwen4 === "object" ? r.qwen4 : {}) as Record<string, unknown>;
  const envPresent = !!q.env && typeof q.env === "object";
  const envRaw = (envPresent ? q.env : {}) as Record<string, unknown>;
  const env: Record<string, string> = {};
  for (const [k, v] of Object.entries(envRaw)) {
    if (typeof v === "string") env[k] = v;
  }
  return {
    engine: r.engine === "qwen4" ? "qwen4" : "inkling",
    model_dirs: Array.isArray(r.model_dirs) ? r.model_dirs.filter((d): d is string => typeof d === "string") : [],
    autostart: asBool(r.autostart, true),
    qwen4: {
      model: asText(q.model, QWEN4_DEFAULTS.model),
      max_context: asNumber(q.max_context, QWEN4_DEFAULTS.max_context),
      kv: asText(q.kv, QWEN4_DEFAULTS.kv),
      mtp: asBool(q.mtp, QWEN4_DEFAULTS.mtp),
      threads: asNumber(q.threads, QWEN4_DEFAULTS.threads),
      expert_cache_gb: asNumber(q.expert_cache_gb, QWEN4_DEFAULTS.expert_cache_gb),
      host_cache_gb: asNumber(q.host_cache_gb, QWEN4_DEFAULTS.host_cache_gb),
      ram_limit_gb: asNumber(q.ram_limit_gb, QWEN4_DEFAULTS.ram_limit_gb),
      vram_limit_gb: asNumber(q.vram_limit_gb, QWEN4_DEFAULTS.vram_limit_gb),
      ram_keep_free_gb: asNumber(q.ram_keep_free_gb, QWEN4_DEFAULTS.ram_keep_free_gb),
      idle_ram_release_s: asNumber(q.idle_ram_release_s, QWEN4_DEFAULTS.idle_ram_release_s),
      idle_sleep_s: asNumber(q.idle_sleep_s, QWEN4_DEFAULTS.idle_sleep_s),
      kv_disk_dir: asText(q.kv_disk_dir, QWEN4_DEFAULTS.kv_disk_dir),
      kv_disk_gb: asNumber(q.kv_disk_gb, QWEN4_DEFAULTS.kv_disk_gb),
      // An absent env gets the proxy's default; an explicitly empty one stays empty.
      env: envPresent ? env : { ...QWEN4_DEFAULTS.env },
    },
    model: asText(r.model, INKLING_DEFAULTS.model),
    draft_model: asText(r.draft_model, INKLING_DEFAULTS.draft_model),
    use_df2: asBool(r.use_df2, INKLING_DEFAULTS.use_df2),
    use_zha: asBool(r.use_zha, INKLING_DEFAULTS.use_zha),
    zha: asText(r.zha, INKLING_DEFAULTS.zha),
    kv: asText(r.kv, INKLING_DEFAULTS.kv),
    max_context: asNumber(r.max_context, INKLING_DEFAULTS.max_context),
    zha_pool: asNumber(r.zha_pool, INKLING_DEFAULTS.zha_pool),
    zha_max_sel: asNumber(r.zha_max_sel, INKLING_DEFAULTS.zha_max_sel),
    vram_reserve_mib: asNumber(r.vram_reserve_mib, INKLING_DEFAULTS.vram_reserve_mib),
    tail_skip: asNumber(r.tail_skip, INKLING_DEFAULTS.tail_skip),
    prefill_batch: asNumber(r.prefill_batch, INKLING_DEFAULTS.prefill_batch),
    threads: asNumber(r.threads, INKLING_DEFAULTS.threads),
    gpu_experts: asNumber(r.gpu_experts, INKLING_DEFAULTS.gpu_experts),
    expert_swaps: asBool(r.expert_swaps, INKLING_DEFAULTS.expert_swaps),
    loop_bf16: asBool(r.loop_bf16, INKLING_DEFAULTS.loop_bf16),
    attn_requant: asOneOf(r.attn_requant, ATTN_REQUANT, "none"),
    max_draft: asNumber(r.max_draft, INKLING_DEFAULTS.max_draft),
    draft_conf: asNumber(r.draft_conf, INKLING_DEFAULTS.draft_conf),
  };
}

export function inklingFrom(config: ProxyConfig | null | undefined): InklingConfig {
  if (!config) return { ...INKLING_DEFAULTS };
  return {
    model: config.model,
    draft_model: config.draft_model,
    use_df2: config.use_df2,
    use_zha: config.use_zha,
    zha: config.zha,
    kv: config.kv,
    max_context: config.max_context,
    zha_pool: config.zha_pool,
    zha_max_sel: config.zha_max_sel,
    vram_reserve_mib: config.vram_reserve_mib,
    tail_skip: config.tail_skip,
    prefill_batch: config.prefill_batch,
    threads: config.threads,
    gpu_experts: config.gpu_experts,
    expert_swaps: config.expert_swaps,
    loop_bf16: config.loop_bf16,
    attn_requant: config.attn_requant,
    max_draft: config.max_draft,
    draft_conf: config.draft_conf,
  };
}

export function qwen4From(config: ProxyConfig | null | undefined): Qwen4Config {
  if (!config) return { ...QWEN4_DEFAULTS, env: { ...QWEN4_DEFAULTS.env } };
  return { ...config.qwen4, env: { ...config.qwen4.env } };
}

/* ------------------------------------------------------------------ *
 * Which model is loaded
 * ------------------------------------------------------------------ */

/** The `/api/models` row that matches the engine the proxy is serving, or null. */
export function loadedModel(models: StudioModel[], stats: Stats | null): StudioModel | null {
  if (!stats) return null;
  const configPath =
    stats.engine_family === "qwen4" ? stats.config?.qwen4?.model : stats.config?.model;
  if (configPath) {
    const match = models.find((m) => samePath(m.path, configPath));
    if (match) return match;
  }
  const engineId = stats.models?.data?.[0]?.id ?? stats.engine?.model ?? null;
  if (!engineId) return null;
  const lower = engineId.toLowerCase();
  return (
    models.find((m) => m.name.toLowerCase() === lower) ??
    models.find((m) => lower.startsWith(m.name.toLowerCase()) || m.name.toLowerCase().startsWith(lower)) ??
    null
  );
}

/**
 * `localStorage` key under which this model's sampling choices are kept: the model id
 * from `/api/models`, else the engine's own model name.
 */
export function samplingKeyFor(
  models: StudioModel[],
  stats: Stats | null,
  engineModelId: string | null,
): string {
  return loadedModel(models, stats)?.id ?? engineModelId ?? "default";
}

/* ------------------------------------------------------------------ *
 * Settings draft: the values the form edits, compared against the proxy's config
 * ------------------------------------------------------------------ */

export interface SettingsDraft {
  qwen4: Qwen4Config;
  inkling: InklingConfig;
}

/** Every leaf of an object as `path: value`, arrays by index; used to count real changes. */
function flatten(value: unknown, prefix: string, out: Map<string, string>): void {
  if (Array.isArray(value)) {
    if (value.length === 0) out.set(prefix, "[]");
    value.forEach((v, i) => flatten(v, `${prefix}[${i}]`, out));
    return;
  }
  if (value && typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length === 0) out.set(prefix, "{}");
    for (const [k, v] of entries) flatten(v, prefix ? `${prefix}.${k}` : k, out);
    return;
  }
  out.set(prefix, JSON.stringify(value));
}

/** Leaf paths where two values differ. */
export function diffPaths(a: unknown, b: unknown): string[] {
  const left = new Map<string, string>();
  const right = new Map<string, string>();
  flatten(a, "", left);
  flatten(b, "", right);
  const keys = new Set([...left.keys(), ...right.keys()]);
  const changed: string[] = [];
  for (const k of keys) {
    if (left.get(k) !== right.get(k)) changed.push(k);
  }
  return changed;
}

/** Which of the form's values differ from the config the engine is saved with. */
export function settingsDiff(
  family: ModelFamily,
  draft: SettingsDraft,
  config: ProxyConfig | null,
): string[] {
  if (!config) return [];
  return family === "qwen4"
    ? diffPaths(draft.qwen4, config.qwen4)
    : diffPaths(draft.inkling, inklingFrom(config));
}

/** The body of `POST /api/config` that saves the form and restarts the engine. */
export function buildApplyBody(
  family: ModelFamily,
  draft: SettingsDraft,
  config?: ProxyConfig | null,
): Record<string, unknown> {
  if (family === "qwen4") {
    const env = cleanEnv(draft.qwen4.env);
    // The proxy merges env key-wise and preserves keys it does not see, so a variable the form
    // deleted must be sent as "" — an absent key would be kept server-side and differ forever.
    for (const k of Object.keys(config?.qwen4?.env ?? {})) {
      if (!(k in env)) env[k] = "";
    }
    return { engine: "qwen4", qwen4: { ...draft.qwen4, env }, restart: true };
  }
  return { engine: "inkling", ...draft.inkling, restart: true };
}

/** The body of `POST /api/config` for a Load button on a model row (proxy issue #97 contract). */
export function buildLoadBody(family: ModelFamily, path: string): Record<string, unknown> {
  if (family === "qwen4") return { engine: "qwen4", qwen4: { model: path }, restart: true };
  return { engine: "inkling", model: path, restart: true };
}

/** Drop half-typed rows and trim what the engine receives. */
export function cleanEnv(env: Record<string, string>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(env)) {
    const key = k.trim();
    if (key) out[key] = String(v ?? "").trim();
  }
  return out;
}

/** Environment pairs as the form edits them (order kept, duplicates visible). */
export function envPairs(env: Record<string, string>): { key: string; value: string }[] {
  const pairs = Object.entries(env).map(([key, value]) => ({ key, value }));
  return pairs.length > 0 ? pairs : [{ key: "", value: "" }];
}

export function pairsToEnv(pairs: { key: string; value: string }[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const { key, value } of pairs) {
    const k = key.trim();
    if (k) out[k] = value;
  }
  return out;
}

export function duplicateEnvKeys(pairs: { key: string; value: string }[]): string[] {
  const seen = new Set<string>();
  const dupes = new Set<string>();
  for (const { key } of pairs) {
    const k = key.trim();
    if (!k) continue;
    if (seen.has(k)) dupes.add(k);
    seen.add(k);
  }
  return [...dupes];
}

/* ------------------------------------------------------------------ *
 * Last selection / draft per model, kept in this browser
 * ------------------------------------------------------------------ */

const DRAFT_KEY = "strata.model-settings.v1";

type DraftStore = Record<string, SettingsDraft>;

function readDraftStore(): DraftStore {
  try {
    const raw = window.localStorage.getItem(DRAFT_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as DraftStore) : {};
  } catch {
    return {};
  }
}

/** The last form values edited for this model, or null. */
export function readModelDraft(modelId: string | null): SettingsDraft | null {
  if (!modelId) return null;
  const stored = readDraftStore()[modelId];
  if (!stored) return null;
  // Normalize on the way in: a stored draft from before a field existed must not break the form.
  const configLike = normalizeProxyConfig({
    ...stored.inkling,
    engine: "inkling",
    qwen4: stored.qwen4,
  });
  return { qwen4: qwen4From(configLike), inkling: inklingFrom(configLike) };
}

export function writeModelDraft(modelId: string | null, draft: SettingsDraft): void {
  if (!modelId) return;
  try {
    const all = readDraftStore();
    all[modelId] = draft;
    window.localStorage.setItem(DRAFT_KEY, JSON.stringify(all));
  } catch {
    /* a full or blocked localStorage must not break the form */
  }
}

/** Key-sorted JSON so two configs can be compared regardless of key order. */
export function stableJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value) ?? "null";
  if (Array.isArray(value)) return `[${value.map(stableJson).join(",")}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableJson(v)}`).join(",")}}`;
}
