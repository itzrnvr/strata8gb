export type Phase = "idle" | "prefill" | "decode";

export interface EngineKv {
  pos: number;
  max_context: number;
  kv_format: string;
  kv_vram_bytes: number;
  kv_host_bytes: number;
  zha_enabled: boolean;
  zha_chunks_built: number;
  session_reuse: boolean;
  active_tokens: number;
  checkpoints: number[];
  parked_sessions: unknown[];
  park_budget_bytes: number;
  prefix_hits: number;
  prefix_tokens_saved: number;
  moe_gpu_slots: number;
  moe_total_experts: number;
  moe_swaps: number;
  free_vram_bytes: number;
  dflash2_enabled: boolean;
  dflash2_vram_bytes: number;
  dflash2_drafts: number;
  proposed_draft_tokens_total?: number;
  dflash2_accepted: number;
  dflash2_rounds: number;
  /* Fields the Qwen4 server adds on top of the Inkling status (absent = unsupported). */
  status?: string;
  model?: string;
  busy?: boolean;
  phase?: "idle" | "prefill" | "decode";
  prefill_pos?: number;
  prefill_total?: number;
  prefill_tok_s?: number;
  decode_pos?: number;
  decode_tok_s?: number;
  mtp?: boolean;
  requests?: number;
  total_prompt_tokens?: number;
  total_completion_tokens?: number;
  last_request?: string;
  basin_enabled?: boolean;
  basin_blocks_built?: number;
  /* Qwen4 memory accounting (absent on older engines). Byte counts are honest allocation sizes. */
  dense_vram_bytes?: number;
  expert_cache_vram_bytes?: number;
  kv_vram_cells?: number;
  indexer_vram_bytes?: number;
  workspace_vram_bytes?: number;
  locked_expert_bytes?: number;
  prefault_bytes?: number;
  host_kv_capacity_bytes?: number;
  host_kv_now_bytes?: number;
  host_kv_cells_now?: number;
  pf_stage_bytes?: number;
  ple_cache_bytes?: number;
  pk_host_bytes?: number;
  vram_limit_bytes?: number;
  ram_limit_bytes?: number;
  ram_keep_free_bytes?: number;
  idle_ram_release_s?: number;
  idle_sleep_s?: number;
  kv_disk_entries?: number;
  kv_disk_bytes?: number;
  kv_disk_budget_bytes?: number;
  idle_ram_released?: boolean;
  /** Engine process working set and private commit bytes, added by the proxy (null when unknown). */
  process_ws_bytes?: number | null;
  process_private_bytes?: number | null;
  /** Engine process VRAM bytes from NVML (null when unknown). */
  process_vram_bytes?: number | null;
}

/** One entry of `GET /v1/models`. */
export interface ModelCard {
  id: string;
  object?: string;
  created?: number;
  owned_by?: string;
  max_model_len?: number;
}

export interface ModelList {
  object?: string;
  data: ModelCard[];
}

export interface GpuStats {
  util: number;
  mem_used_mib: number;
  mem_free_mib: number;
  temp_c: number;
  power_w: number;
}


/** One proxied engine request as the proxy's live registry reports it (additive in /api/stats). */
export interface LiveRequestRecord {
  id: number;
  path: string;
  state: "prefill" | "decode" | "queued" | "completed" | "error";
  started_at: number;
  elapsed_s: number;
  first_token_s: number | null;
  prompt_tokens_est: number;
  prompt_chars: number;
  gen_tokens_est: number;
  completion_tokens_est: number | null;
  stream: boolean;
  http_status: number | null;
  error: string | null;
  ended_at: number | null;
  wall_s: number | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  cached_tokens?: number | null;
  /** Tokens checkpointed during prefill (active record only, when the disk-KV dir is on). */
  prefill_done_tokens?: number | null;
  prefill_tok_s?: number | null;
  decode_tok_s?: number | null;
}

export interface Stats {
  engine: EngineKv | null;
  gpu: GpuStats | null;
  cpu: { util: number | null; perf_pct: number | null } | null;
  fan: { cpu_temp_c: number | null; fan1_rpm: number | null; fan2_rpm: number | null } | null;
  memory?: { used_bytes: number; total_bytes: number } | null;
  disk?: { read_bytes_s: number | null; write_bytes_s: number | null; busy_pct: number | null } | null;
  engine_up: boolean;
  ts: number;
  kv_hit_rate: number;
  counters: { requests: number; prompt_tokens: number; completion_tokens: number };
  live_requests?: {
    active: LiveRequestRecord | null;
    queued: LiveRequestRecord[];
    recent: LiveRequestRecord[];
  } | null;
  engine_proc?: {
    running: boolean;
    pid: number | null;
    uptime_s: number;
    external?: boolean;
    /** True when the proxy itself started the process (it may stop and restart it). */
    managed?: boolean;
  };
  /** The proxy's stored engine config. `null` in external mode: it describes no live process. */
  config?: ProxyConfig | null;
  /** True when the engine is started outside the proxy (STRATA_EXTERNAL_ENGINE=1). */
  external?: boolean;
  /** "proxy" when the proxy manages the engine, "external" when someone else does. */
  config_source?: "proxy" | "external";
  /** "qwen4", "inkling", or null when nothing is known. */
  engine_family?: ModelFamily | null;
  /** The proxy's temperature / power guard (managed mode only). */
  guard?: GuardState | null;
  /** True when Level 2 idle sleep stopped the engine to free 100% of VRAM and RAM. */
  idle_sleeping?: boolean;
  /** True while an incoming request is waking an idle-sleeping engine. */
  waking?: boolean;
  /** Why `GET /api/models` failed (unreadable folder, no config), or null. */
  models_error?: string | null;
  engine_port?: number;
  engine_base?: string;
  /** The engine's own /v1/models answer; only fetched in external mode. */
  models?: ModelList | null;
  derived: {
    moe_gpu_pct: number;
    df2_accept_pct: number;
    context_pct: number;
    vram_used_mib?: number | null;
  };
}

/** Per-request MTP: "default" leaves the server's own setting alone. */
export type MtpMode = "default" | "on" | "off";

/**
 * The sampling choices Studio sends. Everything else the model card fixes lives in
 * `fixedSampling` (lib/sampling.ts), so no other value can be sent by accident.
 */
export interface Params {
  temperature: number;
  max_tokens: number;
  /** -1 means "pick a fresh seed for every request". The UI never sends -1. */
  seed: number;
  /** The Qwen4 model's own four levels; inkling has none (always "none"). */
  reasoning_effort: Effort;
  mtp: MtpMode;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  createdAt: number;
  timings?: { prefill_ms: number; decode_ms: number; tps: number; drafted: number; accepted: number; cached: number; promptTokens?: number; prefillTps?: number };
  streaming?: boolean;
  /** The reader pressed Stop; the answer is partial (or empty). */
  stopped?: boolean;
  error?: string;
}

export interface Session {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

export interface BenchRun {
  id: string;
  label: string;
  promptTokens: number;
  completionTokens: number;
  prefillMs: number;
  decodeMs: number;
  tps: number;
  prefillTps: number;
  drafted: number;
  accepted: number;
  cached: number;
  effort: string;
  at: number;
}

/**
 * The Qwen4 model card's reasoning levels, in the words its template and its API use:
 * Off, Low, High, X-High. `Minimal` and `Medium` are not levels of this model.
 */
export const EFFORTS = ["none", "low", "high", "xhigh"] as const;

export type Effort = (typeof EFFORTS)[number];

/* ------------------------------------------------------------------ *
 * Models on disk (`GET /api/models`, proxy issue #97)
 * ------------------------------------------------------------------ */

export type ModelFamily = "qwen4" | "inkling";

export interface StudioModel {
  /** sha1 of the path, from the proxy. */
  id: string;
  /** File name without `.gguf`. */
  name: string;
  path: string;
  family: ModelFamily;
  size_bytes: number;
  /** Seconds since the epoch, 0 when unknown. */
  modified: number;
  /** Qwen4 only: whether the `.ple-*.bin` page file exists next to the model. */
  sidecar: boolean | null;
}

export interface ModelsResponse {
  models: StudioModel[];
  dirs: string[];
  error: string | null;
}

/* ------------------------------------------------------------------ *
 * Proxy config (`GET /api/config`, proxy issue #97)
 * ------------------------------------------------------------------ */

export interface Qwen4Config {
  model: string;
  max_context: number;
  kv: string;
  mtp: boolean;
  threads: number;
  /** 0 = the engine's own default. */
  expert_cache_gb: number;
  /** 0 = the engine's own default. */
  host_cache_gb: number;
  /** Hard total model RAM budget in GB (0 = automatic). */
  ram_limit_gb: number;
  /** Hard total model VRAM budget in GB (0 = automatic). */
  vram_limit_gb: number;
  /** Minimum system RAM headroom (GB) kept free while locking experts. */
  ram_keep_free_gb: number;
  /** Level 1 idle soft-sleep: release locked experts & shrink host KV after N idle seconds (0 = off). */
  idle_ram_release_s: number;
  /** Level 2 deep idle sleep: stop engine to free all VRAM+RAM after N idle seconds (0 = off). */
  idle_sleep_s: number;
  /** SSD session cache folder (empty = off). */
  kv_disk_dir: string;
  /** SSD session cache LRU budget in GB. */
  kv_disk_gb: number;
  env: Record<string, string>;
}

/** The flat Inkling keys of the proxy config, unchanged from before the Qwen4 engine. */
export interface InklingConfig {
  model: string;
  draft_model: string;
  use_df2: boolean;
  use_zha: boolean;
  zha: string;
  kv: string;
  max_context: number;
  zha_pool: number;
  zha_max_sel: number;
  vram_reserve_mib: number;
  tail_skip: number;
  prefill_batch: number;
  threads: number;
  gpu_experts: number;
  expert_swaps: boolean;
  loop_bf16: boolean;
  attn_requant: string;
  max_draft: number;
  draft_conf: number;
}

export interface ProxyConfig extends InklingConfig {
  engine: ModelFamily;
  model_dirs: string[];
  autostart: boolean;
  qwen4: Qwen4Config;
}

/* ------------------------------------------------------------------ *
 * Guard (`/api/stats.guard`, proxy issue #97)
 * ------------------------------------------------------------------ */

export interface GuardStopReason {
  what: "cpu" | "gpu" | "charger";
  detail?: string;
  /** Seconds since the epoch. */
  at?: number;
}

export interface GuardState {
  cpu_c?: number | null;
  gpu_c?: number | null;
  ac_online?: boolean | null;
  ac_blips?: number;
  auto_restart?: "on" | "paused";
  stop_reason?: GuardStopReason | null;
}
