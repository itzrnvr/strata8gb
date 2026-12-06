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
  dflash2_accepted: number;
  dflash2_rounds: number;
  /* Fields the Qwen4 server adds on top of the Inkling status (absent = unsupported). */
  status?: string;
  model?: string;
  busy?: boolean;
  mtp?: boolean;
  requests?: number;
  total_prompt_tokens?: number;
  total_completion_tokens?: number;
  last_request?: string;
  basin_enabled?: boolean;
  basin_blocks_built?: number;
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

export interface EngineConfig {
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
  autostart?: boolean;
}

export interface Stats {
  engine: EngineKv | null;
  gpu: GpuStats | null;
  cpu: { util: number | null; perf_pct: number | null } | null;
  fan: { cpu_temp_c: number | null; fan1_rpm: number | null; fan2_rpm: number | null } | null;
  engine_up: boolean;
  ts: number;
  kv_hit_rate: number;
  counters: { requests: number; prompt_tokens: number; completion_tokens: number };
  engine_proc?: { running: boolean; pid: number | null; uptime_s: number; external?: boolean };
  /** The proxy's stored engine config. `null` in external mode: it describes no live process. */
  config?: EngineConfig | null;
  /** True when the engine is started outside the proxy (STRATA_EXTERNAL_ENGINE=1). */
  external?: boolean;
  /** "proxy" when the proxy manages the engine, "external" when someone else does. */
  config_source?: "proxy" | "external";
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

export interface Params {
  temperature: number;
  top_k: number;
  top_p: number;
  max_tokens: number;
  seed: number;
  reasoning_effort: string;
  enable_thinking: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  createdAt: number;
  timings?: { prefill_ms: number; decode_ms: number; tps: number; drafted: number; accepted: number; cached: number };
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

export const EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh"] as const;

export const DEFAULT_PARAMS: Params = {
  temperature: 0,
  top_k: 1,
  top_p: 1,
  max_tokens: 512,
  seed: 42,
  reasoning_effort: "high",
  enable_thinking: true,
};
