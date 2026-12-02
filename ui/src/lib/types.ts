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
  engine_proc?: { running: boolean; pid: number | null; uptime_s: number };
  config?: EngineConfig;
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
