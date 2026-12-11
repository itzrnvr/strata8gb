import type { Qwen4Config } from "./types.ts";

export interface HardwareCapacity {
  totalVramGb: number;
  totalRamGb: number;
}

export type ResourceProfileId = "gamedev" | "balanced" | "max";

export interface ResourceProfile {
  id: ResourceProfileId;
  label: string;
  subtitle: string;
  patch: Partial<Qwen4Config>;
}

/**
 * One-click hardware budget profiles (never touch sampling parameters).
 * Designed around leaving headroom on the 8 GB VRAM / 32 GB RAM PC.
 */
export const RESOURCE_PROFILES: readonly ResourceProfile[] = [
  {
    id: "gamedev",
    label: "Game Dev Safe",
    subtitle: "4 GB VRAM · 14 GB RAM · auto-sleep",
    patch: {
      vram_limit_gb: 4,
      ram_limit_gb: 14,
      ram_keep_free_gb: 4,
      idle_ram_release_s: 120,
      idle_sleep_s: 300,
      kv: "nvfp4c",
    },
  },
  {
    id: "balanced",
    label: "Balanced",
    subtitle: "5.5 GB VRAM · 18 GB RAM · 5m sleep",
    patch: {
      vram_limit_gb: 5.5,
      ram_limit_gb: 18,
      ram_keep_free_gb: 4,
      idle_ram_release_s: 180,
      idle_sleep_s: 300,
    },
  },
  {
    id: "max",
    label: "Max Speed",
    subtitle: "Auto VRAM · Auto RAM · stay awake",
    patch: {
      vram_limit_gb: 0,
      ram_limit_gb: 0,
      ram_keep_free_gb: 4,
      idle_ram_release_s: 0,
      idle_sleep_s: 0,
    },
  },
];

export function matchingResourceProfile(q: Qwen4Config): ResourceProfileId | "custom" {
  for (const p of RESOURCE_PROFILES) {
    const t = p.patch;
    if (
      q.vram_limit_gb === t.vram_limit_gb &&
      q.ram_limit_gb === t.ram_limit_gb &&
      q.idle_ram_release_s === t.idle_ram_release_s &&
      q.idle_sleep_s === t.idle_sleep_s &&
      (t.kv === undefined || q.kv === t.kv)
    ) {
      return p.id;
    }
  }
  return "custom";
}

export const IDLE_RAM_OPTIONS: readonly { label: string; seconds: number }[] = [
  { label: "Off", seconds: 0 },
  { label: "1 min", seconds: 60 },
  { label: "2 min", seconds: 120 },
  { label: "5 min", seconds: 300 },
  { label: "10 min", seconds: 600 },
];

export const IDLE_SLEEP_OPTIONS: readonly { label: string; seconds: number }[] = [
  { label: "Off", seconds: 0 },
  { label: "2 min", seconds: 120 },
  { label: "5 min", seconds: 300 },
  { label: "10 min", seconds: 600 },
  { label: "15 min", seconds: 900 },
  { label: "30 min", seconds: 1800 },
];

export function formatIdleDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "Off";
  if (seconds % 60 === 0) return `${seconds / 60} min`;
  return `${Math.round(seconds)} s`;
}

/** Exact KV bytes/token matching `src/qwen4.rs` (`n_attn = 10`, `n_head_kv = 2`, `head_dim = 256`). */
export function kvBytesPerToken(kv: string): number {
  switch (kv) {
    case "f16":
    case "fp16":
      return 20480;
    case "q8_0":
      return 10880;
    case "fp8":
      return 10240;
    case "k8v4":
      return 8320;
    case "nvfp4c":
      return 6400;
    case "q4_0":
      return 5760;
    default:
      return 10880;
  }
}

export interface ResourceEstimate {
  effectiveVramGb: number;
  denseVramGb: number;
  workspaceVramGb: number;
  vramExpertsGb: number;
  approxVramSlots: number;
  freeVramGb: number;
  pkInHost: boolean;
  effectiveRamGb: number;
  kvStartGb: number;
  kvFullGb: number;
  lockedExpertsFullGb: number;
  freeRamGb: number;
  vramWarning: string | null;
  ramWarning: string | null;
  suggestNvfp4c: boolean;
}

/**
 * Estimates VRAM & RAM footprint for Qwen4-35B-A3B under the configured limits,
 * matching `plan_vram_budget` and `ram_expert_lock_budget` in `src/qwen4.rs`.
 */
export function estimateQwen4Resources(
  q: Qwen4Config,
  hw: HardwareCapacity = { totalVramGb: 8, totalRamGb: 32 },
): ResourceEstimate {
  const maxCtx = Math.max(1024, q.max_context || 0);
  const kvBpt = kvBytesPerToken(q.kv);
  const pkBytes = 10 * (Math.floor(maxCtx / 4) + 1) * 128 * 2;
  const pkGb = pkBytes / 1e9;

  const denseVramGb = 2.95; // 2.50 GB dense weights + ~0.45 GB CUDA ctx/margin
  const effectiveVramGb =
    q.vram_limit_gb > 0 ? q.vram_limit_gb : Math.max(4, hw.totalVramGb - 0.5);

  const pkEnv = q.env?.QWEN4_PK_HOST;
  const pkInHost =
    pkEnv === "1" ||
    (pkEnv !== "0" && q.vram_limit_gb > 0 && q.vram_limit_gb - denseVramGb - pkGb < 1.2);

  const baseWorkspace = effectiveVramGb <= 4.5 ? 0.38 : 0.55;
  const workspaceVramGb = baseWorkspace + (pkInHost ? 0 : pkGb);
  const vramExpertsGb = Math.max(0, effectiveVramGb - denseVramGb - workspaceVramGb);
  const approxVramSlots = Math.round((vramExpertsGb * 1e9) / 1_900_000);
  const freeVramGb = Math.max(0, hw.totalVramGb - effectiveVramGb);

  const fixedRamGb = 0.49; // pinned runtime + PLE cache
  const startCtx = Math.min(maxCtx, 65536);
  const kvStartGb =
    (startCtx * kvBpt) / 1e9 +
    (pkInHost ? (startCtx / maxCtx) * pkGb : 0) +
    fixedRamGb;
  const kvFullGb =
    (maxCtx * kvBpt) / 1e9 +
    (pkInHost ? pkGb : 0) +
    fixedRamGb;

  const effectiveRamGb =
    q.ram_limit_gb > 0
      ? q.ram_limit_gb
      : Math.min(hw.totalRamGb, Math.max(kvFullGb + 12, hw.totalRamGb - q.ram_keep_free_gb));

  const lockedExpertsFullGb = Math.min(18.8, Math.max(0, effectiveRamGb - kvFullGb));
  const freeRamGb = Math.max(0, hw.totalRamGb - effectiveRamGb);

  let vramWarning: string | null = null;
  if (q.vram_limit_gb > 0 && q.vram_limit_gb < 3.4) {
    vramWarning = "Qwen4-35B needs at least ~3.5 GB VRAM for dense weights and workspace.";
  }

  let ramWarning: string | null = null;
  if (q.ram_limit_gb > 0 && kvFullGb > q.ram_limit_gb) {
    ramWarning = `At full context, ${q.kv} KV + indexer needs ~${kvFullGb.toFixed(1)} GB RAM (exceeds your ${q.ram_limit_gb} GB limit).`;
  }

  const nvfp4cFullGb =
    (maxCtx * kvBytesPerToken("nvfp4c")) / 1e9 + (pkInHost ? pkGb : 0) + fixedRamGb;
  const suggestNvfp4c =
    ramWarning !== null &&
    q.kv !== "nvfp4c" &&
    q.kv !== "q4_0" &&
    nvfp4cFullGb <= q.ram_limit_gb;

  return {
    effectiveVramGb,
    denseVramGb,
    workspaceVramGb,
    vramExpertsGb,
    approxVramSlots,
    freeVramGb,
    pkInHost,
    effectiveRamGb,
    kvStartGb,
    kvFullGb,
    lockedExpertsFullGb,
    freeRamGb,
    vramWarning,
    ramWarning,
    suggestNvfp4c,
  };
}
