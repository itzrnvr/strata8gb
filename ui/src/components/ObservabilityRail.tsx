import { Activity, Cpu, Database, Gauge, Layers, Zap } from "lucide-react";
import { Badge } from "./ui/badge";
import { Card, Meter, MiniArea, Stat, compact, n } from "./metrics";
import { useStudio } from "../lib/store";
import { useEngineInfo } from "../lib/engineInfo";
import { cn } from "cn";
import type { Phase } from "../lib/types";

const PHASE: Record<Phase, { label: string; className: string }> = {
  idle: { label: "Idle", className: "border-border bg-muted text-muted-foreground" },
  prefill: { label: "Reading", className: "border-[var(--ds-border-warning)] bg-warning-tint text-warning" },
  decode: { label: "Writing", className: "border-line-accent bg-link-tint text-link-text" },
};

function tempTone(c: number | null | undefined, warn: number, danger: number) {
  if (c == null || !Number.isFinite(c)) return "default" as const;
  if (c > danger) return "danger" as const;
  if (c > warn) return "warning" as const;
  return "default" as const;
}

/** "K q8_0 / V q4_0" stays readable as a badge; both halves must survive. */
function kvShort(format: string | null | undefined): string | null {
  if (!format) return null;
  const m = /K\s*([\w.]+)\s*\/\s*V\s*([\w.]+)/i.exec(format);
  return m ? `K ${m[1]} · V ${m[2]}` : format;
}

/** "q8_0 / q4_0" for the stat; a mixed cache is never shown as its key half alone. */
function kvPair(format: string | null | undefined): string | null {
  if (!format) return null;
  const m = /K\s*([\w.]+)\s*\/\s*V\s*([\w.]+)/i.exec(format);
  return m ? `${m[1]} / ${m[2]}` : format;
}

export function ObservabilityRail() {
  const stats = useStudio((s) => s.stats);
  const phase = useStudio((s) => s.phase);
  const liveTps = useStudio((s) => s.liveTps);
  const tpsHistory = useStudio((s) => s.tpsHistory);
  const engineUp = useStudio((s) => s.engineUp);
  const info = useEngineInfo();

  const engine = stats?.engine ?? null;
  const gpu = stats?.gpu ?? null;
  const cpu = stats?.cpu ?? null;
  const fan = stats?.fan ?? null;
  const derived = stats?.derived ?? null;
  const offline = !engineUp || stats?.engine_up === false;

  const lastSample = tpsHistory.length > 0 ? tpsHistory[tpsHistory.length - 1].tps : null;
  // Only a decode phase produces tokens per second; prefill has no rate to show yet.
  const speed = phase === "decode" ? liveTps : lastSample;
  const acceptPct = engine ? (derived?.df2_accept_pct ?? null) : null;
  const drafts = engine?.dflash2_drafts ?? null;
  const accepted = engine?.dflash2_accepted ?? null;
  const draftingEnabled = info.mtpReported ? info.mtp : engine?.dflash2_enabled;
  const moePct = derived?.moe_gpu_pct ?? null;
  const contextPct = derived?.context_pct ?? null;
  const kv = kvShort(engine?.kv_format ?? info.kvFormat);
  const freeTok = engine && engine.max_context > 0 ? Math.max(0, engine.max_context - engine.pos) : null;

  return (
    <aside className="flex h-full min-h-0 w-full flex-col" aria-label="Engine metrics">
      <div className="flex h-11 shrink-0 items-center justify-between gap-2 border-b border-border px-4">
        <span className="text-[12px] font-medium text-muted-foreground">Metrics</span>
        <Badge variant="secondary" className={cn("gap-1.5 text-[12px]", PHASE[phase].className)}>
          <span className="size-1.5 rounded-full bg-current" />
          {PHASE[phase].label}
        </Badge>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <div className="flex flex-col gap-2.5 p-3">
          {offline ? (
            <Card title="Engine" icon={<Activity />}>
              <p className="text-[13px] leading-relaxed text-muted-foreground">
                {info.displayName ?? "The engine"} is not answering. Metrics resume by themselves when it comes back.
              </p>
            </Card>
          ) : (
            <>
              {/* Speed ------------------------------------------------------ */}
              <Card
                title="Speed"
                icon={<Gauge />}
                right={
                  <span className="metric text-[12px] text-[var(--ds-text-secondary)]">
                    {phase !== "idle" ? "live" : lastSample != null ? "last" : ""}
                  </span>
                }
              >
                <div className="flex min-h-[34px] items-baseline gap-1.5">
                  {phase === "prefill" ? (
                    <span className="flex items-center gap-1.5 text-[13px] text-warning">
                      <span className="size-1.5 animate-pulse rounded-full bg-warning" />
                      reading the prompt…
                    </span>
                  ) : (
                    <>
                      <span
                        className={cn(
                          "metric text-[30px] leading-none tracking-tight",
                          phase === "decode" ? "text-link-text" : "text-foreground",
                        )}
                      >
                        {speed != null ? speed.toFixed(1) : "—"}
                      </span>
                      {speed != null ? <span className="text-[12px] text-muted-foreground">tok/s</span> : null}
                    </>
                  )}
                </div>
                <MiniArea data={tpsHistory} />
                {engine?.last_request ? (
                  <p
                    className="line-clamp-2 border-t border-border pt-2 text-[12px] leading-relaxed text-[var(--ds-text-secondary)]"
                    title={engine.last_request}
                  >
                    {engine.last_request}
                  </p>
                ) : null}
                <div className="grid grid-cols-2 gap-x-3 gap-y-2">
                  <Stat label="Requests" value={n(engine?.requests ?? stats?.counters?.requests)} />
                  <Stat
                    label="Tokens out"
                    value={compact(engine?.total_completion_tokens ?? stats?.counters?.completion_tokens)}
                  />
                </div>
              </Card>

              {/* Context ---------------------------------------------------- */}
              <Card
                title="Context"
                icon={<Layers />}
                right={
                  kv ? (
                    <Badge variant="outline" className="border-border text-[11px] font-normal text-muted-foreground">
                      {kv}
                    </Badge>
                  ) : null
                }
              >
                <Meter
                  value={engine?.pos}
                  max={engine?.max_context}
                  percent={contextPct}
                  label="Context used"
                  detail={engine ? `${n(engine.pos) ?? "—"} / ${n(engine.max_context) ?? "—"}` : null}
                  tone={contextPct != null && contextPct >= 90 ? "warning" : "default"}
                />
                <div className="grid grid-cols-2 gap-x-3 gap-y-2">
                  <Stat label="Free" value={freeTok != null ? `${compact(freeTok)} tok` : null} />
                  <Stat
                    label="KV cache"
                    value={kvPair(engine?.kv_format ?? info.kvFormat)}
                    sub="keys / values"
                  />
                </div>
              </Card>

              {/* Engine ----------------------------------------------------- */}
              <Card title="Engine" icon={<Cpu />}>
                <Meter
                  value={engine?.moe_gpu_slots}
                  max={engine?.moe_total_experts}
                  percent={moePct}
                  label="Experts in VRAM"
                  detail={
                    engine ? `${n(engine.moe_gpu_slots)} / ${n(engine.moe_total_experts)}` : null
                  }
                  tone="accent"
                />

                {info.mtpReported || drafts ? (
                  <div className="flex items-end justify-between gap-3 border-t border-border pt-2.5">
                    <Stat
                      label={info.mtpReported ? "MTP acceptance" : "Draft acceptance"}
                      value={acceptPct != null ? `${acceptPct.toFixed(1)}%` : null}
                      sub={drafts ? `${n(accepted) ?? "0"} of ${n(drafts)} drafts` : null}
                      tone={acceptPct != null && acceptPct >= 50 ? "success" : "default"}
                    />
                    <Badge
                      variant="outline"
                      className={cn("mb-0.5 border-border text-[11px]", draftingEnabled ? "text-success" : "text-muted-foreground")}
                    >
                      {info.mtpReported ? "MTP" : "Drafting"} {draftingEnabled ? "on" : "off"}
                    </Badge>
                  </div>
                ) : null}

                <div className="grid grid-cols-2 gap-x-3 gap-y-2.5 border-t border-border pt-2.5">
                  <Stat
                    label="GPU"
                    value={gpu ? `${Math.round(gpu.temp_c)} °C` : null}
                    sub={gpu ? `${Math.round(gpu.power_w)} W · ${Math.round(gpu.util)}% load` : null}
                    tone={tempTone(gpu?.temp_c, 80, 83)}
                  />
                  <Stat
                    label="CPU"
                    value={fan?.cpu_temp_c != null ? `${Math.round(fan.cpu_temp_c)} °C` : null}
                    sub={cpu?.util != null ? `${Math.round(cpu.util)}% load` : null}
                    tone={tempTone(fan?.cpu_temp_c, 85, 88)}
                  />
                  <Stat
                    label="VRAM"
                    value={gpu ? `${(gpu.mem_used_mib / 1024).toFixed(1)} GB` : null}
                    sub={gpu ? `${(gpu.mem_free_mib / 1024).toFixed(1)} GB free` : null}
                  />
                  <Stat
                    label="Fans"
                    value={
                      fan?.fan1_rpm != null
                        ? `${compact(fan.fan1_rpm)}${fan.fan2_rpm != null ? ` / ${compact(fan.fan2_rpm)}` : ""}`
                        : null
                    }
                    sub={fan?.fan2_rpm != null ? "left / right rpm" : "rpm"}
                  />
                </div>
              </Card>

              {/* Reusable KV cache — only engines that keep one ---------------- */}
              {info.supportsSessionCache ? (
                <Card title="Reuse" icon={<Database />}>
                  <div className="grid grid-cols-2 gap-x-3 gap-y-2.5">
                    <Stat
                      label="Prefix hit rate"
                      value={stats ? `${(stats.kv_hit_rate * 100).toFixed(1)}%` : null}
                      tone={stats && stats.kv_hit_rate > 0 ? "success" : "default"}
                    />
                    <Stat label="Prefix hits" value={n(engine?.prefix_hits)} />
                    <Stat label="Tokens saved" value={compact(engine?.prefix_tokens_saved)} />
                    <Stat label="Parked sessions" value={n(engine?.parked_sessions.length)} />
                    <Stat label="Checkpoints" value={n(engine?.checkpoints.length)} />
                  </div>
                </Card>
              ) : null}

              <p className="flex items-center gap-1.5 px-1 pt-0.5 text-[11px] text-[var(--ds-text-muted)]">
                <Zap className="size-3" />
                Polls every 1.5 s
              </p>
            </>
          )}
        </div>
      </div>
    </aside>
  );
}

export default ObservabilityRail;
