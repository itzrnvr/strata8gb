import type { ReactNode } from "react"
import { cn } from "cn"
import {
  Boxes,
  ChartLine,
  CircleExclamationPoint,
  Cpu,
  Database,
  Layers,
  Zap,
} from "lucide-react"
import { Badge } from "./ui/badge"
import { ScrollArea } from "./ui/scroll-area"
import { MeterBar, MiniArea, Section, StatTile } from "./metrics"
import type { MetricTone } from "./metrics"
import { useStudio } from "../lib/store"
import { useEngineInfo } from "../lib/engineInfo"
import type { Phase } from "../lib/types"

const PHASE_BADGE: Record<Phase, { label: string; className: string }> = {
  idle: { label: "Idle", className: "border-border/60 bg-muted/60 text-muted-foreground" },
  prefill: { label: "Prefill", className: "border-warning/40 bg-warning/10 text-warning" },
  decode: { label: "Decode", className: "border-primary/40 bg-primary/10 text-primary" },
}

const MIB = 1024 * 1024

function Dash() {
  return <span className="text-muted-foreground">—</span>
}

/** Null-safe number. Missing readings render as a dash, never as 0. */
function num(v: number | null | undefined, digits = 0): ReactNode {
  if (v == null || !Number.isFinite(v)) return <Dash />
  return digits > 0 ? v.toFixed(digits) : Math.round(v).toLocaleString("en-US")
}

/** Megabytes read as whole units once they pass 100 MiB. */
function mib(v: number | null | undefined): ReactNode {
  if (v == null || !Number.isFinite(v)) return <Dash />
  return v >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(1)
}

/** Large counters are folded; the exact value stays visible on the sub line. */
function compact(v: number | null | undefined): { short: ReactNode; exact?: string } {
  if (v == null || !Number.isFinite(v)) return { short: <Dash /> }
  const exact = Math.round(v).toLocaleString("en-US")
  const abs = Math.abs(v)
  if (abs >= 1_000_000) return { short: `${(v / 1_000_000).toFixed(1)}M`, exact }
  if (abs >= 10_000) return { short: `${(v / 1000).toFixed(1)}k`, exact }
  return { short: exact }
}

function tempTone(c: number | null | undefined, warn: number, danger: number): MetricTone {
  if (c == null || !Number.isFinite(c)) return "default"
  if (c > danger) return "danger"
  if (c > warn) return "warning"
  return "default"
}

export function ObservabilityRail() {
  const stats = useStudio((s) => s.stats)
  const phase = useStudio((s) => s.phase)
  const liveTps = useStudio((s) => s.liveTps)
  const tpsHistory = useStudio((s) => s.tpsHistory)
  const engineUp = useStudio((s) => s.engineUp)

  const engine = stats?.engine ?? null
  const gpu = stats?.gpu ?? null
  const cpu = stats?.cpu ?? null
  const fan = stats?.fan ?? null
  const derived = stats?.derived ?? null
  const info = useEngineInfo()

  const offline = !engineUp || stats?.engine_up === false
  const phaseBadge = PHASE_BADGE[phase]
  // Capability, not value: an engine that keeps no session cache must not show four permanent zeros.
  const sessionCache = info.supportsSessionCache

  // Context
  const pos = engine?.pos ?? null
  const maxContext = engine?.max_context ?? null
  const contextPct = derived?.context_pct ?? null
  const contextTone: MetricTone = contextPct != null && contextPct >= 90 ? "warning" : "default"
  const contextLeft =
    maxContext != null && pos != null ? Math.max(0, maxContext - pos) : null

  // KV cache
  const hitRatePct = stats ? stats.kv_hit_rate * 100 : null
  const hitTone: MetricTone = hitRatePct != null && hitRatePct > 0 ? "success" : "default"
  const prefixHits = compact(engine?.prefix_hits)
  const tokensSaved = compact(engine?.prefix_tokens_saved)
  const parkedSessions = engine?.parked_sessions.length ?? null
  const checkpoints = engine?.checkpoints.length ?? null
  const kvVramMib = engine ? engine.kv_vram_bytes / MIB : null
  const kvHostMib = engine ? engine.kv_host_bytes / MIB : null

  // MoE
  const moeSlots = engine?.moe_gpu_slots ?? null
  const moeExperts = engine?.moe_total_experts ?? null
  const moePct = derived?.moe_gpu_pct ?? null

  // DFlash2
  const acceptPct = derived?.df2_accept_pct ?? null
  const dflash2Enabled = engine?.dflash2_enabled ?? false

  // Hardware
  const gpuTempTone = tempTone(gpu?.temp_c, 80, 83)
  const cpuTempTone = tempTone(fan?.cpu_temp_c, 85, 88)
  const cpuPerf = cpu?.perf_pct ?? null
  const cpuPerfTone: MetricTone = cpuPerf != null && cpuPerf < 90 ? "warning" : "default"

  return (
    <aside className="flex h-full min-h-0 w-full flex-col">
      <ScrollArea className="h-full min-h-0 flex-1">
        <div className="flex flex-col gap-4 p-4">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
              Observability
            </span>
          </div>

          {/* Run ------------------------------------------------------------ */}
          <Section
            title="Run"
            icon={<ChartLine />}
            right={
              <Badge variant="outline" className={cn("gap-1.5", phaseBadge.className)}>
                <span className="size-1.5 rounded-full bg-current" />
                {phaseBadge.label}
              </Badge>
            }
          >
            {offline ? (
              <Badge variant="destructive" className="w-full justify-start gap-1.5">
                <CircleExclamationPoint />
                Engine offline
              </Badge>
            ) : null}

            <div>
              <div className="text-[11px] uppercase tracking-wider text-muted-foreground">
                Live throughput
              </div>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span
                  className={cn(
                    "metric text-3xl leading-none",
                    phase === "decode" ? "text-primary" : "text-foreground",
                  )}
                >
                  {liveTps.toFixed(1)}
                </span>
                <span className="text-[11px] text-muted-foreground">tok/s</span>
              </div>
            </div>

            <div className="flex flex-col gap-1.5">
              <MiniArea data={tpsHistory} height={64} />
              <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span>Throughput over time</span>
                <span className="metric">{tpsHistory.length} samples</span>
              </div>
            </div>
          </Section>

          {/* Context -------------------------------------------------------- */}
          <Section
            title="Context"
            icon={<Layers />}
            right={
              engine ? (
                <Badge
                  variant="outline"
                  className="metric gap-1 border-border/60 bg-muted/60 text-muted-foreground"
                >
                  {engine.kv_format}
                </Badge>
              ) : null
            }
          >
            <MeterBar
              value={pos ?? 0}
              max={maxContext ?? 0}
              percent={contextPct ?? undefined}
              tone={contextTone}
              label="pos / max_context"
              detail={
                maxContext
                  ? `${num(pos)} / ${num(maxContext)}`
                  : undefined
              }
            />
            <div className="grid grid-cols-2 gap-x-3 gap-y-3">
              <StatTile label="Active tokens" value={num(engine?.active_tokens)} />
              <StatTile label="Context left" value={num(contextLeft)} unit="tok" />
            </div>
          </Section>

          {/* KV cache ------------------------------------------------------- */}
          <Section title="KV cache" icon={<Database />}>
            <div className="grid grid-cols-2 gap-x-3 gap-y-3">
              {sessionCache ? (
                <StatTile label="Hit rate" value={num(hitRatePct, 1)} unit="%" tone={hitTone} />
              ) : null}
              {sessionCache ? (
                <StatTile
                  label="Prefix hits"
                  value={prefixHits.short}
                  sub={prefixHits.exact ? `${prefixHits.exact} hits` : undefined}
                />
              ) : null}
              {sessionCache ? (
                <StatTile
                  label="Tokens saved"
                  value={tokensSaved.short}
                  sub={tokensSaved.exact ? `${tokensSaved.exact} tokens` : undefined}
                />
              ) : null}
              {sessionCache ? <StatTile label="Parked sessions" value={num(parkedSessions)} /> : null}
              {sessionCache ? <StatTile label="Checkpoints" value={num(checkpoints)} /> : null}
              {kvVramMib != null && kvVramMib > 0 ? (
                <StatTile
                  label="KV VRAM"
                  value={mib(kvVramMib)}
                  unit="MiB"
                  sub={kvHostMib != null && kvHostMib > 0 ? `host ${mib(kvHostMib)} MiB` : undefined}
                />
              ) : kvHostMib != null && kvHostMib > 0 ? (
                <StatTile label="KV host" value={mib(kvHostMib)} unit="MiB" />
              ) : null}
            </div>
            {!sessionCache ? (
              <p className="text-[11px] leading-tight text-muted-foreground">
                This engine reports no prefix cache, parked sessions or checkpoints.
              </p>
            ) : null}
          </Section>

          {/* MoE experts ---------------------------------------------------- */}
          <Section title="MoE experts" icon={<Boxes />}>
            <MeterBar
              value={moeSlots ?? 0}
              max={moeExperts ?? 0}
              percent={moePct ?? undefined}
              label={info.mtpReported ? "resident experts" : "gpu_slots / total_experts"}
              detail={moeExperts ? `${num(moeSlots)} / ${num(moeExperts)}` : undefined}
            />
            <div className="grid grid-cols-2 gap-x-3 gap-y-3">
              {info.mtpReported ? null : (
                <StatTile label="Expert swaps" value={num(engine?.moe_swaps)} />
              )}
              <StatTile label="GPU slots" value={num(moeSlots)} />
            </div>
          </Section>

          {/* DFlash2 -------------------------------------------------------- */}
          <Section
            title={info.mtpReported ? "MTP drafting" : "DFlash2"}
            icon={<Zap />}
            right={
              engine ? (
                <Badge
                  variant="outline"
                  className={cn(
                    "gap-1.5 border-border/60 bg-muted/60",
                    dflash2Enabled ? "text-foreground" : "text-muted-foreground",
                  )}
                >
                  {dflash2Enabled ? "Enabled" : "Off"}
                </Badge>
              ) : null
            }
          >
            <div className="grid grid-cols-2 gap-x-3 gap-y-3">
              <StatTile
                label="Accept rate"
                value={num(acceptPct, 1)}
                unit="%"
                tone={dflash2Enabled ? "accent" : "default"}
              />
              <StatTile label="Drafts" value={num(engine?.dflash2_drafts)} />
              <StatTile label="Accepted" value={num(engine?.dflash2_accepted)} />
              {engine && engine.dflash2_rounds !== engine.dflash2_drafts ? (
                <StatTile label="Rounds" value={num(engine.dflash2_rounds)} />
              ) : null}
            </div>
          </Section>

          {/* Hardware ------------------------------------------------------- */}
          <Section title="Hardware" icon={<Cpu />}>
            <div className="grid grid-cols-2 gap-x-3 gap-y-3">
              <StatTile label="GPU util" value={num(gpu?.util)} unit="%" />
              <StatTile label="GPU temp" value={num(gpu?.temp_c)} unit="°C" tone={gpuTempTone} />
              <StatTile
                label="VRAM used"
                value={num(gpu?.mem_used_mib)}
                unit="MiB"
                sub={gpu ? `${num(gpu.mem_free_mib)} MiB free` : undefined}
              />
              <StatTile label="GPU power" value={num(gpu?.power_w)} unit="W" />
              <StatTile label="CPU util" value={num(cpu?.util)} unit="%" />
              <StatTile label="CPU perf" value={num(cpuPerf)} unit="%" tone={cpuPerfTone} />
              <StatTile label="CPU temp" value={num(fan?.cpu_temp_c)} unit="°C" tone={cpuTempTone} />
              <StatTile
                label="Fan 1"
                value={num(fan?.fan1_rpm)}
                unit="rpm"
                sub={fan ? `fan 2 ${num(fan.fan2_rpm)} rpm` : undefined}
              />
            </div>
          </Section>
        </div>
      </ScrollArea>
    </aside>
  )
}

export default ObservabilityRail
