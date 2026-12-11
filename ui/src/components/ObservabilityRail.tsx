import { ChevronDown, Cpu, Database, Gauge, HardDrive, Layers } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { ModelMenu } from "./ModelMenu";
import { Card, Meter, MiniArea, Stat, compact, n } from "./metrics";
import { ResetSamplingButton, SamplingControls } from "./SamplingControls";
import { useStudio } from "../lib/store";
import { useEngineInfo } from "../lib/engineInfo";

const gib = (value?: number | null, decimals = 2) => value == null ? "—" : `${(value / 1024 ** 3).toFixed(decimals)} GiB`;
const rate = (value?: number | null) => {
  if (value == null || !Number.isFinite(value) || value <= 0) return "—";
  if (value > 1_000_000) return "Cached";
  if (value >= 100_000) return `${(value / 1000).toFixed(0)}k tok/s`;
  if (value >= 10_000) return `${(value / 1000).toFixed(1)}k tok/s`;
  return `${value.toFixed(1)} tok/s`;
};
const io = (value?: number | null) => value == null ? "—" : `${(value / 1024 ** 2).toFixed(1)} MiB/s`;
const rpm = (value?: number | null) => value == null ? "—" : `${value.toLocaleString()} rpm`;

export function ObservabilityRail({ onManage, samplingRequest = 0 }: { onManage?: () => void; samplingRequest?: number }) {
  const [showSampling, setShowSampling] = useState(false);
  const [showMetrics, setShowMetrics] = useState(true);
  const samplingId = useId();
  const metricsId = useId();
  const samplingSection = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!samplingRequest) return;
    setShowSampling(true);
    const frame = requestAnimationFrame(() => samplingSection.current?.scrollIntoView({ block: "start" }));
    return () => cancelAnimationFrame(frame);
  }, [samplingRequest]);
  const stats = useStudio((s) => s.stats);
  const phase = useStudio((s) => s.phase);
  const liveTps = useStudio((s) => s.liveTps);
  const tpsHistory = useStudio((s) => s.tpsHistory);
  const timings = useStudio((s) => s.sessions.find((session) => session.id === s.activeId)?.messages.findLast((message) => message.timings)?.timings);
  const info = useEngineInfo();

  const engine = stats?.engine;
  const gpu = stats?.gpu;
  const fan = stats?.fan;
  const cpuTemp = fan?.cpu_temp_c ?? stats?.guard?.cpu_c;
  const memory = stats?.memory;
  const disk = stats?.disk;
  const lastRequest = engine?.last_request?.match(/prefill [\d.]+s \((?:([\d.]+) tok\/s|cached)\).*?\(([\d.]+) tok\/s\)/);
  const lastPrefillCached = !!engine?.last_request?.includes("prefill ") && engine?.last_request?.includes("(cached)");
  const lastPrefill = lastRequest && lastRequest[1] ? Number(lastRequest[1]) : lastPrefillCached ? null : timings?.prefillTps;
  const lastDecode = lastRequest ? Number(lastRequest[2]) : timings?.tps;
  const bl = stats?.live_requests?.active ?? null;
  const effPhase =
    phase !== "idle"
      ? phase
      : bl?.state === "decode" || (engine?.busy && (engine.phase === "decode" || (engine.decode_pos ?? 0) > 0))
        ? "decode"
        : bl?.state === "prefill" || (engine?.busy && engine.phase === "prefill")
          ? "prefill"
          : "idle";
  const effLivePrefill =
    effPhase === "prefill"
      ? ((engine?.busy && (engine.prefill_tok_s ?? 0) > 0 ? engine.prefill_tok_s : null) ?? bl?.prefill_tok_s ?? null)
      : null;
  const effLiveTps =
    phase === "decode"
      ? liveTps
      : (engine?.busy && (engine.decode_tok_s ?? 0) > 0 ? engine.decode_tok_s! : (bl?.state === "decode" ? (bl.decode_tok_s ?? 0) : 0));
  const phaseLabel = !stats
    ? "Connecting"
    : stats.waking
      ? "Waking"
      : stats.idle_sleeping
        ? "Sleeping"
        : effPhase === "prefill"
          ? "Prefill"
          : effPhase === "decode"
            ? "Decode"
            : engine?.busy
              ? "Busy"
              : stats.engine_up
                ? engine?.idle_ram_released
                  ? "Idle (RAM freed)"
                  : "Idle"
                : "Offline";

  return (
    <aside className="h-full min-h-0 overflow-y-auto overscroll-contain" aria-label="Settings and metrics">
      <section ref={samplingSection} className="border-b border-border pt-10 md:pt-0">
        <h2>
          <button type="button" aria-expanded={showSampling} aria-controls={samplingId}
            onClick={() => setShowSampling((expanded) => !expanded)}
            className="flex min-h-11 w-full items-center gap-2 px-3.5 text-left text-sm font-medium hover:bg-muted">
            <ChevronDown aria-hidden className={`size-3.5 ${showSampling ? "" : "-rotate-90"}`} />
            Sampling
          </button>
        </h2>
        <div id={samplingId} hidden={!showSampling} role="region" aria-label="Sampling" className="space-y-3 px-3.5 pb-3.5">
          <div className="flex items-center justify-between gap-1">
            <ModelMenu side="bottom" onManage={onManage} />
            <ResetSamplingButton />
          </div>
          <SamplingControls showReasoning={false} />
        </div>
      </section>

      <section>
        <h2>
          <button type="button" aria-expanded={showMetrics} aria-controls={metricsId} aria-label="Metrics"
            onClick={() => setShowMetrics((expanded) => !expanded)}
            className="flex min-h-11 w-full items-center gap-2 px-3.5 text-left text-sm font-medium hover:bg-muted">
            <ChevronDown aria-hidden className={`size-3.5 ${showMetrics ? "" : "-rotate-90"}`} />
            Metrics
            <span className="ml-auto rounded-md bg-muted px-1.5 py-1 text-xs font-normal" role="status">{phaseLabel}</span>
          </button>
        </h2>
        <div id={metricsId} hidden={!showMetrics} role="region" aria-label="Metrics"
          className="space-y-2.5 px-3.5 pb-3.5 [&_.metric]:text-[13px] [&_.truncate]:whitespace-normal [&_.truncate]:wrap-anywhere">
          <Card title="Throughput" icon={<Gauge />}>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Last prefill" value={lastPrefillCached && !lastPrefill ? "Cached" : rate(lastPrefill)} />
              <Stat label="Last decode" value={rate(lastDecode)} />
              {effPhase === "prefill" && effLivePrefill != null && effLivePrefill > 0 && <Stat label="Live prefill" value={rate(effLivePrefill)} />}
              {effPhase === "decode" && effLiveTps > 0 && <Stat label="Live decode" value={rate(effLiveTps)} />}
              <Stat label="Requests" value={n(engine?.requests ?? stats?.counters?.requests)} />
              <Stat label="Tokens out" value={compact(engine?.total_completion_tokens ?? stats?.counters?.completion_tokens)} />
            </div>
            {tpsHistory.length > 0 && <MiniArea data={tpsHistory} />}
          </Card>

          <Card title="Host memory and cooling" icon={<Cpu />}>
            <div className="grid grid-cols-2 gap-2.5">
              <Stat label="RAM used" value={gib(memory?.used_bytes)} sub={memory ? `of ${gib(memory.total_bytes)}` : undefined} />
              <Stat label="VRAM used" value={gib(gpu ? gpu.mem_used_mib * 1024 ** 2 : null)} sub={gpu ? `${gib(gpu.mem_free_mib * 1024 ** 2)} free` : undefined} />
              <Stat label="Left fan" value={rpm(fan?.fan1_rpm)} />
              <Stat label="Right fan" value={rpm(fan?.fan2_rpm)} />
              <Stat label="CPU" value={cpuTemp == null ? "—" : `${Math.round(cpuTemp)} °C`} sub={stats?.cpu?.util != null ? `${Math.round(stats.cpu.util)}% load` : undefined} />
              <Stat label="GPU" value={gpu ? `${Math.round(gpu.temp_c)} °C` : "—"} sub={gpu ? `${Math.round(gpu.power_w)} W · ${Math.round(gpu.util)}% load` : undefined} />
            </div>
          </Card>

          <Card title="Physical disk I/O" icon={<HardDrive />}>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Read" value={io(disk?.read_bytes_s)} />
              <Stat label="Write" value={io(disk?.write_bytes_s)} />
              <Stat label="Active time" value={disk?.busy_pct == null ? "—" : `${disk.busy_pct.toFixed(1)}%`} />
            </div>
          </Card>

          <Card title="KV cache" icon={<Layers />}>
            {(() => {
              const prefilling = !!engine?.busy && (engine.prefill_pos ?? 0) > 0;
              const ctxUsed = prefilling ? engine?.prefill_pos : engine?.pos;
              return (
                <Meter value={ctxUsed} max={engine?.max_context} label={prefilling ? "Context used (prefilling)" : "Context used"}
                  detail={ctxUsed != null && engine?.max_context != null ? `${n(ctxUsed)} / ${n(engine.max_context)}` : null} />
              );
            })()}
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Host allocation" value={gib(engine?.host_kv_now_bytes ?? engine?.kv_host_bytes, 3)}
                sub={engine?.host_kv_capacity_bytes ? `of ${gib(engine.host_kv_capacity_bytes)} max` : engine?.kv_host_bytes?.toLocaleString() ? `${engine.kv_host_bytes.toLocaleString()} bytes` : undefined} />
              <Stat label="VRAM allocation" value={gib(engine?.kv_vram_bytes, 3)} sub={engine?.kv_vram_bytes?.toLocaleString() ? `${engine.kv_vram_bytes.toLocaleString()} bytes` : undefined} />
              <Stat label="Format" value={info.kvFormat ?? "—"} />
              <Stat label="Prefix reuse" value={info.supportsSessionCache ? `${((stats?.kv_hit_rate ?? 0) * 100).toFixed(1)}%` : engine?.session_reuse === false ? "Off" : "—"} />
              {timings?.promptTokens != null && <Stat label="Last chat cache hit" value={`${n(timings.cached)} / ${n(timings.promptTokens)}`} />}
            </div>
          </Card>

          {engine && <Card title="Engine" icon={<Database />}>
            <Meter value={engine.moe_gpu_slots} max={engine.moe_total_experts} label="Experts in VRAM"
              detail={engine.moe_gpu_slots != null ? `${n(engine.moe_gpu_slots)} / ${n(engine.moe_total_experts)}` : null} />
            <div className="grid grid-cols-2 gap-2">
              <Stat label={info.mtpReported ? "MTP" : "Drafting"} value={(info.mtpReported ? info.mtp : engine.dflash2_enabled) ? "On" : "Off"} />
              <Stat label="Drafts accepted" value={engine.dflash2_drafts ? `${n(engine.dflash2_accepted)} / ${n(engine.dflash2_drafts)}` : null} />
              {info.supportsSessionCache && <>
                <Stat label="Prefix hits" value={n(engine.prefix_hits)} />
                <Stat label="Tokens saved" value={compact(engine.prefix_tokens_saved)} />
                <Stat label="Parked sessions" value={n(engine.parked_sessions?.length)} />
                <Stat label="Checkpoints" value={n(engine.checkpoints?.length)} />
              </>}
            </div>
          </Card>}
        </div>
      </section>
    </aside>
  );
}
