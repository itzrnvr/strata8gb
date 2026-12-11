import { Activity, CircuitBoard, Database, Gauge, HardDrive, History, Layers, MemoryStick, Network, Server, Shield } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Card, Meter, MiniArea, Stat, compact, n } from "./metrics";
import { useStudio } from "../lib/store";
import { useEngineInfo } from "../lib/engineInfo";
import { buildMemoryRows, type MemoryRow } from "../lib/memoryRows";

const gib = (value?: number | null, decimals = 2) => (value == null ? "—" : `${(value / 1024 ** 3).toFixed(decimals)} GiB`);
const gb = (value?: number | null, decimals = 2) => (value == null ? "—" : `${(value / 1e9).toFixed(decimals)} GB`);
const rate = (value?: number | null) => {
  if (value == null || !Number.isFinite(value) || value <= 0) return "—";
  if (value > 1_000_000) return "Cached";
  if (value >= 100_000) return `${(value / 1000).toFixed(0)}k tok/s`;
  if (value >= 10_000) return `${(value / 1000).toFixed(1)}k tok/s`;
  return `${value.toFixed(1)} tok/s`;
};
const io = (value?: number | null) => (value == null ? "—" : `${(value / 1024 ** 2).toFixed(1)} MiB/s`);
const rpm = (value?: number | null) => (value == null ? "—" : `${value.toLocaleString()} rpm`);

type HistPoint = { t: number; gpu: number; cpu: number; ram: number };

type LiveReq = {
  startedAt: number;
  promptEst: number;
  posStart: number;
  acceptedStart: number;
  phase: "prefill" | "decode";
  decodePos: number | null;
  gen: number;
  rate: number;
  lastTick: { at: number; pos: number; accepted: number };
};

type HistRow = {
  at: string;
  promptTok: number | null;
  prefillTps: number | null;
  decodeTps: number | null;
  genTok: number | null;
  line: string;
};

const fmtElapsed = (ms: number) => {
  const s = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(sec).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
};

/** One stacked-bar segment colour per memory row key (remainder rows stay neutral). */
const MEM_SEGMENTS: Record<string, string> = {
  dense: "bg-link",
  experts: "bg-[var(--ds-fill-success)]",
  kv: "bg-[var(--ds-fill-warning)]",
  indexer: "bg-[var(--ds-fill-danger)]",
  workspace: "bg-[var(--ds-slider-fill)]",
};

/**
 * A byte breakdown: an optional stacked bar sized against `totalBytes` (the driver total, so the
 * segments sum to the card's used figure), then one line per row. Rows arrive pre-filtered from
 * buildMemoryRows, so an older engine with no accounting renders nothing here at all.
 */
function MemoryBreakdown({ rows, totalBytes }: { rows: MemoryRow[]; totalBytes?: number | null }) {
  if (rows.length === 0) return null;
  return (
    <div className="flex flex-col gap-1.5">
      {totalBytes != null && totalBytes > 0 ? (
        <div className="flex h-1.5 overflow-hidden rounded-full bg-[var(--ds-bg-neutral)]" role="img" aria-label="Memory breakdown">
          {rows.map((row) => (
            <div
              key={row.key}
              className={MEM_SEGMENTS[row.key] ?? "bg-muted"}
              style={{ width: `${Math.min(100, (row.bytes / totalBytes) * 100)}%` }}
            />
          ))}
        </div>
      ) : null}
      <ul className="flex flex-col gap-0.5">
        {rows.map((row) => (
          <li key={row.key} className="flex items-baseline justify-between gap-3 text-[12px] leading-5">
            <span className="truncate text-[var(--ds-text-secondary)]">
              {row.label}
              {row.note ? <span className="text-[var(--ds-text-muted)]"> · {row.note}</span> : null}
            </span>
            <span className="metric shrink-0 text-foreground">{gib(row.bytes)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * Full-page realtime metrics. The numbers come from the proxy's /api/stats poll, which the
 * app runs every 1.5 s regardless of the active tab, so traffic from API clients (Claude
 * Code, SDKs, curl) shows up here exactly like chat traffic does.
 */
export function MetricsPanel() {
  const stats = useStudio((s) => s.stats);
  const phase = useStudio((s) => s.phase);
  const liveTps = useStudio((s) => s.liveTps);
  const tpsHistory = useStudio((s) => s.tpsHistory);
  const timings = useStudio((s) => s.sessions.find((session) => session.id === s.activeId)?.messages.findLast((message) => message.timings)?.timings);
  const info = useEngineInfo();
  const [points, setPoints] = useState<HistPoint[]>([]);
  const [liveDecodePoints, setLiveDecodePoints] = useState<{ t: number; tps: number }[]>([]);
  const ts = stats?.ts;
  const pollAtRef = useRef<number>(Date.now());

  useEffect(() => {
    if (!stats || ts == null) return;
    pollAtRef.current = Date.now();
    setPoints((prev) => {
      if (prev.length > 0 && prev[prev.length - 1].t === ts * 1000) return prev;
      const next = [
        ...prev,
        {
          t: ts * 1000,
          gpu: stats.gpu?.util ?? NaN,
          cpu: stats.cpu?.util ?? NaN,
          ram: stats.memory ? stats.memory.used_bytes / 1024 ** 3 : NaN,
        },
      ];
      return next.slice(-120);
    });
    const act = stats.live_requests?.active;
    const eng = stats.engine;
    const decRate =
      act?.state === "decode"
        ? act.decode_tok_s
        : eng?.busy && (eng.phase === "decode" || (eng.decode_pos ?? 0) > 0) && (eng.decode_tok_s ?? 0) > 0
          ? eng.decode_tok_s
          : null;
    if (decRate != null && Number.isFinite(decRate) && decRate > 0) {
      setLiveDecodePoints((prev) => {
        if (prev.length > 0 && prev[prev.length - 1].t === ts * 1000) return prev;
        return [...prev, { t: ts * 1000, tps: decRate }].slice(-120);
      });
    }
  }, [stats, ts]);

  // Live request lifecycle derived from consecutive stats polls. The engine reports `busy`
  // for the whole request and held `pos` still through prefill in captures (9 Dec), so the
  // phase flips to decode only when pos or accepted drafts start moving. Completion is the
  // busy->idle edge, where the engine's last_request line carries the final rates.
  const [live, setLive] = useState<LiveReq | null>(null);
  const [history, setHistory] = useState<HistRow[]>([]);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const liveRef = useRef<LiveReq | null>(null);
  const prevRef = useRef<{ busy: boolean; pxyPrompt: number; last: string } | null>(null);

  const blActive = stats?.live_requests?.active ?? null;
  useEffect(() => {
    if (!live && !blActive) return;
    setNowMs(Date.now());
    const id = setInterval(() => setNowMs(Date.now()), 250);
    return () => clearInterval(id);
  }, [live, blActive]);

  useEffect(() => {
    if (!stats) return;
    const e = stats.engine;
    const busy = stats.engine_up && !!e?.busy;
    const pxyPrompt = stats.counters?.prompt_tokens ?? 0;
    const pos = (e?.pos ?? 0) + (e?.decode_pos ?? 0);
    const accepted = e?.dflash2_accepted ?? 0;
    const prev = prevRef.current;
    const now = Date.now();
    let cur = liveRef.current;
    if (busy && !cur) {
      cur = {
        startedAt: now,
        promptEst: Math.max(0, pxyPrompt - (prev?.pxyPrompt ?? pxyPrompt)),
        posStart: pos,
        acceptedStart: accepted,
        phase: "prefill",
        decodePos: null,
        gen: 0,
        rate: 0,
        lastTick: { at: now, pos, accepted },
      };
    } else if (busy && cur) {
      if (cur.phase === "prefill" && (pos !== cur.posStart || accepted !== cur.acceptedStart)) {
        cur = { ...cur, phase: "decode", decodePos: pos };
      }
      const dt = (now - cur.lastTick.at) / 1000;
      if (dt >= 0.5) {
        const dPos = pos - cur.lastTick.pos;
        const dAcc = accepted - cur.lastTick.accepted;
        const rate = dPos > 0 ? dPos / dt : dAcc > 0 ? dAcc / dt : cur.rate;
        cur = { ...cur, rate, lastTick: { at: now, pos, accepted } };
      }
      if (cur.decodePos != null) {
        cur = { ...cur, gen: Math.max(0, pos - cur.decodePos) };
      }
    } else if (!busy && cur) {
      const line = e?.last_request ?? "";
      if (line && line !== prev?.last) {
        const m = line.match(/prompt ([\d.]+) tok, prefill [\d.]+s \(([\d.]+) tok\/s\); (\d+) tok in [\d.]+s \(([\d.]+) tok\/s\)/);
        setHistory((h) =>
          [
            {
              at: new Date(now).toLocaleTimeString(),
              promptTok: m ? Number(m[1]) : null,
              prefillTps: m ? Number(m[2]) : null,
              genTok: m ? Number(m[3]) : null,
              decodeTps: m ? Number(m[4]) : null,
              line,
            },
            ...h,
          ].slice(0, 8),
        );
      }
      cur = null;
    }
    liveRef.current = cur;
    setLive(cur);
    prevRef.current = { busy, pxyPrompt, last: e?.last_request ?? prev?.last ?? "" };
  }, [stats]);

  if (!stats) {
    return (
      <div className="p-4 text-sm text-[var(--ds-text-secondary)] sm:p-6" role="status">
        Connecting to the proxy…
      </div>
    );
  }

  const engine = stats.engine;
  const gpu = stats.gpu;
  const fan = stats.fan;
  const guard = stats.guard;
  const cpuTemp = fan?.cpu_temp_c ?? guard?.cpu_c;
  const memory = stats.memory;
  const disk = stats.disk;
  const proc = stats.engine_proc;
  const lastRequest = engine?.last_request?.match(/prefill [\d.]+s \((?:([\d.]+) tok\/s|cached)\).*?\(([\d.]+) tok\/s\)/);
  const lastPrefillCached = !!engine?.last_request?.includes("prefill ") && engine?.last_request?.includes("(cached)");
  const lastPrefill = lastRequest && lastRequest[1] ? Number(lastRequest[1]) : lastPrefillCached ? null : timings?.prefillTps;
  const lastDecode = lastRequest ? Number(lastRequest[2]) : timings?.tps;
  const phaseLabel = stats.waking
    ? "Waking"
    : stats.idle_sleeping
      ? "Sleeping"
      : phase === "prefill"
        ? "Prefill"
        : phase === "decode"
          ? "Decode"
          : stats.live_requests?.active?.state === "decode" || (engine?.busy && (engine.phase === "decode" || (engine.decode_pos ?? 0) > 0))
            ? "Decode"
            : stats.live_requests?.active?.state === "prefill" || (engine?.busy && engine.phase === "prefill")
              ? "Prefill"
              : engine?.busy
                ? "Busy"
                : stats.engine_up
                  ? engine?.idle_ram_released
                    ? "Idle (RAM released)"
                    : "Idle"
                  : "Offline";
  const updated = new Date(stats.ts * 1000).toLocaleTimeString();
  const ramPct = memory && memory.total_bytes > 0 ? (memory.used_bytes / memory.total_bytes) * 100 : null;
  const memRows = buildMemoryRows({
    denseVramBytes: engine?.dense_vram_bytes,
    expertCacheVramBytes: engine?.expert_cache_vram_bytes,
    kvVramBytes: engine?.kv_vram_bytes,
    kvVramCells: engine?.kv_vram_cells,
    indexerVramBytes: engine?.indexer_vram_bytes,
    workspaceVramBytes: engine?.workspace_vram_bytes,
    lockedExpertBytes: engine?.locked_expert_bytes,
    prefaultBytes: engine?.prefault_bytes,
    hostKvNowBytes: engine?.host_kv_now_bytes,
    hostKvCapacityBytes: engine?.host_kv_capacity_bytes,
    hostKvCellsNow: engine?.host_kv_cells_now,
    pkHostBytes: engine?.pk_host_bytes,
    pfStageBytes: engine?.pf_stage_bytes,
    pleCacheBytes: engine?.ple_cache_bytes,
    gpuUsedBytes: gpu ? gpu.mem_used_mib * 1024 ** 2 : null,
    processVramBytes: engine?.process_vram_bytes,
    processWsBytes: engine?.process_ws_bytes,
    processPrivateBytes: engine?.process_private_bytes,
  });
  const bl = stats.live_requests?.active ?? null;
  const backendRecent = stats.live_requests?.recent ?? [];
  const engDecoding = !!engine?.busy && (engine.phase === "decode" || (engine.decode_pos ?? 0) > 0);
  const liveState = bl
    ? bl.state === "queued"
      ? "Queued"
      : bl.state === "decode" || engDecoding
        ? "Decode"
        : "Prefill"
    : live
      ? live.phase === "decode" || engDecoding
        ? "Decode"
        : "Prefill"
      : null;
  const liveElapsedMs = bl ? bl.elapsed_s * 1000 + Math.max(0, nowMs - pollAtRef.current) : live ? Math.max(0, nowMs - live.startedAt) : 0;
  const exactPrompt =
    engine?.busy && (engine.prefill_total ?? 0) > 0
      ? engine.prefill_total!
      : bl?.prompt_tokens ?? null;
  const livePrompt = bl
    ? exactPrompt != null
      ? n(exactPrompt)
      : bl.prompt_tokens_est > 0
        ? `~${n(bl.prompt_tokens_est)}`
        : `context ~${n(engine?.pos)}`
    : live
      ? live.promptEst > 0
        ? `~${n(live.promptEst)}`
        : `context ~${n(live.posStart)}`
      : "—";
  const liveGenCount = bl
    ? bl.completion_tokens ?? (bl.gen_tokens_est > 0 ? bl.gen_tokens_est : (engine?.decode_pos ?? 0))
    : live?.phase === "decode"
      ? live.gen
      : null;
  const liveGen = liveState === "Decode" && liveGenCount != null ? n(liveGenCount) : "—";
  const liveFirst = bl?.first_token_s != null ? `${bl.first_token_s.toFixed(1)} s` : "—";
  const liveDecodeRateVal =
    engine?.busy && (engine.decode_tok_s ?? 0) > 0
      ? engine.decode_tok_s!
      : bl?.state === "decode"
        ? bl.decode_tok_s ?? (phase === "decode" && liveTps > 0 ? liveTps : null)
        : live?.phase === "decode"
          ? live.rate
          : null;
  const liveRate = liveState === "Decode" ? rate(liveDecodeRateVal) : "—";
  const livePrefillTotal =
    engine?.busy && (engine.prefill_total ?? 0) > 0
      ? engine.prefill_total!
      : (bl?.prompt_tokens ?? bl?.prompt_tokens_est ?? 0);
  const livePrefillDone =
    bl?.prefill_done_tokens && bl.prefill_done_tokens > 0
      ? bl.prefill_done_tokens
      : engine?.busy && (engine.prefill_pos ?? 0) > 0
        ? engine.prefill_pos!
        : null;
  const livePrefillPct =
    livePrefillDone != null && livePrefillTotal > 0
      ? Math.min(100, Math.round((livePrefillDone / livePrefillTotal) * 100))
      : null;
  const livePrefillTps =
    engine?.busy && (engine.prefill_tok_s ?? 0) > 0
      ? engine.prefill_tok_s!
      : bl?.prefill_tok_s ??
        (livePrefillDone && liveElapsedMs > 0 && liveState === "Prefill"
          ? livePrefillDone / (liveElapsedMs / 1000)
          : bl?.first_token_s && bl.first_token_s >= 0.01 && livePrefillTotal > 0
            ? livePrefillTotal / bl.first_token_s
            : null);

  return (
    <ScrollArea className="min-h-0 flex-1">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-3 p-3 sm:p-4">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-base font-medium">Realtime metrics</h2>
          <span className="rounded-md bg-muted px-1.5 py-0.5 text-xs" role="status">
            {phaseLabel}
          </span>
          <span className="text-xs text-[var(--ds-text-secondary)]">
            {stats.engine_up
              ? `Engine pid ${proc?.pid ?? "—"} · up ${proc?.uptime_s != null ? `${Math.round(proc.uptime_s)}s` : "—"}${proc?.managed ? " · managed" : ""}`
              : "Engine offline"}
          </span>
          <span className="ml-auto text-xs text-[var(--ds-text-muted)]">
            Updated {updated} · every 1.5s · chat and API clients
          </span>
        </div>

        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          <div className="flex flex-col gap-3 md:col-span-2 xl:col-span-3">
            <Card title="Live request" icon={<Activity />}>
              {bl || live ? (
                <>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
                    <Stat label="State" value={liveState} />
                    <Stat label="Elapsed" value={fmtElapsed(liveElapsedMs)} sub={liveFirst !== "—" ? `TTFT ${liveFirst}` : undefined} />
                    <Stat label="Prompt tokens" value={livePrompt} />
                    <Stat label="Prefill speed" value={rate(livePrefillTps)} />
                    <Stat label="Generated tokens" value={liveGen} />
                    <Stat label="Decode speed" value={liveRate} />
                  </div>
                  {liveState === "Prefill" ? (
                    <div className="flex flex-col gap-1.5">
                      <div className="h-1 overflow-hidden rounded-full bg-[var(--ds-bg-neutral)]">
                        <div
                          className={`h-full rounded-full bg-link ${livePrefillDone ? "" : "w-2/5 animate-pulse"}`}
                          style={livePrefillDone ? { width: `${livePrefillPct ?? 0}%` } : undefined}
                        />
                      </div>
                      <p className="text-[11px] leading-4 text-[var(--ds-text-muted)]">
                        {livePrefillDone && livePrefillTotal > 0
                          ? `Prefill running · ${n(livePrefillDone)} / ${n(livePrefillTotal)} tok (${livePrefillPct}%)${
                              livePrefillTps ? ` · ${livePrefillTps.toFixed(0)} tok/s` : ""
                            }`
                          : "Prefill running. Progress updates at each chunk checkpoint."}
                      </p>
                    </div>
                  ) : liveState === "Queued" ? (
                    <p className="text-[11px] leading-4 text-[var(--ds-text-muted)]">
                      Queued behind the active request. It starts prefill when the active request completes.
                    </p>
                  ) : (
                    <p className="text-[11px] leading-4 text-[var(--ds-text-muted)]">
                      Decoding now. Rate is estimated from position and draft-counter movement between stats polls.
                    </p>
                  )}
                </>
              ) : (
                <p className="text-[12px] leading-5 text-[var(--ds-text-secondary)]" role="status">
                  {history.length > 0
                    ? "Idle. The last completed request is listed below."
                    : "Idle — no request in flight. Chat and API requests appear here while they run."}
                </p>
              )}
            </Card>

            <Card title={backendRecent.length > 0 ? "Recent requests (proxy)" : "Recent requests on this page"} icon={<History />}>
              {backendRecent.length > 0 ? (
                <ul className="flex flex-col divide-y divide-border">
                  {backendRecent.map((rec) => {
                    const isErr = rec.state === "error";
                    const prompt = rec.prompt_tokens ?? rec.prompt_tokens_est;
                    const cached = rec.cached_tokens ?? null;
                    const cachedPct = cached != null && cached > 0 && prompt > 0 ? Math.min(100, Math.round((cached / prompt) * 100)) : null;
                    const fullyCached = cached != null && prompt > 0 && cached >= prompt && !rec.prefill_tok_s;
                    const gen = rec.completion_tokens ?? rec.completion_tokens_est ?? rec.gen_tokens_est;
                    const prefillTps = isErr || fullyCached
                      ? null
                      : rec.prefill_tok_s ??
                        (rec.stream && rec.first_token_s && rec.first_token_s >= 0.01 && prompt > 0 ? prompt / rec.first_token_s : null);
                    const decodeTps = isErr
                      ? null
                      : rec.decode_tok_s ??
                        (rec.stream && rec.wall_s != null && rec.first_token_s != null && rec.wall_s > rec.first_token_s && gen > 0
                          ? gen / (rec.wall_s - rec.first_token_s)
                          : null);
                    return (
                      <li key={rec.id} className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 py-1.5 text-[12px]">
                        <span className="metric text-[var(--ds-text-secondary)]">{new Date((rec.ended_at ?? rec.started_at) * 1000).toLocaleTimeString()}</span>
                        <span>
                          prompt <span className="metric text-foreground">{n(prompt)}</span> tok
                          {cachedPct != null ? <span className="text-[var(--ds-text-muted)]"> ({cachedPct}% cached)</span> : null}
                        </span>
                        <span>prefill <span className="metric text-foreground">{fullyCached ? "Cached" : rate(prefillTps)}</span></span>
                        <span>generated <span className="metric text-foreground">{n(gen)}</span> tok</span>
                        <span>decode <span className="metric text-foreground">{decodeTps != null ? `${decodeTps.toFixed(1)} tok/s` : "—"}</span></span>
                        {isErr ? <span className="text-danger">error</span> : null}
                      </li>
                    );
                  })}
                </ul>
              ) : history.length > 0 ? (
                <ul className="flex flex-col divide-y divide-border">
                  {history.map((row, i) => (
                    <li key={`${row.at}-${i}`} className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 py-1.5 text-[12px]">
                      <span className="metric text-[var(--ds-text-secondary)]">{row.at}</span>
                      <span>prompt <span className="metric text-foreground">{row.promptTok != null ? n(row.promptTok) : "—"}</span> tok</span>
                      <span>prefill <span className="metric text-foreground">{row.prefillTps != null ? `${row.prefillTps.toFixed(0)} tok/s` : "—"}</span></span>
                      <span>generated <span className="metric text-foreground">{row.genTok != null ? n(row.genTok) : "—"}</span> tok</span>
                      <span>decode <span className="metric text-foreground">{row.decodeTps != null ? `${row.decodeTps.toFixed(1)} tok/s` : "—"}</span></span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-[12px] leading-5 text-[var(--ds-text-secondary)]">
                  Completed requests observed while this page is open will list here with their prefill and decode rates.
                </p>
              )}
            </Card>
          </div>

          <Card title="Throughput" icon={<Gauge />}>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Last prefill" value={lastPrefillCached && !lastPrefill ? "Cached" : rate(lastPrefill)} />
              <Stat label="Last decode" value={rate(lastDecode)} />
              {liveState === "Prefill" && livePrefillTps != null && livePrefillTps > 0 && (
                <Stat label="Live prefill" value={rate(livePrefillTps)} />
              )}
              {liveState === "Decode" && liveDecodeRateVal != null && liveDecodeRateVal > 0 && (
                <Stat label="Live decode" value={rate(liveDecodeRateVal)} />
              )}
              <Stat label="Engine requests" value={n(engine?.requests)} />
              <Stat label="Prompt tokens in" value={compact(engine?.total_prompt_tokens)} />
              <Stat label="Tokens out" value={compact(engine?.total_completion_tokens)} />
            </div>
            {(tpsHistory.length > 0 ? tpsHistory : liveDecodePoints).length > 0 && (
              <MiniArea data={tpsHistory.length > 0 ? tpsHistory : liveDecodePoints} />
            )}
          </Card>

          <Card title="Via the proxy" icon={<Network />}>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Proxy requests" value={n(stats.counters?.requests)} sub="chat + API clients" />
              <Stat label="Prompt tokens proxied" value={compact(stats.counters?.prompt_tokens)} sub="chat + API clients" />
              <Stat label="Completion tokens proxied" value={compact(stats.counters?.completion_tokens)} />
              <Stat label="Prefix reuse" value={info.supportsSessionCache ? `${((stats.kv_hit_rate ?? 0) * 100).toFixed(1)}%` : engine?.session_reuse === false ? "Off" : "—"} />
            </div>
            {engine?.last_request ? (
              <p className="break-words font-mono text-[11px] leading-4 text-[var(--ds-text-secondary)]">{engine.last_request}</p>
            ) : null}
          </Card>

          <Card title="GPU" icon={<CircuitBoard />}>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="Utilisation" value={gpu ? `${Math.round(gpu.util)}%` : "—"} sub={gpu ? `${Math.round(gpu.power_w)} W` : undefined} />
              <Stat label="Temperature" value={gpu ? `${Math.round(gpu.temp_c)} °C` : "—"} />
              <Stat
                label="VRAM used (card)"
                value={gib(gpu ? gpu.mem_used_mib * 1024 ** 2 : null)}
                sub={gpu ? `${gib(gpu.mem_free_mib * 1024 ** 2)} free of ${gib((gpu.mem_used_mib + gpu.mem_free_mib) * 1024 ** 2)}` : undefined}
              />
            </div>
            {engine?.vram_limit_bytes && engine.vram_limit_bytes > 0 && memRows.engineVramBytes != null ? (
              <Meter
                value={memRows.engineVramBytes}
                max={engine.vram_limit_bytes}
                tone={memRows.engineVramBytes > engine.vram_limit_bytes * 1.05 ? "warning" : "default"}
                label="Engine VRAM vs budget"
                detail={`${gb(memRows.engineVramBytes)} / ${gb(engine.vram_limit_bytes)}`}
              />
            ) : null}
            <MemoryBreakdown rows={memRows.vramRows} totalBytes={gpu ? gpu.mem_used_mib * 1024 ** 2 : null} />
            <MiniArea data={points} dataKey="gpu" unit="%" height={56} />
          </Card>

          <Card title="Host" icon={<Server />}>
            <Meter percent={ramPct} label="RAM used" detail={memory ? `${gib(memory.used_bytes)} / ${gib(memory.total_bytes)}` : null} />
            <div className="grid grid-cols-2 gap-2">
              <Stat label="CPU temperature" value={cpuTemp == null ? "—" : `${Math.round(cpuTemp)} °C`} sub={stats.cpu?.util != null ? `${Math.round(stats.cpu.util)}% load` : undefined} />
              <Stat label="CPU performance" value={stats.cpu?.perf_pct != null ? `${Math.round(stats.cpu.perf_pct)}%` : "—"} />
              <Stat label="Left fan" value={rpm(fan?.fan1_rpm)} />
              <Stat label="Right fan" value={rpm(fan?.fan2_rpm)} />
            </div>
            <MiniArea data={points} dataKey="cpu" unit="%" height={56} />
          </Card>

          {memRows.ramHeadlineBytes != null || memRows.ramRows.length > 0 ? (
            <Card title="Engine RAM" icon={<MemoryStick />}>
              {engine?.ram_limit_bytes && engine.ram_limit_bytes > 0 ? (
                <Meter
                  value={memRows.pinnedRamBytes}
                  max={engine.ram_limit_bytes}
                  label="Pinned RAM vs budget"
                  detail={`${gb(memRows.pinnedRamBytes)} / ${gb(engine.ram_limit_bytes)}`}
                />
              ) : null}
              <div className="grid grid-cols-2 gap-2">
                {memRows.ramHeadlineBytes != null ? (
                  <Stat
                    label={engine?.process_ws_bytes != null ? "Process working set" : "Process private memory"}
                    value={gib(memRows.ramHeadlineBytes)}
                    sub={engine?.process_ws_bytes != null ? "includes evictable mmap pages" : undefined}
                  />
                ) : null}
                {engine?.process_ws_bytes != null && engine?.process_private_bytes != null ? (
                  <Stat label="Private commit" value={gib(engine.process_private_bytes)} />
                ) : null}
              </div>
              <MemoryBreakdown rows={memRows.ramRows} />
            </Card>
          ) : null}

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
                <Meter
                  value={ctxUsed}
                  max={engine?.max_context}
                  label={prefilling ? "Context used (prefilling)" : "Context used"}
                  detail={ctxUsed != null && engine?.max_context != null ? `${n(ctxUsed)} / ${n(engine.max_context)}` : null}
                />
              );
            })()}
            {engine?.kv_disk_budget_bytes && engine.kv_disk_budget_bytes > 0 ? (
              <Meter
                value={engine.kv_disk_bytes ?? 0}
                max={engine.kv_disk_budget_bytes}
                label="SSD session cache"
                detail={`${gib(engine.kv_disk_bytes ?? 0)} / ${gib(engine.kv_disk_budget_bytes)} · ${n(engine.kv_disk_entries ?? 0)} sessions`}
              />
            ) : null}
            {memRows.kvLocation ? (
              <p className="text-[12px] leading-5 text-[var(--ds-text-secondary)]">{memRows.kvLocation}</p>
            ) : null}
            <div className="grid grid-cols-2 gap-2">
              <Stat
                label="Host allocation"
                value={gib(engine?.host_kv_now_bytes ?? engine?.kv_host_bytes, 3)}
                sub={engine?.host_kv_capacity_bytes ? `of ${gib(engine.host_kv_capacity_bytes)} max` : undefined}
              />
              <Stat label="VRAM allocation" value={gib(engine?.kv_vram_bytes, 3)} />
              <Stat label="Format" value={info.kvFormat ?? "—"} />
              {engine?.prefix_hits != null && engine.prefix_hits > 0 ? (
                <Stat label="Prefix hits" value={n(engine.prefix_hits)} sub={engine.prefix_tokens_saved ? `${compact(engine.prefix_tokens_saved)} tok saved` : undefined} />
              ) : timings?.promptTokens != null ? (
                <Stat label="Last chat cache hit" value={`${n(timings.cached)} / ${n(timings.promptTokens)}`} />
              ) : null}
            </div>
          </Card>

          <Card title="Engine" icon={<Database />}>
            <Meter value={engine?.moe_gpu_slots} max={engine?.moe_total_experts} label="Experts in VRAM"
              detail={engine?.moe_gpu_slots != null ? `${n(engine.moe_gpu_slots)} / ${n(engine.moe_total_experts)}` : null} />
            <div className="grid grid-cols-2 gap-2">
              <Stat label={info.mtpReported ? "MTP" : "Drafting"} value={(info.mtpReported ? info.mtp : engine?.dflash2_enabled) ? "On" : "Off"} />
              <Stat label="Drafts accepted" value={engine?.dflash2_drafts ? `${n(engine.dflash2_accepted)} / ${n(engine.dflash2_drafts)}` : null} />
              {info.supportsSessionCache && (
                <>
                  <Stat label="Prefix hits" value={n(engine?.prefix_hits)} />
                  <Stat label="Tokens saved" value={compact(engine?.prefix_tokens_saved)} />
                  <Stat label="Parked sessions" value={n(engine?.parked_sessions?.length)} />
                  <Stat label="Checkpoints" value={n(engine?.checkpoints?.length)} />
                </>
              )}
            </div>
          </Card>

          <Card title="Guard" icon={<Shield />}>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="CPU temp" value={guard?.cpu_c != null ? `${Math.round(guard.cpu_c)} °C` : "—"} sub="limit 88 °C" />
              <Stat label="GPU temp" value={guard?.gpu_c != null ? `${Math.round(guard.gpu_c)} °C` : "—"} sub="limit 83 °C" />
              <Stat label="Charger" value={guard?.ac_online == null ? "—" : guard.ac_online ? "Online" : "Offline"} />
              <Stat label="Power blips" value={n(guard?.ac_blips)} />
              <Stat label="Auto-restart" value={guard?.auto_restart ?? "—"} />
              <Stat label="Stop reason" value={guard?.stop_reason ? JSON.stringify(guard.stop_reason) : "None"} />
            </div>
          </Card>
        </div>
      </div>
    </ScrollArea>
  );
}
