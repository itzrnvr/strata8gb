import { useEffect, useId, useMemo, useRef, useState } from "react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { EFFORTS, type Stats } from "@/lib/types";

/* ------------------------------------------------------------------ *
 * Engine config contract (see server/proxy.py DEFAULT_CONFIG)
 * ------------------------------------------------------------------ */

const KV_FORMATS = ["fp16", "fp8", "q8_0", "k8v4", "q4_0"] as const;
const ATTN_REQUANT = ["none", "q8_0", "q5_0"] as const;

type KvFormat = (typeof KV_FORMATS)[number];
type AttnRequant = (typeof ATTN_REQUANT)[number];

/**
 * The panel's view of the engine config. It mirrors `EngineConfig` in
 * `lib/types.ts` but narrows `kv` and `attn_requant` to the values the Select
 * offers, and drops `autostart` (the proxy owns that flag).
 */
interface EngineConfig {
  model: string;
  draft_model: string;
  zha: string;
  use_df2: boolean;
  use_zha: boolean;
  kv: KvFormat;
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
  attn_requant: AttnRequant;
  max_draft: number;
  draft_conf: number;
}

const CONFIG_DEFAULTS: EngineConfig = {
  model: "",
  draft_model: "",
  zha: "",
  use_df2: true,
  use_zha: true,
  kv: "q8_0",
  max_context: 8192,
  zha_pool: 320,
  zha_max_sel: 16,
  vram_reserve_mib: 96,
  tail_skip: 0, // issue #63: 0 = every expert pick computed; >0 is not recommended
  prefill_batch: 64,
  threads: 11,
  gpu_experts: 0,
  expert_swaps: true,
  loop_bf16: false,
  attn_requant: "none",
  max_draft: 7,
  draft_conf: 0,
};

interface EngineProc {
  running: boolean;
  pid: number | null;
  uptime_s: number;
}

type EngineAction = "start" | "stop" | "reload";
type Feedback = { kind: "ok" | "error"; text: string } | null;

/* ------------------------------------------------------------------ *
 * Small helpers
 * ------------------------------------------------------------------ */

function asNumber(v: unknown, fallback: number): number {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : Number.NaN;
  return Number.isFinite(n) ? n : fallback;
}

function asText(v: unknown, fallback: string): string {
  return typeof v === "string" ? v : fallback;
}

function asBool(v: unknown, fallback: boolean): boolean {
  return typeof v === "boolean" ? v : fallback;
}

function asOneOf<T extends string>(v: unknown, allowed: readonly T[], fallback: T): T {
  return allowed.includes(v as T) ? (v as T) : fallback;
}

/** Key-sorted JSON so two configs can be compared regardless of key order. */
function stableJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value) ?? "null";
  if (Array.isArray(value)) return `[${value.map(stableJson).join(",")}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort((a, b) =>
    a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0,
  );
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableJson(v)}`).join(",")}}`;
}

function normalizeConfig(raw: unknown): EngineConfig {
  const r = (raw ?? {}) as Record<string, unknown>;
  return {
    model: asText(r.model, CONFIG_DEFAULTS.model),
    draft_model: asText(r.draft_model, CONFIG_DEFAULTS.draft_model),
    zha: asText(r.zha, CONFIG_DEFAULTS.zha),
    use_df2: asBool(r.use_df2, CONFIG_DEFAULTS.use_df2),
    use_zha: asBool(r.use_zha, CONFIG_DEFAULTS.use_zha),
    kv: asOneOf(r.kv, KV_FORMATS, CONFIG_DEFAULTS.kv),
    max_context: asNumber(r.max_context, CONFIG_DEFAULTS.max_context),
    zha_pool: asNumber(r.zha_pool, CONFIG_DEFAULTS.zha_pool),
    zha_max_sel: asNumber(r.zha_max_sel, CONFIG_DEFAULTS.zha_max_sel),
    vram_reserve_mib: asNumber(r.vram_reserve_mib, CONFIG_DEFAULTS.vram_reserve_mib),
    tail_skip: asNumber(r.tail_skip, CONFIG_DEFAULTS.tail_skip),
    prefill_batch: asNumber(r.prefill_batch, CONFIG_DEFAULTS.prefill_batch),
    threads: asNumber(r.threads, CONFIG_DEFAULTS.threads),
    gpu_experts: asNumber(r.gpu_experts, CONFIG_DEFAULTS.gpu_experts),
    expert_swaps: asBool(r.expert_swaps, CONFIG_DEFAULTS.expert_swaps),
    loop_bf16: asBool(r.loop_bf16, CONFIG_DEFAULTS.loop_bf16),
    attn_requant: asOneOf(r.attn_requant, ATTN_REQUANT, CONFIG_DEFAULTS.attn_requant),
    max_draft: asNumber(r.max_draft, CONFIG_DEFAULTS.max_draft),
    draft_conf: asNumber(r.draft_conf, CONFIG_DEFAULTS.draft_conf),
  };
}

/** stats.engine_proc / stats.config are appended by the proxy at runtime. */
function readProc(stats: Stats | null): EngineProc | null {
  if (!stats) return null;
  const raw = (stats as unknown as { engine_proc?: Partial<EngineProc> }).engine_proc;
  if (!raw || typeof raw !== "object") return null;
  return {
    running: Boolean(raw.running),
    pid: typeof raw.pid === "number" ? raw.pid : null,
    uptime_s: asNumber(raw.uptime_s, 0),
  };
}

function readConfig(stats: Stats | null): EngineConfig | null {
  if (!stats) return null;
  const raw = (stats as unknown as { config?: unknown }).config;
  if (!raw || typeof raw !== "object") return null;
  return normalizeConfig(raw);
}

function formatUptime(totalSeconds: number): string {
  if (!Number.isFinite(totalSeconds) || totalSeconds <= 0) return "0 s";
  const s = Math.floor(totalSeconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(sec).padStart(2, "0")}s`;
  if (m > 0) return `${m}m ${String(sec).padStart(2, "0")}s`;
  return `${sec} s`;
}

function errorText(e: unknown): string {
  const raw = e instanceof Error ? e.message : typeof e === "string" ? e : "Request failed";
  return raw.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim().slice(0, 200);
}

/** Base UI sliders hand back a number or an array of numbers. */
function firstNumber(v: number | readonly number[]): number {
  return typeof v === "number" ? v : (v[0] ?? 0);
}

async function postJson<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const raw = await res.text();
  let parsed: unknown = null;
  if (raw) {
    try {
      parsed = JSON.parse(raw);
    } catch {
      parsed = null;
    }
  }
  if (!res.ok) {
    const detail = (parsed as { error?: unknown } | null)?.error;
    if (typeof detail === "string" && detail.trim()) {
      throw new Error(`HTTP ${res.status}: ${detail.trim()}`);
    }
    const text = raw.trim();
    const message = /^<(?:!doctype|html)/i.test(text)
      ? res.statusText || "request failed"
      : text.slice(0, 200);
    throw new Error(`HTTP ${res.status}: ${message}`);
  }
  return parsed as T;
}

/* ------------------------------------------------------------------ *
 * Small building blocks
 * ------------------------------------------------------------------ */

function Section({
  title,
  action,
  children,
}: {
  title: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="flex flex-col gap-4">
      <div className="flex items-center justify-between gap-4">
        <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
          {title}
        </h3>
        {action}
      </div>
      {children}
    </section>
  );
}

function FieldLabel({ htmlFor, children }: { htmlFor: string; children: React.ReactNode }) {
  return (
    <Label
      htmlFor={htmlFor}
      className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground"
    >
      {children}
    </Label>
  );
}

function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  hint,
}: {
  label: string;
  value: number;
  onChange: (n: number) => void;
  min?: number;
  max?: number;
  hint?: string;
}) {
  const id = useId();
  const [text, setText] = useState(() => String(value));
  const editing = useRef(false);

  useEffect(() => {
    if (!editing.current) setText(String(value));
  }, [value]);

  const clamp = (n: number) => Math.min(max ?? Infinity, Math.max(min ?? -Infinity, n));

  return (
    <div className="flex flex-col gap-2">
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <Input
        id={id}
        className="metric h-8 text-xs md:text-xs"
        inputMode="decimal"
        value={text}
        onFocus={() => {
          editing.current = true;
        }}
        onBlur={() => {
          editing.current = false;
          const parsed = Number(text.trim());
          if (text.trim() === "" || !Number.isFinite(parsed)) setText(String(value));
          else onChange(clamp(parsed));
        }}
        onChange={(e) => {
          const raw = e.target.value;
          setText(raw);
          const parsed = Number(raw.trim());
          if (raw.trim() !== "" && Number.isFinite(parsed)) onChange(clamp(parsed));
        }}
      />
      {hint ? <p className="text-[11px] text-muted-foreground/80">{hint}</p> : null}
    </div>
  );
}

function PathField({
  label,
  value,
  onChange,
  placeholder,
  hint,
}: {
  label: string;
  value: string;
  onChange: (s: string) => void;
  placeholder?: string;
  hint?: string;
}) {
  const id = useId();
  return (
    <div className="flex flex-col gap-2">
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <Input
        id={id}
        className="metric h-8 text-xs md:text-xs"
        value={value}
        title={value}
        placeholder={placeholder}
        spellCheck={false}
        autoComplete="off"
        onChange={(e) => onChange(e.target.value)}
      />
      {hint ? <p className="text-[11px] text-muted-foreground/80">{hint}</p> : null}
    </div>
  );
}

function ToggleRow({
  label,
  checked,
  onChange,
  hint,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  hint?: string;
}) {
  const id = useId();
  return (
    <div className="flex items-start justify-between gap-4 rounded-lg border border-border/60 px-4 py-2">
      <div className="flex flex-col gap-1">
        <FieldLabel htmlFor={id}>{label}</FieldLabel>
        {hint ? <p className="text-[11px] text-muted-foreground/80">{hint}</p> : null}
      </div>
      <Switch id={id} checked={checked} onCheckedChange={onChange} />
    </div>
  );
}

function SliderRow({
  label,
  value,
  display,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  onChange: (n: number) => void;
}) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-4">
        <span className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
          {label}
        </span>
        <span className="metric text-xs text-foreground">{display}</span>
      </div>
      <Slider
        value={[value]}
        onValueChange={(v) => onChange(firstNumber(v))}
        min={min}
        max={max}
        step={step}
      />
    </div>
  );
}

/** A label/value line for data the UI only reads (external engine). */
function ReadOnlyRow({
  label,
  value,
  mono = true,
}: {
  label: string;
  value: React.ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="flex flex-col gap-1 rounded-lg border border-border/60 px-4 py-2.5 @min-[280px]:flex-row @min-[280px]:items-baseline @min-[280px]:justify-between @min-[280px]:gap-4">
      <span className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
        {label}
      </span>
      <span
        className={cn(
          "min-w-0 break-words text-sm text-foreground",
          mono && "metric text-xs",
        )}
      >
        {value}
      </span>
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * Panel
 * ------------------------------------------------------------------ */

export function ConfigPanel() {
  const stats = useStudio((s) => s.stats);
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const systemPrompt = useStudio((s) => s.systemPrompt);
  const setSystemPrompt = useStudio((s) => s.setSystemPrompt);
  const engine = useEngineInfo();
  /** External engine: process, model and cache belong to whoever started it. */
  const external = engine.external;

  const [draft, setDraft] = useState<EngineConfig | null>(null);
  const [busy, setBusy] = useState<EngineAction | "apply" | null>(null);
  const [engineFeedback, setEngineFeedback] = useState<Feedback>(null);
  const [applyFeedback, setApplyFeedback] = useState<Feedback>(null);
  const [fallbackConfig, setFallbackConfig] = useState<EngineConfig | null>(null);

  const proc = readProc(stats);
  const running = proc?.running ?? false;

  const serverConfig = useMemo(() => readConfig(stats) ?? fallbackConfig, [stats, fallbackConfig]);
  const serverJson = useMemo(
    () => (serverConfig ? stableJson(serverConfig) : null),
    [serverConfig],
  );

  /* Seed the draft from the proxy's live config. Local edits win until the
     server reports the same config again. */
  const draftRef = useRef<EngineConfig | null>(null);
  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);

  useEffect(() => {
    if (!serverJson) return;
    const current = draftRef.current;
    if (current && stableJson(current) !== serverJson) return;
    setDraft(normalizeConfig(JSON.parse(serverJson)));
  }, [serverJson]);

  /* Fallback source when the stats poll has not produced a config yet. */
  useEffect(() => {
    if (external) return;
    let cancelled = false;
    void (async () => {
      try {
        const res = await fetch("/api/config", { cache: "no-store" });
        if (!res.ok) return;
        const j = (await res.json()) as { config?: unknown };
        if (!cancelled && j?.config) setFallbackConfig(normalizeConfig(j.config));
      } catch {
        /* the stats poll will fill in the config */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [external]);

  const dirty = useMemo(() => {
    if (!draft || !serverJson) return false;
    return stableJson(draft) !== serverJson;
  }, [draft, serverJson]);

  const update = (patch: Partial<EngineConfig>) => {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
  };

  async function runEngineAction(action: EngineAction) {
    setBusy(action);
    setEngineFeedback(null);
    try {
      const res = await postJson<{ ok?: boolean; pid?: number; error?: string; already?: boolean }>(
        `/api/engine/${action}`,
      );
      if (res && res.ok === false) {
        setEngineFeedback({ kind: "error", text: res.error ?? `Engine ${action} failed` });
      } else if (action === "start") {
        setEngineFeedback({
          kind: "ok",
          text: res?.already
            ? "Engine was already running."
            : `Engine loaded (pid ${res?.pid ?? "—"}).`,
        });
      } else if (action === "stop") {
        setEngineFeedback({ kind: "ok", text: "Engine unloaded." });
      } else {
        setEngineFeedback({ kind: "ok", text: `Engine reloaded (pid ${res?.pid ?? "—"}).` });
      }
    } catch (e) {
      setEngineFeedback({ kind: "error", text: errorText(e) });
    } finally {
      setBusy(null);
    }
  }

  async function applyConfig() {
    if (!draft) return;
    setBusy("apply");
    setApplyFeedback(null);
    try {
      const res = await postJson<{
        ok?: boolean;
        error?: string;
        engine?: { ok?: boolean; error?: string };
      }>("/api/config", { ...draft, restart: true });
      const engineError = res?.engine?.error;
      if (engineError) {
        setApplyFeedback({
          kind: "error",
          text: `Config saved, but the engine restart failed: ${engineError}`,
        });
      } else {
        setApplyFeedback({
          kind: "ok",
          text: "Config applied. Engine reloaded with the new settings.",
        });
      }
    } catch (e) {
      setApplyFeedback({ kind: "error", text: errorText(e) });
    } finally {
      setBusy(null);
    }
  }

  const kvValue: KvFormat = draft?.kv ?? CONFIG_DEFAULTS.kv;
  const attnValue: AttnRequant = draft?.attn_requant ?? CONFIG_DEFAULTS.attn_requant;

  return (
    <div className="@container flex h-full min-h-0 flex-col">
      <ScrollArea className="min-h-0 flex-1">
        <div className="flex flex-col gap-8 p-4 sm:p-6">
          {/* ------------------------------------------------ Engine */}
          {external ? (
            <Section
              title="Engine"
              action={
                <Badge
                  variant="outline"
                  className={cn(
                    "gap-2",
                    engine.online
                      ? "border-success/40 bg-success/10 text-success"
                      : "border-border/60 text-muted-foreground",
                  )}
                >
                  <span
                    className={cn(
                      "size-1.5 rounded-full",
                      engine.online ? "bg-success" : "bg-muted-foreground/50",
                    )}
                  />
                  {engine.online ? "Running" : "Stopped"}
                </Badge>
              }
            >
              <div className="grid grid-cols-1 gap-2 @min-[420px]:grid-cols-2">
                <ReadOnlyRow label="Model" value={engine.modelId ?? "—"} />
                <ReadOnlyRow
                  label="Max context"
                  value={
                    engine.maxContext != null
                      ? `${engine.maxContext.toLocaleString("en-US")} tokens`
                      : "—"
                  }
                />
                <ReadOnlyRow label="KV format" value={engine.kvFormat ?? "—"} />
                {stats?.engine?.mtp !== undefined ? (
                  <ReadOnlyRow label="MTP drafting" value={engine.mtp ? "on" : "off"} mono={false} />
                ) : null}
                <ReadOnlyRow label="Engine address" value={engine.engineBase ?? "—"} />
                {proc && proc.uptime_s > 0 ? (
                  <ReadOnlyRow label="Uptime" value={formatUptime(proc.uptime_s)} />
                ) : null}
              </div>
              <p className="text-xs text-muted-foreground">
                This engine is started outside the Studio UI, so the proxy only forwards requests to it
                {engine.enginePort ? ` on port ${engine.enginePort}` : ""}. Load, unload and reload happen
                where it is launched; nothing on this page starts or stops it.
              </p>
            </Section>
          ) : (
            <Section
              title="Engine"
              action={
                <Badge
                  variant="outline"
                  className={cn(
                    "gap-2",
                    running
                      ? "border-success/40 bg-success/10 text-success"
                      : "border-border/60 text-muted-foreground",
                  )}
                >
                  <span
                    className={cn(
                      "size-1.5 rounded-full",
                      running ? "bg-success" : "bg-muted-foreground/50",
                    )}
                  />
                  {running ? "Running" : "Stopped"}
                </Badge>
              }
            >
              <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
                <span className="text-[11px] uppercase tracking-wider text-muted-foreground">
                  pid{" "}
                  <span className="metric ml-1 text-xs text-foreground">
                    {proc?.pid ?? "—"}
                  </span>
                </span>
                <span className="text-[11px] uppercase tracking-wider text-muted-foreground">
                  uptime{" "}
                  <span className="metric ml-1 text-xs text-foreground">
                    {formatUptime(proc?.uptime_s ?? 0)}
                  </span>
                </span>
              </div>

              <div className="flex flex-wrap gap-2">
                <Button
                  onClick={() => void runEngineAction("start")}
                  disabled={busy !== null}
                  className="h-8"
                >
                  {busy === "start" ? "Loading…" : "Load"}
                </Button>
                <Button
                  variant="destructive"
                  onClick={() => void runEngineAction("stop")}
                  disabled={busy !== null}
                  className="h-8"
                >
                  {busy === "stop" ? "Unloading…" : "Unload"}
                </Button>
                <Button
                  variant="outline"
                  onClick={() => void runEngineAction("reload")}
                  disabled={busy !== null}
                  className="h-8"
                >
                  {busy === "reload" ? "Reloading…" : "Reload"}
                </Button>
              </div>

            {engineFeedback ? (
              <p
                className={cn(
                  "text-xs",
                  engineFeedback.kind === "error" ? "text-destructive" : "text-success",
                )}
              >
                {engineFeedback.text}
              </p>
            ) : null}
          </Section>
          )}

          <Separator className="bg-border/60" />

          {!external && (
            <>
          {/* ------------------------------------- Model & cache */}
          <Section title="Model & cache">
            {!draft ? (
              <p className="text-xs text-muted-foreground">Waiting for the engine config…</p>
            ) : null}

            <PathField
              label="Model path"
              value={draft?.model ?? ""}
              onChange={(v) => update({ model: v })}
              placeholder="D:\\models\\inkling-unbound\\model.gguf"
              hint="Weights the engine loads at startup. The file is read once."
            />
            <PathField
              label="Draft model path"
              value={draft?.draft_model ?? ""}
              onChange={(v) => update({ draft_model: v })}
              placeholder="D:\\models\\inkling-unbound\\inkling-dflash2-q4.pack"
              hint="DFlash2 drafter pack. Only used when Use DF2 drafter is on."
            />
            <PathField
              label="ZHA model path"
              value={draft?.zha ?? ""}
              onChange={(v) => update({ zha: v })}
              placeholder="Optional ZHA checkpoint"
              hint="Optional. Empty leaves the engine on its built-in ZHA path."
            />

            <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[280px]:grid-cols-2">
              <div className="flex flex-col gap-2">
                <span className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                  KV format
                </span>
                <Select
                  value={kvValue}
                  onValueChange={(v) => update({ kv: v ?? CONFIG_DEFAULTS.kv })}
                >
                  <SelectTrigger className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {KV_FORMATS.map((k) => (
                      <SelectItem key={k} value={k}>
                        {k}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="flex flex-col gap-2">
                <span className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                  Attention requant
                </span>
                <Select
                  value={attnValue}
                  onValueChange={(v) => update({ attn_requant: v ?? CONFIG_DEFAULTS.attn_requant })}
                >
                  <SelectTrigger className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {ATTN_REQUANT.map((a) => (
                      <SelectItem key={a} value={a}>
                        {a}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            <NumberField
              label="Max context"
              value={draft?.max_context ?? CONFIG_DEFAULTS.max_context}
              onChange={(v) => update({ max_context: v })}
              min={1}
              hint="Tokens the KV cache can hold. Larger values need more VRAM."
            />
          </Section>

          <Separator className="bg-border/60" />

          {/* ---------------------------------- MoE & attention */}
          <Section title="MoE & attention">
            <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[280px]:grid-cols-2">
              <NumberField
                label="ZHA pool"
                value={draft?.zha_pool ?? CONFIG_DEFAULTS.zha_pool}
                onChange={(v) => update({ zha_pool: v })}
                min={0}
              />
              <NumberField
                label="ZHA max sel"
                value={draft?.zha_max_sel ?? CONFIG_DEFAULTS.zha_max_sel}
                onChange={(v) => update({ zha_max_sel: v })}
                min={0}
              />
              <NumberField
                label="VRAM reserve (MiB)"
                value={draft?.vram_reserve_mib ?? CONFIG_DEFAULTS.vram_reserve_mib}
                onChange={(v) => update({ vram_reserve_mib: v })}
                min={0}
              />
              <NumberField
                label="Tail skip (0 = off; not recommended)"
                value={draft?.tail_skip ?? CONFIG_DEFAULTS.tail_skip}
                onChange={(v) => update({ tail_skip: v })}
                min={0}
              />
              <NumberField
                label="Prefill batch"
                value={draft?.prefill_batch ?? CONFIG_DEFAULTS.prefill_batch}
                onChange={(v) => update({ prefill_batch: v })}
                min={1}
              />
              <NumberField
                label="Threads"
                value={draft?.threads ?? CONFIG_DEFAULTS.threads}
                onChange={(v) => update({ threads: v })}
                min={1}
              />
              <NumberField
                label="GPU experts"
                value={draft?.gpu_experts ?? CONFIG_DEFAULTS.gpu_experts}
                onChange={(v) => update({ gpu_experts: v })}
                min={0}
                hint="0 keeps the automatic choice."
              />
              <NumberField
                label="Max draft"
                value={draft?.max_draft ?? CONFIG_DEFAULTS.max_draft}
                onChange={(v) => update({ max_draft: v })}
                min={0}
              />
            </div>

            <NumberField
              label="Draft confidence"
              value={draft?.draft_conf ?? CONFIG_DEFAULTS.draft_conf}
              onChange={(v) => update({ draft_conf: v })}
              min={0}
              max={1}
              hint="Accept threshold for a drafted token, 0 to 1."
            />

            <div className="grid grid-cols-1 gap-2 @min-[280px]:grid-cols-2">
              <ToggleRow
                label="Use DF2 drafter"
                checked={draft?.use_df2 ?? CONFIG_DEFAULTS.use_df2}
                onChange={(v) => update({ use_df2: v })}
                hint="Speculative decoding with the draft pack."
              />
              <ToggleRow
                label="Use ZHA"
                checked={draft?.use_zha ?? CONFIG_DEFAULTS.use_zha}
                onChange={(v) => update({ use_zha: v })}
                hint="ZHA attention path."
              />
              <ToggleRow
                label="Expert swaps"
                checked={draft?.expert_swaps ?? CONFIG_DEFAULTS.expert_swaps}
                onChange={(v) => update({ expert_swaps: v })}
                hint="Swap experts in and out of VRAM."
              />
              <ToggleRow
                label="Loop BF16"
                checked={draft?.loop_bf16 ?? CONFIG_DEFAULTS.loop_bf16}
                onChange={(v) => update({ loop_bf16: v })}
                hint="Run the loop in BF16. Costs VRAM."
              />
            </div>
          </Section>

          <Separator className="bg-border/60" />

          {/* --------------------------------------------- Apply */}
          <Section title="Apply">
            <div className="flex flex-wrap items-center gap-4">
              <Button
                onClick={() => void applyConfig()}
                disabled={busy !== null || !draft}
              >
                {busy === "apply" ? "Applying & reloading…" : "Apply & reload engine"}
              </Button>
              {dirty ? (
                <span className="text-[11px] uppercase tracking-wider text-warning">
                  Unsaved changes
                </span>
              ) : null}
            </div>
            <p className="text-xs text-muted-foreground">
              Writes the config above to the proxy, then restarts the engine process. Any loaded
              session is dropped by the restart.
            </p>
            {applyFeedback ? (
              <p
                className={cn(
                  "text-xs",
                  applyFeedback.kind === "error" ? "text-destructive" : "text-success",
                )}
              >
                {applyFeedback.text}
              </p>
            ) : null}
          </Section>
            </>
          )}

          <Separator className="bg-border/60" />

          {/* -------------------------------- Sampling defaults */}
          <Section title="Sampling defaults">
            <SliderRow
              label="Temperature"
              value={params.temperature}
              display={params.temperature.toFixed(2)}
              min={0}
              max={2}
              step={0.05}
              onChange={(v) => setParams({ temperature: v })}
            />
            <SliderRow
              label="Top K"
              value={params.top_k}
              display={String(params.top_k)}
              min={0}
              max={100}
              step={1}
              onChange={(v) => setParams({ top_k: Math.round(v) })}
            />
            <SliderRow
              label="Top P"
              value={params.top_p}
              display={params.top_p.toFixed(2)}
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => setParams({ top_p: v })}
            />

            <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[280px]:grid-cols-2">
              <NumberField
                label="Max tokens"
                value={params.max_tokens}
                onChange={(v) => setParams({ max_tokens: v })}
                min={1}
              />
              <NumberField
                label="Seed"
                value={params.seed}
                onChange={(v) => setParams({ seed: v })}
              />
            </div>

            <div className="flex flex-col gap-2">
              <span className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                Reasoning effort
              </span>
              <Select
                value={params.reasoning_effort}
                onValueChange={(v) => setParams({ reasoning_effort: v ?? "high" })}
              >
                <SelectTrigger className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {EFFORTS.map((e) => (
                    <SelectItem key={e} value={e}>
                      {e}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <ToggleRow
              label="Enable thinking"
              checked={params.enable_thinking}
              onChange={(v) => setParams({ enable_thinking: v })}
              hint="Show the reasoning stream in new chats."
            />
          </Section>

          <Separator className="bg-border/60" />

          {/* --------------------------------------- System prompt */}
          <Section title="System prompt">
            <Textarea
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="Optional system message prepended to new chats"
              rows={4}
              className="min-h-24 resize-y text-sm"
              spellCheck={false}
            />
            <p className="text-xs text-muted-foreground">
              Prepended to every new chat. Existing sessions keep the prompt they started with.
            </p>
          </Section>
        </div>
      </ScrollArea>
    </div>
  );
}

export default ConfigPanel;
