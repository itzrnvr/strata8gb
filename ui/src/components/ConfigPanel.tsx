import { useEffect, useMemo, useRef, useState } from "react";
import { Boxes, Download, HardDrive, Moon, Play, RotateCw, Square } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Textarea } from "@/components/ui/textarea";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { engineAction, postConfig } from "@/lib/api";
import { useElapsed } from "@/lib/useElapsed";
import {
  buildApplyBody,
  buildLoadBody,
  type SettingsDraft,
  familyLabel,
  inklingFrom,
  kvTooLargeForLongContext,
  loadedModel,
  qwen4From,
  readModelDraft,
  settingsDiff,
  stableJson,
  writeModelDraft,
} from "@/lib/models";
import type { ModelFamily, ProxyConfig, StudioModel } from "@/lib/types";
import { cn } from "cn";
import { Qwen4Form } from "./engine/Qwen4Form";
import { InklingForm } from "./engine/InklingForm";
import { Fold, ReadOnlyRow, Section, formatUptime } from "./engine/Fields";
import { ThemeChips } from "./ThemeMenu";

function seedDraft(config: ProxyConfig | null, selected: StudioModel | null): SettingsDraft {
  const draft: SettingsDraft = { qwen4: qwen4From(config), inkling: inklingFrom(config) };
  if (selected) {
    if (selected.family === "qwen4") draft.qwen4.model = selected.path;
    else draft.inkling.model = selected.path;
  }
  return draft;
}

/** "D:\\models\\x.gguf" -> "x.gguf" for a compact path line. */
function baseName(path: string): string {
  return path.split(/[\\/]/).pop() || path;
}

function StatusStrip({
  family,
  model,
  context,
  kv,
  mtp,
  vram,
  running,
  statusLabel,
}: {
  family: ModelFamily | null;
  model: string;
  context: number | null;
  kv: string | null;
  mtp: boolean | null;
  vram: number | null;
  running: boolean;
  statusLabel: string;
}) {
  const items: { label: string; value: string; title?: string }[] = [
    { label: "Engine", value: family ? familyLabel(family) : "—" },
    { label: "Model", value: model || "—" },
    { label: "Context", value: context != null ? `${context.toLocaleString("en-US")} tok` : "—" },
    { label: "K/V", value: kv ?? "—" },
    { label: "MTP", value: mtp == null ? "—" : mtp ? "on" : "off" },
    { label: "VRAM", value: vram != null ? `${(vram / 1024).toFixed(1)} GB` : "—" },
  ];
  return (
    <div className="panel flex flex-col gap-2 px-3.5 py-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[12px] font-medium text-muted-foreground">Engine status</span>
        <Badge variant={running ? "success" : "secondary"} className="gap-1.5">
          <span className={cn("size-1.5 rounded-full", running ? "bg-success" : "bg-[var(--ds-text-muted)]")} aria-hidden />
          {statusLabel}
        </Badge>
      </div>
      <ul className="flex flex-wrap gap-x-4 gap-y-1.5 text-[12px]">
        {items.map((it) => (
          <li key={it.label} className="flex min-w-0 items-baseline gap-1.5">
            <span className="text-muted-foreground">{it.label}</span>
            <span className="metric min-w-0 max-w-[14rem] truncate text-foreground" title={it.title ?? it.value}>
              {it.value}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ConfigPanel() {
  const stats = useStudio((s) => s.stats);
  const engineConfig = useStudio((s) => s.engineConfig);
  const refreshConfig = useStudio((s) => s.refreshConfig);
  const models = useStudio((s) => s.models);
  const selectedModelId = useStudio((s) => s.selectedModelId);
  const selectModel = useStudio((s) => s.selectModel);
  const openRail = useStudio((s) => s.openRail);
  const engineOp = useStudio((s) => s.engineOp);
  const runEngineOp = useStudio((s) => s.runEngineOp);
  const setSystemPrompt = useStudio((s) => s.setSystemPrompt);
  const systemPrompt = useStudio((s) => s.systemPrompt);
  const engine = useEngineInfo();

  const external = stats?.external === true || stats?.config_source === "external";
  const serverConfig = stats?.config ?? engineConfig ?? null;
  const selected = models.find((m) => m.id === selectedModelId) ?? null;
  const loaded = stats?.engine_up === true ? loadedModel(models, stats) : null;
  const family: ModelFamily =
    selected?.family ??
    (stats?.engine_family === "qwen4" || stats?.engine_family === "inkling"
      ? stats.engine_family
      : (serverConfig?.engine ?? "inkling"));

  const [draft, setDraft] = useState<SettingsDraft>(() => seedDraft(serverConfig, selected));
  const draftRef = useRef(draft);
  const keyRef = useRef<string | null>(null);
  const prevServerRef = useRef<ProxyConfig | null>(null);

  const activeKey = selected?.id ?? `family:${family}`;
  const serverJson = useMemo(() => (serverConfig ? stableJson(serverConfig) : null), [serverConfig]);

  /* The proxy config is the source of truth. Adopt it when the form is clean; keep local
     edits (and the model chosen from the rail) until Apply or Discard. */
  useEffect(() => {
    draftRef.current = draft;
  }, [draft]);

  useEffect(() => {
    const stored = readModelDraft(selected?.id ?? null);
    const keyChanged = keyRef.current !== activeKey;
    if (keyChanged) {
      const next = stored ?? seedDraft(serverConfig, selected);
      if (selected) {
        if (selected.family === "qwen4") next.qwen4.model = selected.path;
        else next.inkling.model = selected.path;
      }
      keyRef.current = activeKey;
      prevServerRef.current = serverConfig;
      setDraft(next);
      writeModelDraft(activeKey, next);
      return;
    }
    if (!serverConfig) return;
    const prev = prevServerRef.current;
    const prevJson = prev ? stableJson(prev) : null;
    const nextJson = serverJson;
    if (prevJson === nextJson) return;
    const dirty = prev ? settingsDiff(family, draftRef.current, prev).length > 0 : false;
    prevServerRef.current = serverConfig;
    if (dirty) return;
    const next = seedDraft(serverConfig, selected);
    if (selected) {
      if (selected.family === "qwen4") next.qwen4.model = selected.path;
      else next.inkling.model = selected.path;
    }
    setDraft(next);
    writeModelDraft(activeKey, next);
    // `selected` and `family` follow activeKey; the JSON is the real trigger.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeKey, serverJson]);

  /* Older proxies answer /api/config but not /api/stats.config: ask, slowly. */
  const askedAt = useRef(0);
  useEffect(() => {
    if (serverConfig) return;
    const now = Date.now();
    if (now - askedAt.current < 10_000) return;
    askedAt.current = now;
    void refreshConfig();
  }, [stats?.ts, serverConfig, refreshConfig]);

  const changed = useMemo(() => settingsDiff(family, draft, serverConfig), [family, draft, serverConfig]);
  const dirty = changed.length > 0;
  const busy = !!engineOp && !engineOp.done;
  const applyBusy = busy && engineOp?.kind === "apply";
  const elapsed = useElapsed(engineOp?.startedAt ?? null, busy);

  const proc = stats?.engine_proc ?? null;
  const running = proc?.running ?? stats?.engine_up ?? false;
  const sleeping = !!stats?.idle_sleeping && !running;
  const waking = !!stats?.waking;
  const ramReleased = running && !!stats?.engine?.idle_ram_released;
  const statusLabel = waking
    ? "Waking…"
    : sleeping
      ? "Sleeping · 0 VRAM"
      : ramReleased
        ? "Idle · RAM freed"
        : running
          ? "Running"
          : "Stopped";
  const hardware = {
    totalVramGb: stats?.gpu
      ? Math.max(4, Math.round(((stats.gpu.mem_used_mib + stats.gpu.mem_free_mib) / 1024) * 2) / 2)
      : 8,
    totalRamGb: stats?.memory ? Math.max(8, Math.round(stats.memory.total_bytes / 1e9)) : 32,
  };
  const lastNote = engineOp?.done ? (engineOp.error ? null : engineOp.note) : null;

  const updateQwen4 = (patch: Partial<SettingsDraft["qwen4"]>) => {
    setDraft((prev) => {
      const next = { ...prev, qwen4: { ...prev.qwen4, ...patch } };
      writeModelDraft(activeKey, next);
      return next;
    });
  };
  const updateInkling = (patch: Partial<SettingsDraft["inkling"]>) => {
    setDraft((prev) => {
      const next = { ...prev, inkling: { ...prev.inkling, ...patch } };
      writeModelDraft(activeKey, next);
      return next;
    });
  };

  const discard = () => {
    const next = seedDraft(serverConfig, selected);
    setDraft(next);
    writeModelDraft(activeKey, next);
    prevServerRef.current = serverConfig;
  };

  const apply = () => {
    if (!dirty || busy || external || !serverConfig) return;
    void runEngineOp("apply", () => postConfig(buildApplyBody(family, draft, serverConfig)), {
      label: selected?.name ?? "engine",
      selectModelId: selected?.id,
    });
  };

  const loadSelected = () => {
    if (!selected || busy || external) return;
    selectModel(selected.id);
    void runEngineOp("load", () => postConfig(buildLoadBody(selected.family, selected.path)), {
      label: selected.name,
      selectModelId: selected.id,
    });
  };

  const runningFamily: ModelFamily | null =
    stats?.engine_family === "qwen4" || stats?.engine_family === "inkling"
      ? stats.engine_family
      : (serverConfig?.engine ?? null);
  const statusContext =
    stats?.engine?.max_context ??
    (runningFamily === "qwen4" ? serverConfig?.qwen4.max_context : serverConfig?.max_context) ??
    engine.maxContext ??
    null;
  const statusKv =
    stats?.engine?.kv_format ?? (runningFamily === "qwen4" ? serverConfig?.qwen4.kv : serverConfig?.kv) ?? null;
  const statusMtp =
    stats?.engine?.mtp !== undefined
      ? stats.engine.mtp
      : runningFamily === "qwen4" && serverConfig
        ? serverConfig.qwen4.mtp
        : null;
  const statusVram = stats?.gpu?.mem_used_mib ?? stats?.derived?.vram_used_mib ?? null;
  const modelName = engine.displayName ?? engine.modelId ?? selected?.name ?? "";

  return (
    <div className="@container flex h-full min-h-0 flex-col">
      <ScrollArea className="min-h-0 flex-1">
        <div className="flex flex-col gap-7 p-4 sm:p-6">
          <StatusStrip
            family={runningFamily}
            model={modelName}
            context={statusContext}
            kv={statusKv}
            mtp={statusMtp}
            vram={statusVram}
            running={running}
            statusLabel={statusLabel}
          />

          {/* ------------------------------------------------ Engine process */}
          {external ? (
            <Section
              title="Engine"
              action={
                <Badge variant="outline" className="gap-2 border-border text-muted-foreground">
                  <span className={cn("size-1.5 rounded-full", engine.online ? "bg-success" : "bg-[var(--ds-text-muted)]")} />
                  {engine.online ? "Running" : "Stopped"}
                </Badge>
              }
            >
              <div className="grid grid-cols-1 gap-2 @min-[420px]:grid-cols-2">
                <ReadOnlyRow label="Model" value={engine.modelId ?? "—"} />
                <ReadOnlyRow label="Max context" value={engine.maxContext != null ? `${engine.maxContext.toLocaleString("en-US")} tokens` : "—"} />
                <ReadOnlyRow label="KV format" value={engine.kvFormat ?? "—"} />
                {stats?.engine?.mtp !== undefined ? <ReadOnlyRow label="MTP drafting" value={engine.mtp ? "on" : "off"} mono={false} /> : null}
                <ReadOnlyRow label="Engine address" value={engine.engineBase ?? "—"} />
                {proc && proc.uptime_s > 0 ? <ReadOnlyRow label="Uptime" value={formatUptime(proc.uptime_s)} /> : null}
              </div>
              <p className="text-xs text-muted-foreground">
                This engine is started outside Studio, so the proxy only forwards requests to it
                {engine.enginePort ? ` on port ${engine.enginePort}` : ""}. Load, unload and reload happen where it
                is launched; the settings below are read-only.
              </p>
            </Section>
          ) : (
            <Section
              title="Engine"
              action={
                <Badge variant={running ? "success" : "secondary"} className="gap-2">
                  <span className={cn("size-1.5 rounded-full", running ? "bg-success" : "bg-[var(--ds-text-muted)]")} />
                  {statusLabel}
                </Badge>
              }
            >
              <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
                <span className="text-[12px] text-muted-foreground">
                  pid <span className="metric ml-1 text-xs text-foreground">{proc?.pid ?? "—"}</span>
                </span>
                <span className="text-[12px] text-muted-foreground">
                  uptime <span className="metric ml-1 text-xs text-foreground">{formatUptime(proc?.uptime_s ?? 0)}</span>
                </span>
                {proc?.managed ? (
                  <span className="text-[12px] text-muted-foreground">managed by the proxy</span>
                ) : null}
              </div>

              <div className="flex flex-wrap gap-2">
                <Button
                  onClick={() => void runEngineOp("start", () => engineAction("start"), { label: "engine" })}
                  disabled={busy}
                  className="h-7"
                >
                  <Play className="size-3.5" />
                  {busy && engineOp?.kind === "start"
                    ? `${sleeping ? "Waking" : "Loading"}… ${elapsed} s`
                    : sleeping
                      ? "Wake"
                      : "Load"}
                </Button>
                <Button
                  variant="outline"
                  onClick={() => void runEngineOp("sleep", () => engineAction("sleep"), { label: "engine" })}
                  disabled={busy || !running}
                  title="Free 100% of VRAM and RAM now; wakes automatically on next message"
                  className="h-7"
                >
                  <Moon className="size-3.5" />
                  {busy && engineOp?.kind === "sleep" ? "Sleeping…" : "Sleep"}
                </Button>
                <Button
                  variant="outline"
                  onClick={() => void runEngineOp("stop", () => engineAction("stop"), { label: "engine" })}
                  disabled={busy || !running}
                  className="h-7 text-danger-text"
                >
                  <Square className="size-3.5" />
                  {busy && engineOp?.kind === "stop" ? "Unloading…" : "Unload"}
                </Button>
                <Button
                  variant="outline"
                  onClick={() => void runEngineOp("reload", () => engineAction("reload"), { label: "engine" })}
                  disabled={busy || !running}
                  className="h-7"
                >
                  <RotateCw className="size-3.5" />
                  {busy && engineOp?.kind === "reload" ? `Reloading… ${elapsed} s` : "Reload"}
                </Button>
              </div>
              {sleeping ? (
                <p className="text-xs text-muted-foreground">
                  Sleeping — VRAM &amp; RAM are free for other apps. Sending any message wakes the engine automatically.
                </p>
              ) : null}

              {engineOp && engineOp.kind !== "apply" && engineOp.done && engineOp.error ? (
                <p className="text-xs text-destructive" role="status">
                  {engineOp.error}
                </p>
              ) : null}
              {lastNote && engineOp?.kind !== "apply" ? <p className="text-xs text-success">{lastNote}</p> : null}
            </Section>
          )}

          <Separator className="bg-border" />

          {/* ------------------------------------------ Model and its settings */}
          <section className="flex flex-col gap-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="flex min-w-0 flex-col gap-1">
                <div className="flex min-w-0 items-center gap-2">
                  <h3 className="text-[12px] font-medium text-muted-foreground">
                    Model settings
                  </h3>
                  <Badge variant={family === "qwen4" ? "default" : "outline"}>
                    {familyLabel(family)}
                  </Badge>
                  {selected && loaded?.id === selected.id ? (
                    <Badge variant="success" className="gap-1">
                      <span className="size-1 rounded-full bg-success" aria-hidden /> Loaded
                    </Badge>
                  ) : null}
                </div>
                <p className="min-w-0 truncate text-[13px] font-medium text-foreground" title={selected?.path}>
                  {selected?.name ??
                    ((family === "qwen4" ? baseName(draft.qwen4.model) : baseName(draft.inkling.model)) ||
                      "No model selected")}
                </p>
                <p className="min-w-0 max-w-full truncate text-[12px] text-muted-foreground" title={selected?.path ?? draft[family].model}>
                  {selected?.path ?? (draft[family].model || "Choose a model in the Models panel.")}
                </p>
              </div>
              <div className="flex shrink-0 flex-wrap gap-2">
                <Button variant="outline" size="sm" className="h-7 gap-1.5" onClick={() => openRail("models")}>
                  <Boxes className="size-3.5" /> Models
                </Button>
                {selected && !external ? (
                  loaded?.id === selected.id ? (
                    <Button
                      variant="outline"
                      size="sm"
                      className="h-7 gap-1.5"
                      disabled={busy}
                      onClick={() => void runEngineOp("stop", () => engineAction("stop"), { label: selected.name })}
                    >
                      <Square className="size-3" /> Unload
                    </Button>
                  ) : (
                    <Button
                      size="sm"
                      className="h-7 gap-1.5"
                      disabled={busy}
                      onClick={loadSelected}
                      title="Start the engine with this model and the settings it has saved"
                    >
                      <Download className="size-3.5" /> Load this model
                    </Button>
                  )
                ) : null}
              </div>
            </div>

            {external ? (
              <p className="rounded-lg border border-border bg-muted px-3 py-2 text-[12px] leading-relaxed text-muted-foreground">
                Read-only: the engine is started outside Studio. These are the values the proxy has saved.
              </p>
            ) : null}

            <div
              role="status"
              aria-live="polite"
              className={cn(
                "sticky top-0 z-10 flex flex-col gap-1.5 rounded-lg bg-popover px-3 py-2 shadow-md ring-1 ring-border",
                external
                  ? "border-border"
                  : dirty
                    ? "border-[var(--ds-border-warning)]"
                    : "border-border",
              )}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-2 text-[12px]">
                  <span
                    className={cn(
                      "size-2 shrink-0 rounded-full",
                      external ? "bg-[var(--ds-text-muted)]" : dirty ? "bg-warning" : "bg-success",
                    )}
                    aria-hidden
                  />
                  <span
                    className={cn(
                      "font-medium",
                      external ? "text-muted-foreground" : dirty ? "text-warning" : "text-muted-foreground",
                    )}
                  >
                    {external
                      ? "Read-only · the engine is started outside Studio"
                      : dirty
                        ? `Unsaved changes · ${changed.length} setting${changed.length === 1 ? "" : "s"} differ`
                        : "Saved settings"}
                  </span>
                  {dirty && !external ? (
                    <button
                      type="button"
                      onClick={discard}
                      className="text-[12px] text-muted-foreground underline-offset-2 hover:text-foreground hover:underline focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
                    >
                      Discard
                    </button>
                  ) : null}
                </span>
                {!external ? (
                  <Button
                    onClick={apply}
                    disabled={!dirty || busy || !serverConfig}
                    size="sm"
                    className="h-7 gap-1.5"
                    title={
                      !serverConfig
                        ? "Waiting for the proxy config"
                        : !dirty
                          ? "No changes to apply"
                          : "Save these settings and restart the engine"
                    }
                  >
                    {applyBusy ? `Applying… ${elapsed} s` : "Apply & restart"}
                  </Button>
                ) : null}
              </div>

              {engineOp && engineOp.kind === "apply" && engineOp.error && busy ? (
                <p className="text-[12px] leading-snug text-warning">
                  The proxy said: {engineOp.error} Still waiting for the engine…
                </p>
              ) : null}
              {engineOp && engineOp.kind === "apply" && engineOp.done && engineOp.error ? (
                <p className="text-[12px] leading-snug text-destructive">Apply failed: {engineOp.error}</p>
              ) : null}
              {engineOp && engineOp.kind === "apply" && engineOp.done && !engineOp.error && lastNote ? (
                <p className="text-[12px] leading-snug text-success">{lastNote}</p>
              ) : null}
              {family === "qwen4" && !draft.qwen4.model.trim() ? (
                <p className="text-[12px] leading-snug text-warning">
                  Choose the model file first: Load a row in the Models panel.
                </p>
              ) : null}
              {family === "qwen4" && kvTooLargeForLongContext(draft.qwen4.kv, draft.qwen4.max_context) ? (
                <p className="text-[12px] leading-snug text-warning">
                  At 128K and more, f16 needs more memory than this PC has. Use q8_0 or k8v4.
                </p>
              ) : null}
            </div>

            {family === "qwen4" ? (
              <Qwen4Form value={draft.qwen4} onChange={updateQwen4} disabled={external} hardware={hardware} />
            ) : (
              <InklingForm value={draft.inkling} onChange={updateInkling} disabled={external} />
            )}
            <p className="text-[12px] leading-relaxed text-muted-foreground/80">
              Apply &amp; restart stops the engine, starts it with these values and waits for it to answer. Loading
              takes about 60 to 80 seconds; any loaded conversation context is dropped.
            </p>
          </section>

          <Separator className="bg-border" />

          {/* ------------------------------------------------ Appearance */}
          <Section title="Appearance">
            <p className="text-[13px] leading-relaxed text-muted-foreground">
              Dark by default, light, or whatever the operating system is set to. The choice is kept in this browser.
            </p>
            <ThemeChips />
          </Section>

          <Separator className="bg-border" />

          {/* ------------------------------------------------ System prompt */}
          <Section title="System prompt">
            <Textarea
              id="system-prompt"
              aria-label="System prompt"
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

          <Fold title="Where these files come from" summary={`${models.length} model${models.length === 1 ? "" : "s"} on disk`}>
            <p className="text-xs leading-relaxed text-muted-foreground">
              The Models panel lists every <span className="metric">.gguf</span> file in the model folders of the
              proxy config (<span className="metric">model_dirs</span>). Each file's family comes from its metadata,
              not from its name.
            </p>
            <div className="flex items-center gap-1.5 text-[12px] text-muted-foreground/80">
              <HardDrive className="size-3.5" aria-hidden />
              Model folders are set in the proxy's config file on the PC.
            </div>
          </Fold>
        </div>
      </ScrollArea>
    </div>
  );
}

export default ConfigPanel;
