import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  Activity,
  Boxes,
  CircleDot,
  FlaskConical,
  MessagesSquare,
  Moon,
  PanelLeft,
  PanelRight,
  Play,
  Settings2,
} from "lucide-react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { SessionsRail } from "./SessionsRail";
import { ModelsRail } from "./ModelsRail";
import { GuardBanner } from "./GuardBanner";
import { ChatPanel } from "./ChatPanel";
import { ObservabilityRail } from "./ObservabilityRail";
import { ConfigPanel } from "./ConfigPanel";
import { BenchPanel } from "./BenchPanel";
import { MetricsPanel } from "./MetricsPanel";
import { ThemeMenu } from "./ThemeMenu";
import { useStudio } from "@/lib/store";
import { engineAction } from "@/lib/api";
import { useEngineInfo } from "@/lib/engineInfo";
import { samplingKeyFor } from "@/lib/models";
import { useIsPhone } from "@/hooks/useMediaQuery";
import { cn } from "cn";

/** Header icon button: 28 px on desktop, 40 px on phones (touch target). */
function IconButton({
  label,
  active,
  onClick,
  children,
}: {
  label: string;
  active?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <Button
      variant="ghost"
      size="icon"
      aria-label={label}
      aria-pressed={active}
      title={label}
      onClick={onClick}
      className={cn(
        "size-9 shrink-0 rounded-lg text-[var(--ds-text-secondary)] hover:text-foreground max-md:size-10",
        active && "bg-[var(--ds-fill-ghost-selected)] text-foreground",
      )}
    >
      {children}
    </Button>
  );
}

/** The left rail's two lists. A plain switch: both stay one click away. */
function RailTabs({ reserveClose = false }: { reserveClose?: boolean }) {
  const leftTab = useStudio((s) => s.leftTab);
  const setLeftTab = useStudio((s) => s.setLeftTab);
  return (
    <div
      className={cn(
        "flex shrink-0 items-center gap-1 border-b border-border px-2 py-2",
        reserveClose && "pr-10",
      )}
    >
      {(
        [
          ["sessions", "Sessions", MessagesSquare],
          ["models", "Models", Boxes],
        ] as const
      ).map(([id, label, Icon]) => (
        <button
          key={id}
          type="button"
          aria-pressed={leftTab === id}
          onClick={() => setLeftTab(id)}
          className={cn(
            "flex h-9 min-w-0 flex-1 items-center justify-center gap-1.5 rounded-lg text-[13px] transition-colors focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-md:h-10",
            leftTab === id
              ? "bg-[var(--ds-fill-ghost-selected)] text-foreground"
              : "text-[var(--ds-text-secondary)] hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground",
          )}
        >
          <Icon className="hidden size-3.5 lg:block" aria-hidden />
          {label}
        </button>
      ))}
    </div>
  );
}

function RailResize({ side, onResize }: { side: "left" | "right"; onResize: (width: number) => void }) {
  const start = useRef({ x: 0, width: 0 });
  const direction = side === "left" ? 1 : -1;
  return (
    <div
      role="separator"
      aria-label={side === "left" ? "Resize chat sidebar" : "Resize metrics sidebar"}
      aria-orientation="vertical"
      tabIndex={0}
      className="group relative z-10 w-1 shrink-0 cursor-col-resize touch-none focus-visible:outline-none"
      onPointerDown={(event) => {
        const rail = side === "left" ? event.currentTarget.previousElementSibling : event.currentTarget.nextElementSibling;
        if (!rail) return;
        start.current = { x: event.clientX, width: rail.getBoundingClientRect().width };
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
        onResize(start.current.width + (event.clientX - start.current.x) * direction);
      }}
      onKeyDown={(event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const rail = side === "left" ? event.currentTarget.previousElementSibling : event.currentTarget.nextElementSibling;
        if (rail) onResize(rail.getBoundingClientRect().width + (event.key === "ArrowRight" ? 16 : -16) * direction);
      }}
    >
      <div className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 group-hover:bg-ring group-focus-visible:bg-ring" />
    </div>
  );
}

export function StudioShell() {
  const centerTab = useStudio((s) => s.centerTab);
  const setCenterTab = useStudio((s) => s.setCenterTab);
  const engineUp = useStudio((s) => s.engineUp);
  const phase = useStudio((s) => s.phase);
  const liveTps = useStudio((s) => s.liveTps);
  const stats = useStudio((s) => s.stats);
  const engineOp = useStudio((s) => s.engineOp);
  const runEngineOp = useStudio((s) => s.runEngineOp);
  const sleeping = !!stats?.idle_sleeping && !engineUp;
  const waking = !!stats?.waking;
  const ramReleased = engineUp && !!stats?.engine?.idle_ram_released;
  const opBusy = !!engineOp && !engineOp.done;
  const panels = useStudio((s) => s.panels);
  const togglePanel = useStudio((s) => s.togglePanel);
  const leftTab = useStudio((s) => s.leftTab);
  const setLeftTab = useStudio((s) => s.setLeftTab);
  const railDrawer = useStudio((s) => s.railDrawer);
  const openRail = useStudio((s) => s.openRail);
  const setRailDrawer = useStudio((s) => s.setRailDrawer);
  const models = useStudio((s) => s.models);
  const loadModels = useStudio((s) => s.loadModels);
  const syncSelection = useStudio((s) => s.syncSelection);
  const bindParams = useStudio((s) => s.bindParams);
  const sessionTitle = useStudio((s) => s.sessions.find((x) => x.id === s.activeId)?.title ?? "");
  const engine = useEngineInfo();
  const isPhone = useIsPhone();
  const [obsDrawer, setObsDrawer] = useState(false);
  const [samplingRequest, setSamplingRequest] = useState(0);
  const [chatWidth, setChatWidth] = useState<number>();
  const [metricsWidth, setMetricsWidth] = useState<number>();

  const leftOpen = !isPhone && panels.sessions;
  const rightOpen = !isPhone && panels.obs;

  /* Sampling belongs to the model being served: model id from /api/models, else the engine's name. */
  const samplingKey = useMemo(() => samplingKeyFor(models, stats, engine.modelId), [models, stats, engine.modelId]);
  useEffect(() => {
    if (!stats) return;
    bindParams(samplingKey, engine.family);
  }, [stats, samplingKey, engine.family, bindParams]);

  /* The model list is read once, and again whenever the engine comes back (a restart may have loaded
     another file; a folder may have changed). */
  const wasUp = useRef(engineUp);
  useEffect(() => {
    void loadModels();
  }, [loadModels]);
  useEffect(() => {
    if (engineUp && !wasUp.current) void loadModels();
    wasUp.current = engineUp;
  }, [engineUp, loadModels]);
  useEffect(() => {
    syncSelection();
  }, [models, stats?.ts, syncSelection]);

  /* `openRail` is the one way to ask for the rail from elsewhere (Config's Models button, a
     phone drawer). On desktop that means opening the panel; on phones, the sheet. */
  useEffect(() => {
    if (isPhone || !railDrawer) return;
    if (!panels.sessions) togglePanel("sessions");
    setRailDrawer(false);
  }, [isPhone, railDrawer, panels.sessions, togglePanel, setRailDrawer]);

  useEffect(() => {
    document.title = engine.chip ? `Strata Studio · ${engine.chip}` : "Strata Studio";
  }, [engine.chip]);

  const openLeft = (tab: "sessions" | "models") => {
    setLeftTab(tab);
    if (isPhone) {
      openRail(tab);
      return;
    }
    if (!panels.sessions) togglePanel("sessions");
  };

  const onSessions = () => {
    if (isPhone) openLeft("sessions");
    else togglePanel("sessions");
  };
  const onObs = () => {
    if (isPhone) setObsDrawer(true);
    else togglePanel("obs");
  };

  return (
    <Tabs
            value={centerTab}
            onValueChange={(v) => setCenterTab(v as "chat" | "bench" | "config" | "metrics")}
            className="flex h-dvh flex-col gap-0 overflow-hidden bg-background"
          >
      <header className="flex h-12 shrink-0 items-center gap-1 border-b border-border px-2 sm:gap-1.5 sm:px-3">
        <IconButton
          label={leftOpen ? "Collapse chat sidebar" : "Expand chat sidebar"}
          active={leftOpen}
          onClick={onSessions}
        >
          <PanelLeft />
        </IconButton>
        <span className="min-w-0 flex-1 truncate px-2 text-sm font-medium">
          {centerTab === "chat" ? sessionTitle || "Strata Studio" : centerTab === "bench" ? "Bench" : centerTab === "metrics" ? "Metrics" : "Config"}
        </span>
        <div className="ml-auto flex shrink-0 items-center gap-1 sm:gap-1.5">
          {(() => {
            const bl = stats?.live_requests?.active;
            const eng = stats?.engine;
            const hdrPhase =
              phase !== "idle"
                ? phase
                : bl?.state === "decode" || (eng?.busy && (eng.phase === "decode" || (eng.decode_pos ?? 0) > 0))
                  ? "decode"
                  : bl?.state === "prefill" || (eng?.busy && eng.phase === "prefill")
                    ? "prefill"
                    : "idle";
            if (hdrPhase === "idle") return null;
            const hdrTps = phase === "decode" ? liveTps : (eng?.busy && (eng.decode_tok_s ?? 0) > 0 ? eng.decode_tok_s! : (bl?.decode_tok_s ?? 0));
            const pfRate = eng?.busy && (eng.prefill_tok_s ?? 0) > 0 ? eng.prefill_tok_s! : (bl?.prefill_tok_s ?? 0);
            const pfDone = bl?.prefill_done_tokens ?? (eng?.busy ? (eng.prefill_pos ?? 0) : 0);
            const pfTot = eng?.busy && (eng.prefill_total ?? 0) > 0
              ? eng.prefill_total!
              : (bl?.prompt_tokens ?? bl?.prompt_tokens_est ?? 0);
            const pfPct = pfDone > 0 && pfTot > 0 ? Math.min(100, Math.round((pfDone / pfTot) * 100)) : null;
            return (
              <span className="hidden items-center gap-1.5 text-xs text-[var(--ds-text-secondary)] sm:flex" aria-live="off">
                <span className="size-1.5 animate-pulse rounded-full bg-link" />
                {hdrPhase === "prefill" ? (
                  <span>
                    {pfPct != null ? `Prefill ${pfPct}%` : "Prefill"}
                    {pfRate > 0 ? ` · ${Math.round(pfRate)} tok/s` : ""}
                  </span>
                ) : hdrTps > 0 ? (
                  <>
                    <span className="metric text-foreground">{hdrTps.toFixed(1)}</span>
                    <span>tok/s</span>
                  </>
                ) : (
                  <span>Decode</span>
                )}
              </span>
            );
          })()}

          <Tooltip>
            <TooltipTrigger
              render={
                <div
                  role="status"
                  aria-label={
                    waking
                      ? "Engine waking"
                      : sleeping
                        ? "Engine sleeping"
                        : ramReleased
                          ? "Engine idle with RAM freed"
                          : engineUp
                            ? "Engine online"
                            : "Engine offline"
                  }
                  className={cn(
                    "flex items-center gap-1.5 rounded-full px-2 py-1 text-xs max-sm:px-1.5",
                    waking
                      ? "bg-warning-tint text-warning"
                      : sleeping
                        ? "bg-muted text-muted-foreground"
                        : engineUp
                          ? "text-[var(--ds-text-secondary)]"
                          : "bg-danger-tint text-danger-text",
                  )}
                >
                  {sleeping ? (
                    <Moon className="size-3.5 text-muted-foreground" />
                  ) : waking ? (
                    <span className="size-1.5 animate-pulse rounded-full bg-warning" />
                  ) : (
                    <CircleDot className={cn("size-3.5", engineUp ? "text-success" : "text-danger-text")} />
                  )}
                  <span className="hidden lg:inline">
                    {waking ? "Waking…" : sleeping ? "Sleeping" : ramReleased ? "RAM freed" : engineUp ? "Online" : "Offline"}
                  </span>
                </div>
              }
            />
            <TooltipContent>
              {engine.external
                ? `${engine.displayName ?? "engine"} · external engine${engine.engineBase ? ` · ${engine.engineBase}` : ""}${
                    stats?.engine_proc?.uptime_s ? ` · up ${Math.round(stats.engine_proc.uptime_s)}s` : ""
                  }`
                : waking
                  ? "Waking engine for incoming request…"
                  : sleeping
                    ? "Sleeping (0 VRAM & RAM used) · auto-wakes on next message"
                    : stats?.engine_proc?.running
                      ? `PID ${stats.engine_proc.pid} · up ${stats.engine_proc.uptime_s}s${ramReleased ? " · idle RAM released" : ""}`
                      : "engine not running"}
            </TooltipContent>
          </Tooltip>

          {!engine.external && engineUp ? (
            <Button
              variant="ghost"
              size="sm"
              disabled={opBusy}
              onClick={() => void runEngineOp("sleep", () => engineAction("sleep"), { label: "engine" })}
              title="Sleep now (free 100% VRAM & RAM; wakes automatically on next message)"
              className="h-7 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground"
            >
              <Moon className="size-3.5" />
              <span className="hidden sm:inline">Sleep</span>
            </Button>
          ) : !engine.external && sleeping ? (
            <Button
              variant="outline"
              size="sm"
              disabled={opBusy}
              onClick={() => void runEngineOp("start", () => engineAction("start"), { label: "engine" })}
              title="Wake engine now"
              className="h-7 gap-1 px-2 text-xs"
            >
              <Play className="size-3.5" />
              <span className="hidden sm:inline">Wake</span>
            </Button>
          ) : null}

              <TabsList variant="line" className="gap-0">
                <TabsTrigger
                  value="chat"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Chat"
                >
                  <MessagesSquare className="size-3.5" /> <span className="hidden lg:inline">Chat</span>
                </TabsTrigger>
                <TabsTrigger
                  value="bench"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Bench"
                >
                  <FlaskConical className="size-3.5" /> <span className="hidden lg:inline">Bench</span>
                </TabsTrigger>
                <TabsTrigger
                  value="config"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Config"
                >
                  <Settings2 className="size-3.5" /> <span className="hidden lg:inline">Config</span>
                </TabsTrigger>
                <TabsTrigger
                  value="metrics"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Realtime metrics"
                >
                  <Activity className="size-3.5" /> <span className="hidden lg:inline">Metrics</span>
                </TabsTrigger>
              </TabsList>
          <ThemeMenu />
          <IconButton
            label={rightOpen ? "Collapse settings and metrics" : "Expand settings and metrics"}
            active={rightOpen || obsDrawer}
            onClick={onObs}
          >
            <PanelRight />
          </IconButton>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {leftOpen ? (
          <aside id="chat-sidebar" style={{ width: chatWidth }} className="hidden w-[clamp(9rem,18vw,17rem)] max-w-[min(28vw,22rem)] max-lg:max-w-[22vw] shrink-0 flex-col border-r border-border bg-sidebar md:flex">
            <RailTabs />
            <div className="min-h-0 flex-1">
              {leftTab === "sessions" ? <SessionsRail /> : <ModelsRail />}
            </div>
          </aside>
        ) : null}

        {leftOpen && <RailResize side="left" onResize={(width) => setChatWidth(Math.max(144, width))} />}

        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
          <GuardBanner />
            <TabsContent value="chat" className="min-h-0 flex-1">
              <ChatPanel onSettings={() => {
                setSamplingRequest((request) => request + 1);
                if (isPhone || !rightOpen) onObs();
              }} />
            </TabsContent>
            <TabsContent value="bench" className="min-h-0 flex-1 overflow-auto">
              <BenchPanel />
            </TabsContent>
            <TabsContent value="config" className="min-h-0 flex-1 overflow-auto">
              <ConfigPanel />
            </TabsContent>
            <TabsContent value="metrics" className="min-h-0 flex-1 overflow-auto">
              <MetricsPanel />
            </TabsContent>
        </main>

        {rightOpen && <RailResize side="right" onResize={(width) => setMetricsWidth(Math.max(208, width))} />}
        {rightOpen ? (
          <div id="metrics-sidebar" style={{ width: metricsWidth }} className="w-[clamp(13rem,23vw,20rem)] max-w-[min(33vw,30rem)] max-lg:max-w-[27vw] shrink-0 border-l border-border bg-surface-deep">
            <ObservabilityRail samplingRequest={samplingRequest} />
          </div>
        ) : null}
      </div>

      <Sheet
        open={isPhone && railDrawer}
        onOpenChange={(o) => {
          setRailDrawer(o);
          if (o) void loadModels();
        }}
      >
        <SheetContent side="left" className="w-[86vw] max-w-72 gap-0 bg-sidebar p-0">
          <SheetTitle className="sr-only">{leftTab === "models" ? "Models" : "Sessions"}</SheetTitle>
          <RailTabs reserveClose />
          <div className="min-h-0 flex-1">
            {leftTab === "sessions" ? (
              <SessionsRail onNavigate={() => setRailDrawer(false)} />
            ) : (
              <ModelsRail onNavigate={() => setRailDrawer(false)} />
            )}
          </div>
        </SheetContent>
      </Sheet>
      <Sheet open={isPhone && obsDrawer} onOpenChange={setObsDrawer}>
        <SheetContent side="right" className="w-[86vw] max-w-80 bg-surface-deep p-0">
          <SheetTitle className="sr-only">Settings and metrics</SheetTitle>
          <ObservabilityRail samplingRequest={samplingRequest} onManage={() => setObsDrawer(false)} />
        </SheetContent>
      </Sheet>
    </Tabs>
  );
}
