import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  Activity,
  Boxes,
  CircleDot,
  FlaskConical,
  MessagesSquare,
  PanelLeft,
  PanelRight,
  Plus,
  Settings2,
} from "lucide-react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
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
import { ThemeMenu } from "./ThemeMenu";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { samplingKeyFor } from "@/lib/models";
import { useIsPhone, useIsWide } from "@/hooks/useMediaQuery";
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
        "size-7 shrink-0 rounded-lg text-[var(--ds-text-secondary)] hover:text-foreground max-md:size-10",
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
            "flex h-7 flex-1 items-center justify-center gap-1.5 rounded-lg text-[13px] transition-colors focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-md:h-10",
            leftTab === id
              ? "bg-[var(--ds-fill-ghost-selected)] text-foreground"
              : "text-[var(--ds-text-secondary)] hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground",
          )}
        >
          <Icon className="size-3.5" aria-hidden />
          {label}
        </button>
      ))}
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
  const panels = useStudio((s) => s.panels);
  const togglePanel = useStudio((s) => s.togglePanel);
  const newSession = useStudio((s) => s.newSession);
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
  const isWide = useIsWide();
  const [obsDrawer, setObsDrawer] = useState(false);

  const leftOpen = !isPhone && panels.sessions;
  const rightOpen = isWide && panels.obs;

  /* Sampling belongs to the model being served: model id from /api/models, else the engine's name. */
  const samplingKey = useMemo(() => samplingKeyFor(models, stats, engine.modelId), [models, stats, engine.modelId]);
  useEffect(() => {
    if (!stats) return;
    bindParams(samplingKey);
  }, [stats, samplingKey, bindParams]);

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
  const onModels = () => openLeft("models");
  const onObs = () => {
    if (!isWide) setObsDrawer(true);
    else togglePanel("obs");
  };

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-background">
      <header className="flex h-11 shrink-0 items-center gap-1 border-b border-border px-2 sm:gap-1.5 sm:px-3">
        <IconButton
          label={leftOpen && leftTab === "sessions" ? "Hide side panel" : "Show sessions"}
          active={leftOpen && leftTab === "sessions"}
          onClick={onSessions}
        >
          <PanelLeft />
        </IconButton>
        <IconButton
          label={leftOpen && leftTab === "models" ? "Hide models" : "Show models"}
          active={leftOpen && leftTab === "models"}
          onClick={onModels}
        >
          <Boxes />
        </IconButton>

        <div className="flex min-w-0 items-center gap-2 pl-1">
          <div className="flex size-6 shrink-0 items-center justify-center rounded-md bg-brand text-on-brand">
            <Activity className="size-3.5" />
          </div>
          <span className="hidden text-[13px] font-medium sm:inline">Strata Studio</span>
        </div>

        {engine.chip ? (
          <Badge
            variant="outline"
            className="ml-1 hidden min-w-0 max-w-[16rem] justify-start overflow-hidden font-normal sm:inline-flex"
            title={engine.chip}
          >
            <span className="truncate">{engine.chip}</span>
          </Badge>
        ) : null}

        <div className="ml-auto flex shrink-0 items-center gap-1 sm:gap-1.5">
          {phase !== "idle" ? (
            <span className="hidden items-center gap-1.5 text-xs text-[var(--ds-text-secondary)] sm:flex" aria-live="off">
              <span className="size-1.5 animate-pulse rounded-full bg-link" />
              {phase === "prefill" ? (
                <span>reading…</span>
              ) : (
                <>
                  <span className="metric text-foreground">{liveTps.toFixed(1)}</span>
                  <span>tok/s</span>
                </>
              )}
            </span>
          ) : null}

          <Tooltip>
            <TooltipTrigger
              render={
                <div
                  role="status"
                  aria-label={engineUp ? "Engine online" : "Engine offline"}
                  className={cn(
                    "flex items-center gap-1.5 rounded-full px-2 py-1 text-xs max-sm:px-1.5",
                    engineUp
                      ? "text-[var(--ds-text-secondary)]"
                      : "bg-danger-tint text-danger-text",
                  )}
                >
                  <CircleDot className={cn("size-3.5", engineUp ? "text-success" : "text-danger-text")} />
                  <span className="hidden sm:inline">{engineUp ? "Online" : "Offline"}</span>
                </div>
              }
            />
            <TooltipContent>
              {engine.external
                ? `${engine.displayName ?? "engine"} · external engine${engine.engineBase ? ` · ${engine.engineBase}` : ""}${
                    stats?.engine_proc?.uptime_s ? ` · up ${Math.round(stats.engine_proc.uptime_s)}s` : ""
                  }`
                : stats?.engine_proc?.running
                  ? `PID ${stats.engine_proc.pid} · up ${stats.engine_proc.uptime_s}s`
                  : "engine not running"}
            </TooltipContent>
          </Tooltip>

          <ThemeMenu />
          <IconButton
            label={rightOpen ? "Hide metrics" : "Show metrics"}
            active={rightOpen || obsDrawer}
            onClick={onObs}
          >
            <PanelRight />
          </IconButton>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {leftOpen ? (
          <aside className="hidden w-72 shrink-0 flex-col border-r border-border bg-sidebar md:flex">
            <RailTabs />
            <div className="min-h-0 flex-1">
              {leftTab === "sessions" ? <SessionsRail /> : <ModelsRail />}
            </div>
          </aside>
        ) : null}

        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
          <GuardBanner />
          <Tabs
            value={centerTab}
            onValueChange={(v) => setCenterTab(v as "chat" | "bench" | "config")}
            className="flex h-full flex-col gap-0"
          >
            <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border px-4 sm:px-5">
              <TabsList variant="line" className="h-full gap-0">
                <TabsTrigger
                  value="chat"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Chat"
                >
                  <MessagesSquare className="size-3.5" /> <span className="hidden sm:inline">Chat</span>
                </TabsTrigger>
                <TabsTrigger
                  value="bench"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Bench"
                >
                  <FlaskConical className="size-3.5" /> <span className="hidden sm:inline">Bench</span>
                </TabsTrigger>
                <TabsTrigger
                  value="config"
                  className="gap-1.5 px-2.5 after:bottom-0 sm:px-3"
                  aria-label="Config"
                >
                  <Settings2 className="size-3.5" /> <span className="hidden sm:inline">Config</span>
                </TabsTrigger>
              </TabsList>

              <div className="ml-auto flex min-w-0 items-center gap-1">
                <span
                  title={sessionTitle}
                  className="hidden max-w-[18rem] truncate text-xs text-[var(--ds-text-secondary)] md:block"
                >
                  {sessionTitle}
                </span>
                {centerTab === "chat" ? (
                  <IconButton label="New session" onClick={() => newSession()}>
                    <Plus />
                  </IconButton>
                ) : null}
              </div>
            </div>

            <TabsContent value="chat" className="min-h-0 flex-1">
              <ChatPanel />
            </TabsContent>
            <TabsContent value="bench" className="min-h-0 flex-1 overflow-auto">
              <BenchPanel />
            </TabsContent>
            <TabsContent value="config" className="min-h-0 flex-1 overflow-auto">
              <ConfigPanel />
            </TabsContent>
          </Tabs>
        </main>

        {rightOpen ? (
          <aside className="hidden w-80 shrink-0 border-l border-border bg-surface-deep xl:block">
            <ObservabilityRail />
          </aside>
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
      <Sheet open={obsDrawer} onOpenChange={setObsDrawer}>
        <SheetContent side="right" className="w-[86vw] max-w-80 bg-surface-deep p-0">
          <SheetTitle className="sr-only">Engine metrics</SheetTitle>
          <ObservabilityRail />
        </SheetContent>
      </Sheet>
    </div>
  );
}
