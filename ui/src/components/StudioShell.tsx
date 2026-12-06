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
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { samplingKeyFor } from "@/lib/models";
import { useIsPhone, useIsWide } from "@/hooks/useMediaQuery";
import { cn } from "cn";

/** Header icon button: 36 px on desktop, 40 px on phones (touch target). */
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
        "size-9 shrink-0 text-muted-foreground hover:text-foreground max-md:size-10",
        active && "bg-muted/70 text-foreground",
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
        "flex shrink-0 items-center gap-1 border-b border-border/50 px-2 py-2",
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
            "flex h-7 flex-1 items-center justify-center gap-1.5 rounded-md text-[12px] transition-colors focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-md:h-9",
            leftTab === id
              ? "bg-secondary text-foreground"
              : "text-muted-foreground hover:bg-muted/50 hover:text-foreground",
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
      <header className="flex h-14 shrink-0 items-center gap-1.5 border-b border-border/60 px-2.5 sm:gap-3 sm:px-4">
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

        <div className="flex min-w-0 items-center gap-2">
          <div className="flex size-7 shrink-0 items-center justify-center rounded-lg bg-primary/15 text-primary">
            <Activity className="size-4" />
          </div>
          <span className="hidden text-sm font-semibold tracking-tight sm:inline">Strata Studio</span>
        </div>

        {engine.chip ? (
          <Badge
            variant="outline"
            className="min-w-0 max-w-[8rem] justify-start overflow-hidden border-border/60 font-normal text-muted-foreground sm:max-w-[16rem]"
            title={engine.chip}
          >
            <span className="truncate">{engine.chip}</span>
          </Badge>
        ) : null}

        <div className="ml-auto flex shrink-0 items-center gap-1 sm:gap-2">
          {phase !== "idle" ? (
            <span className="hidden items-center gap-1.5 text-xs text-primary sm:flex" aria-live="off">
              <span className="size-1.5 animate-pulse rounded-full bg-primary" />
              {phase === "prefill" ? (
                <span className="text-muted-foreground">reading…</span>
              ) : (
                <>
                  <span className="metric">{liveTps.toFixed(1)}</span>
                  <span className="text-muted-foreground">tok/s</span>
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
                    "flex items-center gap-1.5 rounded-full border px-2 py-1 text-xs max-sm:px-1.5",
                    engineUp
                      ? "border-border/60 text-muted-foreground"
                      : "border-destructive/40 bg-destructive/10 text-destructive",
                  )}
                >
                  <CircleDot className={cn("size-3.5", engineUp ? "text-success" : "text-destructive")} />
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
          <aside className="hidden w-64 shrink-0 flex-col border-r border-border/60 bg-sidebar/30 md:flex">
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
            <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border/60 px-2 sm:px-3">
              <TabsList variant="line" className="h-8">
                <TabsTrigger value="chat" className="gap-1.5 px-2 sm:px-3" aria-label="Chat">
                  <MessagesSquare className="size-3.5" /> <span className="hidden sm:inline">Chat</span>
                </TabsTrigger>
                <TabsTrigger value="bench" className="gap-1.5 px-2 sm:px-3" aria-label="Bench">
                  <FlaskConical className="size-3.5" /> <span className="hidden sm:inline">Bench</span>
                </TabsTrigger>
                <TabsTrigger value="config" className="gap-1.5 px-2 sm:px-3" aria-label="Config">
                  <Settings2 className="size-3.5" /> <span className="hidden sm:inline">Config</span>
                </TabsTrigger>
              </TabsList>

              <div className="ml-auto flex min-w-0 items-center gap-1">
                <span
                  title={sessionTitle}
                  className="hidden max-w-[18rem] truncate text-xs text-muted-foreground md:block"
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
          <aside className="hidden w-80 shrink-0 border-l border-border/60 bg-card/20 xl:block">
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
        <SheetContent side="left" className="w-[86vw] max-w-72 gap-0 p-0">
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
        <SheetContent side="right" className="w-[86vw] max-w-80 p-0">
          <SheetTitle className="sr-only">Engine metrics</SheetTitle>
          <ObservabilityRail />
        </SheetContent>
      </Sheet>
    </div>
  );
}
