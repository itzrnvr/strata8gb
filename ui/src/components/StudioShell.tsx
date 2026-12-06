import { useEffect, useState, type ReactNode } from "react";
import {
  Activity,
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
import { ChatPanel } from "./ChatPanel";
import { ObservabilityRail } from "./ObservabilityRail";
import { ConfigPanel } from "./ConfigPanel";
import { BenchPanel } from "./BenchPanel";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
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
  const sessionTitle = useStudio((s) => s.sessions.find((x) => x.id === s.activeId)?.title ?? "");
  const engine = useEngineInfo();
  const isPhone = useIsPhone();
  const isWide = useIsWide();
  const [drawer, setDrawer] = useState<null | "sessions" | "obs">(null);

  const leftOpen = !isPhone && panels.sessions;
  const rightOpen = isWide && panels.obs;

  useEffect(() => {
    document.title = engine.chip ? `Strata Studio · ${engine.chip}` : "Strata Studio";
  }, [engine.chip]);

  const onSessions = () => {
    if (isPhone) setDrawer("sessions");
    else togglePanel("sessions");
  };
  const onObs = () => {
    if (!isWide) setDrawer("obs");
    else togglePanel("obs");
  };

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-background">
      <header className="flex h-14 shrink-0 items-center gap-1.5 border-b border-border/60 px-2.5 sm:gap-3 sm:px-4">
        <IconButton label={leftOpen ? "Hide sessions" : "Show sessions"} active={leftOpen} onClick={onSessions}>
          <PanelLeft />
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
            className="min-w-0 max-w-[9rem] truncate border-border/60 font-normal text-muted-foreground sm:max-w-[16rem]"
            title={engine.chip}
          >
            {engine.chip}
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
            active={rightOpen || drawer === "obs"}
            onClick={onObs}
          >
            <PanelRight />
          </IconButton>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {leftOpen ? (
          <aside className="hidden w-64 shrink-0 border-r border-border/60 bg-sidebar/30 md:block">
            <SessionsRail />
          </aside>
        ) : null}

        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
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

      <Sheet open={drawer === "sessions"} onOpenChange={(o) => setDrawer(o ? "sessions" : null)}>
        <SheetContent side="left" className="w-[86vw] max-w-72 p-0">
          <SheetTitle className="sr-only">Sessions</SheetTitle>
          <SessionsRail onNavigate={() => setDrawer(null)} />
        </SheetContent>
      </Sheet>
      <Sheet open={drawer === "obs"} onOpenChange={(o) => setDrawer(o ? "obs" : null)}>
        <SheetContent side="right" className="w-[86vw] max-w-80 p-0">
          <SheetTitle className="sr-only">Engine metrics</SheetTitle>
          <ObservabilityRail />
        </SheetContent>
      </Sheet>
    </div>
  );
}
