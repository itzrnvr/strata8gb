import { useEffect, useState } from "react";
import { Activity, Cpu, Gauge, MessagesSquare, Settings2, FlaskConical, CircleDot, Menu, PanelRight } from "lucide-react";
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
import { cn } from "cn";

export function StudioShell() {
  const centerTab = useStudio((s) => s.centerTab);
  const setCenterTab = useStudio((s) => s.setCenterTab);
  const engineUp = useStudio((s) => s.engineUp);
  const phase = useStudio((s) => s.phase);
  const liveTps = useStudio((s) => s.liveTps);
  const stats = useStudio((s) => s.stats);
  const engine = useEngineInfo();
  const [mobSessions, setMobSessions] = useState(false);
  const [mobStats, setMobStats] = useState(false);

  useEffect(() => {
    document.title = engine.chip ? `Strata Studio · ${engine.chip}` : "Strata Studio";
  }, [engine.chip]);

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-background">
      <header className="flex h-12 shrink-0 items-center gap-2 border-b border-border/60 px-3 sm:gap-3 sm:px-4">
        <Button variant="ghost" size="sm" className="size-8 p-0 md:hidden" onClick={() => setMobSessions(true)} aria-label="Sessions">
          <Menu className="size-4" />
        </Button>
        <div className="flex items-center gap-2">
          <div className="flex size-6 items-center justify-center rounded-md bg-primary/15 text-primary">
            <Activity className="size-3.5" />
          </div>
          <span className="text-sm font-semibold tracking-tight">Strata Studio</span>
        </div>
        {engine.chip ? (
          <Badge variant="outline" className="metric hidden max-w-[16rem] truncate font-normal text-muted-foreground sm:inline-flex">
            {engine.chip}
          </Badge>
        ) : null}
        <div className="ml-auto flex items-center gap-2 sm:gap-3">
          <span className="metric hidden text-xs text-muted-foreground sm:inline">
            {phase === "decode" ? `${liveTps.toFixed(1)} tok/s` : phase === "prefill" ? "prefill…" : "idle"}
          </span>
          <Tooltip>
            <TooltipTrigger
              render={
                <div className="flex items-center gap-1.5 text-xs">
                  <CircleDot className={cn("size-3.5", engineUp ? "text-success" : "text-destructive")} />
                  <span className={cn("hidden sm:inline", engineUp ? "text-muted-foreground" : "text-destructive")}>
                    {engineUp ? (engine.external ? "engine online · external" : "engine online") : "offline"}
                  </span>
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
          <Button variant="ghost" size="sm" className="size-8 p-0 lg:hidden" onClick={() => setMobStats(true)} aria-label="Metrics">
            <PanelRight className="size-4" />
          </Button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <div className="hidden md:block">
          <SessionsRail />
        </div>

        <main className="flex min-h-0 min-w-0 flex-1 flex-col">
          <Tabs value={centerTab} onValueChange={(v) => setCenterTab(v as "chat" | "bench" | "config")} className="flex h-full flex-col gap-0">
            <div className="flex items-center border-b border-border/60 px-2 py-2 sm:px-3">
              <TabsList variant="line" className="h-8">
                <TabsTrigger value="chat" className="gap-1.5 px-2 sm:px-3">
                  <MessagesSquare className="size-3.5" /> <span className="hidden sm:inline">Chat</span>
                </TabsTrigger>
                <TabsTrigger value="bench" className="gap-1.5 px-2 sm:px-3">
                  <FlaskConical className="size-3.5" /> <span className="hidden sm:inline">Bench</span>
                </TabsTrigger>
                <TabsTrigger value="config" className="gap-1.5 px-2 sm:px-3">
                  <Settings2 className="size-3.5" /> <span className="hidden sm:inline">Config</span>
                </TabsTrigger>
              </TabsList>
              <div className="ml-auto hidden items-center gap-1.5 pr-1 text-[11px] text-muted-foreground/60 sm:flex">
                <Gauge className="size-3.5" />
                <span className="metric">{stats?.derived?.moe_gpu_pct ?? 0}% experts in VRAM</span>
                <Cpu className="ml-2 size-3.5" />
                <span className="metric">{stats?.gpu?.util ?? 0}% GPU</span>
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

        <aside className="hidden w-80 shrink-0 border-l border-border/60 bg-card/20 lg:block">
          <ObservabilityRail />
        </aside>
      </div>

      <Sheet open={mobSessions} onOpenChange={setMobSessions}>
        <SheetContent side="left" className="w-72 p-0">
          <SheetTitle className="sr-only">Sessions</SheetTitle>
          <div className="h-full" onClick={() => setMobSessions(false)}>
            <SessionsRail />
          </div>
        </SheetContent>
      </Sheet>
      <Sheet open={mobStats} onOpenChange={setMobStats}>
        <SheetContent side="right" className="w-80 p-0">
          <SheetTitle className="sr-only">Observability</SheetTitle>
          <div className="h-full">
            <ObservabilityRail />
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
