import { useMemo, useState } from "react";
import { Download, HardDrive, RefreshCw, Search, Settings2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useStudio } from "@/lib/store";
import { familyLabel, formatBytes, loadedModel, buildLoadBody } from "@/lib/models";
import { engineAction, postConfig } from "@/lib/api";
import { useElapsed } from "@/lib/useElapsed";
import type { StudioModel } from "@/lib/types";
import { cn } from "cn";

/** One row: select for the settings below; Load or Unload on the right. */
function ModelRow({
  model,
  selected,
  loaded,
  external,
  busy,
  opText,
  onSelect,
  onLoad,
  onUnload,
}: {
  model: StudioModel;
  selected: boolean;
  loaded: boolean;
  external: boolean;
  busy: boolean;
  /** "Loading…" / "Unloading…" on the row this operation targets, else null. */
  opText: string | null;
  onSelect: () => void;
  onLoad: () => void;
  onUnload: () => void;
}) {
  return (
    <li>
      <div
        className={cn(
          "group/row relative flex items-start gap-1 rounded-lg pr-1 transition-colors",
          selected ? "bg-sidebar-accent text-foreground" : "text-muted-foreground hover:bg-sidebar-accent/50",
        )}
      >
        {selected ? (
          <span className="absolute top-1/2 left-0 h-7 w-[2px] -translate-y-1/2 rounded-full bg-primary" aria-hidden />
        ) : null}

        <button
          type="button"
          onClick={onSelect}
          aria-pressed={selected}
          aria-label={`${model.name}, ${familyLabel(model.family)}, ${formatBytes(model.size_bytes)}${
            loaded ? ", loaded" : ""
          }. Show its settings.`}
          className="flex min-w-0 flex-1 flex-col items-start gap-1 rounded-lg py-2 pl-2.5 text-left focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
        >
          <span className="flex w-full min-w-0 items-center gap-1.5">
            <span className={cn("min-w-0 flex-1 truncate text-[13px]", selected && "font-medium")} title={model.name}>
              {model.name}
            </span>
            {loaded ? (
              <span
                role="img"
                aria-label="Loaded"
                title="Loaded"
                className="size-1.5 shrink-0 rounded-full bg-success"
              />
            ) : null}
          </span>
          <span className="flex w-full min-w-0 items-center gap-1.5 text-[10.5px] text-muted-foreground/80">
            <span
              className={cn(
                "shrink-0 rounded-sm border px-1 py-px text-[9.5px] tracking-wide uppercase",
                model.family === "qwen4" ? "border-primary/35 text-primary/90" : "border-border/70",
              )}
            >
              {familyLabel(model.family)}
            </span>
            <span className="metric truncate">{formatBytes(model.size_bytes)}</span>
            <span aria-hidden>·</span>
            <span className="truncate">{model.sidecar ? "page file" : model.sidecar === false ? "no page file" : "GGUF"}</span>
          </span>
        </button>

        <div className="flex shrink-0 items-center pt-1.5">
          {external ? null : busy ? (
            opText ? (
              <span className="flex items-center gap-1.5 pr-1 text-[10.5px] text-primary" role="status">
                <span className="size-1.5 animate-pulse rounded-full bg-primary" aria-hidden />
                {opText}
              </span>
            ) : (
              <Button variant="outline" size="sm" disabled className="h-7 px-2 text-[11px]" title="Another model is loading">
                Load
              </Button>
            )
          ) : loaded ? (
            <Button
              variant="ghost"
              size="sm"
              onClick={onUnload}
              aria-label={`Unload ${model.name}`}
              title={`Unload ${model.name}`}
              className="h-7 px-2 text-[11px] text-muted-foreground hover:text-destructive max-md:h-9"
            >
              Unload
            </Button>
          ) : (
            <Button
              variant="outline"
              size="sm"
              onClick={onLoad}
              aria-label={`Load ${model.name}`}
              title={`Load ${model.name}`}
              className="h-7 gap-1 px-2 text-[11px] max-md:h-9"
            >
              <Download className="size-3" /> Load
            </Button>
          )}
        </div>
      </div>
    </li>
  );
}

export function ModelsRail({ onNavigate }: { onNavigate?: () => void }) {
  const models = useStudio((s) => s.models);
  const modelDirs = useStudio((s) => s.modelDirs);
  const modelsError = useStudio((s) => s.modelsError);
  const modelsUnsupported = useStudio((s) => s.modelsUnsupported);
  const modelsLoading = useStudio((s) => s.modelsLoading);
  const loadModels = useStudio((s) => s.loadModels);
  const selectedModelId = useStudio((s) => s.selectedModelId);
  const selectModel = useStudio((s) => s.selectModel);
  const setCenterTab = useStudio((s) => s.setCenterTab);
  const stats = useStudio((s) => s.stats);
  const engineOp = useStudio((s) => s.engineOp);
  const runEngineOp = useStudio((s) => s.runEngineOp);
  const [query, setQuery] = useState("");

  const external = stats?.external === true;
  const running = stats?.engine_up === true;
  // A stopped engine has nothing loaded: every row offers Load, including the saved model.
  const loaded = running ? loadedModel(models, stats) : null;
  const busy = !!engineOp && !engineOp.done;
  const elapsed = useElapsed(engineOp?.startedAt ?? null, busy);
  const selected = models.find((m) => m.id === selectedModelId) ?? null;
  const feedback =
    engineOp && engineOp.kind !== "apply"
      ? engineOp.error
        ? busy
          ? `The proxy said: ${engineOp.error} Still waiting for the engine…`
          : `Failed: ${engineOp.error}`
        : engineOp.done
          ? engineOp.note
          : null
      : null;

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? models.filter(
          (m) =>
            m.name.toLowerCase().includes(q) ||
            m.path.toLowerCase().includes(q) ||
            m.family.toLowerCase().includes(q) ||
            familyLabel(m.family).toLowerCase().includes(q),
        )
      : models;
    return [...filtered].sort((a, b) => {
      const al = a.id === loaded?.id ? 0 : 1;
      const bl = b.id === loaded?.id ? 0 : 1;
      if (al !== bl) return al - bl;
      return a.name.localeCompare(b.name);
    });
  }, [models, query, loaded?.id]);

  const openSettings = () => {
    setCenterTab("config");
    onNavigate?.();
  };

  const onLoad = (m: StudioModel) => {
    selectModel(m.id);
    void runEngineOp("load", () => postConfig(buildLoadBody(m.family, m.path)), {
      label: m.name,
      selectModelId: m.id,
    });
  };

  return (
    <div className="flex h-full min-h-0 w-full flex-col">
      <div className="flex shrink-0 flex-col gap-2 px-2.5 pt-3 pb-2">
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <label htmlFor="models-search" className="sr-only">
            Search models
          </label>
          <Input
            id="models-search"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search models…"
            aria-label="Search models"
            className="h-8 bg-background/50 pr-7 pl-7 text-[12.5px]"
          />
          {query ? (
            <button
              type="button"
              aria-label="Clear model search"
              onClick={() => setQuery("")}
              className="absolute top-1/2 right-1 flex size-6 -translate-y-1/2 items-center justify-center rounded-md text-muted-foreground hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
            >
              <X className="size-3.5" />
            </button>
          ) : null}
        </div>
        <div className="flex items-center justify-between px-0.5">
          <span className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">On disk</span>
          <span className="flex items-center gap-1">
            <span className="metric text-[10.5px] text-muted-foreground/70">{rows.length}</span>
            <button
              type="button"
              aria-label="Refresh the model list"
              title="Read the model folders again"
              onClick={() => void loadModels()}
              disabled={modelsLoading || busy}
              className="flex size-6 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none disabled:opacity-50 max-md:size-9"
            >
              <RefreshCw className={cn("size-3", modelsLoading && "animate-spin")} />
            </button>
          </span>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain pb-2">
        {modelsUnsupported ? (
          <p className="px-3 py-2 text-[11.5px] leading-relaxed text-muted-foreground">
            This proxy does not list models on disk (older version). The list is read-only; the model is set on
            the Config tab.
          </p>
        ) : null}

        {!modelsUnsupported && external ? (
          <p className="px-3 py-2 text-[11.5px] leading-relaxed text-muted-foreground">
            The engine runs outside Studio, so this list is read-only. Choosing a row shows its saved settings.
          </p>
        ) : null}

        {feedback ? (
          <p
            role="status"
            className={cn(
              "px-3 py-1.5 text-[11.5px] leading-relaxed",
              engineOp?.error ? (busy ? "text-warning" : "text-destructive") : "text-success",
            )}
          >
            {feedback}
          </p>
        ) : null}

        {modelsError ? (
          <p className="px-3 py-2 text-[11.5px] leading-relaxed text-destructive" role="status" title={modelsError}>
            The model folders could not be read: {modelsError}
          </p>
        ) : null}

        {rows.length === 0 && !modelsUnsupported && !modelsLoading ? (
          <div className="px-3 py-3 text-[11.5px] leading-relaxed text-muted-foreground">
            <p>{query ? `No model matches “${query}”.` : "No model files found."}</p>
            {!query && modelDirs.length === 0 ? (
              <p className="mt-1 text-muted-foreground/80">
                Add a folder to <span className="metric">model_dirs</span> in the proxy config.
              </p>
            ) : null}
          </div>
        ) : null}

        <ul className="flex flex-col gap-0.5 px-1.5">
          {rows.map((m) => {
            const isLoaded = loaded?.id === m.id;
            return (
              <ModelRow
                key={m.id}
                model={m}
                selected={selectedModelId === m.id}
                loaded={isLoaded}
                external={external}
                busy={busy}
                opText={
                  busy && engineOp?.label === m.name
                    ? engineOp.kind === "stop"
                      ? "Unloading…"
                      : `Loading… ${elapsed} s`
                    : null
                }
                onSelect={() => selectModel(m.id)}
                onLoad={() => onLoad(m)}
                onUnload={() => void runEngineOp("stop", () => engineAction("stop"), { label: m.name })}
              />
            );
          })}
        </ul>
      </div>

      <div className="shrink-0 border-t border-border/50 px-2.5 py-2">
        <Button
          variant="outline"
          onClick={openSettings}
          className="h-8 w-full justify-start gap-2 border-border/70 bg-transparent text-[12px] font-medium hover:bg-muted/60"
        >
          <Settings2 className="size-3.5" />
          <span className="truncate">
            {selected ? `Settings: ${selected.name}` : "Model settings"}
          </span>
        </Button>
        <p className="mt-2 flex items-center gap-1.5 px-0.5 text-[10.5px] text-muted-foreground/70">
          <HardDrive className="size-3 shrink-0" aria-hidden />
          <span className="truncate" title={modelDirs.join("\n") || undefined}>
            {modelDirs.length > 0
              ? `${modelDirs.length} model folder${modelDirs.length === 1 ? "" : "s"}`
              : "Model folders come from the proxy"}
          </span>
        </p>
      </div>
    </div>
  );
}

export default ModelsRail;
