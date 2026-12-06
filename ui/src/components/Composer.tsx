import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, Brain, RotateCcw, Settings2, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { useIsPhone } from "@/hooks/useMediaQuery";
import { DEFAULT_PARAMS, EFFORTS } from "@/lib/types";
import { cn } from "cn";

/** API values stay as the engine expects them; only the labels get plain language. */
const EFFORT_LABEL: Record<string, string> = {
  none: "Off",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "X-High",
};

const MAX_TEXTAREA_PX = 208; // ~8 lines at 15.5 px / 1.6

function Row({ label, hint, value, children }: { label: string; hint?: string; value: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1.5">
      <span className="flex items-baseline justify-between gap-2">
        <span className="text-[12.5px] font-medium text-foreground">{label}</span>
        <span className="metric text-[11.5px] text-muted-foreground">{value}</span>
      </span>
      {children}
      {hint ? <span className="text-[11px] leading-tight text-muted-foreground/80">{hint}</span> : null}
    </label>
  );
}

function SettingsPanel({ onClose }: { onClose: () => void }) {
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const ref = useRef<HTMLDivElement>(null);
  const firstRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    firstRef.current?.focus();
    const onDoc = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose();
    };
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  return (
    <div
      ref={ref}
      role="dialog"
      aria-label="Sampling settings"
      className="absolute right-0 bottom-full z-50 mb-2 w-[min(20rem,calc(100vw-1.5rem))] rounded-xl border border-border/70 bg-popover p-3.5 shadow-2xl"
    >
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-[13px] font-semibold">Sampling</h2>
        <Button
          size="xs"
          variant="ghost"
          className="h-6 gap-1 text-[11px] text-muted-foreground"
          onClick={() => setParams({ ...DEFAULT_PARAMS })}
        >
          <RotateCcw className="size-3" /> Reset
        </Button>
      </div>

      <div className="flex flex-col gap-4">
        <Row label="Temperature" value={params.temperature.toFixed(2)} hint="0 repeats the same answer; higher is more varied.">
          <input
            ref={firstRef}
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={Math.min(params.temperature, 1.5)}
            onChange={(e) => setParams({ temperature: Number(e.target.value) })}
            aria-label="Temperature"
            className="h-1.5 w-full cursor-pointer accent-[var(--primary)]"
          />
        </Row>

        <Row label="Top-k" value={String(params.top_k)} hint="How many candidate tokens the engine compares at each step.">
          <input
            type="range"
            min={1}
            max={100}
            step={1}
            value={Math.min(params.top_k, 100)}
            onChange={(e) => setParams({ top_k: Number(e.target.value) })}
            aria-label="Top-k"
            className="h-1.5 w-full cursor-pointer accent-[var(--primary)]"
          />
        </Row>

        <div className="flex flex-col gap-1.5">
          <Row label="Longest answer" value={`${params.max_tokens.toLocaleString()} tok`} hint="Includes thinking tokens. Longer answers take longer.">
            <input
              type="number"
              min={64}
              max={32768}
              step={64}
              value={params.max_tokens}
              onChange={(e) => {
                const n = Number(e.target.value);
                if (Number.isFinite(n)) setParams({ max_tokens: Math.max(64, Math.min(32768, Math.round(n))) });
              }}
              aria-label="Longest answer, in tokens"
              className="h-8 w-full rounded-lg border border-input bg-background/60 px-2.5 text-[13px] tabular-nums focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none"
            />
          </Row>
          <div className="flex gap-1.5">
            {[512, 1024, 2048, 4096].map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => setParams({ max_tokens: n })}
                aria-pressed={params.max_tokens === n}
                className={cn(
                  "h-7 flex-1 rounded-md border text-[11.5px] transition-colors focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none",
                  params.max_tokens === n
                    ? "border-primary/40 bg-primary/15 text-primary"
                    : "border-border/60 text-muted-foreground hover:text-foreground",
                )}
              >
                {n >= 1024 ? `${n / 1024}K` : n}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export function Composer({
  onSend,
  onStop,
  busy,
  disabled,
}: {
  onSend: (text: string) => void;
  onStop: () => void;
  busy: boolean;
  disabled: boolean;
}) {
  const draft = useStudio((s) => s.draft);
  const setDraft = useStudio((s) => s.setDraft);
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const activeId = useStudio((s) => s.activeId);
  const isPhone = useIsPhone();
  const ref = useRef<HTMLTextAreaElement>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const effort = params.enable_thinking ? params.reasoning_effort : "none";

  // Grow with the text up to eight lines, then scroll inside the box.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_TEXTAREA_PX)}px`;
  }, [draft]);

  // Focus the box on open (not on phones, where it would pop the keyboard) and on session switch.
  useEffect(() => {
    if (!isPhone) ref.current?.focus();
  }, [isPhone, activeId]);

  const submit = () => {
    const t = draft.trim();
    if (!t || busy || disabled) return;
    onSend(t);
    setDraft("");
    ref.current?.focus();
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  const setEffort = (v: string) => {
    if (v === "none") setParams({ reasoning_effort: "none", enable_thinking: false });
    else setParams({ reasoning_effort: v, enable_thinking: true });
  };

  const canSend = !disabled && !busy && draft.trim().length > 0;

  return (
    <div className="shrink-0 border-t border-border/60 bg-background/85 px-3 pt-3 pb-2.5 backdrop-blur sm:px-6">
      <div className="mx-auto w-full max-w-[42rem]">
        <div
          className={cn(
            "relative rounded-2xl border bg-card/70 shadow-sm transition-colors focus-within:border-primary/50",
            disabled ? "border-warning/35" : "border-border/70",
          )}
        >
          <label htmlFor="composer" className="sr-only">
            Message
          </label>
          <textarea
            id="composer"
            ref={ref}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKey}
            rows={1}
            placeholder={busy ? "Answering… press Stop to interrupt" : "Message the model…"}
            aria-describedby="composer-hint"
            className="max-h-[13rem] w-full resize-none bg-transparent px-4 pt-3 pb-1 text-[15.5px] leading-[1.6] text-foreground placeholder:text-muted-foreground/70 focus:outline-none"
          />

          <div className="flex items-center gap-1.5 px-2 pb-2 sm:gap-2">
            <div className="flex min-w-0 items-center gap-1">
              <Brain className="ml-1 size-3.5 shrink-0 text-muted-foreground max-sm:hidden" aria-hidden />
              <label htmlFor="effort" className="sr-only">
                Reasoning effort
              </label>
              <div className="relative">
                <select
                  id="effort"
                  value={effort}
                  onChange={(e) => setEffort(e.target.value)}
                  className="h-8 cursor-pointer appearance-none rounded-lg border border-border/60 bg-transparent pr-6 pl-2 text-[12.5px] text-foreground transition-colors hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-sm:h-9"
                  aria-label={`Reasoning effort: ${EFFORT_LABEL[effort] ?? effort}`}
                >
                  {EFFORTS.map((e) => (
                    <option key={e} value={e} className="bg-popover text-foreground">
                      {EFFORT_LABEL[e] ?? e}
                    </option>
                  ))}
                </select>
                <svg
                  className="pointer-events-none absolute top-1/2 right-1.5 size-3.5 -translate-y-1/2 text-muted-foreground"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden
                >
                  <path d="M4 6l4 4 4-4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
              <span className="hidden text-[11.5px] text-muted-foreground sm:inline">reasoning</span>
            </div>

            <Button
              variant="ghost"
              size="sm"
              aria-expanded={settingsOpen}
              onClick={() => setSettingsOpen((v) => !v)}
              className="h-8 gap-1.5 px-2 text-[12.5px] text-muted-foreground hover:text-foreground max-sm:h-9 max-sm:px-2.5"
            >
              <Settings2 className="size-3.5" />
              <span className="max-sm:sr-only">Settings</span>
            </Button>

            <span className="metric ml-auto hidden text-[11px] text-muted-foreground/70 md:inline">
              temp {params.temperature.toFixed(2)} · max {params.max_tokens.toLocaleString()} tok
            </span>

            {busy ? (
              <Button
                variant="outline"
                onClick={onStop}
                className="ml-auto h-9 gap-1.5 rounded-xl border-destructive/40 px-3.5 text-destructive hover:bg-destructive/10 hover:text-destructive md:ml-0"
              >
                <Square className="size-3.5 fill-current" /> Stop
              </Button>
            ) : (
              <Button
                onClick={submit}
                disabled={!canSend}
                aria-label="Send message"
                className="ml-auto h-9 gap-1.5 rounded-xl px-3.5 font-medium shadow-sm md:ml-0"
              >
                <ArrowUp className="size-4" /> Send
              </Button>
            )}
          </div>

          {settingsOpen ? <SettingsPanel onClose={() => setSettingsOpen(false)} /> : null}
        </div>

        <div
          id="composer-hint"
          className="mt-1.5 flex min-h-4 items-center justify-between gap-2 px-1 text-[11px] text-muted-foreground/70"
        >
          <span className="hidden sm:inline">Enter to send · Shift+Enter for a new line</span>
          {disabled ? (
            <span className="text-warning/90" role="status">
              Engine offline — you can keep typing, Send is disabled
            </span>
          ) : (
            <span className="metric">{draft.length > 0 ? `${draft.length.toLocaleString()} chars` : ""}</span>
          )}
        </div>
      </div>
    </div>
  );
}
