import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, Brain, Settings2, Square, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { useIsPhone } from "@/hooks/useMediaQuery";
import { EFFORTS } from "@/lib/types";
import { samplingSummary } from "@/lib/sampling";
import { EFFORT_LABEL, ResetSamplingButton, SamplingControls } from "./SamplingControls";
import { cn } from "cn";

const MAX_TEXTAREA_PX = 208; // ~8 lines at 15.5 px / 1.6

function SettingsPanel({ onClose }: { onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeRef.current?.focus();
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
      className="absolute right-0 bottom-full z-50 mb-2 w-[min(22rem,calc(100vw-1.5rem))] overflow-hidden rounded-xl border border-border/70 bg-popover shadow-2xl"
    >
      <div className="flex max-h-[min(72dvh,34rem)] flex-col">
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border/60 px-3.5 py-2.5">
          <div className="flex min-w-0 flex-col">
            <h2 className="text-[13px] font-semibold">Sampling</h2>
            <p className="text-[11px] text-muted-foreground">Applies to the next message</p>
          </div>
          <div className="flex shrink-0 items-center gap-0.5">
            <ResetSamplingButton />
            <Button
              ref={closeRef}
              size="icon-xs"
              variant="ghost"
              onClick={onClose}
              aria-label="Close sampling settings"
              className="text-muted-foreground"
            >
              <X className="size-3.5" />
            </Button>
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-3.5">
          <SamplingControls showReasoning={false} />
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
  const summary = samplingSummary(params);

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
              aria-haspopup="dialog"
              onClick={() => setSettingsOpen((v) => !v)}
              className="h-8 gap-1.5 px-2 text-[12.5px] text-muted-foreground hover:text-foreground max-sm:h-9 max-sm:px-2.5"
            >
              <Settings2 className="size-3.5" />
              <span className="max-sm:sr-only">Settings</span>
            </Button>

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
          <span className="min-w-0 flex-1 truncate" title={summary}>
            {summary}
          </span>
          <span className="flex shrink-0 items-center gap-2">
            <span className="hidden md:inline">Enter to send · Shift+Enter for a new line</span>
            {disabled ? (
              <span className="text-warning/90" role="status">
                Engine offline
              </span>
            ) : (
              <span className="metric">{draft.length > 0 ? `${draft.length.toLocaleString()} chars` : ""}</span>
            )}
          </span>
        </div>
      </div>
    </div>
  );
}
