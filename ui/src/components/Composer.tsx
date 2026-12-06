import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, Brain, Settings2, Square, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { useIsPhone } from "@/hooks/useMediaQuery";
import { EFFORTS } from "@/lib/types";
import { EFFORT_LABEL, ResetSamplingButton, SamplingControls } from "./SamplingControls";
import { cn } from "cn";

const MAX_TEXTAREA_PX = 208; // ~8 lines at 15 px / 21 px

function SettingsPanel({ onClose }: { onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onDoc = (e: MouseEvent) => {
      if (e.target instanceof Element && !e.target.closest("[aria-controls=sampling-dialog]") && !ref.current?.contains(e.target)) onClose();
    };
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("click", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("click", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  return (
    <div
      ref={ref}
      id="sampling-dialog"
      role="dialog"
      aria-label="Sampling settings"
      className="absolute bottom-full left-2 z-50 mb-2 w-[min(22rem,calc(100vw-1.5rem))] overflow-hidden rounded-2xl bg-popover shadow-popover ring-1 ring-border"
    >
      <div className="flex max-h-[min(72dvh,34rem)] flex-col">
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border px-3.5 py-2.5">
          <div className="flex min-w-0 flex-col">
            <h2 className="text-[13px] font-medium">Sampling</h2>
            <p className="text-[12px] text-[var(--ds-text-secondary)]">Applies to the next message</p>
          </div>
          <div className="flex shrink-0 items-center gap-0.5">
            <ResetSamplingButton />
            <Button
              ref={closeRef}
              size="icon-xs"
              variant="ghost"
              onClick={onClose}
              aria-label="Close sampling settings"
              className="text-[var(--ds-text-secondary)]"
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
  const engine = useEngineInfo();
  const ref = useRef<HTMLTextAreaElement>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const closeSettings = useCallback(() => setSettingsOpen(false), []);

  const effort = params.enable_thinking ? params.reasoning_effort : "none";
  const openRail = useStudio((s) => s.openRail);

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
    <div className="shrink-0 px-3 pt-2 pb-3 sm:px-6 sm:pb-4">
      <div className="mx-auto w-full max-w-[39rem]">
        <div
          className={cn(
            "relative rounded-2xl bg-popover p-2 shadow-[0_4px_20px_var(--ds-shadow-color)] ring-1 ring-border transition-shadow",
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
            placeholder={busy ? "Answering… press Stop to interrupt" : "How can I help today?"}
            aria-keyshortcuts="Enter"
            className="max-h-[13rem] w-full resize-none bg-transparent px-2 pt-1 pb-2 text-[15px] leading-[21px] text-foreground placeholder:text-[var(--ds-text-muted)] focus:outline-none"
          />

          <div className="flex items-center gap-1 px-0.5 pb-0.5">
              <Button
                variant="ghost"
                size="sm"
                aria-controls="sampling-dialog"
                aria-expanded={settingsOpen}
                aria-haspopup="dialog"
                onClick={() => setSettingsOpen((v) => !v)}
                className="h-7 gap-1.5 px-2 text-[12px] text-[var(--ds-text-secondary)] hover:text-foreground max-sm:h-10 max-sm:px-2.5"
              >
                <Settings2 className="size-3.5" />
                <span className="sr-only">Sampling settings</span>
              </Button>
            <div className="ml-auto flex min-w-0 items-center gap-1">
              <div className="relative">
                <Brain
                  className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-[var(--ds-text-secondary)] max-sm:hidden"
                  aria-hidden
                />
                <label htmlFor="effort" className="sr-only">
                  Reasoning effort
                </label>
                <select
                  id="effort"
                  value={effort}
                  onChange={(e) => setEffort(e.target.value)}
                  className="h-7 cursor-pointer appearance-none rounded-lg bg-transparent py-0 pr-6 pl-7 text-[12px] text-[var(--ds-text-secondary)] transition-colors hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-sm:h-10 max-sm:pl-2"
                  aria-label={`Reasoning effort: ${EFFORT_LABEL[effort] ?? effort}`}
                >
                  {EFFORTS.map((e) => (
                    <option key={e} value={e} className="bg-popover text-foreground">
                      {EFFORT_LABEL[e] ?? e}
                    </option>
                  ))}
                </select>
                <svg
                  className="pointer-events-none absolute top-1/2 right-1.5 size-3.5 -translate-y-1/2 text-[var(--ds-text-secondary)]"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden
                >
                  <path d="M4 6l4 4 4-4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>

              {engine.displayName ? (
                <button type="button" onClick={() => openRail("models")} aria-label={`Choose model, current model ${engine.displayName}`}
                  className="max-w-[min(28vw,12rem)] truncate rounded-lg px-2 text-[12px] text-[var(--ds-text-secondary)] hover:bg-muted"
                  title={engine.displayName}
                >
                  {engine.displayName}
                </button>
              ) : null}


            </div>

            {busy ? (
              <Button
                variant="secondary"
                onClick={onStop}
                className="h-7 gap-1.5 rounded-lg px-2.5 max-sm:h-10"
              >
                <Square className="size-3 fill-current" /> Stop
              </Button>
            ) : (
              <Button
                onClick={submit}
                disabled={!canSend}
                aria-label="Send message"
                className="size-7 rounded-lg p-0 disabled:bg-transparent disabled:text-[var(--ds-text-muted)] max-sm:size-10"
              >
                <ArrowUp className="size-4" />
              </Button>
            )}
          </div>

          {settingsOpen ? <SettingsPanel onClose={closeSettings} /> : null}
        </div>


      </div>
    </div>
  );
}
