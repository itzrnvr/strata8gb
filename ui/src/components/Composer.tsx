import { useEffect, useLayoutEffect, useRef, type KeyboardEvent } from "react";
import { ArrowUp, Settings2, Square } from "lucide-react";
import { ModelMenu } from "./ModelMenu";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { useIsPhone } from "@/hooks/useMediaQuery";
import { cn } from "cn";

const MAX_TEXTAREA_PX = 208; // ~8 lines at 15 px / 21 px

export function Composer({
  onSend,
  onStop,
  busy,
  disabled,
  onSettings,
}: {
  onSend: (text: string) => void;
  onStop: () => void;
  busy: boolean;
  disabled: boolean;
  onSettings: () => void;
}) {
  const draft = useStudio((s) => s.draft);
  const setDraft = useStudio((s) => s.setDraft);
  const activeId = useStudio((s) => s.activeId);
  const isPhone = useIsPhone();
  const ref = useRef<HTMLTextAreaElement>(null);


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
            className="max-h-[13rem] w-full resize-none bg-transparent px-2 pt-2 pb-3 text-[16px] leading-[21px] text-foreground placeholder:text-[var(--ds-text-muted)] focus:outline-none"
          />

          <div className="flex items-center gap-1 px-0.5 pb-0.5">
              <Button
                variant="ghost"
                size="sm"
                onClick={onSettings}
                className="h-9 gap-1.5 px-2 text-[12px] text-[var(--ds-text-secondary)] hover:text-foreground max-sm:h-10 max-sm:px-2.5"
              >
                <Settings2 className="size-3.5" />
                <span className="sr-only">Sampling settings</span>
              </Button>
            <div className="ml-auto flex min-w-0 items-center gap-1">
              <ModelMenu />
            </div>

            {busy ? (
              <Button
                variant="secondary"
                onClick={onStop}
                className="h-9 gap-1.5 rounded-lg px-2.5 max-sm:h-10"
              >
                <Square className="size-3 fill-current" /> Stop
              </Button>
            ) : (
              <Button
                onClick={submit}
                disabled={!canSend}
                aria-label="Send message"
                className="size-9 rounded-lg p-0 disabled:bg-transparent disabled:text-[var(--ds-text-muted)] max-sm:size-10"
              >
                <ArrowUp className="size-4" />
              </Button>
            )}
          </div>

        </div>


      </div>
    </div>
  );
}
