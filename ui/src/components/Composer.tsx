import { useRef, useState, type KeyboardEvent } from "react";
import { ArrowUp, Square, Brain } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useStudio } from "@/lib/store";
import { EFFORTS } from "@/lib/types";
import { cn } from "cn";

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
  const [text, setText] = useState("");
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const ref = useRef<HTMLTextAreaElement>(null);

  const submit = () => {
    const t = text.trim();
    if (!t || busy || disabled) return;
    onSend(t);
    setText("");
    if (ref.current) ref.current.style.height = "auto";
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <div className="border-t border-border/60 bg-background/80 p-4 backdrop-blur">
      <div className="mx-auto max-w-3xl">
        <div className="rounded-2xl border border-border/70 bg-card/60 shadow-sm transition-colors focus-within:border-primary/40">
          <textarea
            ref={ref}
            value={text}
            disabled={disabled}
            onChange={(e) => {
              setText(e.target.value);
              e.target.style.height = "auto";
              e.target.style.height = Math.min(e.target.scrollHeight, 220) + "px";
            }}
            onKeyDown={onKey}
            rows={1}
            placeholder={disabled ? "Engine offline — load it from the Config panel" : "Send a prompt…  (Enter to send, Shift+Enter for newline)"}
            className="max-h-[220px] w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[15px] leading-relaxed text-foreground placeholder:text-muted-foreground/60 focus:outline-none disabled:opacity-50"
          />
          <div className="flex items-center gap-2 px-3 pb-3">
            <div className="flex items-center gap-1.5">
              <Brain className="size-3.5 text-muted-foreground" />
              <Select value={params.reasoning_effort} onValueChange={(v) => setParams({ reasoning_effort: String(v) })}>
                <SelectTrigger size="sm" className="h-7 gap-1 border-border/60 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {EFFORTS.map((e) => (
                    <SelectItem key={e} value={e}>
                      {e}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <Tooltip>
              <TooltipTrigger
                render={
                  <div className="flex items-center gap-1.5 rounded-md px-1.5 py-1 text-xs text-muted-foreground">
                    <Switch
                      checked={params.enable_thinking}
                      onCheckedChange={(c) => setParams({ enable_thinking: !!c })}
                      className="scale-90"
                    />
                    <span>think</span>
                  </div>
                }
              />
              <TooltipContent>Toggle chain-of-thought</TooltipContent>
            </Tooltip>
            <span className="metric ml-auto text-[11px] text-muted-foreground/70">
              temp {params.temperature.toFixed(2)} · top_k {params.top_k} · max {params.max_tokens}
            </span>
            {busy ? (
              <Button size="sm" variant="destructive" onClick={onStop} className="h-8 gap-1.5">
                <Square className="size-3.5" /> Stop
              </Button>
            ) : (
              <Button size="sm" onClick={submit} disabled={disabled || !text.trim()} className="h-8 gap-1.5">
                <ArrowUp className="size-4" /> Send
              </Button>
            )}
          </div>
        </div>
        <p className={cn("mt-2 text-center text-[11px] text-muted-foreground/50")}>
          Inkling 2 Mini · strata8gb engine · graphs off · sampling & system prompt in Config
        </p>
      </div>
    </div>
  );
}
