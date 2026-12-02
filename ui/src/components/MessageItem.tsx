import { useState } from "react";
import { Brain, ChevronRight, User, Sparkles, AlertCircle } from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Badge } from "@/components/ui/badge";
import { cn } from "cn";
import type { ChatMessage } from "@/lib/types";

export function MessageItem({ message }: { message: ChatMessage }) {
  const isUser = message.role === "user";
  const [open, setOpen] = useState(false);
  const hasReasoning = !!message.reasoning && message.reasoning.length > 0;

  return (
    <div className={cn("group flex gap-3 px-1 py-4", isUser ? "" : "")}>
      <div
        className={cn(
          "mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-lg border",
          isUser ? "border-border/60 bg-secondary text-muted-foreground" : "border-primary/30 bg-primary/10 text-primary",
        )}
      >
        {isUser ? <User className="size-3.5" /> : <Sparkles className="size-3.5" />}
      </div>
      <div className="min-w-0 flex-1 space-y-2">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
            {isUser ? "You" : "Inkling 2 Mini"}
          </span>
          {message.streaming && (
            <span className="flex items-center gap-1 text-[11px] text-primary">
              <span className="size-1.5 animate-pulse rounded-full bg-primary" /> generating
            </span>
          )}
        </div>

        {hasReasoning && (
          <Collapsible open={open} onOpenChange={setOpen}>
            <CollapsibleTrigger className="flex items-center gap-1.5 rounded-md border border-border/50 bg-muted/30 px-2.5 py-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground">
              <Brain className="size-3.5" />
              <span>Reasoning</span>
              <span className="metric text-[10px] opacity-60">{message.reasoning!.length} chars</span>
              <ChevronRight className={cn("size-3.5 transition-transform", open && "rotate-90")} />
            </CollapsibleTrigger>
            <CollapsibleContent>
              <div className="mt-2 whitespace-pre-wrap rounded-lg border border-border/40 bg-muted/20 p-3 text-[13px] leading-relaxed text-muted-foreground">
                {message.reasoning}
              </div>
            </CollapsibleContent>
          </Collapsible>
        )}

        {message.error ? (
          <div className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
            <AlertCircle className="mt-0.5 size-4 shrink-0" />
            <span className="whitespace-pre-wrap">{message.error}</span>
          </div>
        ) : (
          <div className="whitespace-pre-wrap text-[15px] leading-relaxed text-foreground/90">
            {message.content}
            {message.streaming && <span className="ml-0.5 inline-block h-4 w-[2px] animate-pulse bg-primary align-middle" />}
          </div>
        )}

        {message.timings && !message.streaming && (
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
            <Badge variant="secondary" className="metric font-normal">
              {message.timings.tps.toFixed(1)} tok/s
            </Badge>
            <Badge variant="outline" className="metric font-normal text-muted-foreground">
              prefill {Math.round(message.timings.prefill_ms)} ms
            </Badge>
            <Badge variant="outline" className="metric font-normal text-muted-foreground">
              decode {Math.round(message.timings.decode_ms)} ms
            </Badge>
            {message.timings.drafted > 0 && (
              <Badge variant="outline" className="metric font-normal text-muted-foreground">
                df2 {message.timings.accepted}/{message.timings.drafted}
              </Badge>
            )}
            {message.timings.cached > 0 && (
              <Badge variant="outline" className="metric font-normal text-success">
                kv hit {message.timings.cached}
              </Badge>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
