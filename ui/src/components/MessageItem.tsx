import { useState } from "react";
import { Brain, ChevronRight, User, Sparkles, AlertCircle, RotateCcw } from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Markdown } from "./Markdown";
import { useEngineInfo } from "@/lib/engineInfo";
import { cn } from "cn";
import type { ChatMessage } from "@/lib/types";

export function MessageItem({ message, onRetry }: { message: ChatMessage; onRetry?: () => void }) {
  const isUser = message.role === "user";
  const [open, setOpen] = useState(false);
  const hasReasoning = !!message.reasoning && message.reasoning.length > 0;
  const engine = useEngineInfo();
  const author = isUser ? "You" : (engine.displayName ?? "Assistant");
  const drafting = !isUser && engine.mtp;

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
          <span className="truncate text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
            {author}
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
              <div className="mt-2 rounded-lg border border-border/40 bg-muted/20 p-3 text-[13px] text-muted-foreground">
                <Markdown text={message.reasoning!} className="text-[13px] text-muted-foreground" />
              </div>
            </CollapsibleContent>
          </Collapsible>
        )}

        {message.error ? (
          <div className="flex flex-col gap-2 rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 size-4 shrink-0" />
              <span className="whitespace-pre-wrap break-words">{message.error}</span>
            </div>
            {onRetry ? (
              <div>
                <Button
                  size="sm"
                  variant="outline"
                  className="h-7 gap-1.5 border-destructive/40 text-destructive hover:text-destructive"
                  onClick={onRetry}
                >
                  <RotateCcw className="size-3.5" /> Retry
                </Button>
              </div>
            ) : null}
          </div>
        ) : isUser ? (
          <div className="whitespace-pre-wrap text-[15px] leading-relaxed text-foreground/90 break-words">
            {message.content}
          </div>
        ) : (
          <div className="min-w-0">
            {message.content ? <Markdown text={message.content} /> : null}
            {message.streaming && (
              <span
                className={cn(
                  "inline-block h-4 w-[2px] animate-pulse bg-primary align-middle",
                  message.content ? "ml-0.5" : "",
                )}
              />
            )}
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
                {drafting ? "mtp" : "df2"} {message.timings.accepted}/{message.timings.drafted}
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
