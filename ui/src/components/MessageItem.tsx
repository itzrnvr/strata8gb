import { memo, useCallback, useState } from "react";
import {
  AlertTriangle,
  Brain,
  Check,
  ChevronDown,
  Copy,
  Pencil,
  RotateCcw,
  Sparkles,
  X,
} from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Button } from "@/components/ui/button";
import { Markdown, InlineMarkdown, copyText } from "./Markdown";
import { cn } from "cn";
import type { ChatMessage } from "@/lib/types";

/** 1240 -> "1.2 s", 830 -> "830 ms". Stats read as time, not as a raw millisecond count. */
function fmtMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

/** A tooltip-free icon action; label shows from `sm` up, the icon alone on phones. */
function Action({
  label,
  onClick,
  disabled,
  children,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-[11.5px] font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-40 max-sm:h-10 max-sm:px-2.5"
    >
      {children}
      <span className="max-sm:sr-only">{label}</span>
    </button>
  );
}

/** Errors arrive as `HTTP 502: <html>` or a JSON blob; say what happened, keep the raw text in the title. */
function friendlyError(raw: string): string {
  const http = /^HTTP (\d{3})/.exec(raw);
  if (http) {
    const code = http[1];
    if (code === "502" || code === "503" || code === "504")
      return "The engine did not answer. It may be restarting — retry in a moment.";
    if (code === "401" || code === "403") return "The engine refused the request (authorisation).";
    if (code === "400") return "The engine rejected this request. The message may be too long for the context.";
    return `The engine returned an error (${code}).`;
  }
  if (/Failed to fetch|NetworkError|TypeError/i.test(raw)) return "Could not reach the engine. Check that it is running.";
  return raw.length > 240 ? `${raw.slice(0, 240)}…` : raw;
}

function MessageActions({
  message,
  isUser,
  busy,
  onRegenerate,
  onRetry,
  onStartEdit,
}: {
  message: ChatMessage;
  isUser: boolean;
  busy?: boolean;
  onRegenerate?: () => void;
  onRetry?: () => void;
  onStartEdit?: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const copy = useCallback(() => {
    void copyText(message.content).then((ok) => {
      if (!ok) return;
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    });
  }, [message.content]);

  return (
    <div className="flex flex-wrap items-center gap-0.5">
      <Action label={copied ? "Copied" : "Copy"} onClick={copy}>
        {copied ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
      </Action>
      {isUser ? (
        onStartEdit ? (
          <Action label="Edit" onClick={onStartEdit} disabled={busy}>
            <Pencil className="size-3.5" />
          </Action>
        ) : null
      ) : (
        <>
          {onRetry ? (
            <Action label="Retry" onClick={onRetry} disabled={busy}>
              <RotateCcw className="size-3.5" />
            </Action>
          ) : null}
          {onRegenerate ? (
            <Action label="Regenerate" onClick={onRegenerate} disabled={busy}>
              <RotateCcw className="size-3.5" />
            </Action>
          ) : null}
        </>
      )}
    </div>
  );
}

export interface MessageItemProps {
  message: ChatMessage;
  /** Model name for the assistant label; passed in so a stats poll cannot re-render every row. */
  author: string;
  /** The engine drafts speculatively with MTP (Qwen4) rather than DFlash2 (Inkling). */
  drafting: boolean;
  /** Print the model label above this answer (first answer of a run, not every bubble). */
  showAuthor?: boolean;
  busy?: boolean;
  onRetry?: () => void;
  onRegenerate?: () => void;
  onEditAndResend?: (text: string) => void;
}

export const MessageItem = memo(function MessageItem({
  message,
  author,
  drafting,
  showAuthor = true,
  busy,
  onRetry,
  onRegenerate,
  onEditAndResend,
}: MessageItemProps) {
  const isUser = message.role === "user";
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [editText, setEditText] = useState("");
  const hasReasoning = !!message.reasoning && message.reasoning.length > 0;
  const thinking = !!message.streaming && !message.content;
  // While the model is still thinking, keep the thoughts open so the turn visibly progresses.
  const reasoningOpen = open || thinking;

  const startEdit = () => {
    setEditText(message.content);
    setEditing(true);
  };
  const saveEdit = () => {
    const t = editText.trim();
    setEditing(false);
    if (t && t !== message.content) onEditAndResend?.(t);
  };

  const stats = message.timings;
  const showStats = !isUser && !!stats && !message.streaming && !!message.content;

  return (
    <article
      data-msg={message.role}
      data-mid={message.id}
      aria-label={isUser ? "Your message" : `Answer from ${author}`}
      className={cn(
        "group/msg relative py-5",
        !message.streaming && "[content-visibility:auto] [contain-intrinsic-size:auto_9rem]",
      )}
    >
      {isUser ? (
        <div className="flex flex-col items-end gap-1">
          {editing ? (
            <div className="w-full rounded-2xl border border-primary/40 bg-card/80 p-2.5">
              <textarea
                autoFocus
                value={editText}
                onChange={(e) => setEditText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    saveEdit();
                  }
                  if (e.key === "Escape") setEditing(false);
                }}
                rows={Math.min(10, editText.split("\n").length + 1)}
                aria-label="Edit your message"
                className="w-full resize-none bg-transparent px-1 py-1 text-[15px] leading-[1.6] text-foreground focus:outline-none"
              />
              <div className="mt-1 flex items-center justify-end gap-1.5">
                <Button size="sm" variant="ghost" className="h-7 gap-1" onClick={() => setEditing(false)}>
                  <X className="size-3.5" /> Cancel
                </Button>
                <Button size="sm" className="h-7 gap-1" onClick={saveEdit} disabled={!editText.trim()}>
                  <Check className="size-3.5" /> Send
                </Button>
              </div>
            </div>
          ) : (
            <div className="max-w-[min(85%,42rem)] rounded-2xl rounded-br-md bg-secondary/90 px-4 py-2.5 text-foreground">
              <InlineMarkdown text={message.content} />
            </div>
          )}
          {!editing ? (
            <div className="flex items-center gap-1 pr-1 opacity-100 transition-opacity md:opacity-0 md:group-hover/msg:opacity-100 md:group-focus-within/msg:opacity-100">
              <MessageActions
                message={message}
                isUser
                busy={busy}
                onStartEdit={onEditAndResend ? startEdit : undefined}
              />
            </div>
          ) : null}
        </div>
      ) : (
        <div className="flex min-w-0 flex-col gap-2">
          <div className="flex items-center gap-2">
            <span className="flex size-5 items-center justify-center rounded-md bg-primary/15 text-primary">
              <Sparkles className="size-3" />
            </span>
            <span className="truncate text-[12px] font-medium text-muted-foreground">
              {showAuthor ? author : <span className="sr-only">{author}</span>}
            </span>
            {message.streaming ? (
              <span className="flex items-center gap-1.5 text-[11.5px] text-primary">
                <span className="size-1.5 animate-pulse rounded-full bg-primary" />
                {message.content ? "streaming" : "thinking"}
              </span>
            ) : message.stopped ? (
              <span className="text-[11.5px] text-muted-foreground/80">stopped</span>
            ) : null}
          </div>

          {hasReasoning ? (
            <Collapsible open={reasoningOpen} onOpenChange={setOpen}>
              <CollapsibleTrigger
                className={cn(
                  "flex h-8 items-center gap-1.5 rounded-lg border border-border/50 bg-muted/25 pr-2 pl-2.5 text-[12px] text-muted-foreground transition-colors hover:border-border hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-sm:h-10",
                  thinking && "text-primary",
                )}
              >
                <Brain className="size-3.5" />
                <span>{thinking ? "Thinking" : "Thoughts"}</span>
                <span className="metric text-[10.5px] text-muted-foreground/70">
                  {message.reasoning!.length.toLocaleString()} chars
                </span>
                <ChevronDown className={cn("size-3.5 transition-transform", reasoningOpen && "rotate-180")} />
              </CollapsibleTrigger>
              <CollapsibleContent>
                <div className="mt-2 max-h-[26rem] overflow-y-auto rounded-lg border-l-2 border-border/60 bg-muted/15 py-2 pr-3 pl-3.5 text-[13.5px] leading-[1.6] text-muted-foreground">
                  <Markdown text={message.reasoning!} className="text-[13.5px] text-muted-foreground/90" />
                </div>
              </CollapsibleContent>
            </Collapsible>
          ) : null}

          {message.error ? (
            <div className="flex flex-col gap-2.5 rounded-xl border border-destructive/30 bg-destructive/8 p-3.5">
              <div className="flex items-start gap-2.5 text-[14px] text-destructive" title={message.error}>
                <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                <span className="break-words">{friendlyError(message.error)}</span>
              </div>
              {onRetry ? (
                <div>
                  <Button size="sm" variant="outline" className="h-8 gap-1.5" onClick={onRetry} disabled={busy}>
                    <RotateCcw className="size-3.5" /> Retry
                  </Button>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="min-w-0">
              {message.content ? (
                <Markdown text={message.content} />
              ) : !message.streaming ? (
                <p className="text-[13.5px] text-muted-foreground">
                  {message.stopped ? "Stopped before the answer began." : "No answer was recorded."} Use Regenerate to try
                  again.
                </p>
              ) : null}
              {message.streaming && message.content ? (
                <span className="ml-0.5 inline-block h-[1.05em] w-[2px] translate-y-[0.15em] animate-pulse bg-primary align-middle" />
              ) : null}
            </div>
          )}

          {!message.streaming ? (
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 pt-0.5">
              {showStats ? (
                <span className="metric flex flex-wrap items-center gap-x-2 gap-y-1 text-[11.5px] text-muted-foreground/80 [&>span+span]:before:mr-2 [&>span+span]:before:text-border [&>span+span]:before:content-['·']">
                  <span className="text-muted-foreground">{stats.tps.toFixed(1)} tok/s</span>
                  <span>prefill {fmtMs(stats.prefill_ms)}</span>
                  <span>decode {fmtMs(stats.decode_ms)}</span>
                  {stats.drafted > 0 ? (
                    <span>
                      {drafting ? "MTP" : "DF2"} {stats.accepted}/{stats.drafted} ·{" "}
                      {Math.round((stats.accepted / stats.drafted) * 100)}%
                    </span>
                  ) : null}
                  {stats.cached > 0 ? <span>{stats.cached.toLocaleString()} tok reused</span> : null}
                </span>
              ) : (
                <span />
              )}
              <div className="ml-auto flex items-center gap-0.5 opacity-100 transition-opacity md:opacity-0 md:group-hover/msg:opacity-100 md:group-focus-within/msg:opacity-100">
                <MessageActions
                  message={message}
                  isUser={false}
                  busy={busy}
                  onRetry={onRetry}
                  onRegenerate={onRegenerate}
                />
              </div>
            </div>
          ) : null}
        </div>
      )}
    </article>
  );
});

export default MessageItem;
