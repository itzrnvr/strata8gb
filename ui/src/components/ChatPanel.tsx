import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowDown, RefreshCw, ServerCrash } from "lucide-react";
import { Button } from "@/components/ui/button";
import { MessageItem } from "./MessageItem";
import { Composer } from "./Composer";
import { useStudio, uid } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { streamChat, type StreamUsage, type StreamTimings } from "@/lib/api";
import { samplingSummary } from "@/lib/sampling";
import type { ChatMessage } from "@/lib/types";
import { cn } from "cn";

type Wire = { role: string; content: string }[];

function historyMessage(message: ChatMessage) {
  return {
    role: message.role,
    content: message.content,
    ...(message.role === "assistant" && message.reasoning ? { reasoning_content: message.reasoning } : {}),
  };
}

/** The greeting is the one place the serif face is used. */
function greeting(now = new Date()): string {
  const h = now.getHours();
  if (h < 5) return "Working late";
  if (h < 12) return "Good morning";
  if (h < 17) return "Good afternoon";
  if (h < 22) return "Good evening";
  return "Working late";
}

export function ChatPanel({ onSettings }: { onSettings: () => void }) {
  const activeId = useStudio((s) => s.activeId);
  const messages = useStudio((s) => s.sessions.find((x) => x.id === s.activeId)?.messages);
  const systemPrompt = useStudio((s) => s.systemPrompt);
  const params = useStudio((s) => s.params);
  const engineUp = useStudio((s) => s.engineUp);
  const guardStopped = useStudio((s) => !!s.stats?.guard?.stop_reason);
  const phase = useStudio((s) => s.phase);
  const refreshing = useStudio((s) => s.refreshing);
  const refreshStats = useStudio((s) => s.refreshStats);
  const addMessage = useStudio((s) => s.addMessage);
  const patchMessage = useStudio((s) => s.patchMessage);
  const truncateFrom = useStudio((s) => s.truncateFrom);
  const setPhase = useStudio((s) => s.setPhase);
  const pushTps = useStudio((s) => s.pushTps);
  const resetTps = useStudio((s) => s.resetTps);
  const setLiveTps = useStudio((s) => s.setLiveTps);
  const engine = useEngineInfo();

  const abortRef = useRef<AbortController | null>(null);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const threadRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const metricRef = useRef({ send: 0, first: 0, count: 0, lastPush: 0 });
  const abortedRef = useRef(false);
  /** SSE chunks are coalesced to one React update per animation frame during streaming. */
  const bufRef = useRef({ content: "", reasoning: "" });
  const rafRef = useRef<number | null>(null);
  const [atBottom, setAtBottom] = useState(true);

  const busy = phase !== "idle";
  const msgs = messages ?? [];
  const last = msgs[msgs.length - 1];
  const lastLen = last?.content.length ?? 0;
  const modelName = engine.displayName ?? "the engine";

  /** Follow the stream only while the reader is already at the bottom. */
  useEffect(() => {
    if (stickRef.current) bottomRef.current?.scrollIntoView({ block: "end" });
  }, [msgs.length, lastLen]);

  /* content-visibility renders off-screen messages with an estimated height, so the first
     scroll lands short of the real bottom. While the reader is following, re-pin to the bottom
     whenever the thread's height settles (messages rendering, images loading, a new turn). */
  useEffect(() => {
    const thread = threadRef.current;
    if (!thread || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      if (!stickRef.current) return;
      const el = scrollerRef.current;
      if (el) el.scrollTop = el.scrollHeight;
    });
    ro.observe(thread);
    return () => ro.disconnect();
  }, [activeId, msgs.length === 0]);

  const onScroll = () => {
    const el = scrollerRef.current;
    if (!el) return;
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < 100;
    stickRef.current = near;
    setAtBottom(near);
  };

  const jumpToBottom = () => {
    stickRef.current = true;
    setAtBottom(true);
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  };

  /** Stream one assistant message into `aid`. Shared by send, edit-and-resend and regenerate. */
  const startStream = useCallback(
    (sid: string, aid: string, wire: Wire, clear: boolean) => {
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      metricRef.current = { send: performance.now(), first: 0, count: 0, lastPush: 0 };
      abortedRef.current = false;
      bufRef.current = { content: "", reasoning: "" };
      resetTps();
      setPhase("prefill");
      stickRef.current = true;
      patchMessage(sid, aid, {
        streaming: true,
        stopped: false,
        error: undefined,
        timings: undefined,
        ...(clear ? { content: "", reasoning: "" } : {}),
      });

      const tick = () => {
        const m = metricRef.current;
        const now = performance.now();
        if (!m.first) m.first = now;
        m.count += 1;
        if (now - m.lastPush > 200) {
          m.lastPush = now;
          const secs = (now - m.first) / 1000;
          if (secs > 0.05) pushTps(m.count / secs);
        }
      };

      const read = (mid: string, key: "content" | "reasoning") =>
        useStudio.getState().sessions.find((s) => s.id === sid)?.messages.find((m) => m.id === mid)?.[key] ?? "";

      /** Append whatever arrived since the last frame, in one store write. */
      const flush = () => {
        if (rafRef.current != null) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
        const buf = bufRef.current;
        if (!buf.content && !buf.reasoning) return;
        const next: { content?: string; reasoning?: string } = {};
        if (buf.content) next.content = read(aid, "content") + buf.content;
        if (buf.reasoning) next.reasoning = read(aid, "reasoning") + buf.reasoning;
        buf.content = "";
        buf.reasoning = "";
        patchMessage(sid, aid, next);
      };
      const schedule = () => {
        if (rafRef.current == null) rafRef.current = requestAnimationFrame(flush);
      };

      let usage: StreamUsage = {};
      let timings: StreamTimings = {};
      streamChat(
        wire,
        params,
        engine.family,
        {
          onReasoning: (chunk) => {
            setPhase("decode");
            tick();
            bufRef.current.reasoning += chunk;
            schedule();
          },
          onContent: (chunk) => {
            setPhase("decode");
            tick();
            bufRef.current.content += chunk;
            schedule();
          },
          onUsage: (u) => {
            usage = u;
          },
          onTimings: (t) => {
            timings = t;
          },
          onDone: () => {
            flush();
            const m = metricRef.current;
            const now = performance.now();
            const prefillMs = m.first ? m.first - m.send : 0;
            const decodeMs = m.first ? now - m.first : 0;
            const duration = timings.decode_ms ?? decodeMs;
            const tps = usage.decode_tokens_per_second ?? (duration > 0 ? ((usage.completion_tokens ?? m.count) * 1000) / duration : 0);
            setLiveTps(tps);
            const stopped = abortedRef.current;
            const cached = usage.prompt_tokens_details?.cached_tokens ?? usage.cached_tokens;
            const freshTokens = cached != null && usage.prompt_tokens != null ? Math.max(0, usage.prompt_tokens - cached) : null;
            patchMessage(sid, aid, {
              streaming: false,
              stopped,
              timings:
                stopped && m.count === 0
                  ? undefined
                  : {
                      prefill_ms: timings.prefill_ms ?? prefillMs,
                      decode_ms: timings.decode_ms ?? decodeMs,
                      tps,
                      drafted: timings.dflash2_drafted ?? 0,
                      accepted: timings.dflash2_accepted ?? 0,
                      cached: cached ?? 0,
                      promptTokens: usage.prompt_tokens,
                      prefillTps: freshTokens === 0 ? undefined : (usage.prefill_tokens_per_second ??
                        (timings.prefill_ms && freshTokens != null ? freshTokens * 1000 / timings.prefill_ms : undefined)),
                    },
            });
            setPhase("idle");
            abortRef.current = null;
          },
          onError: (err) => {
            flush();
            patchMessage(sid, aid, { streaming: false, error: err });
            setPhase("idle");
            abortRef.current = null;
          },
        },
        ctrl.signal,
        sid,
      );
    },
    [params, engine.family, patchMessage, setPhase, pushTps, resetTps, setLiveTps],
  );

  /** Append the user turn and stream the answer. */
  const runTurn = useCallback(
    (sid: string, text: string) => {
      const userMsg: ChatMessage = { id: uid(), role: "user", content: text, createdAt: Date.now() };
      const aid = uid();
      const asstMsg: ChatMessage = {
        id: aid,
        role: "assistant",
        content: "",
        reasoning: "",
        createdAt: Date.now(),
        streaming: true,
      };
      addMessage(sid, userMsg);
      addMessage(sid, asstMsg);

      const history: Wire = (useStudio.getState().sessions.find((s) => s.id === sid)?.messages ?? [])
        .filter((m) => m.id !== aid && !m.error)
        .map(historyMessage);
      const wire: Wire = systemPrompt.trim() ? [{ role: "system", content: systemPrompt.trim() }, ...history] : history;
      startStream(sid, aid, wire, false);
    },
    [systemPrompt, addMessage, startStream],
  );

  /** Re-run the turn that produced a message, in place. */
  const regenerate = useCallback(
    (messageId: string) => {
      const sid = activeId;
      const all = useStudio.getState().sessions.find((s) => s.id === sid)?.messages ?? [];
      const idx = all.findIndex((m) => m.id === messageId);
      if (idx < 0) return;
      const history: Wire = all.slice(0, idx).map(historyMessage);
      const wire: Wire = systemPrompt.trim() ? [{ role: "system", content: systemPrompt.trim() }, ...history] : history;
      startStream(sid, messageId, wire, true);
    },
    [activeId, systemPrompt, startStream],
  );

  /** Edit a user turn: drop it and everything after it, then send the edited text. */
  const editAndResend = useCallback(
    (messageId: string, text: string) => {
      truncateFrom(activeId, messageId);
      runTurn(activeId, text);
    },
    [activeId, truncateFrom, runTurn],
  );

  const onStop = useCallback(() => {
    abortedRef.current = true;
    abortRef.current?.abort();
    abortRef.current = null;
    setPhase("idle");
  }, [setPhase]);

  const liveStatus = phase === "prefill" ? "Thinking" : phase === "decode" ? "Writing the answer" : "";

  return (
    <div className="flex h-full min-h-0 flex-col">
      <p aria-live="polite" className="sr-only">
        {liveStatus}
      </p>

      {!engineUp && !guardStopped ? (
        <div role="alert" className="mx-auto w-full max-w-3xl shrink-0 px-4 pt-3 sm:px-6">
          <div className="flex w-full flex-col gap-2 rounded-[10px] bg-warning-tint px-3 py-2.5 text-[13px] text-warning sm:flex-row sm:items-center">
            <ServerCrash className="mt-0.5 size-4 shrink-0 sm:mt-0" />
            <div className="min-w-0 flex-1">
              <span className="font-medium">Engine offline.</span>{" "}
              <span className="opacity-90">
                {engine.external
                  ? `${modelName} runs outside Studio${engine.engineBase ? ` (${engine.engineBase})` : ""}; it comes back on its own.`
                  : `${modelName} is not answering. Load a model from the Models panel, or retry.`}
              </span>
            </div>
            <Button
              size="sm"
              variant="outline"
              className="h-7 shrink-0 gap-1.5 border-[var(--ds-border-warning)] text-warning hover:bg-warning-tint hover:text-warning max-sm:h-10"
              onClick={() => void refreshStats()}
              disabled={refreshing}
            >
              <RefreshCw className={cn("size-3.5", refreshing && "animate-spin")} /> Retry
            </Button>
          </div>
        </div>
      ) : null}

      {msgs.length === 0 ? (
        <h1 className="mt-auto px-4 pb-4 text-center font-serif text-4xl tracking-tight">{greeting()}</h1>
      ) : (
      <div className="relative min-h-0 flex-1">
        <div
          ref={scrollerRef}
          onScroll={onScroll}
          className="h-full overflow-y-auto overscroll-contain"
          role="log"
          aria-label="Conversation"
        >
          <div className="mx-auto w-full max-w-3xl px-4 pb-8 sm:px-6">
              <div ref={threadRef} className="flex flex-col gap-5 pt-2">
                {msgs.map((m, i) => (
                  <MessageItem
                    key={m.id}
                    message={m}
                    author={engine.displayName ?? "Assistant"}
                    drafting={engine.mtp}
                    busy={busy}
                    showAuthor={m.role === "assistant" && msgs[i - 1]?.role !== "assistant"}
                    onRetry={m.error ? () => regenerate(m.id) : undefined}
                    onRegenerate={m.role === "assistant" && !m.error ? () => regenerate(m.id) : undefined}
                    onEditAndResend={m.role === "user" ? (text) => editAndResend(m.id, text) : undefined}
                  />
                ))}
              </div>
            <div ref={bottomRef} className="h-1" />
          </div>
        </div>

        {!atBottom && msgs.length > 0 ? (
          <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center">
            <Button
              size="sm"
              variant="secondary"
              onClick={jumpToBottom}
              className="pointer-events-auto h-7 gap-1.5 rounded-full bg-popover px-3 text-[var(--ds-text-secondary)] shadow-popover ring-1 ring-border hover:bg-[var(--ds-fill-ghost-hover)]"
            >
              <ArrowDown className="size-3.5" /> Jump to latest
            </Button>
          </div>
        ) : null}
      </div>

      )}
      <Composer onSettings={onSettings} onSend={(text) => runTurn(activeId, text)} onStop={onStop} busy={busy} disabled={!engineUp} />
      <p className="mx-auto w-full max-w-[39rem] shrink-0 px-3 pb-2 text-center text-[11px] leading-tight text-[var(--ds-text-muted)] sm:px-6">
        {samplingSummary(params)}
      </p>
      {msgs.length === 0 && <div className="mb-auto" />}
    </div>
  );
}
