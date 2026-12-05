import { useEffect, useRef, useCallback } from "react";
import { MessagesSquare, RefreshCw, ServerCrash } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Button } from "@/components/ui/button";
import { MessageItem } from "./MessageItem";
import { Composer } from "./Composer";
import { useStudio, uid } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import { streamChat, type StreamTimings } from "@/lib/api";
import type { ChatMessage } from "@/lib/types";

type Wire = { role: string; content: string }[];

export function ChatPanel() {
  const activeId = useStudio((s) => s.activeId);
  const session = useStudio((s) => s.sessions.find((x) => x.id === s.activeId));
  const params = useStudio((s) => s.params);
  const systemPrompt = useStudio((s) => s.systemPrompt);
  const engineUp = useStudio((s) => s.engineUp);
  const phase = useStudio((s) => s.phase);
  const refreshing = useStudio((s) => s.refreshing);
  const refreshStats = useStudio((s) => s.refreshStats);
  const addMessage = useStudio((s) => s.addMessage);
  const patchMessage = useStudio((s) => s.patchMessage);
  const setPhase = useStudio((s) => s.setPhase);
  const pushTps = useStudio((s) => s.pushTps);
  const resetTps = useStudio((s) => s.resetTps);
  const setLiveTps = useStudio((s) => s.setLiveTps);
  const engine = useEngineInfo();

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const metricRef = useRef({ send: 0, first: 0, count: 0, lastPush: 0 });

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [session?.messages.length, session?.messages[session.messages.length - 1]?.content]);

  /** Stream one assistant message into `aid`. Shared by send and retry. */
  const startStream = useCallback(
    (sid: string, aid: string, messages: Wire, clear: boolean) => {
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      metricRef.current = { send: performance.now(), first: 0, count: 0, lastPush: 0 };
      resetTps();
      setPhase("prefill");
      if (clear) {
        patchMessage(sid, aid, {
          content: "",
          reasoning: "",
          error: undefined,
          timings: undefined,
          streaming: true,
        });
      } else {
        patchMessage(sid, aid, { streaming: true, error: undefined });
      }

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

      let usage: { prompt_tokens?: number; completion_tokens?: number; cached_tokens?: number } = {};
      let timings: StreamTimings = {};
      streamChat(
        messages,
        params,
        {
          onReasoning: (chunk) => {
            setPhase("decode");
            tick();
            const cur = useStudio.getState().sessions.find((s) => s.id === sid)?.messages.find((m) => m.id === aid);
            patchMessage(sid, aid, { reasoning: (cur?.reasoning ?? "") + chunk });
          },
          onContent: (chunk) => {
            setPhase("decode");
            tick();
            const cur = useStudio.getState().sessions.find((s) => s.id === sid)?.messages.find((m) => m.id === aid);
            patchMessage(sid, aid, { content: (cur?.content ?? "") + chunk });
          },
          onUsage: (u) => {
            usage = u;
          },
          onTimings: (t) => {
            timings = t;
          },
          onDone: () => {
            const m = metricRef.current;
            const now = performance.now();
            const prefillMs = m.first ? m.first - m.send : 0;
            const decodeMs = m.first ? now - m.first : 0;
            const tps = decodeMs > 0 ? (m.count / decodeMs) * 1000 : 0;
            setLiveTps(tps);
            patchMessage(sid, aid, {
              streaming: false,
              timings: {
                prefill_ms: timings.prefill_ms ?? prefillMs,
                decode_ms: timings.decode_ms ?? decodeMs,
                tps,
                drafted: timings.dflash2_drafted ?? 0,
                accepted: timings.dflash2_accepted ?? 0,
                cached: usage.cached_tokens ?? 0,
              },
            });
            setPhase("idle");
            abortRef.current = null;
          },
          onError: (err) => {
            patchMessage(sid, aid, { streaming: false, error: err });
            setPhase("idle");
            abortRef.current = null;
          },
        },
        ctrl.signal,
      );
    },
    [params, patchMessage, setPhase, pushTps, resetTps, setLiveTps],
  );

  const onSend = useCallback(
    (text: string) => {
      const sid = activeId;
      const userMsg: ChatMessage = { id: uid(), role: "user", content: text, createdAt: Date.now() };
      const aid = uid();
      const asstMsg: ChatMessage = { id: aid, role: "assistant", content: "", reasoning: "", createdAt: Date.now(), streaming: true };
      addMessage(sid, userMsg);
      addMessage(sid, asstMsg);

      const history: Wire = (useStudio.getState().sessions.find((s) => s.id === sid)?.messages ?? [])
        .filter((m) => m.id !== aid)
        .map((m) => ({ role: m.role, content: m.content }));
      const messages: Wire = systemPrompt.trim()
        ? [{ role: "system", content: systemPrompt.trim() }, ...history]
        : history;

      startStream(sid, aid, messages, false);
    },
    [activeId, systemPrompt, addMessage, startStream],
  );

  /** Re-run the turn that produced a failed message, in place (no duplicate user bubble). */
  const onRetry = useCallback(
    (messageId: string) => {
      const sid = activeId;
      const msgs = useStudio.getState().sessions.find((s) => s.id === sid)?.messages ?? [];
      const idx = msgs.findIndex((m) => m.id === messageId);
      if (idx <= 0) return;
      const history: Wire = msgs.slice(0, idx).map((m) => ({ role: m.role, content: m.content }));
      const messages: Wire = systemPrompt.trim()
        ? [{ role: "system", content: systemPrompt.trim() }, ...history]
        : history;
      startStream(sid, messageId, messages, true);
    },
    [activeId, systemPrompt, startStream],
  );

  const onStop = useCallback(() => {
    abortRef.current?.abort();
    setPhase("idle");
  }, [setPhase]);

  const msgs = session?.messages ?? [];
  const modelName = engine.displayName ?? "the engine";

  return (
    <div className="flex h-full flex-col">
      {!engineUp && (
        <div className="flex items-start gap-2 border-b border-destructive/30 bg-destructive/10 px-4 py-2.5 text-xs text-destructive">
          <ServerCrash className="mt-0.5 size-4 shrink-0" />
          <div className="flex min-w-0 flex-1 flex-col gap-1">
            <span className="font-medium">Engine offline — {modelName} is not answering.</span>
            <span className="text-destructive/80">
              {engine.external
                ? `The engine is started outside Studio${engine.engineBase ? ` (${engine.engineBase})` : ""}; it restarts on its own or by whoever runs it.`
                : "Load it from the Config panel, or retry once it is back."}
            </span>
          </div>
          <Button
            size="sm"
            variant="outline"
            className="h-7 shrink-0 gap-1.5 border-destructive/40 text-destructive hover:text-destructive"
            onClick={() => void refreshStats()}
            disabled={refreshing}
          >
            <RefreshCw className={refreshing ? "size-3.5 animate-spin" : "size-3.5"} /> Retry
          </Button>
        </div>
      )}
      <ScrollArea className="min-h-0 flex-1">
        <div className="mx-auto max-w-3xl px-5 py-4">
          {msgs.length === 0 ? (
            <div className="flex h-[50vh] flex-col items-center justify-center gap-3 text-center">
              <div className="flex size-12 items-center justify-center rounded-2xl border border-border/60 bg-card/60">
                <MessagesSquare className="size-5 text-primary" />
              </div>
              <div>
                <p className="text-sm font-medium text-foreground/80">Strata Studio</p>
                <p className="mt-1 max-w-sm text-[13px] text-muted-foreground">
                  Send a prompt to test {modelName}. Watch live tok/s, context use and expert residency in the right
                  rail.
                </p>
              </div>
            </div>
          ) : (
            <div className="divide-y divide-border/40">
              {msgs.map((m) => (
                <MessageItem key={m.id} message={m} onRetry={m.error ? () => onRetry(m.id) : undefined} />
              ))}
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </ScrollArea>
      <Composer onSend={onSend} onStop={onStop} busy={phase !== "idle"} disabled={!engineUp} />
    </div>
  );
}
