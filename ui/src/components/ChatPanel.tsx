import { useEffect, useRef, useCallback } from "react";
import { MessagesSquare } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";
import { MessageItem } from "./MessageItem";
import { Composer } from "./Composer";
import { useStudio, uid } from "@/lib/store";
import { streamChat } from "@/lib/api";
import type { ChatMessage } from "@/lib/types";

export function ChatPanel() {
  const activeId = useStudio((s) => s.activeId);
  const session = useStudio((s) => s.sessions.find((x) => x.id === s.activeId));
  const params = useStudio((s) => s.params);
  const systemPrompt = useStudio((s) => s.systemPrompt);
  const engineUp = useStudio((s) => s.engineUp);
  const phase = useStudio((s) => s.phase);
  const addMessage = useStudio((s) => s.addMessage);
  const patchMessage = useStudio((s) => s.patchMessage);
  const setPhase = useStudio((s) => s.setPhase);
  const pushTps = useStudio((s) => s.pushTps);
  const resetTps = useStudio((s) => s.resetTps);
  const setLiveTps = useStudio((s) => s.setLiveTps);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const metricRef = useRef({ send: 0, first: 0, count: 0, lastPush: 0 });

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [session?.messages.length, session?.messages[session.messages.length - 1]?.content]);

  const onSend = useCallback(
    (text: string) => {
      const sid = activeId;
      const userMsg: ChatMessage = { id: uid(), role: "user", content: text, createdAt: Date.now() };
      const aid = uid();
      const asstMsg: ChatMessage = { id: aid, role: "assistant", content: "", reasoning: "", createdAt: Date.now(), streaming: true };
      addMessage(sid, userMsg);
      addMessage(sid, asstMsg);

      const history = (useStudio.getState().sessions.find((s) => s.id === sid)?.messages ?? [])
        .filter((m) => m.id !== aid)
        .map((m) => ({ role: m.role, content: m.content }));
      const messages = systemPrompt.trim()
        ? [{ role: "system", content: systemPrompt.trim() }, ...history]
        : history;

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      metricRef.current = { send: performance.now(), first: 0, count: 0, lastPush: 0 };
      resetTps();
      setPhase("prefill");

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
                prefill_ms: prefillMs,
                decode_ms: decodeMs,
                tps,
                drafted: 0,
                accepted: 0,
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
    [activeId, params, systemPrompt, addMessage, patchMessage, setPhase, pushTps, resetTps, setLiveTps],
  );

  const onStop = useCallback(() => {
    abortRef.current?.abort();
    setPhase("idle");
  }, [setPhase]);

  const msgs = session?.messages ?? [];

  return (
    <div className="flex h-full flex-col">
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
                  Send a prompt to test Inkling 2 Mini. Watch live tok/s, KV reuse and expert residency in the right rail.
                </p>
              </div>
            </div>
          ) : (
            <div className="divide-y divide-border/40">
              {msgs.map((m) => (
                <MessageItem key={m.id} message={m} />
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
