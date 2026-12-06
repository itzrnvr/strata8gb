import type { Params, Stats } from "./types";

export interface StreamTimings {
  prefill_ms?: number;
  decode_ms?: number;
  dflash2_drafted?: number;
  dflash2_accepted?: number;
}

export interface StreamHandlers {
  onReasoning?: (chunk: string) => void;
  onContent?: (chunk: string) => void;
  onUsage?: (u: { prompt_tokens?: number; completion_tokens?: number; cached_tokens?: number }) => void;
  onTimings?: (t: StreamTimings) => void;
  onDone?: (finishReason: string) => void;
  onError?: (err: string) => void;
}

function paramBody(p: Params) {
  return {
    temperature: p.temperature,
    top_k: p.top_k,
    top_p: p.top_p,
    max_tokens: p.max_tokens,
    seed: p.seed,
    reasoning_effort: p.reasoning_effort,
    enable_thinking: p.enable_thinking,
  };
}

export async function streamChat(
  messages: { role: string; content: string }[],
  params: Params,
  h: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let resp: Response;
  try {
    resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ messages, stream: true, stream_options: { include_usage: true }, ...paramBody(params) }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") {
      h.onDone?.("aborted");
      return;
    }
    h.onError?.(String(e));
    return;
  }
  if (!resp.ok || !resp.body) {
    const txt = await resp.text().catch(() => "");
    h.onError?.(`HTTP ${resp.status}: ${txt.slice(0, 300)}`);
    return;
  }
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let finish = "stop";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx: number;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        try {
          const j = JSON.parse(payload);
          const ch = j.choices?.[0];
          if (ch?.delta?.reasoning_content) h.onReasoning?.(ch.delta.reasoning_content);
          if (ch?.delta?.content) h.onContent?.(ch.delta.content);
          if (ch?.finish_reason) finish = ch.finish_reason;
          if (j.usage) h.onUsage?.(j.usage);
          if (j.timings) h.onTimings?.(j.timings);
        } catch {
          /* partial json across chunks is rare; ignore */
        }
      }
    }
  } catch (e) {
    // A stop is not an error: end the turn so the message settles instead of hanging on "streaming".
    if ((e as Error).name !== "AbortError") h.onError?.(String(e));
  } finally {
    reader.releaseLock();
  }
  h.onDone?.(finish);
}

export async function runCompletion(prompt: string, params: Params): Promise<{
  text: string;
  usage: { prompt_tokens: number; completion_tokens: number; cached_tokens: number };
  timings: { prefill_ms: number; decode_ms: number; dflash2_drafted: number; dflash2_accepted: number };
}> {
  const resp = await fetch("/v1/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, ...paramBody(params) }),
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${(await resp.text()).slice(0, 200)}`);
  const j = await resp.json();
  return {
    text: j.choices?.[0]?.text ?? "",
    usage: {
      prompt_tokens: j.usage?.prompt_tokens ?? 0,
      completion_tokens: j.usage?.completion_tokens ?? 0,
      cached_tokens: j.usage?.cached_tokens ?? 0,
    },
    timings: {
      prefill_ms: j.timings?.prefill_ms ?? 0,
      decode_ms: j.timings?.decode_ms ?? 0,
      dflash2_drafted: j.timings?.dflash2_drafted ?? 0,
      dflash2_accepted: j.timings?.dflash2_accepted ?? 0,
    },
  };
}

export async function getStats(): Promise<Stats | null> {
  try {
    const r = await fetch("/api/stats", { cache: "no-store" });
    if (!r.ok) return null;
    return (await r.json()) as Stats;
  } catch {
    return null;
  }
}

export async function getHealth(): Promise<boolean> {
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    if (!r.ok) return false;
    const j = await r.json();
    return !!j.engine_up;
  } catch {
    return false;
  }
}
