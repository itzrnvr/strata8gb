import type { ModelFamily, ModelsResponse, Params, ProxyConfig, Stats } from "./types";
import { modelsFromResponse, normalizeProxyConfig } from "./models.ts";
import { fixedSampling, thinkingFor } from "./sampling.ts";

export interface StreamTimings {
  prefill_ms?: number;
  decode_ms?: number;
  dflash2_drafted?: number;
  dflash2_accepted?: number;
}

export interface StreamUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  cached_tokens?: number;
  prompt_tokens_details?: { cached_tokens?: number };
  prefill_tokens_per_second?: number;
  decode_tokens_per_second?: number;
}

export interface StreamHandlers {
  onReasoning?: (chunk: string) => void;
  onContent?: (chunk: string) => void;
  onUsage?: (u: StreamUsage) => void;
  onTimings?: (t: StreamTimings) => void;
  onDone?: (finishReason: string) => void;
  onError?: (err: string) => void;
}

/**
 * The request fields of engine issue #96. Every value is sent on every request: the reader's
 * temperature, the model card's fixed sampler values for the mode (`fixedSampling`), and the
 * request choices (length, seed, effort). `mtp` is sent only when the reader picked on or off,
 * because "model default" means "do not say". A seed of -1 means "random": a fresh seed is
 * picked here and sent, never -1.
 */
export function paramBody(p: Params, family: ModelFamily) {
  const thinking = thinkingFor(family, p.reasoning_effort);
  const body: Record<string, unknown> = {
    temperature: p.temperature,
    ...fixedSampling(family, thinking),
    max_tokens: p.max_tokens,
    seed: p.seed >= 0 ? Math.floor(p.seed) : Math.floor(Math.random() * 2147483647),
    reasoning_effort: family === "inkling" ? "none" : p.reasoning_effort,
    enable_thinking: thinking,
  };
  if (p.mtp === "on") body.mtp = true;
  if (p.mtp === "off") body.mtp = false;
  return body;
}

export async function streamChat(
  messages: { role: string; content: string; reasoning_content?: string }[],
  params: Params,
  family: ModelFamily,
  h: StreamHandlers,
  signal?: AbortSignal,
  sessionId?: string,
): Promise<void> {
  let resp: Response;
  try {
    resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream", ...(sessionId ? { "X-Strata-Session-Id": sessionId } : {}) },
      body: JSON.stringify({ messages, stream: true, stream_options: { include_usage: true }, ...paramBody(params, family) }),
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

export async function runCompletion(prompt: string, params: Params, family: ModelFamily): Promise<{
  text: string;
  usage: { prompt_tokens: number; completion_tokens: number; cached_tokens: number };
  timings: { prefill_ms: number; decode_ms: number; dflash2_drafted: number; dflash2_accepted: number };
}> {
  const resp = await fetch("/v1/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, ...paramBody(params, family) }),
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

/* ------------------------------------------------------------------ *
 * The proxy's model manager (issue #97)
 * ------------------------------------------------------------------ */

/** Plain text of an HTTP error body, without HTML noise. */
function httpError(status: number, raw: string): string {
  let detail = raw.trim();
  try {
    const j = JSON.parse(raw) as { error?: unknown; detail?: unknown };
    const text = typeof j.error === "string" ? j.error : typeof j.detail === "string" ? j.detail : "";
    if (text) detail = text;
  } catch {
    /* not JSON */
  }
  if (/^<(?:!doctype|html)/i.test(detail)) detail = "";
  return `HTTP ${status}${detail ? `: ${detail.replace(/\s+/g, " ").slice(0, 200)}` : ""}`;
}

/** A POST that returns JSON; a non-2xx answer becomes an Error the caller can show. */
export async function postJson<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const raw = await res.text();
  let parsed: unknown = null;
  if (raw) {
    try {
      parsed = JSON.parse(raw);
    } catch {
      parsed = null;
    }
  }
  if (!res.ok) throw new Error(httpError(res.status, raw));
  return parsed as T;
}

export type ModelsFetch =
  | { ok: true; data: ModelsResponse }
  | { ok: false; unsupported: boolean; error: string | null };

/** `GET /api/models`. An older proxy without the endpoint answers 404: the list is read-only. */
export async function getModels(): Promise<ModelsFetch> {
  let res: Response;
  try {
    res = await fetch("/api/models", { cache: "no-store" });
  } catch (e) {
    return { ok: false, unsupported: false, error: String(e) };
  }
  if (res.status === 404 || res.status === 405) return { ok: false, unsupported: true, error: null };
  const raw = await res.text();
  if (!res.ok) return { ok: false, unsupported: false, error: httpError(res.status, raw) };
  try {
    return { ok: true, data: modelsFromResponse(JSON.parse(raw)) };
  } catch {
    return { ok: false, unsupported: true, error: null };
  }
}

/** `GET /api/config`, normalized. Null when the proxy is unreachable or has no config. */
export async function getConfig(): Promise<ProxyConfig | null> {
  try {
    const res = await fetch("/api/config", { cache: "no-store" });
    if (!res.ok) return null;
    const j = (await res.json()) as { config?: unknown };
    return j?.config ? normalizeProxyConfig(j.config) : null;
  } catch {
    return null;
  }
}

export interface ConfigResponse {
  ok?: boolean;
  error?: string;
  config?: unknown;
  engine?: { ok?: boolean; error?: string; pid?: number; already?: boolean };
}

/** `POST /api/config`: a partial config, optionally with `restart: true`. */
export function postConfig(body: Record<string, unknown>): Promise<ConfigResponse> {
  return postJson<ConfigResponse>("/api/config", body);
}

export interface EngineResponse {
  ok?: boolean;
  error?: string;
  pid?: number;
  already?: boolean;
}

/** `POST /api/engine/start|stop|reload|sleep`. */
export function engineAction(action: "start" | "stop" | "reload" | "sleep"): Promise<EngineResponse> {
  return postJson<EngineResponse>(`/api/engine/${action}`);
}
