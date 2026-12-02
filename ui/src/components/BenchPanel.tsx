import { useMemo, useState } from "react";
import { cn } from "cn";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { runCompletion } from "@/lib/api";
import { useStudio } from "@/lib/store";
import type { BenchRun } from "@/lib/types";

const PRESETS = [
  {
    label: "Fibonacci",
    prompt: "List the first 15 Fibonacci numbers separated by commas: 0, 1, 1,",
  },
  {
    label: "Count",
    prompt: "Count: 1, 2, 3,",
  },
  {
    label: "Multiply",
    prompt: "Compute 17 * 23 step by step.",
  },
] as const;

function errorText(e: unknown): string {
  const raw = e instanceof Error ? e.message : typeof e === "string" ? e : "Benchmark failed";
  const m = raw.match(/^(HTTP\s+\d{3})\s*:\s*([\s\S]*)$/);
  if (!m) return raw.replace(/\s+/g, " ").slice(0, 200);
  const body = m[2].trim();
  if (/^<(?:!doctype|html)/i.test(body)) {
    return `${m[1]}: the engine did not return a JSON reply.`;
  }
  return `${m[1]}: ${body.replace(/\s+/g, " ").slice(0, 180)}`;
}

function fmt(value: number, digits: number): string {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function acceptPct(run: BenchRun): string {
  if (!run.drafted) return "—";
  return `${((run.accepted / run.drafted) * 100).toFixed(1)}%`;
}

export function BenchPanel() {
  const params = useStudio((s) => s.params);
  const bench = useStudio((s) => s.bench);
  const addBench = useStudio((s) => s.addBench);
  const clearBench = useStudio((s) => s.clearBench);

  const [label, setLabel] = useState<string>(PRESETS[0].label);
  const [prompt, setPrompt] = useState<string>(PRESETS[0].prompt);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastWallMs, setLastWallMs] = useState<number | null>(null);

  const canRun = prompt.trim().length > 0 && !running;

  const rows = useMemo(() => bench.slice(0, 60), [bench]);

  async function run() {
    if (!canRun) return;
    setRunning(true);
    setError(null);
    const started = performance.now();
    try {
      const res = await runCompletion(prompt, params);
      const wallMs = performance.now() - started;

      const promptTokens = res.usage.prompt_tokens;
      const completionTokens = res.usage.completion_tokens;
      const prefillMs = res.timings.prefill_ms;
      const decodeMs = res.timings.decode_ms;

      const run: BenchRun = {
        id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
        label: label.trim() || "Custom",
        promptTokens,
        completionTokens,
        prefillMs,
        decodeMs,
        tps: decodeMs > 0 ? completionTokens / (decodeMs / 1000) : 0,
        prefillTps: prefillMs > 0 ? promptTokens / (prefillMs / 1000) : 0,
        drafted: res.timings.dflash2_drafted,
        accepted: res.timings.dflash2_accepted,
        cached: res.usage.cached_tokens,
        effort: params.reasoning_effort,
        at: Date.now(),
      };

      addBench(run);
      setLastWallMs(wallMs);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <ScrollArea className="min-h-0 flex-1">
        <div className="flex flex-col gap-8 p-4 sm:p-6">
          {/* ------------------------------------------------- Prompt */}
          <section className="flex flex-col gap-4">
            <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
              Benchmark
            </h3>

            <div className="flex flex-wrap gap-2">
              {PRESETS.map((p) => {
                const active = label === p.label && prompt === p.prompt;
                return (
                  <Button
                    key={p.label}
                    variant="outline"
                    onClick={() => {
                      setLabel(p.label);
                      setPrompt(p.prompt);
                    }}
                    className={cn("h-8", active && "border-primary/50 text-primary")}
                  >
                    {p.label}
                  </Button>
                );
              })}
            </div>

            <div className="flex flex-col gap-2">
              <label
                htmlFor="bench-prompt"
                className="text-[11px] font-normal uppercase tracking-wider text-muted-foreground"
              >
                Prompt
              </label>
              <Textarea
                id="bench-prompt"
                value={prompt}
                onChange={(e) => {
                  setPrompt(e.target.value);
                  setLabel("Custom");
                }}
                placeholder="Prompt to send to the engine"
                rows={3}
                className="min-h-20 resize-y text-sm"
                spellCheck={false}
              />
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <Button onClick={() => void run()} disabled={!canRun}>
                {running ? "Running…" : "Run benchmark"}
              </Button>
              {lastWallMs !== null ? (
                <span className="text-[11px] uppercase tracking-wider text-muted-foreground">
                  wall{" "}
                  <span className="metric ml-1 text-xs text-foreground">
                    {(lastWallMs / 1000).toFixed(2)} s
                  </span>
                </span>
              ) : null}
              {running ? (
                <span className="text-[11px] uppercase tracking-wider text-muted-foreground">
                  waiting for the engine
                </span>
              ) : null}
            </div>

            {error ? <p className="text-xs text-destructive">{error}</p> : null}
          </section>

          {/* ------------------------------------------------ Results */}
          <section className="flex flex-col gap-4">
            <div className="flex items-center justify-between gap-4">
              <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Results
              </h3>
              <Button
                variant="ghost"
                size="xs"
                onClick={clearBench}
                disabled={bench.length === 0}
                className="text-muted-foreground"
              >
                Clear
              </Button>
            </div>

            {rows.length === 0 ? (
              <div className="rounded-xl border border-border/60 px-4 py-6 text-center">
                <p className="text-sm text-muted-foreground">No benchmark runs yet.</p>
                <p className="mt-1 text-xs text-muted-foreground/80">
                  Pick a preset above and run it to see prefill and decode rates.
                </p>
              </div>
            ) : (
              <div className="overflow-x-auto rounded-xl border border-border/60">
                <table className="w-full min-w-[440px] border-collapse text-left">
                  <thead>
                    <tr className="border-b border-border/60">
                      <th className="px-4 py-2 text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                        Label
                      </th>
                      <th className="px-4 py-2 text-right text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                        Prompt tok
                      </th>
                      <th className="px-4 py-2 text-right text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                        Prefill tok/s
                      </th>
                      <th className="px-4 py-2 text-right text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                        Decode tok/s
                      </th>
                      <th className="px-4 py-2 text-right text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                        Accept %
                      </th>
                      <th className="px-4 py-2 text-right text-[11px] font-normal uppercase tracking-wider text-muted-foreground">
                        Cached
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.id} className="border-b border-border/40 last:border-b-0">
                        <td className="px-4 py-2 text-sm text-foreground">
                          {r.label}
                          <span className="ml-1.5 text-[11px] text-muted-foreground">{r.effort}</span>
                        </td>
                        <td className="metric px-4 py-2 text-right text-xs text-foreground">
                          {r.promptTokens}
                        </td>
                        <td className="metric px-4 py-2 text-right text-xs text-foreground">
                          {fmt(r.prefillTps, 1)}
                        </td>
                        <td className="metric px-4 py-2 text-right text-xs text-foreground">
                          {fmt(r.tps, 2)}
                        </td>
                        <td className="metric px-4 py-2 text-right text-xs text-foreground">
                          {acceptPct(r)}
                        </td>
                        <td className="metric px-4 py-2 text-right text-xs text-foreground">
                          {r.cached}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <p className="text-xs text-muted-foreground">
              Rates come from the engine timings, not wall clock. Long-context fixtures (2K, 128K, 500K)
              run through the engine CLI ladder and are not measured here.
            </p>
          </section>
        </div>
      </ScrollArea>
    </div>
  );
}

export default BenchPanel;
