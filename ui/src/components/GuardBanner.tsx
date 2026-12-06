import { Play, ShieldAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { engineAction } from "@/lib/api";
import { useElapsed } from "@/lib/useElapsed";
import { cn } from "cn";

function reasonText(what: "cpu" | "gpu" | "charger", detail?: string): string {
  const head =
    what === "cpu"
      ? "the CPU reached 88 °C"
      : what === "gpu"
        ? "the GPU reached 83 °C"
        : "the charger was disconnected for more than 3 seconds";
  const extra = detail && detail.trim() && !detail.toLowerCase().includes("°c") ? ` (${detail.trim()})` : "";
  return `${head}${extra}`;
}

/**
 * The proxy's guard stopped the engine (CPU, GPU or charger) and it is not running.
 * Says why, what happens next, and offers Start in both auto-restart states: on
 * 6 Dec the server stayed down for an hour with nothing in the UI to explain it.
 */
export function GuardBanner() {
  const stats = useStudio((s) => s.stats);
  const engineUp = useStudio((s) => s.engineUp);
  const engineOp = useStudio((s) => s.engineOp);
  const runEngineOp = useStudio((s) => s.runEngineOp);

  const guard = stats?.guard;
  const reason = guard?.stop_reason ?? null;
  const external = stats?.external === true;
  const busy = !!engineOp && !engineOp.done;
  const starting = busy && engineOp?.kind !== "stop";
  const elapsed = useElapsed(engineOp?.startedAt ?? null, starting);

  if (
    !reason ||
    (reason.what !== "cpu" && reason.what !== "gpu" && reason.what !== "charger") ||
    external ||
    engineUp
  ) {
    return null;
  }

  const paused = guard?.auto_restart === "paused";
  const readings = [
    guard?.cpu_c != null && Number.isFinite(guard.cpu_c) ? `CPU ${Math.round(guard.cpu_c)} °C` : null,
    guard?.gpu_c != null && Number.isFinite(guard.gpu_c) ? `GPU ${Math.round(guard.gpu_c)} °C` : null,
    guard?.ac_online === true ? "power on" : guard?.ac_online === false ? "on battery" : null,
  ].filter(Boolean);

  return (
    <div
      role="alert"
      aria-live="polite"
      className="mx-2 mt-2 flex shrink-0 items-start gap-2.5 rounded-[10px] bg-warning-tint px-3 py-2.5 text-[13px] text-warning sm:mx-3 sm:px-3.5"
    >
      <ShieldAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="leading-snug">
          <span className="font-medium">The engine was stopped to protect the PC:</span>{" "}
          <span className="text-warning">{reasonText(reason.what, reason.detail)}.</span>
        </p>
        <p className="mt-1 text-[12px] leading-snug text-warning">
          {starting
            ? `Starting now — ${elapsed} s. A model takes about 60 to 80 seconds to load.`
            : paused
              ? "Auto-restart is paused after 3 starts in 30 minutes. Press Start to load it now; it comes back by itself once that window passes."
              : "It restarts by itself when the PC is safe: power on, CPU under 84 °C, GPU under 80 °C."}
        </p>
        {readings.length > 0 ? (
          <p className="metric mt-1 text-[12px] text-warning">{readings.join(" · ")}</p>
        ) : null}
        {engineOp?.kind !== "stop" && engineOp?.error && !busy ? (
          <p className="mt-1 text-[12px] leading-snug text-destructive" role="status">
            Start failed: {engineOp.error}
          </p>
        ) : null}
      </div>
      <Button
        variant="outline"
        size="sm"
        disabled={busy}
        onClick={() => void runEngineOp("start", () => engineAction("start"), { label: "engine" })}
        className={cn(
          "h-7 shrink-0 gap-1.5 border-[var(--ds-border-warning)] max-sm:h-10 text-warning hover:bg-warning-tint hover:text-warning",
          busy && "opacity-70",
        )}
      >
        <Play className="size-3.5" />
        {starting ? `Starting… ${elapsed} s` : "Start"}
      </Button>
    </div>
  );
}

export default GuardBanner;
