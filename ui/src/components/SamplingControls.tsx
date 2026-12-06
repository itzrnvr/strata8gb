import { useEffect, useId, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import { useEngineInfo } from "@/lib/engineInfo";
import {
  EFFORT_LABEL,
  applyEffort,
  defaultTemperature,
  fixedSamplingLine,
  thinkingFor,
} from "@/lib/sampling";
import { EFFORTS, type Effort, type MtpMode } from "@/lib/types";
import { cn } from "cn";
import { Slider } from "@/components/ui/slider";
import { Chip, firstNumber } from "./engine/Fields";

/** A slider with a typeable value; the slider never leaves its range, the box may. */
function ValueSlider({
  label,
  hint,
  value,
  min,
  max,
  step,
  digits,
  onChange,
}: {
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits: number;
  onChange: (n: number) => void;
}) {
  const id = useId();
  const [text, setText] = useState(() => value.toFixed(digits));
  const editing = useRef(false);
  useEffect(() => {
    if (!editing.current) setText(value.toFixed(digits));
  }, [value, digits]);

  const commit = (raw: string) => {
    setText(raw);
    const n = Number(raw.trim());
    if (raw.trim() === "" || !Number.isFinite(n)) return;
    onChange(n);
  };

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between gap-2">
        <label htmlFor={id} className="text-[13px] font-medium text-foreground">
          {label}
        </label>
        <input
          type="number"
          inputMode="decimal"
          step={step}
          min={min}
          max={max}
          value={text}
          aria-label={`${label} value`}
          onFocus={() => {
            editing.current = true;
          }}
          onBlur={() => {
            editing.current = false;
            const n = Number(text.trim());
            if (text.trim() === "" || !Number.isFinite(n)) setText(value.toFixed(digits));
            else {
              const clamped = Math.min(max, Math.max(min, n));
              setText(clamped.toFixed(digits));
              onChange(clamped);
            }
          }}
          onChange={(e) => commit(e.target.value)}
          className="metric h-6 w-[4.5rem] rounded-md border border-input bg-background px-1.5 text-right text-[12px] focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none"
        />
      </div>
      <Slider
        id={id}
        value={[Math.min(max, Math.max(min, value))]}
        onValueChange={(next) => onChange(firstNumber(next))}
        min={min}
        max={max}
        step={step}
        aria-label={label}
      />
      {hint ? <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">{hint}</p> : null}
    </div>
  );
}

/**
 * The sampling panel (issue 111), shared by the settings rail and the Config tab so the two
 * can never drift.
 *
 * Two settings are the reader's — the reasoning effort and the temperature. Everything else
 * is the model card's value for the mode, fixed: `fixedSampling` in lib/sampling.ts is where
 * those numbers live, `paramBody` sends them on every request, and the one line under the
 * temperature says what they are. There are no presets.
 */
export function SamplingControls({
  showReasoning = true,
  className,
}: {
  showReasoning?: boolean;
  className?: string;
}) {
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const family = useEngineInfo().family;

  const maxTokensId = useId();
  const effortId = useId();
  const [maxTokensDraft, setMaxTokensDraft] = useState<string | null>(null);

  const thinking = thinkingFor(family, params.reasoning_effort);
  // Inkling has no reasoning at all: no effort control, and thinking counts as off.
  const showEffort = showReasoning && family === "qwen4";

  return (
    <div className={cn("@container flex flex-col gap-4", className)}>
      <ValueSlider
        label="Temperature"
        value={params.temperature}
        min={0}
        max={2}
        step={0.05}
        digits={2}
        onChange={(temperature) => setParams({ temperature })}
        hint="0 picks the most likely token every time; higher is more varied."
      />
      <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">{fixedSamplingLine(family, thinking)}</p>

      <div className="flex flex-col gap-1.5">
        <span className="flex items-baseline justify-between gap-2">
          <label htmlFor={maxTokensId} className="text-[13px] font-medium text-foreground">
            Longest answer
          </label>
          <span className="metric text-[12px] text-muted-foreground">tokens</span>
        </span>
        <input
          id={maxTokensId}
          type="number"
          min={64}
          max={131072}
          step={1}
          value={maxTokensDraft ?? params.max_tokens}
          aria-label="Longest answer, in tokens"
          onChange={(e) => setMaxTokensDraft(e.target.value)}
          onBlur={(e) => {
            const value = e.currentTarget.valueAsNumber;
            if (maxTokensDraft !== null && Number.isFinite(value)) {
              setParams({ max_tokens: Math.max(64, Math.min(131072, Math.round(value))) });
            }
            setMaxTokensDraft(null);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              e.currentTarget.blur();
            }
          }}
          className="metric h-7 w-full rounded-lg border border-transparent bg-field px-2.5 text-[13px] focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none"
        />
        <div className="flex gap-1.5">
          {[512, 1024, 2048, 4096].map((n) => (
            <Chip
              key={n}
              active={params.max_tokens === n}
              onClick={() => setParams({ max_tokens: n })}
              className="flex-1 px-1"
              label={`Longest answer ${n} tokens`}
            >
              {n >= 1024 ? `${n / 1024}K` : n}
            </Chip>
          ))}
        </div>
      </div>

      <div className="flex flex-col gap-2">
        <div className="flex items-end justify-between gap-2">
          <span className="text-[12px] font-medium text-[var(--ds-text-secondary)]">Seed</span>
          <Chip
            active={params.seed < 0}
            onClick={() => setParams({ seed: params.seed < 0 ? 42 : -1 })}
            label={params.seed < 0 ? "Seed is random; click for a fixed seed" : "Pick a fresh seed for every request"}
          >
            {params.seed < 0 ? "Random" : "Make random"}
          </Chip>
        </div>
        <input
          type="number"
          step={1}
          value={params.seed}
          aria-label="Seed, −1 for a new one every request"
          onChange={(e) => {
            const n = Number(e.target.value);
            if (Number.isFinite(n)) setParams({ seed: Math.max(-1, Math.min(2147483647, Math.round(n))) });
          }}
          className="metric h-7 w-full rounded-lg border border-transparent bg-field px-2.5 text-[13px] focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:outline-none"
        />
        <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
          The same seed and settings give the same answer. −1 picks a new seed for every request.
        </p>
      </div>

      {showEffort ? (
        <div className="flex flex-col gap-1.5">
          <label htmlFor={effortId} className="text-[13px] font-medium text-foreground">
            Reasoning effort
          </label>
          <select
            id={effortId}
            value={params.reasoning_effort}
            onChange={(e) => setParams(applyEffort(params, e.target.value as Effort, family))}
            className="h-7 w-full cursor-pointer rounded-lg border border-transparent bg-field px-2 text-[13px] text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
          >
            {EFFORTS.map((level) => (
              <option key={level} value={level} className="bg-popover text-foreground">
                {EFFORT_LABEL[level]}
              </option>
            ))}
          </select>
          <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
            How long the model may think before it answers. Off answers fastest.
          </p>
        </div>
      ) : null}

      <div className="flex flex-col gap-1.5">
        <span className="flex items-baseline justify-between gap-2">
          <span className="text-[13px] font-medium text-foreground">MTP for this request</span>
          <span className="text-[12px] text-muted-foreground">draft tokens</span>
        </span>
        <div className="flex gap-1.5" role="group" aria-label="MTP for this request">
          {(
            [
              ["default", "Model default"],
              ["on", "On"],
              ["off", "Off"],
            ] as const
          ).map(([mode, label]) => (
            <Chip
              key={mode}
              active={params.mtp === (mode as MtpMode)}
              onClick={() => setParams({ mtp: mode as MtpMode })}
              className="flex-1"
              label={`MTP ${label}`}
            >
              {label}
            </Chip>
          ))}
        </div>
        <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
          Model default uses the engine's own setting. Override it here for one conversation.
        </p>
      </div>
    </div>
  );
}

/** The header action of the settings panel: back to the model's own temperature for this mode. */
export function ResetSamplingButton() {
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const family = useEngineInfo().family;
  const thinking = thinkingFor(family, params.reasoning_effort);
  return (
    <Button
      size="xs"
      variant="ghost"
      className="h-6 gap-1 px-1.5 text-[12px] text-muted-foreground"
      onClick={() => setParams({ temperature: defaultTemperature(family, thinking) })}
      aria-label="Reset temperature to the model's default"
      title={`Back to the model's default temperature for this mode (${defaultTemperature(family, thinking).toFixed(2)})`}
    >
      Reset temp
    </Button>
  );
}
