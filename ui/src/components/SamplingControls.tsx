import { useEffect, useId, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { useStudio } from "@/lib/store";
import {
  PRESET_ORDER,
  SAMPLING_PRESETS,
  applyPreset,
  baseValuesFor,
  isNamedPreset,
  presetLabel,
  samplingSummary,
} from "@/lib/sampling";
import { EFFORTS } from "@/lib/types";
import type { MtpMode, NamedPreset } from "@/lib/types";
import { cn } from "cn";
import { Slider } from "@/components/ui/slider";
import { Chip, Fold, firstNumber } from "./engine/Fields";

export const EFFORT_LABEL: Record<string, string> = {
  none: "Off",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "X-High",
};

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
 * Every sampling control of the engine's request contract (#96), shared by the
 * composer's settings popover and the Config tab so the two can never drift.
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

  const [maxTokensDraft, setMaxTokensDraft] = useState<string | null>(null);

  const named = isNamedPreset(params.preset) ? (params.preset as NamedPreset) : null;
  const base = baseValuesFor(params);
  const advancedHint =
    `min-p ${params.min_p} · rep ${params.repeat_penalty.toFixed(2)} · ` +
    `pres ${params.presence_penalty.toFixed(2)} · freq ${params.frequency_penalty.toFixed(2)}`;

  return (
    <div className={cn("@container flex flex-col gap-4", className)}>
      <div className="flex flex-col gap-2">
        <span className="text-[12px] font-medium text-[var(--ds-text-secondary)]">Preset</span>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Sampling preset">
          {PRESET_ORDER.map((name) => (
            <Chip
              key={name}
              active={params.preset === name}
              onClick={() => setParams(applyPreset(params, name))}
              label={`${SAMPLING_PRESETS[name].label} preset`}
            >
              {SAMPLING_PRESETS[name].label}
            </Chip>
          ))}
          <Chip
            active={params.preset === "custom"}
            onClick={() =>
              setParams({
                preset: "custom",
                basePreset: params.preset === "custom" ? (params.basePreset ?? "balanced") : params.preset,
              })
            }
            label="Custom preset: keep the values and change them by hand"
          >
            Custom
          </Chip>
        </div>
        <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
          {named
            ? SAMPLING_PRESETS[named].hint
            : `Hand-tuned. Changing a value leaves the preset; these values came from ${
                SAMPLING_PRESETS[base.name].label
              }.`}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-x-4 gap-y-3.5 @min-[360px]:grid-cols-2">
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
        <ValueSlider
          label="Top-p"
          value={params.top_p}
          min={0}
          max={1}
          step={0.01}
          digits={2}
          onChange={(top_p) => setParams({ top_p })}
          hint="Keeps the smallest set of likely tokens that add up to this share."
        />
        <ValueSlider
          label="Top-k"
          value={params.top_k}
          min={1}
          max={200}
          step={1}
          digits={0}
          onChange={(top_k) => setParams({ top_k: Math.round(top_k) })}
          hint="How many candidate tokens the engine compares at each step."
        />
        <div className="flex flex-col gap-1.5">
          <span className="flex items-baseline justify-between gap-2">
            <label htmlFor="sampling-max" className="text-[13px] font-medium text-foreground">
              Longest answer
            </label>
            <span className="metric text-[12px] text-muted-foreground">tokens</span>
          </span>
          <input
            id="sampling-max"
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
      </div>

      <Fold title="Advanced sampling" summary={advancedHint}>
        <div className="grid grid-cols-1 gap-x-4 gap-y-3.5 @min-[360px]:grid-cols-2">
          <ValueSlider
            label="Min-p"
            value={params.min_p}
            min={0}
            max={1}
            step={0.005}
            digits={3}
            onChange={(min_p) => setParams({ min_p })}
            hint="Drops tokens far less likely than the best one. 0 keeps all of them."
          />
          <ValueSlider
            label="Repeat penalty"
            value={params.repeat_penalty}
            min={0.5}
            max={2}
            step={0.01}
            digits={2}
            onChange={(repeat_penalty) => setParams({ repeat_penalty })}
            hint="Above 1 makes a repeated token less likely. 1 leaves it alone."
          />
          <ValueSlider
            label="Presence penalty"
            value={params.presence_penalty}
            min={-2}
            max={2}
            step={0.05}
            digits={2}
            onChange={(presence_penalty) => setParams({ presence_penalty })}
            hint="Subtracted once from any token already in the conversation."
          />
          <ValueSlider
            label="Frequency penalty"
            value={params.frequency_penalty}
            min={-2}
            max={2}
            step={0.05}
            digits={2}
            onChange={(frequency_penalty) => setParams({ frequency_penalty })}
            hint="Subtracted for every time a token already appears; grows with repeats."
          />
        </div>
      </Fold>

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

      {showReasoning ? (
        <div className="flex flex-col gap-1.5">
          <label htmlFor="sampling-effort" className="text-[13px] font-medium text-foreground">
            Reasoning effort
          </label>
          <select
            id="sampling-effort"
            value={params.enable_thinking ? params.reasoning_effort : "none"}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "none") setParams({ reasoning_effort: "none", enable_thinking: false });
              else setParams({ reasoning_effort: v, enable_thinking: true });
            }}
            className="h-7 w-full cursor-pointer rounded-lg border border-transparent bg-field px-2 text-[13px] text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
          >
            {EFFORTS.map((e) => (
              <option key={e} value={e} className="bg-popover text-foreground">
                {EFFORT_LABEL[e] ?? e}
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

      <p className="border-t border-border pt-2.5 text-[12px] leading-tight text-[var(--ds-text-muted)]">
        {samplingSummary(params)}. Saved for this model in this browser.
      </p>
    </div>
  );
}

/** The header action of the settings popover: back to the preset the set came from. */
export function ResetSamplingButton() {
  const params = useStudio((s) => s.params);
  const setParams = useStudio((s) => s.setParams);
  const base = baseValuesFor(params);
  return (
    <Button
      size="xs"
      variant="ghost"
      className="h-6 gap-1 px-1.5 text-[12px] text-muted-foreground"
      onClick={() => setParams(applyPreset(params, base.name))}
      aria-label={`Reset sampling to ${presetLabel(base.name)}`}
      title={`Back to the ${presetLabel(base.name)} values`}
    >
      Reset
    </Button>
  );
}
