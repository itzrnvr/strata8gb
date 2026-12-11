import { useEffect, useId, useRef, useState } from "react";
import { Info, Plus, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  QWEN4_ENV_GROUPS,
  QWEN4_ENV_VARS,
  envToggleChecked,
  splitQwen4Env,
  withEnvToggle,
  withEnvValue,
  type Qwen4EnvVar,
} from "@/lib/qwen4Env";
import {
  CONTEXT_PRESETS,
  QWEN4_KV_FORMATS,
  cleanEnv,
  duplicateEnvKeys,
  envPairs,
  formatContext,
  kvLabel,
  pairsToEnv,
} from "@/lib/models";
import type { Qwen4Config } from "@/lib/types";
import { Chip, FieldLabel, Fold, NumberField, PathField, ToggleRow } from "./Fields";

/** Qwen4 model settings: the fields of the engine's `--ctx`, `--kv`, `--mtp` and cache flags. */
export function Qwen4Form({
  value,
  onChange,
  disabled,
}: {
  value: Qwen4Config;
  onChange: (patch: Partial<Qwen4Config>) => void;
  disabled?: boolean;
}) {
  const kvHint = "How the KV cache is stored. At 128K and more, f16 is too large for this PC; q8_0 or k8v4 fit.";

  return (
    <div className="flex flex-col gap-4">
      <PathField
        label="Model file path"
        value={value.model}
        onChange={(model) => onChange({ model })}
        placeholder="C:\\Users\\you\\models\\Qwen4-35B-A3B.gguf"
        hint="The .gguf file the engine loads. Choosing a model in the Models panel fills this in."
        disabled={disabled}
      />

      <div className="flex flex-col gap-2">
        <div className="flex items-baseline justify-between gap-3">
          <FieldLabel htmlFor="qwen4-context">Context length</FieldLabel>
          <span className="metric text-xs text-foreground">{value.max_context.toLocaleString("en-US")} tokens</span>
        </div>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Context length presets">
          {CONTEXT_PRESETS.map((p) => (
            <Chip
              key={p.value}
              active={value.max_context === p.value}
              onClick={() => onChange({ max_context: p.value })}
              disabled={disabled}
              label={`Context length ${p.label}`}
            >
              {p.label}
            </Chip>
          ))}
        </div>
        <input
          id="qwen4-context"
          type="number"
          min={1024}
          step={1024}
          value={value.max_context}
          disabled={disabled}
          aria-label="Context length in tokens"
          onChange={(e) => {
            const n = Number(e.target.value);
            if (Number.isFinite(n) && n > 0) onChange({ max_context: Math.round(n) });
          }}
          className="metric h-7 w-full rounded-lg border border-transparent bg-field px-2.5 text-[13px] focus-visible:border-ring focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link disabled:opacity-50"
        />
        <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
          Room for the conversation. More needs more VRAM; {formatContext(value.max_context)} is the current
          setting.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[420px]:grid-cols-2">
        <div className="flex flex-col gap-2">
          <span className="text-[12px] font-normal text-muted-foreground">
            K/V cache type
          </span>
          <Select value={value.kv} onValueChange={(v) => onChange({ kv: v ?? "q8_0" })} disabled={disabled}>
            <SelectTrigger className="w-full" aria-label="K/V cache type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {QWEN4_KV_FORMATS.map((k) => (
                <SelectItem key={k} value={k}>
                  {kvLabel(k)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">{kvHint}</p>
        </div>

        <NumberField
          label="CPU threads"
          value={value.threads}
          onChange={(threads) => onChange({ threads })}
          min={1}
          max={64}
          hint="Threads the engine may use for work off the GPU."
          disabled={disabled}
        />
      </div>

      <ToggleRow
        label="MTP draft tokens"
        checked={value.mtp}
        onChange={(mtp) => onChange({ mtp })}
        hint="The model drafts a few tokens ahead. Usually faster; turn it off if the draft keeps failing."
        disabled={disabled}
      />

      <Fold
        title="Memory"
        summary={[
          value.ram_limit_gb > 0 ? `RAM limit ${value.ram_limit_gb} GB` : null,
          value.vram_limit_gb > 0 ? `VRAM limit ${value.vram_limit_gb} GB` : null,
          `expert cache ${value.expert_cache_gb > 0 ? `${value.expert_cache_gb} GB` : "automatic"}`,
          `host cache ${value.host_cache_gb > 0 ? `${value.host_cache_gb} GB` : "automatic"}`,
        ]
          .filter(Boolean)
          .join(" · ")}
      >
        <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[420px]:grid-cols-2">
          <NumberField
            label="Expert cache (GB)"
            value={value.expert_cache_gb}
            onChange={(expert_cache_gb) => onChange({ expert_cache_gb })}
            min={0}
            step={1}
            hint="0 lets the engine choose. Larger values keep more experts in memory."
            disabled={disabled}
          />
          <NumberField
            label="Host cache (GB)"
            value={value.host_cache_gb}
            onChange={(host_cache_gb) => onChange({ host_cache_gb })}
            min={0}
            step={1}
            hint="0 lets the engine choose. RAM kept for weights that do not fit in VRAM."
            disabled={disabled}
          />
          <NumberField
            label="RAM limit (GB)"
            value={value.ram_limit_gb}
            onChange={(ram_limit_gb) => onChange({ ram_limit_gb })}
            min={0}
            step={0.5}
            hint="Total RAM the model may pin for experts. 0 = automatic. Lower leaves more room for other apps; long prompts get slower."
            disabled={disabled}
          />
          <NumberField
            label="VRAM limit (GB)"
            value={value.vram_limit_gb}
            onChange={(vram_limit_gb) => onChange({ vram_limit_gb })}
            min={0}
            step={0.5}
            hint="Total model VRAM budget. The expert cache gets what remains after weights and KV (about 3.3 GB). 0 = automatic. Below about 4.5 GB long prompts fail."
            disabled={disabled}
          />
        </div>
      </Fold>

      <Fold
        title="Environment variables"
        summary={`${Object.keys(cleanEnv(value.env)).length} ${
          Object.keys(cleanEnv(value.env)).length === 1 ? "variable" : "variables"
        }`}
      >
        <GuidedEnvPanel env={value.env} onChange={(env) => onChange({ env })} disabled={disabled} />
        <div className="flex flex-col gap-2 border-t border-border pt-3">
          <span className="text-[13px] font-medium text-foreground">Custom variables</span>
          <EnvEditor
            env={splitQwen4Env(value.env).custom}
            onChange={(custom) => onChange({ env: { ...splitQwen4Env(value.env).known, ...custom } })}
            disabled={disabled}
          />
        </div>
      </Fold>
    </div>
  );
}

/** Bounds shown on the few number rows where the engine clamps or rejects values. */
const NUMBER_BOUNDS: Record<string, { min?: number; max?: number; step?: string }> = {
  QWEN4_MTP_DRAFTS: { min: 1, max: 7 },
  QWEN4_MTP_PMIN: { min: 0, max: 1, step: "any" },
  QWEN4_MTP_MARGIN: { step: "any" },
  QWEN4_HYB_ROWS: { min: 1, max: 8 },
  QWEN4_PRED: { min: 0, max: 16 },
  QWEN4_PPT: { min: 0, max: 2 },
};

/** Select value meaning "no variable set; the engine default applies". */
const DEFAULT_OPTION = "__default__";

/**
 * Guided rows for every known QWEN4_* variable: a plain label, the env key in
 * small mono text, the right control, and an info button explaining the
 * setting and what happens when it is unset. Edits merge into the existing
 * env object, so custom keys are never dropped.
 */
function GuidedEnvPanel({
  env,
  onChange,
  disabled,
}: {
  env: Record<string, string>;
  onChange: (env: Record<string, string>) => void;
  disabled?: boolean;
}) {
  const [filter, setFilter] = useState("");
  const query = filter.trim().toLowerCase();
  const matches = (entry: Qwen4EnvVar) =>
    query === "" ||
    entry.label.toLowerCase().includes(query) ||
    entry.key.toLowerCase().includes(query) ||
    entry.group.toLowerCase().includes(query);
  const shown = QWEN4_ENV_VARS.filter(matches);

  return (
    <div className="flex flex-col gap-3">
      <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
        Known engine settings. Turning a switch on sets its variable; turning it off, or clearing a
        box, removes the variable so the engine default applies. Custom variables stay below.
      </p>
      <Input
        value={filter}
        disabled={disabled}
        spellCheck={false}
        autoComplete="off"
        aria-label="Filter environment settings"
        placeholder="Filter settings…"
        onChange={(e) => setFilter(e.target.value)}
        className="h-7 text-xs md:text-xs"
      />
      {QWEN4_ENV_GROUPS.map((group) => {
        const entries = shown.filter((entry) => entry.group === group);
        if (entries.length === 0) return null;
        return (
          <div key={group} className="flex flex-col gap-1.5">
            <h4 className="text-[12px] font-medium text-muted-foreground">{group}</h4>
            {entries.map((entry) => (
              <EnvVarRow key={entry.key} entry={entry} env={env} onChange={onChange} disabled={disabled} />
            ))}
          </div>
        );
      })}
      {shown.length === 0 ? (
        <p className="text-[12px] text-[var(--ds-text-muted)]" role="status">
          No settings match “{filter.trim()}”.
        </p>
      ) : null}
    </div>
  );
}

function EnvVarRow({
  entry,
  env,
  onChange,
  disabled,
}: {
  entry: Qwen4EnvVar;
  env: Record<string, string>;
  onChange: (env: Record<string, string>) => void;
  disabled?: boolean;
}) {
  const id = useId();
  const raw = env[entry.key];

  return (
    <div className="flex items-center gap-2 rounded-lg border border-border px-3 py-1.5">
      <div className="flex min-w-0 flex-1 flex-col">
        <span className="text-[13px] leading-tight font-normal text-foreground">{entry.label}</span>
        <span className="metric text-[11px] text-muted-foreground">{entry.key}</span>
      </div>
      <Tooltip>
        <TooltipTrigger
          render={
            <button
              type="button"
              aria-label={`About ${entry.key}`}
              className="inline-flex size-7 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link"
            >
              <Info className="size-3.5" />
            </button>
          }
        />
        <TooltipContent className="max-w-xs">
          <div className="flex flex-col gap-1">
            <p className="leading-tight">{entry.explanation}</p>
            <p className="leading-tight opacity-80">{entry.unsetBehavior}</p>
          </div>
        </TooltipContent>
      </Tooltip>
      {entry.kind === "toggle" ? (
        <Switch
          id={id}
          checked={envToggleChecked(env, entry)}
          disabled={disabled}
          aria-label={entry.label}
          onCheckedChange={(on) => onChange(withEnvToggle(env, entry, on))}
        />
      ) : entry.kind === "readonly" ? (
        <span className="metric w-36 shrink-0 truncate text-right text-xs text-muted-foreground" title={raw ?? "Automatic"}>
          {raw ?? "Automatic"}
        </span>
      ) : entry.kind === "select" ? (
        <Select
          value={raw ?? DEFAULT_OPTION}
          disabled={disabled}
          onValueChange={(v) => onChange(withEnvValue(env, entry.key, v === DEFAULT_OPTION ? "" : (v ?? "")))}
        >
          <SelectTrigger className="w-36 shrink-0" aria-label={entry.label}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={DEFAULT_OPTION}>Default</SelectItem>
            {(entry.options ?? []).map((option) => (
              <SelectItem key={option} value={option}>
                {option}
              </SelectItem>
            ))}
            {raw && !(entry.options ?? []).includes(raw) ? <SelectItem value={raw}>{raw}</SelectItem> : null}
          </SelectContent>
        </Select>
      ) : (
        <Input
          id={id}
          className="metric h-7 w-36 shrink-0 text-xs md:text-xs"
          type={entry.kind === "number" ? "number" : "text"}
          inputMode={entry.kind === "number" ? "decimal" : undefined}
          step={NUMBER_BOUNDS[entry.key]?.step ?? (entry.kind === "number" ? 1 : undefined)}
          min={NUMBER_BOUNDS[entry.key]?.min}
          max={NUMBER_BOUNDS[entry.key]?.max}
          value={raw ?? ""}
          placeholder={entry.placeholder}
          title={raw}
          spellCheck={false}
          autoComplete="off"
          disabled={disabled}
          aria-label={entry.label}
          onChange={(e) => onChange(withEnvValue(env, entry.key, e.target.value))}
        />
      )}
    </div>
  );
}

/**
 * Key/value rows for the engine's environment. Rows are kept as typed (so a half-typed
 * key does not vanish); the object sent to the proxy drops empty keys and keeps the last
 * value of a repeated key, which the warning points out.
 */
function EnvEditor({
  env,
  onChange,
  disabled,
}: {
  env: Record<string, string>;
  onChange: (env: Record<string, string>) => void;
  disabled?: boolean;
}) {
  const baseId = useId();
  const [pairs, setPairs] = useState(() => envPairs(env));
  const lastEmitted = useRef(JSON.stringify(pairsToEnv(envPairs(env))));

  useEffect(() => {
    const incoming = cleanEnv(env);
    const json = JSON.stringify(incoming);
    if (json !== lastEmitted.current) {
      setPairs(envPairs(incoming));
      lastEmitted.current = json;
    }
  }, [env]);

  const commit = (next: { key: string; value: string }[]) => {
    setPairs(next);
    const clean = pairsToEnv(next);
    lastEmitted.current = JSON.stringify(clean);
    onChange(clean);
  };

  const dupes = duplicateEnvKeys(pairs);

  return (
    <div className="@container flex flex-col gap-2">
      <p className="text-[12px] leading-tight text-[var(--ds-text-muted)]">
        Custom variables the engine reads at start, for keys not listed above. Known settings are edited in the
        guided list and never appear here.
      </p>
      {pairs.map((pair, i) => (
        <div
          key={`${baseId}-${i}`}
          className="grid grid-cols-1 gap-1.5 @min-[420px]:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]"
        >
          <input
            value={pair.key}
            disabled={disabled}
            spellCheck={false}
            autoComplete="off"
            aria-label={`Variable ${i + 1} name`}
            placeholder="NAME"
            onChange={(e) => commit(pairs.map((p, j) => (j === i ? { ...p, key: e.target.value } : p)))}
            className="metric h-7 min-w-0 rounded-lg border border-transparent bg-field px-2.5 text-[12px] focus-visible:border-ring focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link disabled:opacity-50"
          />
          <input
            value={pair.value}
            disabled={disabled}
            spellCheck={false}
            autoComplete="off"
            aria-label={`Variable ${i + 1} value`}
            placeholder="value"
            onChange={(e) => commit(pairs.map((p, j) => (j === i ? { ...p, value: e.target.value } : p)))}
            className="metric h-7 min-w-0 rounded-lg border border-transparent bg-field px-2.5 text-[12px] focus-visible:border-ring focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link disabled:opacity-50"
          />
          <Button
            variant="ghost"
            size="icon"
            aria-label={`Remove variable ${i + 1}`}
            title="Remove this variable"
            disabled={disabled || pairs.length === 1}
            onClick={() => commit(pairs.filter((_, j) => j !== i))}
            className="size-8 justify-self-end text-muted-foreground hover:text-destructive max-sm:size-10"
          >
            <Trash2 className="size-3.5" />
          </Button>
        </div>
      ))}
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          className="h-7 gap-1.5"
          disabled={disabled}
          onClick={() => commit([...pairs, { key: "", value: "" }])}
        >
          <Plus className="size-3.5" /> Add variable
        </Button>
        {dupes.length > 0 ? (
          <span className="text-[12px] text-warning" role="status">
            {dupes.join(", ")} is listed twice; the last value is used.
          </span>
        ) : null}
      </div>
    </div>
  );
}
