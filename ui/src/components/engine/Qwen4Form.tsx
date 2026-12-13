import { useEffect, useId, useRef, useState } from "react";
import { AlertTriangle, Info, Plus, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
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
import {
  IDLE_RAM_OPTIONS,
  IDLE_SLEEP_OPTIONS,
  RESOURCE_PROFILES,
  estimateQwen4Resources,
  formatIdleDuration,
  matchingResourceProfile,
  type HardwareCapacity,
} from "@/lib/resourceBudget";
import type { Qwen4Config } from "@/lib/types";
import { Chip, FieldLabel, Fold, NumberField, PathField, ToggleRow, firstNumber } from "./Fields";

/** Qwen4 model settings: the fields of the engine's `--ctx`, `--kv`, `--mtp` and cache flags. */
export function Qwen4Form({
  value,
  onChange,
  disabled,
  hardware = { totalVramGb: 8, totalRamGb: 32 },
}: {
  value: Qwen4Config;
  onChange: (patch: Partial<Qwen4Config>) => void;
  disabled?: boolean;
  hardware?: HardwareCapacity;
}) {
  const kvHint = "How the KV cache is stored. At 128K and more, f16 is too large for this PC; q8_0, k8v4, or nvfp4c fit.";
  const est = estimateQwen4Resources(value, hardware);
  const activeProfile = matchingResourceProfile(value);
  const activeProfileObj = RESOURCE_PROFILES.find((p) => p.id === activeProfile);

  const vramMax = Math.max(6, Math.floor(hardware.totalVramGb * 2) / 2);
  const vramSliderVal = Math.min(
    vramMax,
    Math.max(3.5, value.vram_limit_gb > 0 ? value.vram_limit_gb : est.effectiveVramGb),
  );
  const ramMax = Math.max(12, Math.floor(hardware.totalRamGb - 4));
  const ramSliderVal = Math.min(
    ramMax,
    Math.max(6, value.ram_limit_gb > 0 ? value.ram_limit_gb : Math.round(est.effectiveRamGb)),
  );

  const vramDensePct = Math.min(100, ((est.denseVramGb + est.workspaceVramGb) / Math.max(1, hardware.totalVramGb)) * 100);
  const vramExpertsPct = Math.min(Math.max(0, 100 - vramDensePct), (est.vramExpertsGb / Math.max(1, hardware.totalVramGb)) * 100);
  const ramKvPct = Math.min(100, (est.kvFullGb / Math.max(1, hardware.totalRamGb)) * 100);
  const ramExpertsPct = Math.min(Math.max(0, 100 - ramKvPct), (est.lockedExpertsFullGb / Math.max(1, hardware.totalRamGb)) * 100);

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

      <div className="flex flex-col gap-4 rounded-xl border border-border bg-card/50 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-[13px] font-medium text-foreground">Resource budget &amp; sleep</span>
            <Badge variant="secondary">
              {activeProfileObj ? activeProfileObj.label : "Custom"}
            </Badge>
          </div>
          <span className="text-[11px] text-muted-foreground">
            {activeProfileObj
              ? activeProfileObj.subtitle
              : `${value.vram_limit_gb > 0 ? `${value.vram_limit_gb} GB VRAM` : "Auto VRAM"} · ${
                  value.ram_limit_gb > 0 ? `${value.ram_limit_gb} GB RAM` : "Auto RAM"
                }`}
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Hardware budget profiles">
          {RESOURCE_PROFILES.map((profile) => (
            <Chip
              key={profile.id}
              active={activeProfile === profile.id}
              onClick={() => onChange(profile.patch)}
              disabled={disabled}
              label={`${profile.label}: ${profile.subtitle}`}
            >
              {profile.label}
            </Chip>
          ))}
        </div>

        {/* Visual VRAM budget */}
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-[13px] font-normal text-foreground">VRAM budget</span>
              <Chip
                active={value.vram_limit_gb <= 0}
                onClick={() => onChange({ vram_limit_gb: 0 })}
                disabled={disabled}
                label="Automatic VRAM budget"
                className="min-h-6 px-2 text-[11px]"
              >
                Auto
              </Chip>
            </div>
            <span className="metric text-xs text-foreground">
              {value.vram_limit_gb > 0
                ? `≤ ${value.vram_limit_gb.toFixed(1)} GB · ~${est.freeVramGb.toFixed(1)} GB free for PC`
                : `Automatic (~${est.effectiveVramGb.toFixed(1)} GB)`}
            </span>
          </div>
          <Slider
            aria-label="VRAM budget in GB"
            min={3.5}
            max={vramMax}
            step={0.5}
            value={[vramSliderVal]}
            disabled={disabled}
            onValueChange={(v) => onChange({ vram_limit_gb: firstNumber(v) })}
          />
          <div
            className="flex h-2.5 overflow-hidden rounded-full bg-[var(--ds-bg-neutral)]"
            role="img"
            aria-label="Estimated GPU VRAM allocation"
          >
            <div className="bg-link transition-all" style={{ width: `${vramDensePct}%` }} />
            <div className="bg-[var(--ds-fill-success)] transition-all" style={{ width: `${vramExpertsPct}%` }} />
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-link" aria-hidden />
              Dense+work ({(est.denseVramGb + est.workspaceVramGb).toFixed(1)} GB)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-[var(--ds-fill-success)]" aria-hidden />
              VRAM experts (~{est.approxVramSlots} slots)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-[var(--ds-bg-neutral)] ring-1 ring-border" aria-hidden />
              Free for PC (~{est.freeVramGb.toFixed(1)} GB)
            </span>
            {est.pkInHost ? <span className="text-[var(--ds-text-secondary)]">· Indexer in RAM</span> : null}
          </div>
          {est.vramWarning ? (
            <div className="flex items-center gap-2 rounded-lg bg-warning-tint px-3 py-2 text-[12px] text-warning" role="status">
              <AlertTriangle className="size-3.5 shrink-0" aria-hidden />
              <span>{est.vramWarning}</span>
            </div>
          ) : null}
        </div>

        {/* Visual RAM budget */}
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-[13px] font-normal text-foreground">RAM budget</span>
              <Chip
                active={value.ram_limit_gb <= 0}
                onClick={() => onChange({ ram_limit_gb: 0 })}
                disabled={disabled}
                label="Automatic RAM budget"
                className="min-h-6 px-2 text-[11px]"
              >
                Auto
              </Chip>
            </div>
            <span className="metric text-xs text-foreground">
              {value.ram_limit_gb > 0
                ? `≤ ${value.ram_limit_gb.toFixed(0)} GB · ~${est.freeRamGb.toFixed(0)} GB free for PC`
                : `Automatic (~${est.effectiveRamGb.toFixed(0)} GB)`}
            </span>
          </div>
          <Slider
            aria-label="RAM budget in GB"
            min={6}
            max={ramMax}
            step={1}
            value={[ramSliderVal]}
            disabled={disabled}
            onValueChange={(v) => onChange({ ram_limit_gb: firstNumber(v) })}
          />
          <div
            className="flex h-2.5 overflow-hidden rounded-full bg-[var(--ds-bg-neutral)]"
            role="img"
            aria-label="Estimated system RAM allocation at full context"
          >
            <div className="bg-[var(--ds-fill-warning)] transition-all" style={{ width: `${ramKvPct}%` }} />
            <div className="bg-[var(--ds-fill-success)] transition-all" style={{ width: `${ramExpertsPct}%` }} />
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-[var(--ds-fill-warning)]" aria-hidden />
              KV at {formatContext(value.max_context)} ({est.kvFullGb.toFixed(1)} GB, starts {est.kvStartGb.toFixed(1)} GB)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-[var(--ds-fill-success)]" aria-hidden />
              Locked experts ({est.lockedExpertsFullGb.toFixed(1)} GB)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-[var(--ds-bg-neutral)] ring-1 ring-border" aria-hidden />
              Free for PC (~{est.freeRamGb.toFixed(0)} GB)
            </span>
          </div>
          {est.ramWarning ? (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-warning-tint px-3 py-2 text-[12px] text-warning" role="status">
              <span className="flex min-w-0 items-center gap-2">
                <AlertTriangle className="size-3.5 shrink-0" aria-hidden />
                <span>{est.ramWarning}</span>
              </span>
              {est.suggestNvfp4c ? (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={disabled}
                  onClick={() => onChange({ kv: "nvfp4c" })}
                  className="h-6 border-[var(--ds-border-warning)] text-[11px] text-warning hover:bg-warning-tint hover:text-warning"
                >
                  Switch KV to nvfp4c
                </Button>
              ) : null}
            </div>
          ) : null}
        </div>

        {/* Visual Idle Auto-Sleep */}
        <div className="flex flex-col gap-3 border-t border-border pt-3">
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-normal text-foreground">Release RAM when idle</span>
              <span className="metric text-xs text-muted-foreground">{formatIdleDuration(value.idle_ram_release_s)}</span>
            </div>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Release RAM when idle">
              {IDLE_RAM_OPTIONS.map((opt) => (
                <Chip
                  key={opt.seconds}
                  active={value.idle_ram_release_s === opt.seconds}
                  onClick={() => onChange({ idle_ram_release_s: opt.seconds })}
                  disabled={disabled}
                >
                  {opt.label}
                </Chip>
              ))}
              {!IDLE_RAM_OPTIONS.some((opt) => opt.seconds === value.idle_ram_release_s) ? (
                <Chip active onClick={() => {}} disabled={disabled}>
                  {formatIdleDuration(value.idle_ram_release_s)}
                </Chip>
              ) : null}
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-normal text-foreground">Full sleep (free 100% VRAM &amp; RAM)</span>
              <span className="metric text-xs text-muted-foreground">{formatIdleDuration(value.idle_sleep_s)}</span>
            </div>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Full sleep idle timeout">
              {IDLE_SLEEP_OPTIONS.map((opt) => (
                <Chip
                  key={opt.seconds}
                  active={value.idle_sleep_s === opt.seconds}
                  onClick={() => onChange({ idle_sleep_s: opt.seconds })}
                  disabled={disabled}
                >
                  {opt.label}
                </Chip>
              ))}
              {!IDLE_SLEEP_OPTIONS.some((opt) => opt.seconds === value.idle_sleep_s) ? (
                <Chip active onClick={() => {}} disabled={disabled}>
                  {formatIdleDuration(value.idle_sleep_s)}
                </Chip>
              ) : null}
            </div>
          </div>

          <p className="text-[11px] leading-relaxed text-muted-foreground">
            Frees locked RAM first, then stops the engine to give 100% of VRAM &amp; RAM back. Wakes automatically when you send a message.
          </p>
        </div>

        {/* Visual SSD Session Cache */}
        <div className="flex flex-col gap-3 border-t border-border pt-3">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 flex-col gap-0.5">
              <span className="text-[13px] font-normal text-foreground">Persist KV cache on SSD</span>
              <span className="text-[11px] text-muted-foreground">
                Keep agentic sessions cached across turns and sleep
              </span>
            </div>
            <Switch
              aria-label="Persist KV cache on SSD"
              checked={value.kv_disk_dir.trim() !== ""}
              disabled={disabled}
              onCheckedChange={(on) =>
                onChange({
                  kv_disk_dir: on ? (value.kv_disk_dir.trim() || "C:\\Users\\babys\\qwen4-issue81\\kv-cache") : "",
                  kv_disk_gb: value.kv_disk_gb > 0 ? value.kv_disk_gb : 100,
                })
              }
            />
          </div>

          {value.kv_disk_dir.trim() !== "" ? (
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12px] text-muted-foreground">SSD cache size cap</span>
                <span className="metric text-xs text-foreground">{value.kv_disk_gb || 100} GB cap · LRU eviction</span>
              </div>
              <Slider
                aria-label="SSD cache size cap in GB"
                min={16}
                max={256}
                step={16}
                value={[Math.min(256, Math.max(16, value.kv_disk_gb || 100))]}
                disabled={disabled}
                onValueChange={(v) => onChange({ kv_disk_gb: firstNumber(v) })}
              />
              <Input
                aria-label="SSD cache folder path"
                value={value.kv_disk_dir}
                disabled={disabled}
                spellCheck={false}
                placeholder="C:\Users\babys\qwen4-issue81\kv-cache"
                onChange={(e) => onChange({ kv_disk_dir: e.target.value })}
                className="metric h-7 text-xs md:text-xs"
              />
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                Sessions stay cached on SSD until this cap is reached (least-recently-used evicted first) and auto-save before sleep for instant resume.
              </p>
            </div>
          ) : null}
        </div>
      </div>

      <Fold
        title="Advanced memory"
        summary={[
          `keep free ${value.ram_keep_free_gb} GB`,
          value.vram_limit_gb > 0 ? "expert cache auto (budget)" : `expert cache ${value.expert_cache_gb > 0 ? `${value.expert_cache_gb} GB` : "automatic"}`,
          `host cache ${value.host_cache_gb > 0 ? `${value.host_cache_gb} GB` : "automatic"}`,
        ].join(" · ")}
      >
        <div className="grid grid-cols-1 gap-x-4 gap-y-4 @min-[420px]:grid-cols-2">
          <NumberField
            label="Keep system RAM free (GB)"
            value={value.ram_keep_free_gb}
            onChange={(ram_keep_free_gb) => onChange({ ram_keep_free_gb })}
            min={0}
            step={0.5}
            hint="Live OS RAM headroom kept free while locking experts so Windows never swaps other apps to SSD."
            disabled={disabled}
          />
          <NumberField
            label="Expert cache override (GB)"
            value={value.expert_cache_gb}
            onChange={(expert_cache_gb) => onChange({ expert_cache_gb })}
            min={0}
            step={1}
            hint={
              value.vram_limit_gb > 0
                ? "Controlled by VRAM budget above while VRAM budget is set."
                : "0 lets the engine choose. Larger values keep more experts in VRAM."
            }
            disabled={disabled || value.vram_limit_gb > 0}
          />
          <NumberField
            label="Host cache override (GB)"
            value={value.host_cache_gb}
            onChange={(host_cache_gb) => onChange({ host_cache_gb })}
            min={0}
            step={1}
            hint="0 lets the engine choose. RAM kept for weights that do not fit in VRAM."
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
  QWEN4_DF2_PMIN: { min: 0, max: 1, step: "any" },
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
