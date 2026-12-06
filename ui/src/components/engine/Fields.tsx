import { useEffect, useId, useRef, useState } from "react";
import { ChevronRight } from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { cn } from "cn";

/* ------------------------------------------------------------------ *
 * Shared building blocks for the engine forms
 * ------------------------------------------------------------------ */

export function Section({
  title,
  action,
  children,
}: {
  title: string;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="flex flex-col gap-4">
      <div className="flex items-center justify-between gap-4">
        <h3 className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">{title}</h3>
        {action}
      </div>
      {children}
    </section>
  );
}

export function FieldLabel({ htmlFor, children }: { htmlFor: string; children: React.ReactNode }) {
  return (
    <Label htmlFor={htmlFor} className="text-[11px] font-normal tracking-wider text-muted-foreground uppercase">
      {children}
    </Label>
  );
}

export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step,
  hint,
  disabled,
}: {
  label: string;
  value: number;
  onChange: (n: number) => void;
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
  disabled?: boolean;
}) {
  const id = useId();
  const [text, setText] = useState(() => String(value));
  const editing = useRef(false);

  useEffect(() => {
    if (!editing.current) setText(String(value));
  }, [value]);

  const clamp = (n: number) => Math.min(max ?? Infinity, Math.max(min ?? -Infinity, n));

  return (
    <div className="flex flex-col gap-2">
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <Input
        id={id}
        className="metric h-8 text-xs md:text-xs"
        inputMode="decimal"
        type="number"
        step={step}
        min={min}
        max={max}
        disabled={disabled}
        value={text}
        onFocus={() => {
          editing.current = true;
        }}
        onBlur={() => {
          editing.current = false;
          const parsed = Number(text.trim());
          if (text.trim() === "" || !Number.isFinite(parsed)) setText(String(value));
          else onChange(clamp(parsed));
        }}
        onChange={(e) => {
          const raw = e.target.value;
          setText(raw);
          const parsed = Number(raw.trim());
          if (raw.trim() !== "" && Number.isFinite(parsed)) onChange(clamp(parsed));
        }}
      />
      {hint ? <p className="text-[11px] text-muted-foreground/80">{hint}</p> : null}
    </div>
  );
}

export function PathField({
  label,
  value,
  onChange,
  placeholder,
  hint,
  disabled,
}: {
  label: string;
  value: string;
  onChange: (s: string) => void;
  placeholder?: string;
  hint?: string;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <Input
        id={id}
        className="metric h-8 text-xs md:text-xs"
        value={value}
        title={value}
        placeholder={placeholder}
        spellCheck={false}
        autoComplete="off"
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      />
      {hint ? <p className="text-[11px] text-muted-foreground/80">{hint}</p> : null}
    </div>
  );
}

export function ToggleRow({
  label,
  checked,
  onChange,
  hint,
  disabled,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  hint?: string;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <div className="flex items-start justify-between gap-4 rounded-lg border border-border/60 px-4 py-2">
      <div className="flex min-w-0 flex-col gap-1">
        <FieldLabel htmlFor={id}>{label}</FieldLabel>
        {hint ? <p className="text-[11px] text-muted-foreground/80">{hint}</p> : null}
      </div>
      <Switch id={id} checked={checked} onCheckedChange={onChange} disabled={disabled} />
    </div>
  );
}

export function SliderRow({
  label,
  value,
  display,
  min,
  max,
  step,
  onChange,
  disabled,
}: {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  onChange: (n: number) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-4">
        <span className="text-[11px] font-normal tracking-wider text-muted-foreground uppercase">{label}</span>
        <span className="metric text-xs text-foreground">{display}</span>
      </div>
      <Slider value={[value]} onValueChange={(v) => onChange(firstNumber(v))} min={min} max={max} step={step} disabled={disabled} />
    </div>
  );
}

/** Base UI sliders hand back a number or an array of numbers. */
export function firstNumber(v: number | readonly number[]): number {
  return typeof v === "number" ? v : (v[0] ?? 0);
}

/** A label/value line for data the UI only reads. */
export function ReadOnlyRow({
  label,
  value,
  mono = true,
}: {
  label: string;
  value: React.ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="flex flex-col gap-1 rounded-lg border border-border/60 px-4 py-2.5 @min-[280px]:flex-row @min-[280px]:items-baseline @min-[280px]:justify-between @min-[280px]:gap-4">
      <span className="text-[11px] font-normal tracking-wider text-muted-foreground uppercase">{label}</span>
      <span className={cn("min-w-0 break-words text-sm text-foreground", mono && "metric text-xs")}>{value}</span>
    </div>
  );
}

/**
 * A collapsed advanced section with a one-line summary that is always visible: the
 * controls are folded, never hidden behind a mode.
 */
export function Fold({
  title,
  summary,
  children,
  defaultOpen = false,
  id,
}: {
  title: string;
  summary: string;
  children: React.ReactNode;
  defaultOpen?: boolean;
  id?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger
        id={id}
        aria-label={`${title}: ${summary}`}
        className="flex min-h-9 w-full items-center gap-2 rounded-lg border border-border/60 bg-card/30 px-3 py-2 text-left transition-colors hover:bg-muted/40 focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-sm:min-h-10"
      >
        <ChevronRight className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform", open && "rotate-90")} />
        <span className="text-[12.5px] font-medium text-foreground">{title}</span>
        <span className="ml-auto min-w-0 truncate text-[11px] text-muted-foreground" title={summary}>
          {summary}
        </span>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="mt-3 flex flex-col gap-4">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}

/** A small pressed/unpressed button used for presets, context lengths and MTP. */
export function Chip({
  active,
  onClick,
  children,
  className,
  disabled,
  label,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
  className?: string;
  disabled?: boolean;
  label?: string;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        "min-h-8 rounded-md border px-2.5 text-[11.5px] whitespace-nowrap transition-colors focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50 max-sm:min-h-9",
        active
          ? "border-primary/40 bg-primary/15 text-primary"
          : "border-border/60 text-muted-foreground hover:text-foreground",
        className,
      )}
    >
      {children}
    </button>
  );
}

export function formatUptime(totalSeconds: number): string {
  if (!Number.isFinite(totalSeconds) || totalSeconds <= 0) return "0 s";
  const s = Math.floor(totalSeconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m ${String(sec).padStart(2, "0")}s`;
  if (m > 0) return `${m}m ${String(sec).padStart(2, "0")}s`;
  return `${sec} s`;
}

export function errorText(e: unknown): string {
  const raw = e instanceof Error ? e.message : typeof e === "string" ? e : "Request failed";
  return raw.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim().slice(0, 200);
}
