import * as React from "react";
import { cn } from "cn";
import { Area, AreaChart, Tooltip as RechartsTooltip, XAxis, YAxis } from "recharts";

export type MetricTone = "default" | "accent" | "success" | "warning" | "danger";

const TONE_TEXT: Record<MetricTone, string> = {
  default: "text-foreground",
  accent: "text-link-text",
  success: "text-success",
  warning: "text-warning",
  danger: "text-danger-text",
};

const TONE_FILL: Record<MetricTone, string> = {
  default: "bg-[var(--ds-slider-fill)]",
  accent: "bg-link",
  success: "bg-[var(--ds-fill-success)]",
  warning: "bg-[var(--ds-fill-warning)]",
  danger: "bg-[var(--ds-fill-danger)]",
};

/** Thousands with thin grouping; never a bare "0" where the engine said nothing. */
export function n(v: number | null | undefined, digits = 0): string | null {
  if (v == null || !Number.isFinite(v)) return null;
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** 1_240 -> "1.2k", 23611 -> "23.6k", 500000 -> "500k". */
export function compact(v: number | null | undefined): string | null {
  if (v == null || !Number.isFinite(v)) return null;
  const abs = Math.abs(v);
  if (abs >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${Math.round(v / 1000)}k`;
  if (abs >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return String(Math.round(v));
}

/** A card sits one step above the canvas and earns its edge from a hairline, not a shadow. */
export function Card({
  title,
  icon,
  right,
  children,
  className,
}: {
  title: string;
  icon?: React.ReactNode;
  right?: React.ReactNode;
  children?: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={cn("panel p-3.5", className)}>
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          {icon ? (
            <span className="inline-flex shrink-0 items-center text-[var(--ds-text-secondary)] [&>svg]:size-3.5">{icon}</span>
          ) : null}
          <h2 className="truncate text-[12px] leading-5 font-medium text-[var(--ds-text-secondary)]">{title}</h2>
        </div>
        {right ? <div className="flex shrink-0 items-center gap-1.5">{right}</div> : null}
      </div>
      <div className="mt-3 flex flex-col gap-3">{children}</div>
    </section>
  );
}

/**
 * One reading. The unit is part of the value string (`"58 °C"`), so a missing reading renders
 * nothing at all — never a dash followed by a stranded "tok".
 */
export function Stat({
  label,
  value,
  sub,
  tone = "default",
}: {
  label: string;
  value: React.ReactNode | null;
  sub?: React.ReactNode;
  tone?: MetricTone;
}) {
  if (value == null) return null;
  return (
    <div className="min-w-0">
      <div className="truncate text-[12px] leading-4 text-[var(--ds-text-secondary)]">{label}</div>
      <div className={cn("metric mt-0.5 truncate text-[20px] leading-6", TONE_TEXT[tone])}>{value}</div>
      {sub ? <div className="mt-0.5 truncate text-[12px] leading-4 text-[var(--ds-text-muted)]">{sub}</div> : null}
    </div>
  );
}

export function Meter({
  value,
  max,
  percent,
  tone = "default",
  label,
  detail,
}: {
  value?: number | null;
  max?: number | null;
  percent?: number | null;
  tone?: MetricTone;
  label?: string;
  detail?: string | null;
}) {
  if (percent == null && (value == null || !max)) return null;
  const computed = percent ?? (max && max > 0 && value != null ? (value / max) * 100 : 0);
  const pct = Math.min(100, Math.max(0, computed));
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-3">
        {label ? <span className="truncate text-[12px] text-[var(--ds-text-secondary)]">{label}</span> : <span />}
        {detail ? <span className="metric shrink-0 text-[12px] text-[var(--ds-text-secondary)]">{detail}</span> : null}
      </div>
      <div className="flex items-center gap-2">
        <div
          role="progressbar"
          aria-valuenow={Math.round(pct)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={label ?? "progress"}
          className="h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-[var(--ds-bg-neutral)]"
        >
          <div
            className={cn("h-full rounded-full transition-[width] duration-300 ease-out", TONE_FILL[tone])}
            style={{ width: `${pct}%` }}
          />
        </div>
        <span className={cn("metric w-10 shrink-0 text-right text-[12px]", TONE_TEXT[tone])}>{pct.toFixed(1)}%</span>
      </div>
    </div>
  );
}

function ChartTip({
  active,
  payload,
  unit = " tok/s",
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ value?: unknown }>;
  unit?: string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const raw = payload[0]?.value;
  const value = typeof raw === "number" ? raw : Number(raw);
  if (!Number.isFinite(value)) return null;
  return (
    <div className="rounded-sm bg-popover px-2 py-1 text-[12px] text-[var(--ds-text-secondary)] shadow-popover ring-1 ring-border">
      <span className="metric text-foreground">{value.toFixed(1)}</span>
      {unit}
    </div>
  );
}

/**
 * Live throughput sparkline. The chart is given an explicit pixel width measured by a
 * ResizeObserver instead of Recharts' `ResponsiveContainer`, whose `width(-1)` phase logged a
 * warning on every stats poll while the rail was hidden or still laying out.
 */
export function MiniArea({
  data,
  height = 64,
  dataKey = "tps",
  unit = " tok/s",
}: {
  data: ({ t: number; tps?: number } | { t: number; [key: string]: number })[];
  height?: number;
  dataKey?: string;
  unit?: string;
}) {
  const wrapRef = React.useRef<HTMLDivElement>(null);
  const [width, setWidth] = React.useState(0);
  const gradientId = React.useId().replace(/[^a-zA-Z0-9]/g, "");

  React.useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = Math.round(entries[0]?.contentRect.width ?? 0);
      setWidth((prev) => (prev === w ? prev : w));
    });
    ro.observe(el);
    setWidth(Math.round(el.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);

  const points = React.useMemo(
    () => data.filter((d) => Number.isFinite((d as { [key: string]: number })[dataKey]) && Number.isFinite(d.t)),
    [data, dataKey],
  );

  return (
    <div ref={wrapRef} className="w-full" style={{ height }}>
      {points.length > 1 && width > 8 ? (
        <AreaChart width={width} height={height} data={points} margin={{ top: 4, right: 2, bottom: 0, left: 2 }}>
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--ds-fill-accent)" stopOpacity={0.2} />
              <stop offset="100%" stopColor="var(--ds-fill-accent)" stopOpacity={0} />
            </linearGradient>
          </defs>
          <XAxis dataKey="t" hide />
          <YAxis hide domain={[0, "auto"]} />
          <RechartsTooltip
            cursor={{ stroke: "var(--ds-border-strong)", strokeWidth: 1 }}
            content={<ChartTip unit={unit} />}
          />
          <Area
            type="monotone"
            dataKey={dataKey}
            stroke="var(--ds-fill-accent)"
            strokeWidth={1.5}
            fill={`url(#${gradientId})`}
            dot={false}
            activeDot={{ r: 2, stroke: "var(--ds-fill-accent)", strokeWidth: 0, fill: "var(--ds-fill-accent)" }}
            isAnimationActive={false}
          />
        </AreaChart>
      ) : (
        <div
          className="flex items-center justify-center rounded-lg border border-dashed border-border text-[12px] text-[var(--ds-text-muted)]"
          style={{ height }}
        >
          {points.length === 0 ? "No samples yet" : "Collecting…"}
        </div>
      )}
    </div>
  );
}
