import * as React from "react"
import { cn } from "cn"
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from "recharts"
import { Progress } from "./ui/progress"

export type MetricTone = "default" | "accent" | "success" | "warning" | "danger"

/** Tone only ever colors the value, never the label or the surface around it. */
const TONE_TEXT: Record<MetricTone, string> = {
  default: "text-foreground",
  accent: "text-primary",
  success: "text-success",
  warning: "text-warning",
  danger: "text-destructive",
}

/** Meter fills use the same semantic budget as the text tones. */
const TONE_FILL: Record<MetricTone, string> = {
  default: "[&_[data-slot=progress-indicator]]:bg-primary/60",
  accent: "[&_[data-slot=progress-indicator]]:bg-primary",
  success: "[&_[data-slot=progress-indicator]]:bg-success",
  warning: "[&_[data-slot=progress-indicator]]:bg-warning",
  danger: "[&_[data-slot=progress-indicator]]:bg-destructive",
}

export function Section({
  title,
  icon,
  right,
  children,
}: {
  title: string
  icon?: React.ReactNode
  right?: React.ReactNode
  children?: React.ReactNode
}) {
  return (
    <section className="panel p-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          {icon ? (
            <span className="inline-flex shrink-0 items-center text-muted-foreground [&>svg]:size-3.5">
              {icon}
            </span>
          ) : null}
          <h2 className="truncate text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
            {title}
          </h2>
        </div>
        {right ? <div className="flex shrink-0 items-center gap-1.5">{right}</div> : null}
      </div>
      <div className="mt-3 flex flex-col gap-3">{children}</div>
    </section>
  )
}

export function StatTile({
  label,
  value,
  unit,
  sub,
  tone = "default",
  valueClassName,
}: {
  label: string
  value: React.ReactNode
  unit?: string
  sub?: React.ReactNode
  tone?: MetricTone
  valueClassName?: string
}) {
  return (
    <div className="min-w-0">
      <div className="truncate text-[11px] uppercase tracking-wider text-muted-foreground">
        {label}
      </div>
      <div className="mt-1 flex items-baseline gap-1">
        <span
          className={cn("metric text-2xl leading-none", TONE_TEXT[tone], valueClassName)}
          title={typeof value === "string" || typeof value === "number" ? String(value) : undefined}
        >
          {value}
        </span>
        {unit ? (
          <span className="shrink-0 text-[11px] leading-none text-muted-foreground">{unit}</span>
        ) : null}
      </div>
      {sub ? (
        <div className="mt-1 text-[11px] leading-tight text-muted-foreground">{sub}</div>
      ) : null}
    </div>
  )
}

export function MeterBar({
  value,
  max,
  tone = "default",
  label,
  detail,
  percent,
}: {
  value: number
  max: number
  tone?: MetricTone
  label?: string
  detail?: React.ReactNode
  /** Overrides the computed percentage, for values the server already derives. */
  percent?: number
}) {
  const computed = max > 0 ? (value / max) * 100 : 0
  const pct = Math.min(100, Math.max(0, percent ?? computed))

  return (
    <div className="flex flex-col gap-1.5">
      {label || detail ? (
        <div className="flex items-baseline justify-between gap-3">
          {label ? (
            <span className="truncate text-[11px] uppercase tracking-wider text-muted-foreground">
              {label}
            </span>
          ) : (
            <span />
          )}
          {detail ? (
            <span className="metric shrink-0 text-[11px] leading-none text-muted-foreground">
              {detail}
            </span>
          ) : null}
        </div>
      ) : null}
      <div className="flex items-center gap-2">
        <Progress
          value={pct}
          className={cn(
            "h-1 min-w-0 flex-1 gap-0",
            "[&_[data-slot=progress-track]]:h-1",
            "[&_[data-slot=progress-indicator]]:transition-[width] duration-300 ease-out",
            TONE_FILL[tone],
          )}
        />
        <span
          className={cn("metric w-11 shrink-0 text-right text-[11px] leading-none", TONE_TEXT[tone])}
        >
          {pct.toFixed(1)}%
        </span>
      </div>
    </div>
  )
}

function MiniAreaTooltip({
  active,
  payload,
}: {
  active?: boolean
  payload?: ReadonlyArray<{ value?: unknown }>
}) {
  if (!active || !payload || payload.length === 0) return null
  const raw = payload[0]?.value
  const value = typeof raw === "number" ? raw : Number(raw)
  if (!Number.isFinite(value)) return null
  return (
    <div className="rounded-md border border-border/60 bg-popover px-2 py-1 text-[11px] text-muted-foreground">
      <span className="metric text-foreground">{value.toFixed(1)}</span>
      <span className="ml-1">tok/s</span>
    </div>
  )
}

export function MiniArea({
  data,
  height = 64,
}: {
  data: { t: number; tps: number }[]
  height?: number
}) {
  const gradientId = React.useId().replace(/[^a-zA-Z0-9]/g, "")
  const points = React.useMemo(
    () => data.filter((d) => Number.isFinite(d.tps) && Number.isFinite(d.t)),
    [data],
  )

  if (points.length === 0) {
    return (
      <div
        className="flex items-center justify-center rounded-lg border border-dashed border-border/40 text-[11px] text-muted-foreground"
        style={{ height }}
      >
        No samples yet
      </div>
    )
  }

  return (
    <div className="w-full" style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={points} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}>
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--primary)" stopOpacity={0.18} />
              <stop offset="100%" stopColor="var(--primary)" stopOpacity={0} />
            </linearGradient>
          </defs>
          <XAxis dataKey="t" hide />
          <YAxis hide domain={[0, "auto"]} />
          <RechartsTooltip
            cursor={{ stroke: "var(--border)", strokeWidth: 1 }}
            content={<MiniAreaTooltip />}
          />
          <Area
            type="monotone"
            dataKey="tps"
            stroke="var(--primary)"
            strokeWidth={1.5}
            fill={`url(#${gradientId})`}
            dot={false}
            activeDot={{ r: 2, stroke: "var(--primary)", strokeWidth: 0, fill: "var(--primary)" }}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}
