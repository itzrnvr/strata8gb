import * as React from "react"
import { cn } from "cn"

function Textarea({ className, ...props }: React.ComponentProps<"textarea">) {
  return (
    <textarea
      data-slot="textarea"
      className={cn(
        "flex field-sizing-content min-h-[88px] w-full rounded-lg border border-transparent bg-field px-2.5 py-2.5 text-sm leading-[1.5] text-foreground transition-colors outline-none placeholder:text-[var(--ds-text-muted)] hover:border-border focus-visible:border-line-strong focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-[var(--ds-fill-danger)] aria-invalid:outline-1 aria-invalid:outline-destructive",
        className
      )}
      {...props}
    />
  )
}

export { Textarea }
