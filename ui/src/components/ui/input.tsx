import * as React from "react"
import { Input as InputPrimitive } from "@base-ui/react/input"
import { cn } from "cn"

/* A field is a 5% wash with no border until it is hovered or focused. */
function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <InputPrimitive
      type={type}
      data-slot="input"
      className={cn(
        "h-7 w-full min-w-0 rounded-lg border border-transparent bg-field px-2.5 py-1 text-[13px] text-foreground transition-colors outline-none file:inline-flex file:h-6 file:border-0 file:bg-transparent file:text-[13px] file:font-medium file:text-foreground placeholder:text-[var(--ds-text-muted)] hover:border-border focus-visible:border-line-strong focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-[var(--ds-fill-danger)] aria-invalid:outline-1 aria-invalid:outline-destructive",
        className
      )}
      {...props}
    />
  )
}

export { Input }
