import { Button as ButtonPrimitive } from "@base-ui/react/button"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "cn"

const buttonVariants = cva(
  "group/button inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border border-transparent bg-clip-padding text-[13px] font-medium whitespace-nowrap transition-[background-color,color,box-shadow,opacity] outline-none select-none focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link active:not-aria-[haspopup]:opacity-80 disabled:pointer-events-none aria-invalid:border-destructive [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
  {
    variants: {
      variant: {
        default:
          "bg-primary text-primary-foreground hover:bg-[var(--ds-fill-primary-hover)] disabled:bg-[var(--ds-fill-disabled)] disabled:text-[var(--ds-text-button-disabled)]",
        outline:
          "border-line-strong bg-transparent text-foreground hover:bg-[var(--ds-fill-ghost-hover)] aria-expanded:bg-[var(--ds-fill-ghost-hover)] disabled:opacity-50",
        secondary:
          "bg-secondary text-secondary-foreground hover:bg-[var(--ds-fill-secondary-hover)] aria-expanded:bg-[var(--ds-fill-secondary-hover)] disabled:opacity-50",
        ghost:
          "text-foreground hover:bg-[var(--ds-fill-ghost-hover)] aria-expanded:bg-[var(--ds-fill-ghost-hover)] disabled:opacity-50",
        destructive:
          "bg-[var(--ds-fill-danger)] text-[var(--ds-on-danger)] hover:bg-[var(--ds-fill-danger-hover)] disabled:opacity-50",
        link: "text-link-text underline-offset-4 hover:underline",
      },
      size: {
        default: "h-7 px-3 has-data-[icon=inline-end]:pr-2.5 has-data-[icon=inline-start]:pl-2.5",
        xs: "h-6 gap-1 rounded-sm px-2 text-xs in-data-[slot=button-group]:rounded-lg has-data-[icon=inline-end]:pr-1.5 has-data-[icon=inline-start]:pl-1.5 [&_svg:not([class*='size-'])]:size-3",
        sm: "h-6 gap-1 rounded-sm px-2 text-xs in-data-[slot=button-group]:rounded-lg has-data-[icon=inline-end]:pr-1.5 has-data-[icon=inline-start]:pl-1.5 [&_svg:not([class*='size-'])]:size-3.5",
        lg: "h-10 rounded-lg px-3.5 text-sm in-data-[slot=button-group]:rounded-lg has-data-[icon=inline-end]:pr-3 has-data-[icon=inline-start]:pl-3",
        icon: "size-7",
        "icon-xs":
          "size-6 rounded-sm in-data-[slot=button-group]:rounded-lg [&_svg:not([class*='size-'])]:size-3",
        "icon-sm": "size-6 rounded-sm in-data-[slot=button-group]:rounded-lg",
        "icon-lg": "size-10",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

function Button({
  className,
  variant = "default",
  size = "default",
  ...props
}: ButtonPrimitive.Props & VariantProps<typeof buttonVariants>) {
  return (
    <ButtonPrimitive
      data-slot="button"
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
}

export { Button, buttonVariants }
