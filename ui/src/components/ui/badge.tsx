import { mergeProps } from "@base-ui/react/merge-props"
import { useRender } from "@base-ui/react/use-render"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "cn"

/* An 18 px pill at 12 px text; a tint for status, a wash for neutral, never a solid fill. */
const badgeVariants = cva(
  "group/badge inline-flex h-[18px] w-fit shrink-0 items-center justify-center gap-1 overflow-hidden rounded-full border border-transparent px-1.5 py-0 text-xs font-medium whitespace-nowrap transition-colors focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link has-data-[icon=inline-end]:pr-1 has-data-[icon=inline-start]:pl-1 [&>svg]:pointer-events-none [&>svg]:size-3!",
  {
    variants: {
      variant: {
        default: "bg-link-tint text-link-text [a]:hover:bg-link-tint",
        secondary: "bg-secondary text-secondary-foreground [a]:hover:bg-[var(--ds-fill-secondary-hover)]",
        outline: "border-border text-[var(--ds-text-secondary)] [a]:hover:bg-accent",
        ghost: "text-[var(--ds-text-secondary)] hover:bg-accent",
        success: "bg-success-tint text-success",
        warning: "bg-warning-tint text-warning",
        destructive: "bg-danger-tint text-danger-text",
        link: "text-link-text underline-offset-4 hover:underline",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
)

function Badge({
  className,
  variant = "default",
  render,
  ...props
}: useRender.ComponentProps<"span"> & VariantProps<typeof badgeVariants>) {
  return useRender({
    defaultTagName: "span",
    props: mergeProps<"span">(
      {
        className: cn(badgeVariants({ variant }), className),
      },
      props
    ),
    render,
    state: {
      slot: "badge",
      variant,
    },
  })
}

export { Badge, badgeVariants }
