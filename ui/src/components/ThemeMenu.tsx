import { Monitor, Moon, Sun } from "lucide-react";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useStudio } from "@/lib/store";
import { THEME_MODES, readThemeMode, type ThemeMode } from "@/lib/theme";
import { cn } from "cn";

export const THEME_LABEL: Record<ThemeMode, string> = {
  system: "System",
  light: "Light",
  dark: "Dark",
};

export const THEME_ICON = { system: Monitor, light: Sun, dark: Moon } as const;

/** Header control: the app's theme, in a menu so the choice is named, not just cycled. */
export function ThemeMenu({ className }: { className?: string }) {
  const mode = useStudio((s) => s.themeMode);
  const setMode = useStudio((s) => s.setThemeMode);
  const Icon = THEME_ICON[mode];

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        aria-label={`Theme: ${THEME_LABEL[mode]}`}
        title={`Theme: ${THEME_LABEL[mode]}`}
        className={cn(
          "inline-flex size-7 shrink-0 items-center justify-center rounded-lg text-[var(--ds-text-secondary)] transition-colors hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-md:size-10",
          className,
        )}
      >
        <Icon className="size-4" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-[10rem]">
        <DropdownMenuGroup>
          <DropdownMenuLabel>Theme</DropdownMenuLabel>
          <DropdownMenuRadioGroup value={mode} onValueChange={(value) => setMode(readThemeMode(String(value)))}>
            {THEME_MODES.map((m) => {
              const ItemIcon = THEME_ICON[m];
              return (
                <DropdownMenuRadioItem key={m} value={m}>
                  <ItemIcon className="size-4 text-[var(--ds-text-secondary)]" />
                  {THEME_LABEL[m]}
                </DropdownMenuRadioItem>
              );
            })}
          </DropdownMenuRadioGroup>
        </DropdownMenuGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** The same choice as three chips, for the Config tab. */
export function ThemeChips() {
  const mode = useStudio((s) => s.themeMode);
  const setMode = useStudio((s) => s.setThemeMode);

  return (
    <div
      role="group"
      aria-label="Theme"
      className="inline-flex w-fit items-center gap-0.5 rounded-lg bg-[var(--ds-bg-neutral)] p-0.5"
    >
      {THEME_MODES.map((m) => {
        const Icon = THEME_ICON[m];
        const active = mode === m;
        return (
          <button
            key={m}
            type="button"
            aria-pressed={active}
            onClick={() => setMode(m)}
            className={cn(
              "inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[13px] transition-colors focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-sm:h-10",
              active
                ? "bg-[var(--ds-surface-3)] text-foreground shadow-sm"
                : "text-[var(--ds-text-secondary)] hover:text-foreground",
            )}
          >
            <Icon className="size-3.5" />
            {THEME_LABEL[m]}
          </button>
        );
      })}
    </div>
  );
}

export default ThemeMenu;
