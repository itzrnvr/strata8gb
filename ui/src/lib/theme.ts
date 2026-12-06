/**
 * Theme mode plumbing. The design system switches on `data-mode` on <html>; shadcn's
 * components switch on the `.dark` class, so both are written together from one resolved value.
 */

export type ThemeMode = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

export const THEME_KEY = "strata-theme";

export const THEME_MODES: readonly ThemeMode[] = ["system", "light", "dark"];

/** A fresh browser opens dark; System and Light are choices, not the default. */
export const DEFAULT_THEME: ThemeMode = "dark";

/** The minimum of <html> this needs, so a test can pass a plain object. */
export interface ThemeTarget {
  dataset: { mode?: string };
  classList: { toggle(token: string, force?: boolean): void };
  style: { colorScheme?: string };
}

export function resolveTheme(mode: ThemeMode, prefersDark: boolean): ResolvedTheme {
  return mode === "system" ? (prefersDark ? "dark" : "light") : mode;
}

/** Anything stored that is not one of the three modes falls back to the default (dark). */
export function readThemeMode(raw: string | null | undefined): ThemeMode {
  return raw === "light" || raw === "dark" || raw === "system" ? raw : DEFAULT_THEME;
}

/** Write the mode where the first-paint script in index.html can find it. */
export function persistThemeMode(mode: ThemeMode): void {
  try {
    window.localStorage.setItem(THEME_KEY, mode);
  } catch {
    // Private mode or a full quota: the app still follows the system.
  }
}

export function applyTheme(root: ThemeTarget, mode: ThemeMode, prefersDark: boolean): ResolvedTheme {
  const resolved = resolveTheme(mode, prefersDark);
  root.dataset.mode = resolved;
  root.classList.toggle("dark", resolved === "dark");
  root.style.colorScheme = resolved;
  return resolved;
}
