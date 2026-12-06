import assert from "node:assert/strict";
import { test } from "node:test";
import { THEME_MODES, applyTheme, readThemeMode, resolveTheme, type ThemeMode } from "../src/lib/theme.ts";

test("resolveTheme follows the OS only in system mode", () => {
  assert.equal(resolveTheme("system", true), "dark");
  assert.equal(resolveTheme("system", false), "light");
  assert.equal(resolveTheme("light", true), "light");
  assert.equal(resolveTheme("dark", false), "dark");
});

test("readThemeMode accepts the three modes and falls back to dark", () => {
  for (const mode of THEME_MODES) assert.equal(readThemeMode(mode), mode);
  assert.equal(readThemeMode(null), "dark");
  assert.equal(readThemeMode("Dark"), "dark");
  assert.equal(readThemeMode(""), "dark");
});

test("applyTheme writes data-mode, the dark class and color-scheme together", () => {
  const calls: Array<[string, boolean | undefined]> = [];
  const root = {
    dataset: {} as { mode?: string },
    classList: {
      toggle(token: string, force?: boolean) {
        calls.push([token, force]);
      },
    },
    style: {} as { colorScheme?: string },
  };

  const resolved = applyTheme(root, "system", true);
  assert.equal(resolved, "dark");
  assert.equal(root.dataset.mode, "dark");
  assert.equal(root.style.colorScheme, "dark");
  assert.deepEqual(calls.at(-1), ["dark", true]);

  assert.equal(applyTheme(root, "light", true), "light");
  assert.equal(root.dataset.mode, "light");
  assert.equal(root.style.colorScheme, "light");
  assert.deepEqual(calls.at(-1), ["dark", false]);
});

test("applyTheme never invents a mode", () => {
  const root = {
    dataset: {} as { mode?: string },
    classList: { toggle() {} },
    style: {} as { colorScheme?: string },
  };
  for (const mode of ["system", "light", "dark"] as ThemeMode[]) {
    const resolved = applyTheme(root, mode, false);
    assert.ok(resolved === "light" || resolved === "dark");
    assert.equal(root.dataset.mode, resolved);
  }
});
