import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import {
  KNOWN_QWEN4_ENV_KEYS,
  QWEN4_ENV_GROUPS,
  QWEN4_ENV_VARS,
  envToggleChecked,
  isKnownQwen4EnvKey,
  qwen4EnvVar,
  splitQwen4Env,
  toggleOnValue,
  withEnvToggle,
  withEnvValue,
} from "../src/lib/qwen4Env.ts";

test("registry covers every QWEN4_* literal the Rust engine reads, with no extras or duplicates", () => {
  const srcDir = new URL("../../src/", import.meta.url);
  const rust = readdirSync(srcDir)
    .filter((name) => name.endsWith(".rs"))
    .map((name) => readFileSync(new URL(name, srcDir), "utf8"))
    .join("\n");
  const inSource = new Set([...rust.matchAll(/"(QWEN4_[A-Z0-9_]+)"/g)].map((m) => m[1]));
  const keys = QWEN4_ENV_VARS.map((entry) => entry.key);
  assert.equal(new Set(keys).size, keys.length, "duplicate registry keys");
  assert.deepEqual(new Set(keys), inSource);
  assert.equal(keys.length, inSource.size);
});

test("every entry has a label, explanation, unset behavior, valid kind and group", () => {
  const kinds = new Set(["toggle", "number", "path", "text", "select", "readonly"]);
  for (const entry of QWEN4_ENV_VARS) {
    assert.ok(entry.key.startsWith("QWEN4_"), entry.key);
    assert.ok(entry.label.trim().length > 0, entry.key);
    assert.ok(entry.explanation.trim().length > 0, entry.key);
    assert.ok(entry.unsetBehavior.trim().length > 0, entry.key);
    assert.ok(kinds.has(entry.kind), `${entry.key}: ${entry.kind}`);
    assert.ok((QWEN4_ENV_GROUPS as readonly string[]).includes(entry.group), `${entry.key}: ${entry.group}`);
    if (entry.kind === "select") {
      assert.ok((entry.options?.length ?? 0) > 0, `${entry.key} needs options`);
    }
  }
});

test("known live-config variables have the expected kinds", () => {
  assert.equal(qwen4EnvVar("QWEN4_NO_KVSTAGE")?.kind, "toggle");
  assert.equal(qwen4EnvVar("QWEN4_KV_DISK_DIR")?.kind, "path");
  assert.equal(qwen4EnvVar("QWEN4_PLE_CACHE_ROWS")?.kind, "number");
  assert.equal(qwen4EnvVar("QWEN4_LOCK_FREE_GB")?.kind, "readonly");
  const rows = qwen4EnvVar("QWEN4_PLE_CACHE_ROWS")?.explanation ?? "";
  assert.match(rows, /0/);
  assert.match(rows, /off/i);
  assert.match(rows, /SSD/);
  const lock = qwen4EnvVar("QWEN4_LOCK_FREE_GB");
  assert.match(`${lock?.explanation} ${lock?.unsetBehavior}`, /RAM limit|proxy/i);
});

test("toggle on sets 1 and toggle off removes the key", () => {
  const entry = qwen4EnvVar("QWEN4_NO_KVSTAGE")!;
  const on = withEnvToggle({ CUSTOM: "x" }, entry, true);
  assert.equal(on.QWEN4_NO_KVSTAGE, "1");
  assert.equal(envToggleChecked(on, entry), true);
  const off = withEnvToggle(on, entry, false);
  assert.equal("QWEN4_NO_KVSTAGE" in off, false);
  assert.equal(envToggleChecked(off, entry), false);
  assert.equal(off.CUSTOM, "x");
});

test("inverted toggles write 0 when on and read back correctly", () => {
  const entry = qwen4EnvVar("QWEN4_GDN_FUSE")!;
  assert.equal(toggleOnValue(entry), "0");
  const on = withEnvToggle({}, entry, true);
  assert.equal(on.QWEN4_GDN_FUSE, "0");
  assert.equal(envToggleChecked(on, entry), true);
  assert.equal(envToggleChecked({}, entry), false);
  assert.equal("QWEN4_GDN_FUSE" in withEnvToggle(on, entry, false), false);
});

test("exact-value toggles only count the exact on value", () => {
  const entry = qwen4EnvVar("QWEN4_PREFILL_DMA_OVERLAP")!;
  assert.equal(envToggleChecked({ QWEN4_PREFILL_DMA_OVERLAP: "1" }, entry), true);
  assert.equal(envToggleChecked({ QWEN4_PREFILL_DMA_OVERLAP: "0" }, entry), false);
  assert.equal(envToggleChecked({ QWEN4_PREFILL_DMA_OVERLAP: "yes" }, entry), false);
  assert.equal(envToggleChecked({}, entry), false, "an ordinary toggle is off when unset");
});

test("toggles the engine turns on by default read as on when unset and write 0 when turned off", () => {
  // the engine reads each of these as on unless it is exactly 0 (15 Dec 2026)
  for (const key of ["QWEN4_BELL", "QWEN4_PREFILL_DIRECT_X", "QWEN4_PREFILL_COMPACT", "QWEN4_EARLY1"]) {
    const entry = qwen4EnvVar(key)!;
    assert.equal(entry.kind, "toggle", key);
    assert.equal(entry.defaultOn, true, `${key} is on by default in the engine`);
    assert.equal(entry.exactOnValue, undefined, `${key}: the engine no longer asks for exactly 1`);
    assert.equal(envToggleChecked({}, entry), true, `${key}: unset is on`);
    assert.equal(envToggleChecked({ [key]: "1" }, entry), true);
    assert.equal(envToggleChecked({ [key]: "0" }, entry), false, `${key}: only 0 is off`);
    assert.equal(envToggleChecked({ [key]: "yes" }, entry), true, `${key}: anything else keeps the default`);
    const off = withEnvToggle({ CUSTOM: "x" }, entry, false);
    assert.equal(off[key], "0", `${key}: turning it off must write 0, or the engine would stay on`);
    assert.equal(envToggleChecked(off, entry), false);
    assert.equal(off.CUSTOM, "x");
    const on = withEnvToggle(off, entry, true);
    assert.equal(on[key], "1");
    assert.equal(envToggleChecked(on, entry), true);
    const cleared = withEnvValue(on, key, "");
    assert.equal(key in cleared, false);
    assert.equal(envToggleChecked(cleared, entry), true, `${key}: an empty value is the default, which is on`);
  }
});

test("a toggle that is on by default carries no onValue of 0", () => {
  for (const entry of QWEN4_ENV_VARS) {
    if (entry.defaultOn) {
      assert.equal(entry.kind, "toggle", entry.key);
      assert.notEqual(toggleOnValue(entry), "0", entry.key);
      assert.match(entry.unsetBehavior, /default/i, `${entry.key} says that unset is on`);
    }
  }
});

test("the expert window of the prefill is a known number setting", () => {
  const entry = qwen4EnvVar("QWEN4_LM_WIN")!;
  assert.equal(entry.kind, "number");
  assert.equal(entry.group, "Long prompts (prefill)");
  assert.equal(entry.placeholder, "32");
  assert.match(entry.unsetBehavior, /32/);
  assert.match(entry.unsetBehavior, /0/);
  assert.equal(isKnownQwen4EnvKey("QWEN4_LM_WINBUF"), true);
  const custom = splitQwen4Env({ QWEN4_LM_WIN: "64", OTHER: "x" });
  assert.deepEqual(custom.known, { QWEN4_LM_WIN: "64" });
  assert.deepEqual(custom.custom, { OTHER: "x" });
});

test("empty number, path and text values remove the key", () => {
  const env = { QWEN4_PLE_CACHE_ROWS: "10", QWEN4_KV_DISK_DIR: "D:\\kv", OTHER: "keep" };
  const noRows = withEnvValue(env, "QWEN4_PLE_CACHE_ROWS", "");
  assert.equal("QWEN4_PLE_CACHE_ROWS" in noRows, false);
  assert.equal(noRows.OTHER, "keep");
  const noDir = withEnvValue(env, "QWEN4_KV_DISK_DIR", "   ");
  assert.equal("QWEN4_KV_DISK_DIR" in noDir, false);
  const set = withEnvValue(env, "QWEN4_PLE_CACHE_ROWS", " 0 ");
  assert.equal(set.QWEN4_PLE_CACHE_ROWS, "0");
});

test("editing known variables preserves unknown custom keys", () => {
  const env = { CUSTOM_ONE: "a", QWEN4_EFFORT_DEFAULT: "high", ANOTHER: "b" };
  const toggled = withEnvToggle(env, qwen4EnvVar("QWEN4_NO_WARM")!, true);
  assert.deepEqual(
    { one: toggled.CUSTOM_ONE, another: toggled.ANOTHER },
    { one: "a", another: "b" },
  );
  const valued = withEnvValue(env, "QWEN4_PLE_CACHE_ROWS", "5");
  assert.equal(valued.CUSTOM_ONE, "a");
  assert.equal(valued.ANOTHER, "b");
});

test("splitQwen4Env separates known from custom keys without loss", () => {
  const env = { QWEN4_NO_KVSTAGE: "1", CUSTOM: "x", QWEN4_LOCK_FREE_GB: "7.5" };
  const { known, custom } = splitQwen4Env(env);
  assert.deepEqual(known, { QWEN4_NO_KVSTAGE: "1", QWEN4_LOCK_FREE_GB: "7.5" });
  assert.deepEqual(custom, { CUSTOM: "x" });
  assert.deepEqual({ ...known, ...custom }, env);
  assert.equal(isKnownQwen4EnvKey("QWEN4_BELL"), true);
  assert.equal(isKnownQwen4EnvKey("CUSTOM"), false);
  assert.equal(KNOWN_QWEN4_ENV_KEYS.has("QWEN4_TRACE"), true);
});

test("select defaults mean unset", () => {
  const entry = qwen4EnvVar("QWEN4_EFFORT_DEFAULT")!;
  assert.equal(entry.kind, "select");
  const cleared = withEnvValue({ QWEN4_EFFORT_DEFAULT: "low", KEEP: "1" }, entry.key, "");
  assert.deepEqual(cleared, { KEEP: "1" });
});
