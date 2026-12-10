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
  const entry = qwen4EnvVar("QWEN4_BELL")!;
  assert.equal(envToggleChecked({ QWEN4_BELL: "1" }, entry), true);
  assert.equal(envToggleChecked({ QWEN4_BELL: "0" }, entry), false);
  assert.equal(envToggleChecked({ QWEN4_BELL: "yes" }, entry), false);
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
