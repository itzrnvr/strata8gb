import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildApplyBody,
  kvTooLargeForLongContext,
  normalizeProxyConfig,
  qwen4From,
  settingsDiff,
} from "../src/lib/models.ts";

test("only f16 is too large for a 128K or longer context", () => {
  assert.equal(kvTooLargeForLongContext("f16", 131072), true);
  assert.equal(kvTooLargeForLongContext("f16", 500000), true);
  assert.equal(kvTooLargeForLongContext("fp16", 131072), true);
});

test("q8_0, k8v4, q4_0 and fp8 are safe at 500K", () => {
  for (const kv of ["q8_0", "k8v4", "q4_0", "fp8"]) {
    assert.equal(kvTooLargeForLongContext(kv, 500000), false, kv);
    assert.equal(kvTooLargeForLongContext(kv, 131072), false, kv);
  }
});

test("f16 is fine below 128K", () => {
  assert.equal(kvTooLargeForLongContext("f16", 65536), false);
  assert.equal(kvTooLargeForLongContext("f16", 131071), false);
});

test("apply body sends empty deletions for env keys the form removed", () => {
  const server = normalizeProxyConfig({
    engine: "qwen4",
    qwen4: { env: { KEEP_ME: "1", DELETE_ME: "1" } },
  });
  const draft = { qwen4: qwen4From(server), inkling: {} as never };
  delete draft.qwen4.env.DELETE_ME;
  const body = buildApplyBody("qwen4", draft, server) as {
    qwen4: { env: Record<string, string> };
  };
  assert.equal(body.qwen4.env.KEEP_ME, "1");
  assert.equal(body.qwen4.env.DELETE_ME, ""); // proxy merge reads "" as delete
});

test("apply body without a config sends no deletions", () => {
  const server = normalizeProxyConfig({
    engine: "qwen4",
    qwen4: { env: { ONLY: "1" } },
  });
  const draft = { qwen4: qwen4From(server), inkling: {} as never };
  const body = buildApplyBody("qwen4", draft) as {
    qwen4: { env: Record<string, string> };
  };
  assert.equal(body.qwen4.env.ONLY, "1");
  assert.equal("DELETE_ME" in body.qwen4.env, false);
});

test("resource budget & idle sleep fields normalize and diff cleanly", () => {
  const server = normalizeProxyConfig({ engine: "qwen4", qwen4: {} });
  assert.equal(server.qwen4.ram_keep_free_gb, 4);
  assert.equal(server.qwen4.idle_ram_release_s, 120);
  assert.equal(server.qwen4.idle_sleep_s, 300);

  const draft = { qwen4: qwen4From(server), inkling: {} as never };
  assert.deepEqual(settingsDiff("qwen4", draft, server), []);

  draft.qwen4.vram_limit_gb = 4;
  draft.qwen4.ram_limit_gb = 14;
  draft.qwen4.idle_sleep_s = 600;
  const changed = settingsDiff("qwen4", draft, server).sort();
  assert.deepEqual(changed, ["idle_sleep_s", "ram_limit_gb", "vram_limit_gb"]);
});
