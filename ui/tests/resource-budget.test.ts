import assert from "node:assert/strict";
import { test } from "node:test";
import { normalizeProxyConfig, qwen4From } from "../src/lib/models.ts";
import {
  estimateQwen4Resources,
  formatIdleDuration,
  matchingResourceProfile,
  RESOURCE_PROFILES,
} from "../src/lib/resourceBudget.ts";

function sampleQwen4(overrides: Record<string, unknown> = {}) {
  const cfg = normalizeProxyConfig({
    engine: "qwen4",
    qwen4: overrides,
  });
  return qwen4From(cfg);
}

test("Game Dev Safe profile fits 1M nvfp4c inside 4 GB VRAM and 14 GB RAM", () => {
  const gamedev = RESOURCE_PROFILES.find((p) => p.id === "gamedev")!;
  const q = sampleQwen4({ max_context: 1048576, ...gamedev.patch });
  assert.equal(matchingResourceProfile(q), "gamedev");

  const est = estimateQwen4Resources(q, { totalVramGb: 8, totalRamGb: 32 });
  assert.equal(est.pkInHost, true);
  assert.equal(est.freeVramGb, 4);
  assert.equal(est.freeRamGb, 18);
  assert.equal(est.vramWarning, null);
  assert.equal(est.ramWarning, null);
  assert.ok(est.lockedExpertsFullGb >= 5, `expected >= 5 GB locked experts, got ${est.lockedExpertsFullGb}`);
  assert.ok(est.approxVramSlots >= 250, `expected >= 250 VRAM slots, got ${est.approxVramSlots}`);
});

test("1M q8_0 inside 10 GB RAM warns and suggests switching to nvfp4c", () => {
  const q = sampleQwen4({
    max_context: 1048576,
    kv: "q8_0",
    vram_limit_gb: 4,
    ram_limit_gb: 10,
  });
  const est = estimateQwen4Resources(q, { totalVramGb: 8, totalRamGb: 32 });
  assert.ok(est.ramWarning !== null);
  assert.equal(est.suggestNvfp4c, true);
});

test("profile matching distinguishes balanced, max, and custom", () => {
  const balanced = RESOURCE_PROFILES.find((p) => p.id === "balanced")!;
  const max = RESOURCE_PROFILES.find((p) => p.id === "max")!;
  assert.equal(matchingResourceProfile(sampleQwen4(balanced.patch)), "balanced");
  assert.equal(matchingResourceProfile(sampleQwen4(max.patch)), "max");
  assert.equal(matchingResourceProfile(sampleQwen4({ vram_limit_gb: 4.5, ram_limit_gb: 15 })), "custom");
});

test("formatIdleDuration formats off, minutes, and seconds cleanly", () => {
  assert.equal(formatIdleDuration(0), "Off");
  assert.equal(formatIdleDuration(60), "1 min");
  assert.equal(formatIdleDuration(300), "5 min");
  assert.equal(formatIdleDuration(45), "45 s");
});
