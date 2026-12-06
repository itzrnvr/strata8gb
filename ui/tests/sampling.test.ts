import assert from "node:assert/strict";
import { test } from "node:test";
import { paramBody } from "../src/lib/api.ts";
import {
  applyEffort,
  defaultParamsFor,
  defaultSeed,
  defaultTemperature,
  fixedSampling,
  fixedSamplingLine,
  normalizeEffort,
  normalizeParams,
  samplingSummary,
  thinkingFor,
} from "../src/lib/sampling.ts";
import type { Effort } from "../src/lib/types.ts";

const QWEN_THINKING = {
  top_p: 0.95,
  top_k: 20,
  min_p: 0,
  repeat_penalty: 1,
  presence_penalty: 0,
  frequency_penalty: 0,
};
const QWEN_PLAIN = {
  top_p: 0.8,
  top_k: 20,
  min_p: 0,
  repeat_penalty: 1,
  presence_penalty: 1.5,
  frequency_penalty: 0,
};
const INKLING = {
  top_p: 1,
  top_k: 1,
  min_p: 0,
  repeat_penalty: 1,
  presence_penalty: 0,
  frequency_penalty: 0,
};

/** The four levels the model card and its template name, and nothing else. */
test("the effort list is the model's own four levels", () => {
  const levels: Effort[] = ["none", "low", "high", "xhigh"];
  assert.deepEqual(levels, ["none", "low", "high", "xhigh"]);
  assert.equal(normalizeEffort("none"), "none");
  assert.equal(normalizeEffort("low"), "low");
  assert.equal(normalizeEffort("high"), "high");
  assert.equal(normalizeEffort("xhigh"), "xhigh");
  // Studio's two old words are not levels of this model: the nearest level it has.
  assert.equal(normalizeEffort("minimal"), "low");
  assert.equal(normalizeEffort("medium"), "high");
  assert.equal(normalizeEffort("nonsense"), "high");
  assert.equal(normalizeEffort(undefined), "high");
});

test("the fixed values are the model card's, mode by mode", () => {
  assert.deepEqual(fixedSampling("qwen4", true), QWEN_THINKING);
  assert.deepEqual(fixedSampling("qwen4", false), QWEN_PLAIN);
  assert.deepEqual(fixedSampling("inkling", true), INKLING);
  assert.deepEqual(fixedSampling("inkling", false), INKLING);
});

test("temperature and seed default by family and mode", () => {
  assert.equal(defaultTemperature("qwen4", true), 1);
  assert.equal(defaultTemperature("qwen4", false), 0.7);
  assert.equal(defaultTemperature("inkling", true), 0);
  assert.equal(defaultTemperature("inkling", false), 0);
  assert.equal(defaultSeed("qwen4"), -1);
  assert.equal(defaultSeed("inkling"), 42);
  assert.deepEqual(defaultParamsFor("qwen4"), {
    temperature: 1,
    max_tokens: 512,
    seed: -1,
    reasoning_effort: "high",
    mtp: "default",
  });
  assert.deepEqual(defaultParamsFor("inkling"), {
    temperature: 0,
    max_tokens: 512,
    seed: 42,
    reasoning_effort: "none",
    mtp: "default",
  });
});

test("a saved preset object loads as the new defaults", () => {
  const saved = {
    temperature: 0,
    top_p: 1,
    top_k: 1,
    min_p: 0,
    repeat_penalty: 1,
    presence_penalty: 0,
    frequency_penalty: 0,
    max_tokens: 2048,
    seed: 42,
    reasoning_effort: "high",
    enable_thinking: true,
    mtp: "on",
    preset: "focused",
  };
  const p = normalizeParams(saved, "qwen4");
  assert.equal(p.temperature, 1);
  assert.equal(p.seed, -1);
  assert.equal(p.reasoning_effort, "high");
  // The request choices the reader made are not the preset's, so they stay.
  assert.equal(p.max_tokens, 2048);
  assert.equal(p.mtp, "on");
  // With thinking off the same migration gives the model card's 0.7.
  assert.equal(normalizeParams({ ...saved, reasoning_effort: "none" }, "qwen4").temperature, 0.7);
});

test("a hand-tuned save keeps its own temperature", () => {
  assert.equal(normalizeParams({ preset: "custom", temperature: 1.35 }, "qwen4").temperature, 1.35);
  // A save from before the presets never held one: its temperature is the reader's.
  assert.equal(normalizeParams({ temperature: 0.4 }, "qwen4").temperature, 0.4);
  assert.equal(normalizeParams({ temperature: 9 }, "qwen4").temperature, 2);
  assert.equal(normalizeParams({ temperature: -1 }, "qwen4").temperature, 0);
  assert.equal(normalizeParams(null, "qwen4").temperature, 1);
});

test("inkling has no reasoning: the effort is Off and thinking counts as off", () => {
  const p = normalizeParams({ reasoning_effort: "high", temperature: 1.2, seed: 7 }, "inkling");
  assert.equal(p.reasoning_effort, "none");
  assert.equal(thinkingFor("inkling", p.reasoning_effort), false);
  assert.equal(p.seed, 7);
  assert.equal(normalizeParams({}, "inkling").temperature, 0);
  assert.equal(thinkingFor("qwen4", "high"), true);
  assert.equal(thinkingFor("qwen4", "none"), false);
});

test("crossing between Off and an on-level brings that mode's temperature back", () => {
  const on = { ...defaultParamsFor("qwen4"), temperature: 0.9 };
  const lower = applyEffort(on, "low", "qwen4");
  assert.equal(lower.reasoning_effort, "low");
  assert.equal(lower.temperature, 0.9); // Low for High is the same mode: keep the temperature
  const off = applyEffort(on, "none", "qwen4");
  assert.equal(off.reasoning_effort, "none");
  assert.equal(off.temperature, 0.7);
  const backOn = applyEffort(off, "xhigh", "qwen4");
  assert.equal(backOn.reasoning_effort, "xhigh");
  assert.equal(backOn.temperature, 1);
  // Inkling answers to no effort: it stays Off and keeps its temperature.
  const ink = applyEffort(defaultParamsFor("inkling"), "high", "inkling");
  assert.equal(ink.reasoning_effort, "none");
  assert.equal(ink.temperature, 0);
});

test("the request body carries the mode's fixed values", () => {
  const thinking = paramBody({ ...defaultParamsFor("qwen4"), temperature: 1.1 }, "qwen4");
  assert.equal(thinking.temperature, 1.1);
  assert.equal(thinking.top_p, 0.95);
  assert.equal(thinking.top_k, 20);
  assert.equal(thinking.min_p, 0);
  assert.equal(thinking.repeat_penalty, 1);
  assert.equal(thinking.presence_penalty, 0);
  assert.equal(thinking.frequency_penalty, 0);
  assert.equal(thinking.reasoning_effort, "high");
  assert.equal(thinking.enable_thinking, true);
  assert.equal(thinking.max_tokens, 512);
  assert.equal(typeof thinking.seed, "number");
  assert.ok((thinking.seed as number) >= 0, "a random seed is picked, never -1");
  assert.equal("mtp" in thinking, false);

  const off = paramBody({ ...defaultParamsFor("qwen4"), reasoning_effort: "none", mtp: "on" }, "qwen4");
  assert.equal(off.top_p, 0.8);
  assert.equal(off.top_k, 20);
  assert.equal(off.presence_penalty, 1.5);
  assert.equal(off.reasoning_effort, "none");
  assert.equal(off.enable_thinking, false);
  assert.equal(off.mtp, true);
});

test("the inkling body sends fixed values and no thinking", () => {
  const body = paramBody({ ...defaultParamsFor("inkling"), temperature: 0, mtp: "off" }, "inkling");
  assert.equal(body.temperature, 0);
  assert.equal(body.top_p, 1);
  assert.equal(body.top_k, 1);
  assert.equal(body.min_p, 0);
  assert.equal(body.repeat_penalty, 1);
  assert.equal(body.presence_penalty, 0);
  assert.equal(body.frequency_penalty, 0);
  assert.equal(body.reasoning_effort, "none");
  assert.equal(body.enable_thinking, false);
  assert.equal(body.mtp, false);
  assert.equal(paramBody({ ...defaultParamsFor("qwen4"), seed: 42 }, "qwen4").seed, 42);
});

test("the summary line names no preset", () => {
  const base = { ...defaultParamsFor("qwen4"), temperature: 1, max_tokens: 512, seed: 42 };
  assert.equal(samplingSummary(base), "High · temp 1.00 · 512 tok");
  assert.equal(samplingSummary({ ...base, reasoning_effort: "xhigh" }), "X-High · temp 1.00 · 512 tok");
  assert.equal(samplingSummary({ ...base, reasoning_effort: "none" }), "Off · temp 1.00 · 512 tok");
  // The Qwen default seed is a fresh one per request: the line says so.
  assert.equal(samplingSummary({ ...base, seed: -1 }), "High · temp 1.00 · 512 tok · seed random");
  for (const effort of ["none", "low", "high", "xhigh"] as const) {
    const line = samplingSummary({ ...base, reasoning_effort: effort });
    assert.doesNotMatch(line, /Focused|Balanced|Creative|Custom|preset/i);
  }
});

test("the read-only line prints the table for the mode", () => {
  assert.equal(
    fixedSamplingLine("qwen4", true),
    "Qwen's recommended sampling for thinking: top-p 0.95, top-k 20, no penalties.",
  );
  assert.equal(
    fixedSamplingLine("qwen4", false),
    "Qwen's recommended sampling without thinking: top-p 0.80, top-k 20, presence penalty 1.5.",
  );
  assert.equal(
    fixedSamplingLine("inkling", false),
    "Fixed sampling for Inkling (it does not reason): top-p 1.00, top-k 1, no penalties.",
  );
});
