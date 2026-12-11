import assert from "node:assert/strict";
import { test } from "node:test";
import { buildMemoryRows } from "../src/lib/memoryRows.ts";

const GIB = 1024 ** 3;
const keys = (rows: { key: string }[]) => rows.map((r) => r.key);

test("missing fields build no rows (older engine safety)", () => {
  const out = buildMemoryRows({});
  assert.deepEqual(out.vramRows, []);
  assert.deepEqual(out.ramRows, []);
  assert.equal(out.ramHeadlineBytes, null);
  assert.equal(out.kvLocation, null);
});

test("zero fields build no rows, except a present N-gram cache 0", () => {
  const out = buildMemoryRows({
    denseVramBytes: 0,
    kvVramBytes: 0,
    lockedExpertBytes: 0,
    pleCacheBytes: 0,
    processWsBytes: null,
    processPrivateBytes: null,
  });
  assert.deepEqual(out.vramRows, []);
  assert.deepEqual(keys(out.ramRows), ["ple"]);
  assert.equal(out.ramRows[0].bytes, 0);
  assert.equal(out.ramRows[0].label, "N-gram cache");
  assert.equal(out.kvLocation, null);
});

test("VRAM rows itemize the engine buffers and remainder against the driver total", () => {
  const out = buildMemoryRows({
    denseVramBytes: 3 * GIB,
    expertCacheVramBytes: 4 * GIB,
    kvVramBytes: 1 * GIB,
    kvVramCells: 65536,
    indexerVramBytes: 0.5 * GIB,
    workspaceVramBytes: 1.5 * GIB,
    gpuUsedBytes: 12 * GIB,
  });
  assert.deepEqual(keys(out.vramRows), ["dense", "experts", "kv", "indexer", "workspace", "other"]);
  assert.equal(out.vramRows[2].note, "65,536 cells");
  assert.equal(out.vramRows.at(-1)?.label, "Other and reserved");
  assert.equal(out.vramRows.at(-1)?.bytes, 2 * GIB);
});

test("VRAM remainder clamps at zero and needs a driver total to exist", () => {
  const over = buildMemoryRows({ denseVramBytes: 9 * GIB, gpuUsedBytes: 8 * GIB });
  assert.deepEqual(keys(over.vramRows), ["dense"]);
  const noDriver = buildMemoryRows({ denseVramBytes: 1 * GIB });
  assert.deepEqual(keys(noDriver.vramRows), ["dense"]);
});

test("RAM rows: pinned sum drives the private remainder; prefault and N-gram stay out of it", () => {
  const out = buildMemoryRows({
    lockedExpertBytes: 10 * GIB,
    hostKvNowBytes: 1 * GIB,
    hostKvCapacityBytes: 6.5 * GIB,
    pfStageBytes: 0.5 * GIB,
    prefaultBytes: 20 * GIB,
    pleCacheBytes: 0,
    processWsBytes: 30 * GIB,
    processPrivateBytes: 14 * GIB,
  });
  assert.deepEqual(keys(out.ramRows), ["locked", "hostkv", "staging", "prefault", "ple", "other-private"]);
  assert.equal(out.ramRows[0].note, "pinned");
  assert.equal(out.ramRows[1].note, "(6.50 GiB max)");
  assert.equal(out.ramRows[3].note, "evictable");
  assert.equal(out.ramRows.at(-1)?.bytes, 14 * GIB - 11.5 * GIB);
  assert.equal(out.ramHeadlineBytes, 30 * GIB);
});

test("RAM remainder clamps at zero when pinned bytes exceed private commit", () => {
  const out = buildMemoryRows({
    lockedExpertBytes: 20 * GIB,
    processPrivateBytes: 5 * GIB,
  });
  assert.deepEqual(keys(out.ramRows), ["locked"]);
  assert.equal(out.ramHeadlineBytes, 5 * GIB); // private is the headline fallback
});

test("KV location line joins the VRAM and host parts that are present", () => {
  const both = buildMemoryRows({
    kvVramBytes: 1 * GIB,
    kvVramCells: 65536,
    hostKvNowBytes: 0.5 * GIB,
    hostKvCapacityBytes: 6.5 * GIB,
  });
  assert.equal(both.kvLocation, "1.00 GiB in VRAM (65,536 cells) + 0.50 GiB pinned in host RAM now (6.50 GiB max)");

  const hostOnly = buildMemoryRows({ hostKvNowBytes: 1 * GIB });
  assert.equal(hostOnly.kvLocation, "1.00 GiB pinned in host RAM now");

  const vramOnly = buildMemoryRows({ kvVramBytes: 2 * GIB });
  assert.equal(vramOnly.kvLocation, "2.00 GiB in VRAM");
});

test("processVramBytes clamps inflated workspace and separates other apps", () => {
  const out = buildMemoryRows({
    denseVramBytes: 2.5 * GIB,
    expertCacheVramBytes: 0.7 * GIB,
    kvVramBytes: 0.03 * GIB,
    indexerVramBytes: 0.02 * GIB,
    workspaceVramBytes: 2.0 * GIB,
    processVramBytes: 3.75 * GIB,
    gpuUsedBytes: 5.0 * GIB,
  });
  assert.equal(out.engineVramBytes, 3.75 * GIB);
  const ws = out.vramRows.find((r) => r.key === "workspace");
  assert.ok(ws);
  assert.ok(Math.abs(ws.bytes - 0.5 * GIB) < 1024);
  const other = out.vramRows.find((r) => r.key === "other");
  assert.ok(other);
  assert.equal(other.label, "Other apps & display");
  assert.ok(Math.abs(other.bytes - 1.25 * GIB) < 1024);
});

test("pinnedRamBytes sums only pinned/budgeted engine RAM", () => {
  const out = buildMemoryRows({
    lockedExpertBytes: 7.5 * GIB,
    hostKvNowBytes: 0.5 * GIB,
    pkHostBytes: 0.05 * GIB,
    pfStageBytes: 0.95 * GIB,
    prefaultBytes: 10 * GIB,
    processWsBytes: 20 * GIB,
  });
  assert.ok(Math.abs(out.pinnedRamBytes - 9.0 * GIB) < 1024);
});
