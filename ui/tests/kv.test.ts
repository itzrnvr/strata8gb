import assert from "node:assert/strict";
import { test } from "node:test";
import { kvTooLargeForLongContext } from "../src/lib/models.ts";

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
