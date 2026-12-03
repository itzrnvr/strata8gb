# Issue 74 — BasinKV 1M groundwork (worker basin1m-worker)

## Decisions
- (stub) Bounded scope: D1 lazy host slabs, C1 alpha=0.25 radius weight, C2 WHT-INT4 verify, F1 basin self-test. Escalated B (async DF2 prefetch) untouched.

## Measured vs inferred
- (stub) Nothing measured; worker runs no hardware. Anchors to be verified against src/main.rs.

## Untested risks
- (stub) To be filled after edits.

## Next step
- (stub) Manager test round: `cargo check`, Tier 0 `--self-test-cuda` (basin self-test), A1 flatness 128K/256K decode.
