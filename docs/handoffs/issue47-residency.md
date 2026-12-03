# Issue #47 — decode residency, iteration 2 (worker: bellworker)

## Decisions
- **Switches added, printed once at load**: `STRATA8GB_S2=0` (decay denominator back to `n_used * n_layer` = 192),
  `STRATA8GB_S3=0` (issue 44's cadence and synchronous install), `STRATA8GB_S4=0` (rank-order seeding); default ON,
  read once through `OnceLock`, S1 (the counters) has none. `STRATA8GB_SWAP_MIB` (default 48) is the upload budget.
- **The regression is S3's two gates on `cuStreamQuery(st_swap)` — read, not guessed.** The install ("is the swap
  stream empty?") and the histogram read both keyed on that stream, and the prefill stager *also* drives it:
  `stager_wait` spin kernels and per-window `cu_stream_wait_event`s are queued there (main.rs:15847, 15823/15844).
  Anything keyed on its emptiness can stay shut for ever after a prefill. Symptoms: **no installs** (pending trades
  pile up, their slots stay unowned, their experts non-resident), **no counter reads** (`recent` never grows, no
  candidate reaches the floor), and a starved **prefill warming**, so decode began from the seed. One cause for both
  "swaps fell" and "misses rose".
- **Second, arithmetic and certain**: 24 MiB bound the plan at exactly 7 trades a call (24 / 3.77 MB) and 557 swaps
  over ~80 rounds is 7.0 — under issue 44's 947 (11.8/round), so even working installs were throttled. Default 48 MiB
  (12 a call, ~2.8 ms of host copy a round ≈ 0.45 ms a token).
- **Fix**: the cache owns its upload stream (`sw_stream`) and a batch event (`sw_done`) recorded after its last
  copy; the next call waits on that event — the reference's protocol (`Swap::kSent`, engine.cpp:3152-3190) — so
  nothing the stager parks can starve it. The histograms are read with a blocking 512-byte copy a layer on st_main.
- **S4 is not proven guilty**: the bias is added to the sigmoid before the top-k, so its direction is right, but its
  weight is unmeasured — the switch is there for the A/B (`S4=0` restores the index order).

## Measured vs inferred
- **Measured (manager, 2K/512, 937 slots both runs)**: issue-44-only 47.3 jobs, 38.6 unique, CPU wall 8.73 ms,
  bell_wait 6.22 ms, 51.0 tok/s; with #47 in, hit rate **72.02 %** (226.9 of 315.0 eligible, 88.1 misses), 61.5
  unique, wall 11.72 ms, bell_wait 8.76 ms, 40.7-46.5 tok/s, 557 swaps. Issue 46's kernels are bit-exact and faster
  alone, so the wall rose from more work, not slower work.
- **Inferred**: with the gates gone, prefill warming and every-round following both work; 12 trades a round is at
  least issue 44's rate, so the first checkpoint is misses back to ~47 and the wall near 8.7 ms, then the decay/lead
  rule should take it under 40. Not measured here (no hardware).

## Untested risks
- The reap now waits on our own event: bounded by one batch's PCIe (48 MiB ≈ 3 ms), usually already complete.
- `S3=0` keeps the old cadence and synchronous path, the clean A/B for this finding; `S2=0`, `S4=0` are independent.
- Prefill must stay ≤ 2,202 ms: its warming reads the counters again (48 blocking reads a chunk boundary);
  `swap_ms` under 1 ms/token with `SWAP_MIB=48` (lower it to 24 to trade rate for host time).

## Next step
A/B on one binary: all-on, then `S3=0`, then `S3=0 S4=0`, then `S3=0 S2=0`. The all-on run should already be back at
issue 44's misses; whichever switch recovers the rest names the stage that still has to be re-derived from follow().
