# Issue #25 — drafter acceptance on GENERATIVE output (handoff, worker: drafter2)

## Decisions
- Gap (1) "ring bf16 where the reference keeps fp32" is FALSIFIED, nothing changed: the measured reference
  defaults to BF16 (`core/dflash2.cpp:251`, alloc `:381`, `include/strata/core/dflash2.hpp:194`) and its 70.4%
  runs were bf16 (V3_SPEED_LOG §10 p1_full), so fp32 buys ~0 for +42 MB.
- Gap (2) is real but speed-only: our attention grid is (n_head, rows), so a ring element is read 32x; the
  reference shares a key tile across a K/V head's 32 queries (`dflash2.cu:186-190`, `:236-262`), which reorders
  the online softmax and would move the greedy text — next round.
- Fixed instead, the discrepancy the acceptance number exposes: the VERIFY DEPTH. `df2_width_` is only what the
  block is asked for (`inkling2.cpp:781-785`); the depth verified is `use.t` from a policy (`main.cpp:648`), a guess
  more joins only while its expected tokens pay for a row (`guesses.hpp:99-101`), priced from a measured length
  table (`:114-117`), and only `use.t - 1` are counted (`main.cpp:683`). We verified the whole width (7) every
  round, so "47-60% of 7" and "~70% of ~3" are one drafter over ~1.3x the rows per accepted token.
- Port: `SpecController` keeps the width ladder and gains `depth_for` (maximise tokens per round-ms,
  `1 + p0 + p0p1 + ...` — the `sure_` product — over `d + 1` rows), survival and ms measured from this run's own
  rounds, and a full-width refresh every 8th round (`guesses.hpp:12-15`); one line caps the window in the loop.
- Gated to the sampled path: a shorter round moves `step_idx`, hence `maybe_swap_hot`/`decay_uses` residency,
  and residency is a numerics path (PR 27 was bounced on the prose gate), so temp 0 is bit-identical.

## Measured vs inferred
- Verified by reading both trees: all citations; the ring falsification; the 32x read count; and that a window
  stopping early cannot change greedy's argmax chain (row i's argmax depends only on the prefix).
- Inferred, nothing built or run here, so no number is measured: **temp 0.7, 1.1K ctx, 350 tok: 28-31 tok/s,
  ESTIMATE** (from 22-24). Mechanism: rows per accepted token fall ~1.5x at depth 1-2 while a round's cost is
  ~linear in rows here. The estimator itself has never run.

## Untested risks
- Per-row cost strongly sublinear makes a shallow window lose: chat tok/s falls, `--profile` shows it; revert
  is deleting the one `depth_for` call.
- temp > 0 text differs from master by construction (fewer verify draws, more rounds, other swap cadence); the
  gate is coherence plus tok/s, and Tier 1's prose gate is greedy so inert.
- The cap feeds `observe` a capped window, so the width ladder settles at its floor 3 and the refresh measures 4
  rows; `surv_rate`'s 0.8 prior and the `% 8` refresh are the only tuned numbers - raise either if too tight.

## Next step
1. Drop the `!sub_greedy` guard for ~+25% on the 2K greedy row — after a token-based swap cadence
   (`maybe_swap_hot` keyed on `step_idx`), else the prose text moves and the gate rightly bounces it.
2. Then the ring-read tiling (`dflash2.cu:186-190`): bit-identical per query only if each query keeps its own
   key order; ~5-7 ms off a ~150 ms round, and it adds to whatever 1. buys.
