# Issue 74 — BasinKV 1M groundwork (worker basin1m-worker)

Bounded items only: D1, C1, C2, F1. The escalated core (B: async DF2-driven prefetch) and the A1 flatness
measurement are NOT in this branch.

## Decisions
- D1 lazy host slabs — `BasinHostSlab` pins nothing at load; the first BasinKV store allocates 4 blocks
  (256 toks) and each later step grows `max(need, 2*cap)` up to `host_cap_toks`, so a short context never
  pins the 12 GiB budget. Growth is guarded by free physical RAM minus a 2 GiB reserve, and `cu.sync()`
  precedes the re-allocate (a promote queued on `st_swap` can read the old buffer). Store and index are
  bounded by the covered capacity, which also removes the old read past `h_kc` when the budget is short.
- C1 `--basin-alpha <F>` (default 0.25) reaches both modes: sphere radius weight (was 0.15) and quest's
  `(1-alpha)/2` shrink. Inkling here has no rotary transform, so alpha weights both stored radii.
- C2 transform pair is symmetric: store does `H*D`, promote does `D*H` (= exact inverse, `D^2 = H^2 = I`),
  K and V alike — no asymmetry in the kernels.
- C2 **the residual bit-check failures were a kernel reproducibility defect, localised by the manager's
  numbers** (`y 63.500019073`, exactly 5 ulp over `.5`): promote's dequant `code * kd` feeds the FIRST
  butterfly add of the inverse WHT, and ptxas contracts that pair into an FFMA — the PTX carries plain
  `mul.f32`/`add.f32`, so the fusion happens below PTX and is invisible there. The store direction is
  immune because its transform inputs are raw loads, which is exactly why its mirror was already exact.
- C2 fix — `__fmul_rn` on the four dequant products (K and V): `_rn` intrinsics are never merged into an
  FMA, so the inverse WHT is bit-reproducible and the mirror's single rounded multiply is the card's op.
- C2 quantiser, PTX-verified and unchanged: `d = __fdiv_rn(ka,127)`, `inv = __frcp_rn(d)`, and `roundf` =
  `trunc(add.rz(y, copysign(0.5,y)))` — half away from zero, NOT cvt.rn; the mirror's f32 `/` and
  `f32::round()` are those same operations.
- C2 check — both directions, every code classified exact / tie-resolved (<= 1 ulp of y) / fatal, counts
  printed. With the fusion gone the expected tie count is ZERO; any non-zero count means another op has
  started contracting, and any fatal mismatch fails the round with `y`, `ka`, `inv` and the ulp distance.
- F1 self-test: the two transform checks, score mirror at alpha 0.25/0.0 for both modes, co-fetch 4 cases,
  NVMe round-trip in `%TEMP%`. Only the bytes each kernel writes are compared.
- F1 co-fetch test feeds synthetic scores, one `max_blks` slice PER KV HEAD (`select_topk` indexes
  `d_scores + g*max_blks`, 9923), and pins four branches: budget headroom -> `[0,3,4,5]`, budget spent ->
  `[0,3]`, last block -> `[0,7]`, successor already selected -> `[0,4,5,3]` (transcribed from the kernel).

## Measured vs inferred
- Measured: store mirror 131072/131072 exact; promote before the fix 130888 exact + 182 tie + 2 fatal at
  5 ulp; a local f32 simulation of the first-stage FFMA moves y by 0 ulp for 84% of values and 1–10 ulp in
  the tail; the PTX instruction sequence quoted above.
- Verified in code: transform order store 9718/9733 vs promote 10027/10039; 72/136 B layouts; 8-lane
  32-dim scale groups; every anchor count == 1.
- Not measured here: nothing was built or run (worker rule); the new numbers are the next round.

## Untested risks
- Test-side defects the rounds caught (kernel was right both times): 8 undefined names in the mirror (the
  four host WHT-INT4 slices, dropped by the C2 rewrite, restored at 23230), and an 8-float score buffer
  where `select_topk` reads one slice per head (a head read past its end; now replicated per head).
- If any tie-resolved code still appears, another multiply-add has started contracting; the printed count
  and max ulp say so even when the round is green.
- Growth stalls the main stream once per doubling (<= 13/visit at 1M), never at steady state.

## Next step
Manager round: `cargo check`, then Tier 0 `--self-test-cuda` — expect `store WHT-INT4 bit-check: 131072
codes, 131072 exact, 0 tie-resolved, 0 mismatches` and the same exact counts for promote fmt 2 and fmt 4.
Then A1 flatness 128K/256K with `--use-basin` plus an alpha ablation.
