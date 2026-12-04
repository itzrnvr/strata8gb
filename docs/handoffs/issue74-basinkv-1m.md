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
- C2 the transform pair is symmetric: store does `H*D`, promote does `D*H` (= exact inverse since
  `D^2 = H^2 = I`), K and V alike — no kernel asymmetry found.
- C2 **the failed bit-check was a mirror/tie artefact, not a kernel code error.** PTX of the manager's build
  (`basin_promote_wht4_kernel`, cached PTX) shows `div.rn.f32 %f6,%f5,0f42FE0000` (ka/127),
  `rcp.rn.f32 %f329,%f6`, then `mul.f32` + `add.rz.f32 y,copysign(0.5,y)` + `cvt.rzi.f32.f32` — i.e.
  `roundf` is **half away from zero, not cvt.rn**, so the mirror's f32 division and `f32::round()` were
  already the card's operations. The residual is a last-ulp difference in the transform's own result at
  exact half-steps: dequantised host values are integer multiples of one scale, so `127*n/m` lands on `.5`
  for ~0.3% of codes (simulated), and a one-ulp input difference resolves those to the other neighbour.
- C2 fix — the check runs **both directions** (store forward from K/V, promote inverse from the host bytes)
  and classifies each code: exact, tie-resolved (adjacent code AND y within 2 ulp of a half-step), or fatal.
  Counts print; any non-tie disagreement fails.
- C2 hardening — basin quantisers use `__fdiv_rn`/`__frcp_rn` like `q8_0_put_warp_rn` (issue #63), so an
  NVRTC `--prec-div` change cannot desync kernel and mirror. Bit-identical to the old code.
- F1 self-test: the two transform checks, score mirror at alpha 0.25/0.0 for both modes, co-fetch 3 cases,
  NVMe round-trip in `%TEMP%`. Only the bytes each kernel writes are compared.

## Measured vs inferred
- Measured: the failure (184/131072 codes, all ±1, first `K g0 t9 lane27 c1 192 != 193`); a 0.33% tie
  frequency in a local f32 simulation; the PTX above, read from the build's PTX cache.
- Verified in code: transform order store 9718/9733 vs promote 10008/10039; 72/136 B layouts; 8-lane 32-dim
  scale groups; every anchor count == 1.
- Not measured here: nothing was built or run (worker rule); the new checks' own output is the next round.

## Untested risks
- The store-direction check is new and may itself report tie-resolved codes; a non-zero `mismatches` count
  there would mean the mirror's transform is not ulp-exact and the band must be revisited, not widened.
- The first cargo check caught 8 undefined names in the mirror (the four host WHT-INT4 slices, dropped by
  the C2 rewrite); defined at 23230 from hkc_h/hks_h/hvc_h/hvs_h. Growth stalls the main stream once per
  doubling (<= 13/visit at 1M), never at steady state.

## Next step
Manager round: `cargo check`, then Tier 0 `--self-test-cuda` (new lines: `store WHT-INT4 bit-check`,
`promote inverse-WHT bit-check ... exact / tie-resolved / mismatches`), then A1 flatness 128K/256K with
`--use-basin` plus an alpha ablation. If the store line shows mismatches, send the count and first line.
