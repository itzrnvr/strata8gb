# Issue 74 — BasinKV 1M groundwork (worker basin1m-worker)

Bounded items only: D1, C1, C2, F1. The escalated core (B: async DF2-driven prefetch) and the A1 flatness
measurement are NOT in this branch.

## Decisions
- D1 lazy host slabs — `BasinHostSlab` pins nothing at load; the first BasinKV store allocates 4 blocks
  (256 toks) and each later step grows `max(need, 2*cap)` up to `host_cap_toks`, so a short context never
  pins the 12 GiB budget. Geometric rather than a full first allocation, which would still pin ~8.1 GiB at
  1M before the first token; the cost is one host copy per doubling.
- D1 growth is guarded by `GlobalMemoryStatusEx` free physical minus a 2 GiB reserve; a shortfall caps the
  slab (warned once) instead of failing the run. `cu.sync()` precedes the re-allocate because a promote
  queued on `st_swap` can still read the old buffer.
- D1 store and index are bounded by the covered capacity (`host_cap_now`, `h_kc.cap_toks/blk`), which also
  removes the old read-past-the-end when `host_cap_toks < max_context`; spill skips slots never stored.
- C1 `--basin-alpha <F>` (default 0.25) reaches both modes: SphereIndex radius weight (was hard-coded 0.15)
  and Quest's ported shrink `(1-alpha)/2`. One knob; each branch keeps its own formula.
- C1 this engine's Inkling attention has no rotary transform (`clip_head_dev` in `ink_qkv_win` + rel bias),
  so all 128 dims are non-rotary and alpha weights both stored radii; a partial-RoPE model would weight
  only the non-rotary half. Said in the kernel comment.
- C2 K and V both store `H*D` and promote `D*H` — the exact inverse since `D^2 = H^2 = I`. Symmetric;
  no kernel change, only comments and the bit-check.
- F1 self-test: promote inverse-WHT bit-check (codes exact, f16 scale 3e-3), score mirror at alpha 0.25
  and 0.0 for both modes, co-fetch 3 cases (budget, mid, last-block), NVMe round-trip in `%TEMP%`. Only the
  bytes each kernel writes are compared.

## Measured vs inferred
- Verified in code: transform order store 9718/9733 vs promote 10008/10039; 72/136 B layouts; 8-lane
  32-dim scale groups; `host_cap_toks` math; every anchor count == 1.
- Inferred, unmeasured: nothing was built or run here (worker rule). Recall, tok/s, RSS and the self-test
  result are the manager's round.

## Untested risks
- Rust not compiled: ~300 hand-written lines (self-test mirrors); `cargo check` finds any type slip.
- Growth stalls the main stream with `cu.sync()` once per doubling (<= 13/visit at 1M), never at steady
  state; a 512-token decode shows at most one early growth line per visit.
- Transient host peak at the last doubling (~+1.6 GiB per visit at 1M); RSS should stay under 31 GB.
- Sphere default alpha 0.15 -> 0.25 may move recall either way: ablate `--basin-alpha 0.15` / `0.0`.
- A promote code exactly on a .5 boundary would fail the bit-check and print the first mismatch; that would
  be a real asymmetry, not tolerance.

## Next step
Manager round: `cargo check`, then Tier 0 `--self-test-cuda` (prints `BasinKV host slabs grown ...`,
`promote inverse-WHT bit-check`, `score (...) max_rel_err`, `successor co-fetch`, `NVMe round-trip`), then
A1 flatness 128K/256K with `--use-basin` plus an alpha ablation. B stays with agent-prem.
