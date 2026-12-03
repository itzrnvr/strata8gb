# Issue 74 — BasinKV 1M groundwork (worker basin1m-worker)

Bounded items only: D1, C1, C2, F1. The escalated core (B: async DF2-driven prefetch) and the A1
flatness measurement are NOT in this branch.

## Decisions
- D1 lazy host slabs — `BasinHostSlab` (code region 13000) pins nothing at load; the first BasinKV store
  allocates 4 blocks (256 toks) and each later step grows `max(need, 2*cap)` up to `host_cap_toks`, so
  short contexts never pin the 12 GiB budget. Chosen geometric-over-full because a full-budget first
  allocation would still pin ~8.1 GiB at 1M before the first token; the cost is a host copy per doubling.
- D1 growth is guarded by `GlobalMemoryStatusEx` free physical minus a 2 GiB reserve; a shortfall caps the
  slab (warned once) instead of failing the run. `cu.sync()` before the re-allocate because a promote queued
  on `st_swap` can still be reading the old buffer.
- D1 store and index are bounded by the covered capacity (`host_cap_now`, `h_kc.cap_toks/blk`), which also
  removes the old read-past-the-end when `host_cap_toks < max_context`; spill skips slots never stored.
- C1 `--basin-alpha <F>` (default 0.25) reaches both index modes: SphereIndex radius weight (was the
  hard-coded 0.15) and Quest's ported shrink `(1-alpha)/2`. One knob, each branch keeps its own formula.
- C1 this engine's Inkling attention applies no rotary transform (`clip_head_dev` in `ink_qkv_win`, plus a
  relative bias), so the whole 128-dim WHT vector is non-rotary and alpha weights both stored radii; a
  partial-RoPE model would weight only the non-rotary half. Noted in the kernel comment.
- C2 K and V both store `H*D` (rademacher then wht128) and promote `D*H` — the exact inverse since
  `D^2 = H^2 = I`. Verified symmetric; no kernel change, only the comment and the bit-check.
- F1 self-test additions: promote inverse-WHT bit-check (codes exact, f16 scale 3e-3), score mirror at
  alpha 0.25 and 0.0 for both index modes, co-fetch 3 cases (budget, mid, last-block boundary), NVMe
  round-trip in `%TEMP%`. Only bytes each kernel writes are compared (no zeroed-buffer assumptions).

## Measured vs inferred
- Verified against the code: transform order store 9718/9733 vs promote 10008/10039; 72/136 B slab layout
  and 8-lane/32-dim scale groups; `host_cap_toks` math (136 B/token/KV head); all anchor counts == 1.
- Inferred, not measured: nothing was built or run here (worker rule). Recall, tok/s, RSS and the
  self-test result are the manager's round.

## Untested risks
- Rust has not been compiled: ~300 new lines (self-test mirrors) are hand-written; `cargo check` will find
  any type slip. Highest-risk spots: the tuple-slice loop in the bit-check and `d_idx.bytes` access.
- Growth stalls the main stream with `cu.sync()` — once per doubling (<= 13/visit at 1M), never at steady
  state; a 512-token decode should show at most one early growth line per visit.
- Transient host peak at the last doubling (~+1.6 GiB per visit at 1M); RSS should stay under 31 GB.
- Sphere default alpha 0.15 -> 0.25 may move recall either way: ablate `--basin-alpha 0.15` / `0.0`.
- If a promote code lands exactly on a .5 rounding boundary the bit-check names the first mismatch; that
  would be a real asymmetry, not tolerance.

## Next step
Manager round: `cargo check`, then Tier 0 `--self-test-cuda` on this branch (the four new lines print
`BasinKV host slabs grown ...`, `promote inverse-WHT bit-check`, `score (...) max_rel_err`, `successor
co-fetch`, `NVMe round-trip`), then A1 flatness 128K/256K with `--use-basin` plus an alpha ablation.
The async DF2 lookahead prefetch (B) stays with agent-prem on the escalated core.
