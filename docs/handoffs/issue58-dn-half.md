# Issue #58 — deterministic MoE down buffer in two channel halves (worker: dnbuf)
## Decisions
- Channel halves, not pick halves — a pick split would re-read an expert's down tiles in a second launch (the #37
  chunk streak), up to 2x weight bytes; a channel half reads only its own 128-row tiles, so weight bytes are unchanged.
- `cb` (first channel tile) and `cw` (row width) on `fx_body` + `moe_fused_dn_tc_kernel`, `c0`/`cw` on
  `moe_sum_rows_kernel`; `cb` only moves which weight rows a block reads (`bxg = bx + cb`) and where its 128 channels
  land — the channel -> thread map, the K order in `acc` and the sum's `__fadd_rn`/`__fmul_rn` k walk are untouched.
- Order of the halves: half 0's down launches (resident segment, then each miss window), sum 0 over `[0, dn_w)`, then
  half 1's down launches for the resident segment and every window again — gu is NOT repeated — and sum 1 over
  `[dn_w, n_embd)`; the buffer is reused only after sum 0 has drained it.
- Miss-window bank release (`pf_ev_cmp`, issue 21's handshake) moves into the second sweep when `nhalf == 2` (the bank
  is still read there); `nhalf == 1` records it once, in the first loop. Nothing else in staging changed.
- `dn_w` is a scratch field: n_embd/2 when `pf_all_fused` (the existing per-model predicate), else n_embd — a fallback
  layer keeps the full width (`moe_grouped_mmvq` writes whole n_embd rows) and takes `nhalf = 1`, master's single pass.
- Buffer = `max(max_rows*n_used*dn_w*4, 8*n_used*n_embd*4)`; the floor is decode's 8 whole rows, any batch size.
- ITERATION 2, the crash: every sum site now passes all nine parameters (the 3b call was left behind) and both kernels
  reject an impossible window/bounds instead of indexing with it — an argument list is invisible to cargo and to the
  kernel's signature, so a mismatch must surface as a wrong answer the tests compare, never as an illegal address.
- New test 3c: the FUSED down pass on a real expert blob from the model, buffer at exactly picks*n_embd/2, one buffer
  reused between the halves, halves vs one full-width pass (the `nhalf == 1` path) at tolerance 0.
## Measured vs inferred
- Falsifier (iteration 1, manager, PC, combined with #59): `--self-test-cuda` died at the first sync after section 3 with
  error 700. Cause: the 3b sum launch passed 7 arguments to a 9-parameter kernel, so `c0`/`cw` came from past the
  parameter array and `t = idx/cw`, `dn[inv*cw + i]` ran out of range. Test-only, so the 2K/16K runs after it were fine.
- Measured, `cargo check` (rustc 1.100.1, aarch64 Mac, --offline): diagnostics byte-identical to base 6b55cf7's
  (17 pre-existing x86_64-only AVX2 E0425 + 1 pre-existing `unused_mut`), none of them in a changed region.
- Measured, arithmetic: 2304/2 * 8 * 4 = 36,864 B a row -> **72.0 MiB at --prefill-batch 2048, 18.0 MiB at 512**
  (master 144 / 36); at the planner's 3.42 MiB stride that is ~21 slots at 2048 (898 -> ~919).
- Measured by script: all 8 sites that launch these kernels now match them (3 sum x 9, 5 dn x 11). Every index checked
  against dn_w: the fused store is pick*dn_w + column within the half; whole-row writers only when dnw == n_embd.
## Untested risks
- NVRTC compiles the CUDA at runtime, so `cargo` still proves nothing about it: tier 0 is the only check that reads it.
- The down halves' channel map is tested on real weights (3c), for one type and 5 picks; 2K parity checks the visit
  wiring (grid.z over 256 experts, gz chunks, windows).
- Bit-exactness against master is expected, not proven: two 512-token greedy decodes on the 2K fixture show it.
- Slots: the planner reads free VRAM after this allocation, so 919 needs the measured planner line, not this claim.
- Timing: the delayed bank release could cost DMA overlap in the copy path (pool mode is unaffected).
## Next step
Tier-0 first (it is the point of this iteration), then Tier-1: read `MoE planner: ... -> N slots`, prefill ms and the
prose gate against master; if the text moves, diff the visit-0 hidden state before blaming the sum.
