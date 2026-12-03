# Issue #58 — deterministic MoE down buffer in two channel halves (worker: dnbuf)
## Decisions
- Channel halves, not pick halves — a pick split re-reads an expert's down tiles in a second launch (the #37 chunk
  streak), up to 2x weight bytes; a channel half reads only its own 128-row tiles, so weight bytes are unchanged.
- `cb`/`cw` on `fx_body` + `moe_fused_dn_tc_kernel`, `c0`/`cw` on `moe_sum_rows_kernel`; `cb` only moves which weight
  rows a block reads (`bxg = bx + cb`) and where its 128 channels land — the channel -> thread map, the K order in
  `acc` and the sum's `__fadd_rn`/`__fmul_rn` k walk are untouched.
- Order of the halves: half 0's down launches (resident, then each miss window), sum 0 over `[0, dn_w)`, then half 1's
  down launches for resident and windows again (gu NOT repeated) and sum 1 over `[dn_w, n_embd)`; the buffer is reused
  only after sum 0 drained it. Grid.x is `dn_blk = dn_w/128` at every down launch, `cb` 0 then `dn_blk`.
- Miss-window bank release (`pf_ev_cmp`, issue 21's handshake) moves into the second sweep when `nhalf == 2` (the bank
  is still read there); `nhalf == 1` records it once, in the first loop. Nothing else in staging changed.
- `dn_w` is a scratch field: n_embd/2 when `pf_all_fused` (the per-model predicate), else n_embd — a fallback layer keeps
  the full width (`moe_grouped_mmvq` writes whole rows) and takes `nhalf = 1`. Buffer = max(picks*dn_w*4, decode floor).
- Iteration 2: every sum site passes all nine parameters and the kernels reject an impossible window/bounds, so a
  mis-specified launch is a wrong answer rather than an illegal address. Iteration 3: 3c's fixture was short, fixed;
  it now pre-fills both destinations with a sentinel and requires every element written, finite and in magnitude.
## Measured vs inferred
- Falsifier 1 (iteration 1, PC): error 700 at the first sync after section 3 — the 3b sum launch still had the pre-half
  7-argument list, so `c0`/`cw` came from past the parameter array (test-only; the 2K/16K runs after it were fine).
- Falsifier 2 (iteration 2 head, PC): "295 of 11520 differ, pick 0 channel 42 half NaN, full -1.06e4". Channel 42 is
  block 0 of half 0 (`bx = 0`, `cb = 0`, `cw = 1152`) — same weight rows, activation and column as the single pass, and
  the guard cannot reject it, so neither grid nor guard could make that value. The fixture could: `d_blob` held 2 rows
  of 792 B instead of 2 experts of 1.82 MB, so the kernel walked 2,304 rows into VRAM where a f16 is Inf/NaN; both
  passes read junk and the second read different junk.
- Measured, `cargo check` (rustc 1.100.1, aarch64 Mac): diagnostics byte-identical to base 6b55cf7's (17 pre-existing
  x86_64-only AVX2 E0425 + 1 `unused_mut`), none in a changed region; the PC `--release` check was clean too.
- Measured, arithmetic: 2304/2 * 8 * 4 = 36,864 B a row -> **72.0 MiB at --prefill-batch 2048, 18.0 MiB at 512**
  (master 144 / 36); at the planner's 3.42 MiB stride that is ~21 slots at 2048 (898 -> ~919).
- Measured by script: 8 launch sites match their kernels (3 sum x 9, 5 dn x 11), all 5 dn sites `dn_blk` blocks.
## Untested risks
- NVRTC compiles the CUDA at runtime, so `cargo` proves nothing about it: tier 0 is the only check that reads it, and 3c
  the only test that exercises the fused down kernel at all.
- 3c is one weight type and 5 picks; the visit wiring is still only proved by the 2K run (text parity).
- Bit-exactness against master is expected, not proven: two 512-token greedy decodes on the 2K fixture show it.
- Slots: the planner reads free VRAM after this allocation, so 919 needs the measured planner line, not this claim.
- Timing: the delayed bank release could cost DMA overlap in the copy path (pool mode is unaffected).
## Next step
Tier-0 first: 3c must print "every one of 5 x 2304 channels written, none NaN" plus the halves line, then Tier-1 for
slots/prefill/prose and the 2K text parity that alone proves the visit wiring.
