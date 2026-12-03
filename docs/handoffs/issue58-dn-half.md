# Issue #58 — halve the deterministic MoE down buffer (worker: dnbuf)
## Decisions
- Channel halves, not pick halves — a pick split would re-read an expert's down tiles in a second launch (the #37
  chunk streak), up to 2x weight bytes; a channel half reads only its own 128-row tiles, so weight traffic is
  unchanged (every byte belongs to exactly one half).
- `cb` (first channel tile) and `cw` (row width) added to `fx_body` + `moe_fused_dn_tc_kernel`, `c0`/`cw` to
  `moe_sum_rows_kernel`; `cb` only moves which weight rows a block reads (`bxg = bx + cb`) and where its 128 channels
  land — the channel -> thread map, the K order inside `acc` and the sum's `__fadd_rn`/`__fmul_rn` k walk are
  untouched, which is why a half is bit-identical to the single pass.
- Order of the halves: half 0's down launches (resident segment, then each miss window), sum 0 over `[0, dn_w)`, then
  half 1's down launches for the resident segment and every window again — gu is NOT repeated, its int8 rows are
  reused — and sum 1 over `[dn_w, n_embd)`. The buffer is reused only after sum 0 has drained it.
- Miss-window bank release (`pf_ev_cmp`, issue 21's handshake) moves from the first-half loop into the second sweep
  when `nhalf == 2`, because the bank is still read there. Nothing else about staging changed.
- `dn_w` is a field on the scratch: n_embd/2 when `pf_all_fused` (the existing predicate over all layers), else
  n_embd — a fallback layer keeps the full width, because `moe_grouped_mmvq`'s down pass writes whole n_embd rows (no
  channel window), and such a model takes `nhalf = 1`, i.e. master's single pass.
- Buffer = `max(max_rows*n_used*dn_w*4, 8*n_used*n_embd*4)`; the floor is decode's 8 whole rows, any batch size.
## Measured vs inferred
- Measured, `cargo check` (rustc 1.100.1, aarch64 Mac, --offline): my tree's diagnostics are byte-identical to base
  6b55cf7's (17 pre-existing x86_64-only AVX2 E0425 + 1 pre-existing `unused_mut`); no new error or warning, none of
  them in a changed region.
- Measured, arithmetic: 2304/2 * 8 * 4 = 36,864 B a row -> **72.0 MiB at --prefill-batch 2048, 18.0 MiB at 512**
  (master 144 / 36); at the planner's 3.42 MiB stride that is ~21 slots at 2048 (898 -> ~919).
- Read, not run: fx_body's store and index, `fx_wrow_index<0>`, both fused dn launch sites, the grouped fallback
  sites (full width, guarded by `dnw == n_embd`), the decode arm, the sum's launch site, the ring's `w >= 4` wait.
- Inferred: the second sweep adds launches and 2 small htods a window but the same total MACs and weight bytes; the
  DMA release shifts by one down pass (~1.5 ms of a ~50 ms visit) out of a ~40 ms hiding window.
## Untested risks
- NVRTC compiles the CUDA at runtime, so `cargo` proves nothing about it: tier 0 `--self-test-cuda` plus the 2K run
  do. The new self-test proves the sum halves equal the single pass bit for bit (tolerance 0, buffer reused between
  halves); the down halves' channel map is argued from kernel geometry, not tested — a wrong `cb` would permute
  channels, which the 2K text parity catches.
- Bit-exactness against master is expected, not proven: two 512-token greedy decodes on the 2K fixture show it.
- Slots: the planner reads free VRAM after this allocation, so 919 needs the measured planner line, not this claim.
- Timing: the delayed bank release could cost DMA overlap in the copy path (pool mode is unaffected).
- A null expert slot leaves its pick unwritten; that stale read now comes from the other half (pre-existing gap).
## Next step
Tier-1 on the 2K fixture: read `MoE planner: ... -> N slots`, prefill ms and the prose gate against master; if slots
< 919 dump the scratch byte total, and if the text moves diff the visit-0 hidden state before blaming the sum.
