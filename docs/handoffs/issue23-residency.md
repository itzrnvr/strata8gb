# Issue #23 — VRAM residency: retire dead pick scratch (handoff, worker: vram-worker)

**Bounced once**: the first version (f4b9cee) failed the Tier 1 prose gate (alpha=0, one repeated character) because it
shrank `d_mix_out[1]`, `d_cur_buf[1]`, `d_ch[1]` to 16-byte guards. Those three ARE written: the blk-start mix takes
`outs = [d_mix_out[0],[1],[2]]`, the 3-rank control launch takes `ch` / `out` arrays with `count: 3`, so a guard was
overwritten with `rows*n_embd*4` bytes and corrupted its neighbour. My index scan had filtered out any line containing a
literal index, which hid the `[1]` in a line that also carried `[0]` and `[2]`. All three are restored.

## Decisions
- Deleted as dead, each proved three ways: (a) `scratch.<field>` count 0; (b) bare-name count exactly 2 in master, the
  declaration and the literal, so no alias, destructure, closure parameter or helper reaches it (a Rust field is only
  reachable by naming it); (c) no function takes `&EngineScratch`/`&mut EngineScratch` except the stager closures, which
  name their fields. The nine: `d_bank_out`, `d_hy_prefill`, `d_pf_x_f16`, `d_pf_gu_f32`, `d_pf_situ_f16`, `d_pf_dn_f32`,
  `d_moe_situ_y`, `d_bank_slots` (256 B), `h_pf_wts` (64 KiB pinned host).
- Every Vec-indexed buffer keeps its master size and length. Literal index sets over the whole file: `d_mix_out` {0,1,2}
  of 4, `d_cur_buf` {0,1,2} of 4, `d_ch` {0,1,2} of 3, `d_bl` {0,1,2,3}, `d_loop_msg` {0,1,2,3}, `d_x_norm`/`d_x_q8`
  {0,1,2}. Index 3 of `d_mix_out`/`d_cur_buf` is unreferenced and still allocated: a wrong size is silent corruption, a
  wrong length is a panic, and 37.7 MiB does not buy either.
- `d_moe_gu_y`/`d_moe_dn_y` are never named in the fused path: all four `moe_fused_gu_tc`/`moe_fused_dn_tc` launches
  (14312, 14320, 14392, 14400) pass only slot tables, `d_pf_x_q8`, `d_moe_situ_q8`, `d_delta`, `d_pf_rows`, `d_pf_wts`;
  the other mentions are the fallback (14334/14342 `rc`, 14415/14423 `off`) and decode (14476–14502, `count_i`). Sized
  by a load-time predicate identical to `fx_ok` (`fx_ty(gu) && fx_ty(dn)` on every layer, `n_embd%256/128`, `n_ff%64`;
  `gu_ty`/`dn_ty` are load-once, never reassigned): 8 rows = 64 picks when all layers fuse, `max_rows` otherwise.
- Decode bound re-checked: branch `if rows > 8` at 13946, `else` at 14446, `count_i = rows*n_used` (14468) ≤ 64 picks,
  and every decode write is bounded by `count_i`/`gridDim.y` (`gy[row*nout]`, the `dn_y` memset of `count_i*n_embd*4`,
  `bell_sum_add`). 64 picks x 2*n_ff x 4 = 589,824 B is exactly the allocation: equality at the maximum, no slack, no
  doubt left.

| freed at --prefill-batch 2048 | MiB |
| --- | --- |
| dead pick scratch (`max_rows*{n_used*n_embd*2, 2*n_ff*4, n_ff*2, n_embd*4}`) | 112.50 |
| `d_bank_out`, `d_hy_prefill` (`max_rows*n_embd*4` each) | 36.00 |
| `d_moe_gu_y`+`d_moe_dn_y` 288.00 → 1.13 (`8*n_used` picks) | 286.88 |
| `d_moe_situ_y` + `d_bank_slots` + `h_pf_wts` | 0.28 |
| **total** | **435.7** |

Row-scaled scratch 1,180.1 → 743.6 MiB (fused model, with drafter). Slots: 435.7 MiB / 3.42 MB stride ≈ **+130**, i.e.
837 → **~965** at --prefill-batch 2048. The ≥ 1100 target is not reachable from dead scratch alone.

## Measured vs inferred
- Manager-measured, first version: 2K prefill 4,270 ms (479.6 tok/s), issue 24 guard works, prose gate FAILED. This
  version is unmeasured — worker rules, nothing compiled or run here.
- Verified in the tree this round: the index sets, the four fused launches' argument lists, the decode bound, and that
  `gu_ty`/`dn_ty` are load-time constants. Computed from the spec: the per-row column, both totals, and the 885 MiB
  row-scaled delta 512 → 2048 rows (the issue quotes 1,282 MiB; the KV rings clamp `prefill_batch` to 512, so ~400 MiB
  of that measurement is not `EngineScratch` either).

## Untested risks
- `pf_all_fused` duplicates the runtime `fx_ok` at load — a copy, not a shared helper. A new `fx_ok` condition later
  without updating it would make the fallback index past 64 picks: CUDA 700, loud, not silent.
- No sub-max_rows-size entries remain except the two y buffers, so the corruption class that bounced this is gone.
- Prose text must match master exactly; the arithmetic is untouched, only allocation sizes changed.

## Next step
The remaining lever is the planner's `n_big`, not dead buffers: ~111 Q5_0 slots (L0..5, one visit per prompt) cost
~607 MiB for ~5.5 MB of staging saved each, while a tight core slot (L6..17, three visits) saves ~10.3 MB for 3.42 MB —
2.7× the saving per byte. Cutting `n_big` to ~22/layer keeps big-layer decode locality and buys ~85 core slots (~1.0 GB
less staging per 2K prompt); the cost is up to 6 more decode stagings per token, so measure decode before merging it.
