# Issue #23 — VRAM residency: retire dead pick scratch (handoff, worker: vram-worker)

## Decisions
- Deleted as dead (each `scratch.<field>` count was 0 in the file): `d_bank_out`, `d_hy_prefill`, `d_pf_x_f16`, `d_pf_gu_f32`, `d_pf_situ_f16`, `d_pf_dn_f32`, `d_moe_situ_y`, `d_bank_slots` (256 B), `h_pf_wts` (64 KiB pinned host).
- `d_moe_gu_y`/`d_moe_dn_y`: only the grouped-MMVQ fallback (absolute pick offset `rc`/`off`) and decode (rows ≤ 8, `count_i = rows*n_used` ≤ 64 picks) use them; `moe_fused_gu_tc/dn_tc` never do. They are sized by a load-time predicate identical to `fx_ok` over all layers (8 rows when every layer can fuse, `max_rows` otherwise), so a fallback model keeps the exact indexing it had.
- `d_mix_out[1]/[3]`, `d_cur_buf[1]/[3]`, `d_ch[1]` are never referenced (literal 0/2 only, no dynamic index): kept as 16-byte guards so no use site, `Vec` length or kernel argument moved.
- The byte table sits next to `struct EngineScratch` (per-row bytes, MiB at 2048, the path that still needs each).
- Not touched: kernels, stager closures, fused launch sites, drafter, speculative loop, `n_big`/reserve arithmetic.

| freed at --prefill-batch 2048 | MiB |
| --- | --- |
| dead pick scratch (`max_rows*{n_used*n_embd*2, 2*n_ff*4, n_ff*2, n_embd*4}`) | 112.50 |
| `d_bank_out`, `d_hy_prefill` (`max_rows*n_embd*4` each) | 36.00 |
| `d_moe_gu_y`+`d_moe_dn_y` 288.00 → 1.13 (`8*n_used` picks instead of `max_rows*n_used`) | 286.88 |
| unused `d_mix_out[1],[3]`, `d_cur_buf[1],[3]` (2×18.00) + `d_ch[1]` (0.50) | 72.44 |
| `d_moe_situ_y` 0.28 + `d_bank_slots` + `h_pf_wts` | 0.34 |
| **total** | **508.2** |

Row-scaled scratch 1,180.1 → 672.2 MiB (fused model, with drafter). Slots: 508 MiB / 3.42 MB expert stride ≈ **+155**,
i.e. 837 → **~990** at --prefill-batch 2048 — short of the issue's ≥ 1100 (see next step).

## Measured vs inferred
- Verified in the tree: every `max_rows`-scaled allocation and formula; every use site of the four y buffers, `d_eid_ids`, `d_bank_gu/dn`, `d_moe_groups`, the unused `Vec` entries; `count_i`; `rc`/`off`; that `fx_ok` reads only load-time data (`lw.gu_ty`, `lw.dn_ty`, `n_embd`, `n_ff`).
- Computed from the spec (n_embd 2304, n_ff 1152, n_used 8, q_chan 3072, kv_chan 1024, gate_rank 64): the per-row column, both totals, the 885 MiB row-scaled delta from 512 to 2048 rows.
- Not measured: nothing compiled or run here (worker rules; no Rust toolchain, no GPU). No planner line, no tok/s.
- For the manager: the computable 512→2048 delta is 885 MiB, the issue quotes 1,282 MiB; the KV rings clamp `prefill_batch` to 512, so ~400 MiB of that measurement is not `EngineScratch` either.

## Untested risks
- `pf_all_fused` copies the runtime `fx_ok` at load; if a layer's `gu_ty`/`dn_ty` could change later (nothing does), the fallback would index past a 64-pick buffer → CUDA 700, which Tier 0 self-tests and Tier 1 text would show.
- The 16-byte guards are safe only while nothing indexes 1/3; a silent regression there corrupts a neighbour buffer (prose garbage, not a crash) — the Tier 1 text gate is the detector.
- The slot count is an estimate: the stride is `core_stride` from real expert bytes, so read the planner line.
- ≥ 1100 slots is not reachable with dead scratch alone; that needs the pool split below.

## Next step
The remaining lever is the planner's `n_big`, not dead buffers: ~111 Q5_0 slots (L0..5, one visit per prompt) cost ~607 MiB
for ~5.5 MB of staging saved each, while a tight core slot (L6..17, three visits) saves ~10.3 MB for 3.42 MB — 2.7× the
saving per byte. Cutting `n_big` to ~22/layer keeps big-layer decode locality and buys ~85 core slots (~1.0 GB less
staging per 2K prompt); the cost is up to 6 more decode stagings per token, so measure decode before merging it.
