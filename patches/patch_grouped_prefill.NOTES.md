# patch_grouped_prefill — notes

Deliverable: `patches/patch_grouped_prefill.json` (5 ordered entries, verbatim
`anchor` / `replacement` pairs, no regex).

Base: `strata8gb/main_batch19.rs` (16733 lines, read-only reference).

Scope: the **prefill** MoE path only, i.e. the `if rows > 8 { ... }` branch of
`InklingEngine::eval_rows`. The decode `else` branch is byte-identical to the base file
(checked programmatically, see Verification).

Goal: replace the per-expert `moe_ids_mmvq` transform-code path (5 launches × expert, per layer)
with the grouped quantized path that decode already uses — `moe_group_gpu` +
`moe_grouped_mmvq` + `situ_rows` + `moe_scatter_add` — for both resident and miss experts.

## Entries

| # | anchor (base lines) | what it does |
|---|---|---|
| 1 | 6629–6667 | `moe_pack_prefill_kernel` v2: 3 new params (`gu_slots`, `pf_eid`, `h_hdr_out`), two-block prefix pass (resident picks first, then miss picks), `pf_eid[pos] = e`, header `[res_total, miss_total]`, keeps the trailing `__threadfence_system()` |
| 2 | 11292–11294 | `EngineScratch`: `d_pf_eid: GpuAlloc` + `h_pf_hdr: PinnedAlloc`, next to `d_pf_x_q8` |
| 3 | 11716–11718 | their allocations: `GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)` and `PinnedAlloc::new(&cu, 8)` |
| 4 | 13118–13125 | pack launch: 3 extra locals (`p_gus`, `p_peid`, `p_hhdr`) in the existing local-then-`cptr` style, appended in kernel-parameter order |
| 5 | 13139–13290 | the whole prefill compute region: host bank build → resident grouped pass → miss 2-bank ping-pong grouped pipeline → same endgame sync/destroy/profiling tail |

## Decisions

### Region boundary of entry 5 (deviation from the brief, deliberate)
The brief named the anchor `let (gu_len, dn_len) = (lw.gu_exp_bytes, lw.dn_exp_bytes);` and said the
region also "has" the `res_list`/`miss_list` build. Those lines sit *above* that anchor
(base 13139–13149), so starting at `let (gu_len, ...)` would have left `res_list`, `miss_list`,
`off_all` and the `t_rp` use dangling outside the patch. Entry 5 therefore starts one block earlier,
at `let mut res_list: ...` and ends at the closing `}` of the `if let Some(t) = t_miss { ... }` block
(base 13290), so `res_list`, `miss_list`, `off_all` and `macro_rules! run_exp_tc!` are all removed
inside one contiguous, byte-exact anchor. `cnts` and the `pf_route_pack_ms` timing are re-created at
the top of the replacement (identical text), so nothing that the replacement needs is lost and nothing
that referenced the removed items survives.

### `pf_grp_chunk = 768` (deviation from the brief's single-shot resident pass)
`moe_group_gpu_kernel` has a hard table of **256** groups
(`grp->eid/cnt/slot/row[256]`, `if (g < 0 && ng < 256)` — a pick that would need group 257 is
silently skipped). With `rows = 256` and `n_used = 8` a layer has up to 2048 picks; resident picks
are packed contiguously per expert, so `sum_e ceil(k_e / 8)` can exceed 256 (e.g. 128 experts × 16
picks = exactly 256, and any concentration above that overflows). One grouped launch over all
`res_u` picks would therefore corrupt the result at larger prefill sizes.

Both grouped passes are therefore chunked to **<= 768 picks**:
* resident: `while rc < res_u { cc = min(768, res_u - rc); 5 launches with `rc`-offset pointers }`
  — worst case `sum ceil(k/8) <= 768/8 + 128*(7/8) ~= 208 < 256`;
* miss banks: a bank holds `<= bank_exps` (= 8) segments **and** `<= 768` picks, so its group count
  stays `<= ~104`.

For `res_u <= 768` (and any miss bank that fits) this is exactly the single launch the brief
describes: one chunk, `grid.y = cc`, same arguments and pointer bases. `np`/`cc` is what the brief
calls `res_u`/`np`; nothing else about the launch shapes changed.

Miss experts longer than 768 picks are split into several contiguous segments
(`miss_segs`), which keeps a bank's pick range contiguous — required because the DMA, the
`pf_rows`/`pf_wts` scatter offsets and the `d_eid_ids` slice all address one contiguous range.

### Everything else follows the file, not the brief, where they differ
* `situ_rows` second arg is the optional output pointer; decode passes `0u64` (null) and writes only
  the q8 buffer — copied exactly (`p_no2 = 0u64`). The brief's `p_no` name is decode's `p_no`.
* `moe_grouped_mmvq` grid: `(((2*n_ff+3)/4) as u32, count as u32, 1)` for the gate/up pass and
  `(((n_embd+3)/4) as u32, count as u32, 1)` for the down pass, block `(128,1,1)` — copied from decode
  (base 13322/13329).
* `moe_scatter_add` grid `((((count * n_embd) + 255) / 256) as u32, 1, 1)`, block `(256,1,1)`.
* `moe_group_gpu` block `(32,1,1)`, `x_every = 1` (one gathered row per pick), `n_expert` passed for
  the kernel's bounds check.
* Pointer bases, per the brief: y = `d_moe_gu_y + off * 2*n_ff*4`, situ q8 = `d_moe_situ_q8 +
  off * (n_ff/32)*36`, dn y = `d_moe_dn_y + off * n_embd*4`, x = `d_pf_x_q8 + off * rb_x` where
  `rb_x = (n_embd/32)*36` is reused from the existing gather block above the region.
* The pack kernel's parameter order is `..., h_cnt_out, gu_slots, pf_eid, h_hdr_out` (new params
  appended) and the launch in entry 4 appends the same three in that order.

### Removed / left alone
* Removed inside the region only: `res_list`, `miss_list`, `off_all`, `macro_rules! run_exp_tc!`,
  and all their `d_eid_ids`/`d_pf_rows`/`d_pf_wts` uses.
* `d_pf_x_f16`, `d_pf_gu_f32`, `d_pf_situ_f16`, `d_pf_dn_f32`, `d_w_f16`, `d_x_f16` are **not**
  touched: they were already unreferenced by this region in batch19 (only declared/allocated), and the
  brief allows the allocations to remain.
* `d_bank_slots` and `h_pf_wts` stay unused (they were unused before as well).
* No CUDA graphs, no changes to `st_main`/`st_swap` roles, no change to the `ev_swap` / delta-zero /
  gather ordering above the region.
* The miss pipeline keeps the old 2-bank structure, the same event names (`ev_dma`, `ev_cmp`), the
  same `fill_bank` non-temporal streaming copy (now expert-indexed through `exps[ei]`), the same
  `pf_miss_copy_ms` / `pf_miss_dma_cmp_ms` accounting and the same `cu_event_sync(ev_cmp[last_b])`
  + destroy endgame.
* `d_moe_groups` is shared by the resident chunk and every miss bank; all launches are on
  `st_main` in order, so the group table is consumed before it is rebuilt.

## Verification performed (no build, no GPU — as instructed)

* every `anchor` occurs **exactly once** in the base file (`str.count`, all 5 = 1);
* anchor line ranges do not overlap;
* `(replacement.count('{') - replacement.count('}')) == (anchor.count('{') - anchor.count('}'))`
  for all 5 (all deltas 0); same for `(`/`)` (two comments with a stray `)` in both anchor and
  replacement, hence the equal `-2` delta);
* a comment/string/raw-string-aware delimiter scan of the whole base file and of the fully patched
  file: base `0` residual delimiters / `0` mismatches, patched `0` / `0` — i.e. the patch keeps every
  brace, paren and bracket properly nested, and the CUDA raw-string kernels are not counted;
* "outside-anchor identity": with all 5 anchors removed from the base and all 5 replacements removed
  from the patched file, the remaining text is byte-identical → nothing outside the 5 anchors changed;
* the decode `else` branch text is present verbatim once in the patched file;
* round-trip: the JSON applies cleanly in order to the base file.

## Interaction with `patches/patch_pipeline_overlap.json` (sibling patch, same base)

That patch (8 entries) and this one **cannot both be applied as they stand**:

* its `fill_bank_as_bg_closure` (base 13160–13181) and `bank0_fill_offload` (base 13183–13200) sit
  **inside** entry 5's region (13139–13290), which this patch replaces wholesale — so the two are
  mutually exclusive: whichever applies first invalidates the other's anchors;
* its last two entries (`kick_resident_pass`, `pipelined_bank_loop`) already have **zero** matches in
  `main_batch19.rs` (their anchors still describe a `run_exp_tc!(self.moe.h_gu_slots[il][e], ...)`
  variant that this file does not contain);
* its first four entries (`WorkerPool` bg fields/init/dispatch, `run_bg_and_bg_done`, base
  2880–2970) do not overlap anything here and are orthogonal.

If the background-fill idea is to be kept on top of this patch, it must be re-authored against the
new text — the changes are mechanical:

1. in `fill_bank`, `pool.run(|tid, nt| { ... })` becomes `pool.run_bg(...)`/`run_bg_and_bg_done(...)`
   and the expert lookup `exps[ei]` (this patch changed the parameter from
   `batch: &[(usize,usize,usize)]` to `exps: &[i32]`) must come from the shared job record instead of
   a captured slice — store `(pin_addr, bank_index, np)` in atomics and read `banks[bi].3[ei]`;
2. the bank-0 kick becomes `bg_seq = self.moe.pool.run_bg(&bg_fill)` before the `for bi` loop, and each
   later `fill_bank(...)` call in the loop becomes a store + `run_bg_and_bg_done(bg_seq)` pair.

Nothing in this patch blocks that; it only means the sibling patch's two middle entries have to be
regenerated.

## Follow-ups worth measuring on the PC

1. `moe_group_gpu`'s 256-group ceiling is the only structural limit left; if a future `pf_grp_chunk`
   needs to grow, the group table (and the kernel's `cnt[g] < 8` fill rule) has to grow with it.
2. `moe_grouped_mmvq` reads `type_row_bytes_dev(ty, n_in)` per block; a mixed-`ty` layer still works,
   but each bank uploads whole experts, so the DMA volume is unchanged from the old path — the win is
   launch count and the removal of the f16 dequant staging, not bytes moved.
3. The scatter is `+=` without atomics (as before); correctness relies on grouped launches being
   serialized on `st_main`, which they are.
