# Issue #6 — parallel route+pack offsets (handoff, written post-merge-candidate)

## Decisions
- Warp-scan over the two 128-expert passes instead of serial `tid==0` loop: 32-wide `shfl_up` inclusive scan, lane 31 publishes warp totals, thread 0 does an 8-iteration exclusive scan writing resident/miss offsets and both `h_hdr_out` words.
- `h_cnt_out[e]` written by thread `e` → 4 coalesced 128-byte burst writes instead of 128 scalar pinned stores (each was preceded by a dependent 8-byte `gu_slots[e]` load).
- `__threadfence()` unconditional (host-visible stores no longer all from thread 0) — revert to `if (tid==0)` guard if the pack measures slower.

## Measured vs inferred
- Inferred from the base (not profiled per-kernel): the serial pass costs ~36–55 µs/call → ~15–23 ms over 384 calls ≈ **~1% of the 2.99 s bucket**.
- The `t_rp` timer spans `route_rows_only` launch through `cu_event_sync(ev_swap)` — the 2.99 s is wall-time **across the barrier**, so the dominant cost is likely stream drain at the barrier, not the pack kernel itself.

## Untested risks
- Small measured win predicted (<2%) — that is the expected outcome of this patch, not a failure signal.
- Invariant to assert in test round: `res_u + miss_u == rows*n_used` per visit; every row appears exactly `n_used` times in `pf_rows`.
- If Fibonacci text changes, suspect the non-atomic `moe_scatter_add_kernel +=` (pre-existing, line ~5094: one launch can hold two picks of the same row).

## Next step
Split the bucket: CUDA-event pair around `route_rows_only` and around the pack launch separately (post-sync reads on st_swap timestamped events), so the barrier-drain share becomes a number. If drain dominates, the follow-up is batching or event-query pacing at the ev_swap barrier, not more pack tuning.
