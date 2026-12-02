# Issue #10 — GPU-side pack/sort port (handoff, worker: pack-sort)

## Decisions
- Three launches instead of one block: count → 128-expert prefix → emit — the single 256-thread block ran the
  count, the prefix and a 4096-pick emit in one grid of one; each phase is now sized to its own parallelism.
- One warp per expert (grid `ceil(n_expert/8)` blocks of 256), not an atomic cursor — an atomic cursor makes a
  pick's slot depend on block scheduling; a warp that owns its expert reproduces the reference's serial
  `slot[i] = fill[e]++` (prefill.cpp:6121-6127) exactly, so the arrays are byte-identical run to run.
- Counts and header stay in a device scratch (`d_pf_sort` = `[cnt | off | hdr]`), not in host-mapped pinned
  memory; the host copies come from two `cuMemcpyDtoHAsync` on `st_main` — one DMA, no PCIe store per launch.
- `__threadfence_system()` deleted, not narrowed — the measured reference has no such fence anywhere in
  `prefill/`; stream order + the existing `cu_event_sync(ev_swap)` is what it relies on (prefill.cpp:5867-5871).
- Kept the host sync, `h_pf_ids`/`h_pf_hdr` host buffers, and the `[resident | miss]` layout: the surrounding
  code (miss banks, `res_u`/`miss_u`, group table) is untouched.
- Emit is O(picks) per expert-warp, i.e. O(n_expert·picks/32) total; at 512-row chunks (4096 picks) that is 128
  iterations per warp ≈ 1 µs per pass. Buying determinism for ~1 µs against a 30 ms bucket.

## Measured vs inferred
- Inferred, not measured (worker has no GPU): 2890 ms / 96 launches = 30.1 ms per layer-chunk, while the whole
  pack is ~4 KB of stores and ~2 µs of GPU work — three orders of magnitude apart, so the bucket is not the
  kernel's arithmetic. What is left in it: the device-wide system fence (96× per prompt), 128 mapped-pinned
  scalar stores per launch, and the event completing only after the PCIe flush. This change removes all three.
- Verified against the tree: old launch was `(1,1,1)`/`(256,1,1)`, `gu_slots[e] != 0` is the resident test, the
  emit's only inputs are `ids`, `wts`, `idx/n_used`, and `h_pf_ids`/`h_pf_hdr` are read in exactly two places
  (both after the sync) — no other reader exists in the file.
- Verified against the reference: `mmq_resident_sort.hpp` is host-only, so the C++ "sort" is the `off`/`fill`
  construction; the GPU shape to copy is "tables live once, host reads after one sync", which is what this does.

## Untested risks
- Compile/NVRTC: not built here. If `__ballot_sync` masks or `d_pf_sort` offsets are wrong, Tier 0 self-test
  and the first prefill abort or print "pack invariant broken at layer N" (added, fires only on a mismatch).
- Two extra launches + two DtoH per layer-chunk (~6-10 µs) against one kernel: if the mapped-write path was
  never the cost, Tier 1 shows route+pack unchanged (~2890 ms) and the extra launches make it slightly worse.
- Within-expert order is now ascending pick index, which the old shared-atomic version did not guarantee; if
  `moe_scatter_add` accumulation order mattered, Fibonacci text could move in the last bits — Tier 1 text diff
  against master shows it, and the pack arrays themselves can be diffed byte-for-byte with the dump hook.
- `d_pf_sort` adds 1040 B of VRAM; irrelevant on 8 GB, but listed because allocation failure surfaces at load.
- Risk that `res_u`/`miss_u` order of writes to host is now copy-completion — covered by the same invariant check.

## Next step
Split the bucket with the hook that is already there: run Tier 1 twice, once with `STRATA8GB_PACK_DUMP=/tmp/pk`,
and if route+pack is still far above the pack's own microseconds, record the three launches' own event
timestamps (they are three separable submits now) — the remainder is queue depth at the `ev_swap` barrier, and
the fix then is issue #6's: batch or pace the barrier, not the pack.
