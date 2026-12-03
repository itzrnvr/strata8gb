# Issue #73 — ZHA 1M bounded groundwork (worker zha1m-worker)

## Decisions
- One named cap, `ZHA_MAX_CHUNKS = 16384` (1,048,576 tokens of 64), used at all five clamp sites — a cap in five literals drifts; one const plus one shared-memory constant makes the invariant checkable.
- Selection histogram left bin-based (2 x 1024 bins) and only its comment changed — it never holds a chunk count; the chunk-sized part is the `pk` shared array, so `ZHA_SEL_SMEM_BYTES = 65536` names it and sizes all three attributes and both launch sites. Not raised past 64 KiB: the kernel's ~4.4 KiB of static arrays plus 64 KiB must stay under sm_86's 100 KiB a block.
- A2 is a pre-flight budget + refusal, NOT a silent clamp: shrinking the stored extent needs a cap inside `zha_store_q4` and a smaller `zpf_chunks` in the prompt path, both outside the Zha branch; a quietly ignored budget is worse than none.
- Leaves stay eagerly pinned (one `cuMemHostAlloc` a visit at load). On-demand commit needs `cuMemAddressReserve` + `cuMemCreate/cuMemMap` on a budgeted window — its own change, not this one.
- A3 prints from the allocations themselves (`ZhaLayerCache::vram_bytes` and each `.bytes`), and the 128K/256K/512K/1M projection repeats the exact expressions the allocations use, so a drift shows as a mismatch against the per-visit line.
- F1 keeps the 8,192-slot case byte-for-byte and adds 16,384 slots / 16,384 chunks with the strict chunk at index 16,000 (mirrored), so a slot above the old cap is selected, not just written; the #43 prompt fixture keeps its 640 tokens and takes the cap only as its stride.

## Measured vs inferred
- Verified in the tree (each anchor `count()==1`): five clamps, the histogram is bin-based, attribute was a bare `65536` at three chunk-indexed kernels, `smem = z.max_chunks * 4` at two engine sites (`pf_smem`, decode select) and `max_chunks * 4` in the #43 fixture.
- Cross-check of the leaf formula against a measured number: 32K gives 288.0 MiB a context of leaves, the issue's own 288 MiB at ctx 32768 — the 1,152 B/token derivation is right.
- Formula projection (not measured): ZHA VRAM at 1M = 1,359 MiB (845 visits + 515 shared scratch), of which `d_zha_pf_score` 384 MiB and `d_zha_pf_rstar` 96 MiB; host leaves 1,152 MiB a visit, 9,216 MiB of the 12,288 MiB budget. Against the issue's ~400 MiB target that is a 960 MiB gap: summaries 592, pool 180, ring 68, shared scratch 515.
- NOT compiled or run by me: no build on the Mac, no hardware by rule. `cargo check` on 8837fb0 is the manager's.

## Untested risks
- 1M load holds 9.2 GiB pinned and 1.36 GiB VRAM at once: RSS may approach the 31 GB with model + expert pool. The load lines print both totals; watch RSS in the same round.
- The one-level tail is untouched: `zha_tail_dec_multi` walks every far chunk (16,384 / 4 warps = 4,096 steps a head-row), so decode latency at 1M grows linearly — the ceiling checklist B/C exists to remove.
- `d_zha_pf_score` 384 MiB at 1M competes with expert slots; the load line's free-VRAM/slots figure is the readout.
- The deep #56 case now depends on the 2-level histogram resolving 16,383 values with 20-bit resolution; if it cannot, that test fails — deliberately.
- `--zha-host-mib` default 12288 leaves 22% headroom at 1M; a lower value fails the load with both numbers rather than trimming the store.

## Next step
- The escalated core, untouched here: B (multi-level summary tree) and C (far-leaf VRAM cache + async prefetch). Before that, the cheapest 1M VRAM win is the prompt pass's chunk-sized `d_zha_pf_score`/`d_zha_pf_rstar` (480 MiB at 1M), which the tail approximation forces to cover every far chunk.
