# Issue #22 — prefill attention tiling (handoff)

## Decisions

- Attention: one block = **16 query rows x 1 key head**, walking the ring in **32-key tiles held in shared memory as fp32** (32 KB), 512 threads — the port of the reference tile (`reference/polystrata-v3speed/engine/src/poly/inkling2.cu:2213-2226`, `ink_flash_kernel`: 64 rows, 64 keys of `__half`), applied to our q8_0 / q4_0 / FP16 / FP8 ring and our fp32 path. Replaces the one-row-per-block `ink_flash_gqa3_kernel` at the rows>8 launch site only.
- **Bit-identical by construction.** Each row keeps four partial online-softmax states; partial P visits the keys `j = P, P+4, ...` of that row's `[lo_row, p_row]` range in increasing j and the four are merged with today's correction factors — the four warps of the old kernel, now four register sets in one warp. A tile only decides which j comes next: every key of a row's range is visited once, in the same order, and no key outside it is touched, so no -inf padding enters any sum (verified: the per-partial key order under tiling equals the old order for every phase).
- Grid `(row tiles, n_kv)`, heaviest tile first, so the blocks resident together are neighbouring tiles of ONE key head whose key ranges overlap by `window-16` — that is what keeps staged tiles in L2. `window==0` (dense) and `window>0` (the 40 SWA visits) take the same path; ring wrap `kp % ring` and `dist < extent` rel-bias unchanged.
- Untouched: ZHA (`zha_exact_dec_multi`/`zha_score_dec_multi`), BasinKV, decode (rows<=8 `ink_flash_exact`), all KV layouts, MoE, drafter. No CUDA graphs, single file, no crates.
- Conv left alone (brief point 2): the reference shape does map (`inkling2.cu:1002-1011` `ink_conv_add_rows_kernel`, `:1363-1384` `ink_qkv_rows_kernel`), but `ink_conv_update` is ~0.15 s of the 16.4 s bucket and a per-row grid splits 2304 channels into 9 blocks of 1 KB each (18k blocks) — a latency-bound shape — while the K/V conv also carries the ring store and the conv-state update. Deferred so this branch has ONE failing surface: attention numerics.
- Self-test: the tiled kernel now runs the existing attention vector for all 5 KV formats and must match `ink_flash_exact` within the existing tolerance; it prints `max|tiled-one-row|`.

## Measured vs inferred

Verified in code (worker-read, nothing executed): the old launch is `(n_kv, rows)` x 128 threads, one query row per block (`src/main.rs` rows>8 branch); its four warps are the four partials a tile must reproduce; the tile path covers the SWA and dense cases and no other call site; the ring is sized `swa + prefill_batch + 16`, so a 2048-row chunk keeps the 1040 cells the 1024 window needs; per-partial key order under tiling is identical (script over all phases). The whole crate type-checks (`cargo check --release`) and the kernel parses as C++17 against stub CUDA headers.
Inferred, **estimates not measurements** — per 2048-row chunk at 16K, one SWA visit: 2048 rows x 1024 keys x 8 key heads x 1536 flop = **25.8 GFLOP, unchanged by the port** (same arithmetic; only traffic moves: **4.56 GB -> 0.29 GB** of K/V reads, 16x). Whole 16K prefill: **~1752 GB -> ~237 GB, ~8.3 TFLOP either way**. At the old kernel's implied ~110 GB/s that traffic is ~14 s of the 16.4 s bucket; the new kernel is bounded below by instruction issue (~1.6 s at perfect issue, ~29 warp-instructions per key-head) plus ~0.6 s of traffic, so expect attention ~2-3 s and 16K prefill ~25-26 s (**~630-650 tok/s**, from 436).

## Untested risks

- NVRTC register allocation: 74 live floats/thread (4 partials x 18) at 512 threads. `__launch_bounds__(512,1)` caps it at 128 and spills rather than failing the launch; a spill shows as 16K attention well above 3 s with Tier 0/1 still green.
- Bit-identity rests on the two kernels compiling to the same fma-contracted expression (`--fmad=true`, identical operator order). If the last bits differ, `max|tiled-one-row|` in Tier 0 prints it, and Tier 1's prose would move — a nonzero value there means "not bit-identical", not "wrong".
- The 32 KB static shared tile assumes `dim == 128` (gated at the launch) and `ring >= 32`; every `kv_fmt` is staged through the same `load_kv_elem` the old kernel calls, and the 5-format self-test is the check.
- L2 behaviour of the `(tiles, n_kv)` grid order is reasoned, not measured: if it is worse than assumed the traffic falls short of 16x but results do not change.
- Rows not a multiple of 16, or a last chunk shorter than 16: warps past `rows` idle but still hit both `__syncthreads()` (no divergent barrier); the self-test's 4-row launch covers grid.x = 1.

## Next step

If 16K lands short of 600, the instruction floor is the wall, not traffic: re-lay the QK dot to **8 lanes per key, 4 keys a warp** — leaf i in lane (i mod 8), in-lane `(l_j + l_{j+16}) + (l_{j+8} + l_{j+24})` then 3 butterflies, which reproduces `warp_sum`'s tree exactly and drops the reduction from 10 to 6 instructions and the softmax 4x per key (~2x fewer instructions overall, still bit-exact).
