# Issue #34 — tensor-core flash attention for prefill (handoff)

## Decisions

- **`ink_flash_tc_kernel` = the reference kernel without LEAN at `TOKENS = 64`** (`reference/polystrata-v3speed/engine/src/poly/inkling2.cu:2214-2443`): a block is 64 rows of one key head, a warp 16 rows of one of the head's 3 query heads, 4 sub-groups x 3 heads = **12 warps = 384 threads**, exactly `__launch_bounds__(TOKENS / 16 * G * 32, 1)` (:2214). The brief's "6 warps = 192" is the TOKENS=32 shape; 64 rows cannot be 6 warps.
- **No LEAN** — `flash_lean()` is sm_80 only (:4284-4293) and the reference's own note keeps sm_86 on the plain kernel (:2191-2199): no bias table in shared memory, no per-tile skip, **plain block order** (:2226).
- mma.m16n8k16 f16->f32 + `ldmatrix.x4`, PTX's fragments verbatim: `qa[k][i + 2*hi]` (:2234-2246), K non-transposed at `[8n + lane%8][16k + 8*(lane/8)]` (:2353), V transposed at `[16k + lane%8 + 8*(lane/8%2)][8n + 8*(lane/16)]` (:2420), the weights rebuilt as an A fragment (:2415).
- Numerics in the reference's order: q rounded to halves **unscaled**, the float dot x `q_scale`, the bias by distance as `NR/4` float4 dots, minus the sink, all in floats (:2376-2388); the weight rounded to a half before the value product (:2409-2412); softmax with the extra score-0 term (:2431). Hence **not bit-identical** to `ink_flash_exact`.
- `cp.async` double buffer of 64 keys (:2256-2331): fp16 by `cp.async.cg` with the src-size zero-fill (:2170); the four quantised layouts dequantised to halves on the way into shared memory (:2266-2326), `load_kv_elem`'s layouts and the ring's cell.
- `r` staged in shared memory once a block (:2230-2233); the bias read with plain `float4` loads instead of `__ldg` (same four products, same order, no bit change).
- **81,920 B of dynamic shared memory** = `flash_smem(3, false, 64)` (:2208-2211) + `cuFuncSetAttribute`, as the launch at (:4419) does; a failed attribute call prints a stderr line, and the launch is then refused rather than wrong.
- No gate in the kernel (the reference's `a.gate` branch dropped): the engine applies `ink_mul_sigmoid_kernel` after attention for rows > 8.
- Launch when `rows > 8 && n_head == 3*n_kv && dim == 128 && n_rel == 16 && sm_major >= 8` (`flash_per`, :4306); `STRATA8GB_ATTN_SIMT=1` keeps the issue-#22 SIMT tiled kernel as the A/B switch; one stderr line names the kernel on the first launch.
- Self-test: each format runs twice — pos0=0 (1 key tile) and pos0=128 (3 tiles: prefetch, ring wrapped twice) — against `ink_flash_exact`, printing max err per format; over the existing tolerance it prints `tolerance decision needed: max err X` and fails **after** all five numbers print. No tolerance was loosened.

## Measured vs inferred

- Verified against code: every reference mechanism and line above; our five KV layouts, ring cell, per-row `[lo_row, p_row]` mask, `extent` and sink against `load_kv_elem` and `ink_flash_gqa3_tile_kernel`; the reference's non-LEAN shared memory is that same 81,920 B; the whole file delimiter-balanced; the PTX constructs are the ones the reference ships.
- Inferred (no hardware here): **per visit**. ~53 GFLOP a visit (from the measured 1598 ms at ~1.6 TFLOPS) against ~39 TFLOPS fp16/f32-accumulate on 48 SMs -> 1.4 ms at 100 % MMA issue, **5-9 ms at 15-25 %**; the 1598 ms of attention -> **200-450 ms a chunk**, i.e. 4.1 s -> ~2.7-2.9 s (~700 tok/s).
- Inferred: **max err**. FP16 ~1e-4..5e-4 (f16 q is 2^-11 per element but sums to ~4e-5 of a 128-term dot; the half-rounded weights are ±2^-11 on a convex combination). Quantised layouts: the f16 step is far under their own code error, so 0.02-0.12 holds.

## Untested risks

- Geometry past 4 rows is never run (one block, sub = 0 only). Falsifier: self-test err >> 1e-3 on FP16 (a fragment-map bug), or Tier 1 prose that is not prose.
- ptxas may spill at 168 registers/thread (the reference spills too at 64 tokens). Falsifier: STRATA8GB_PHASES attention ms near the 1598 ms baseline.
- 81,920 B needs `cuFuncSetAttribute` to stick: if it does not, the first prefill launch returns "CUDA error 1 in cuLaunchKernel", with a stderr line at compile time.
- Sliding-window layers (lo > 0, `first < lo`, the window mask) and the last partial row tile are masked as the reference does but never run here. Falsifier: Tier 1/2 text parity, or an err that appears only at pos0 >= 64.
- Plain block order leaves the heaviest tiles last (the reference's own choice for sm_86); the tail is unmeasured. Falsifier: attention ms that fall when the SIMT kernel's reversed order is copied in.

## Next step

Tier 0 for the five numbers, then Tier 1 with `STRATA8GB_PHASES=1` for ms/visit and `STRATA8GB_ATTN_SIMT=1` on the same binary for the A/B. If it measures slow, the levers in order are: reverse `blockIdx.x` (heaviest tile first, as issue #22 does), TOKENS=48 (`flash_pick`, :4361-4387), and splitting the 3 query heads out of one block to halve the register pressure.
