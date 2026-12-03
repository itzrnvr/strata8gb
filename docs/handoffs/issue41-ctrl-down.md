# issue #41 — prefill controller down-projection on the tensor cores

## Decisions
- cuBLAS f16 (option 1), no hand-written mma kernel — the contraction is two plain dot products and `gemm_f16_f32` already expresses it, so no tiling or PTX risk enters the tree.
- One 2·n_embd-long dot a rank, not two products a rank — the per-row norms fold into the activation (`x16 = [cur·ia | msg·ib]`), the form the reference's own `ink_ctrl_down_kernel` has (reference/polystrata-v3speed engine/src/poly/inkling2.cu:657-661). Halves the GEMM count, needs no second f32 buffer and no combine kernel.
- New `ink_ctrl_down_prep_kernel` forms ia/ib with `ink_ctrl_down_rows_kernel`'s exact reduction (256-thread stride, `warp_sum`, then the 8 warp sums in order) and writes the f16 row, so ia/ib are bit-identical; only the dot's summation order and the f16 cast move.
- Reused `d_x_f16` (one tile of tokens) and `d_w_f16` (the down rows) — **0 new VRAM**: 1365-row tile at `--prefill-batch 2048` is the whole 12.0 MiB d_x_f16, weights 1.77 MiB of 14.2 MiB.
- Reused `dequant_to_f16` with `ty` from `c.bf16` (30 BF16 / 0 F32 = exactly what `ctrl_wval` reads) — no new dequant kernel, no `gemm_f16_f32` change.
- `ink_ctrl_down_rows` stays as the fallback inside the rows>8 branch (`launch_ctrl_down_gemm` returns false on absent cuBLAS or an oversized batch); `ink_ctrl_down_kernel` and the decode path are untouched.

## Measured vs inferred
- Verified against the code: the per-element formula (pre-change src/main.rs:6409-6438); `gemm_f16_f32`'s `CUBLAS_OP_T/OP_N` giving `y[r*rank+o] = Σ_k W[o][k]·x[r][k]` with lda=ldb=n_in, ldc=n_out; `dequant_to_f16`'s block = one down row of 2·n_embd; d_x_f16 = max_rows·3072 f16, d_w_f16 = 3072·2304 f16.
- Verified numerically (numpy, this Mac): old form vs scaled-concat form agree to 3e-6 relative in f32; with the f16 activation and f16 weight |Δ| ≤ 4e-4 relative on |ch| ≲ 4.
- **Inferred, worker measured nothing** (no hardware): 11.9 ms → ~1.0 ms a visit, i.e. ~24 ms per 2K prompt over 23 visits — 6 preps of 37.7 MB, 6 GEMMs of 13.5 MB, 3 dequants of 1.8 MB at ~300 GB/s and ~10 TFLOPS.

## Untested risks
- A wrong GEMM orientation or a swapped down half would still compute something: Tier 1's prose gate (alpha share, repeated runs) is what catches it, and it is the first thing to look at.
- 13 launches a visit on WDDM instead of 1. If enqueue overhead dominates, `in0` lands near 150 ms rather than ~145 — the `STRATA8GB_PHASES=1` in0 number answers it; fusing prep into the GEMM is the fix either way.
- f16 range: rows are normalised to RMS 1 before the cast so overflow is out; a bf16 weight below 6e-8 dequantizes to 0 in f16, which the tanh gate would hide — parity, not timing, would show it.

## Next step
- Fuse the cast into the product (a tiled `m16n8k16` kernel reading f32 and converting in shared): drops the 56 MB write + 56 MB read a visit and the 6 prep launches, ~24 ms → ~12 ms per 2K prompt.
