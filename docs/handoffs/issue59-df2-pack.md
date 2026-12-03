# Issue #59 — DF2 drafter weights stay in the q4_0 pack form (worker: df2pack-worker)
## Decisions
- `d_wq` now holds the pack's 16 code bytes a 32-weight block verbatim and `d_wd` its fp16 scale (2 B): 18 B per 32 weights against the expanded int8 tile's 34 (32 codes + 2). The tiled plane order is untouched — 16 rows a tile, 16 blocks a step, block-contiguous — and the scale plane keeps the same bytes in the same slots.
- `df2_q4_tile_kernel` is now a byte copy of `blk[2..18]` to `blk_idx*16`: the pack's own convention, byte j = value j in the low nibble and value j + 16 in the high one.
- `df2_gemm_tc_kernel` dequantises on read, as the reference does: `w0` = the block's uint32 at `tid4*4`, `a0 = df2_u4x4_to_s8x4(w0)` (k = tid4*4..+3), `a2 = df2_u4x4_to_s8x4(w0 >> 4)` (k = 16 + tid4*4..+3), `a1`/`a3` the same for row group+8. Two word loads a row pair instead of four, and no permutation pass.
- Reference (`core/dflash2.cpp:267`, `kernels/cuda/dflash2.cu`): its `q4_tile_kernel` **re-packs** each block (word w holds values w*8+p low and w*8+4+p high) so both halves of a lane come from one 16-byte read, `Df2Mat.q4` points at the tensor's own bytes and `Df2Seg.d = q + n_out*n_in/2`, i.e. its q4 layout is exactly the pack's size. We keep the pack's byte order and take the upper 16 values with `>>4`: same values in the same MMA lanes, one less pass.
- Untouched: the codes, the scales, the block order of the float accumulation, `d_wd`, and everything outside the drafter (target MoE and the dn buffer, HybridMoECache, staging, attention, ZHA, CPU dot kernels).

## Measured vs inferred
- Measured on the PC from the pack index only (read-only CPU: `D:\models\inkling-unbound\inkling-dflash2-q4.pack`): 81 tensors, 47 q4_0 weight tensors, 12,248,064 blocks, every rows%16 == 0 and cols%32 == 0 -> tiled 416,434,176 B (397.12 MiB) against 220,465,152 B (210.25 MiB) packed: **186.89 MiB freed**.
- So the load line prints `DF2=252.7 MiB VRAM` (439.6 today − 186.89), free VRAM gains 186.89 MiB, i.e. **~52 slots** at issue 51's 3.60 MiB a slot (51.9). Acceptance is 260 MiB and 948 slots.
- Bytes per 32 weights: **34 before, 18 after**, the pack's own size.
- Inferred, not measured: the decode effect. Half the weight bytes a block are read, and the dequant is 4 `__vsub4` per row tile per block (once for all 8 columns), so per-token arithmetic is unchanged but for 2 fewer loads a row pair.

## Untested risks
- Nothing built or run here (no Rust toolchain, no GPU): `cargo check` was requested in the issue comment. NVRTC compiles the CUDA text at run time, so that is where the real risk sits; `__vsub4` was already in this source and compiles today.
- The 4-byte reads sit inside a 16-byte block (block base a multiple of 16, `tid4*4 < 16`) and a partial last tile keeps `n_here` in both kernels; the tile kernel's grid and both planes' sizes moved together (16 not 32 bytes a block) — a mismatch would show as garbage in the self-test, not as a small error.
- Acceptance (>= 85%), decode (>= 56 tok/s) and 2K prefill are the manager's to measure. The products are bit-identical, so a change in acceptance is a bug in the load or the read, not in the arithmetic.

## Next step
- `cargo check`, then Tier 0 + `--self-test-cuda` (the pack-form block is 0-tolerance on all 6912x2304 rows), then the 2K fixture round: expect DF2 250-253 MiB, +51 slots, decode not below 56 tok/s and prefill flat.
