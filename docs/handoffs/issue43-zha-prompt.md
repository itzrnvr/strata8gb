# issue #43 — the sparse prompt path for the full-attention (ZHA) layers

## Decisions
- Stage 2 complete: A and B are the reference's fp16 mma forms, gated on R = 4 and n_rel = 16 (its throw at
  inkling2_zha.cu:2419, its rank-16 bias); iteration 1's dp4a kernels stay as the fallback and are still self-tested.
- Three launches a pass: `zha_pf_score_mma` (scores, `rstar`, `top`; `zha_score_kernel` :1763, block :1812-1856),
  `zha_pf_select` (`comb` from the score buffer, the reference's loop :783-793, then iteration 1's rule, constants and
  staging unchanged), `zha_pf_attend_mma` (exact chunk in shared :1596, the ring, tail :1944, join :1428). Block =
  (64-row tile, KV group), 12 warps = 3 heads x 4 bands of 16 rows (:1489), so a 64-row summary tile (16 chunks at
  R = 4) is dequantized to halves once (:145) and scored by all 192 (head,row); `top` comes from that same walk,
  which removes iteration 1's second walk over every far key.
- The tail reads `score`/`rstar` rather than re-running QK; the reference's tail does the same, no difference to state.
- Every key is read once: leaves below the row's ring window, the ring the rest (`key < fr` vs `key >= fr`), picks at
  or past `fr` skipped, the tail skipping picked chunks. Iteration 1's attend read chunk 0 twice when `fr == 0`
  (fixed), and gave every 256-row pass `pos0`, so a visit's rows past its first 256 used its first 256 positions;
  now `pos0 + pass offset` - the 16K numbers below were measured with far chunks under-counted.
- New scratch: `score` n_head x ZHA_PF_ROWS x max_chunks floats (6.3 MB at 16K), `rstar` (a quarter), `top` (24 KB).
  `STRATA8GB_PF_SKIP` still guards each launch (`score` = score+select, `attend`, `q8` = the fallback's quantize).

## Measured vs inferred
- Measured (manager, 16K, 274c98a): score_sel 4.0 s + attend 3.2 s of 21.5 s = 62 + 50 ms a layer-chunk; attention
  stage 1,262 ms a chunk against 400; 2K prefill 2,228 ms.
- The brief's work count is 16x high: a chunk carries R = 4 summary rows, not 64 (`refs_per_head` = 4, :2419), so the
  score is 5.8 G MAC a prompt, not 59 G. 43 G MAC/s measured = 0.1% of the dp4a rate: latency, not MACs.
- Inferred (no hardware): per (head,row) per far chunk the score falls from ~104 warp instructions (two walks, four
  dp4a dots with five shuffles each) to ~2.3 (a quarter of one mma plus the mask); an exact 64-key chunk from ~1,280
  (per-key online softmax) to ~10 (8 mma). Expect 3-8 ms a layer-chunk at the last chunk of a 16K prompt (~30 us a
  256-row pass) against the measured 112.

## Untested risks
- Compile: Tier 0. The CUDA was only clang-syntax-checked on this Mac; the attend kernel's 144 live floats a lane may
  spill at `__launch_bounds__(384)`, its 47 KiB of dynamic shared is one block an SM, and a pass is 32 blocks (4 tiles
  x 8 groups) on 48 SMs, 2/3 of the card; a wrong stride shows as garbage text.
- Numerics: all-picked should print ~1e-4 (fp16 q and keys against the fp32 CPU reference), one-chunk ~0.0186; a move
  past 0.002 means half-precision scores flipped a near tie in the selection, the one place this port changes picks.
- R != 4 / n_rel != 16 never take the new path; the model is R = 4, n_rel = 16, so the new path is what is measured.

## Next step
`STRATA8GB_PHASES=1` at 16K, the `attn` column. If a layer-chunk is inside a few ms, split the tail across `gridDim.z`
with a part buffer and join with `zha_join_group_kernel` (:1428, the reference's own kSegTail split) to use all 48 SMs.
