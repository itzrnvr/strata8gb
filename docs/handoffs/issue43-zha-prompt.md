# issue #43 — the sparse prompt path for the full-attention (ZHA) layers

## Decisions
- `zha_pf_score_sel_kernel` ports `zha_score_kernel`'s prompt shape (inkling2_zha.cu:1763) plus the tile's `comb`:
  block = (KV group, tile of 64 rows), 1024 threads, all far chunks of the tile, one launch.
- Two score passes inside it (each (head,row)'s `top`, then each chunk's best less that top) instead of the
  reference's `(per+1)*rows*max_chunks` float score buffer: same value, no scratch that grows with the context.
- Top-B by repeated block max (`bcap = max_sel-1`, chunk 0 the sink first, as our decode selection does) instead of
  `zha_cap_sel` + the 1024-bin histogram (:303, :766): B <= 64, nf <= 8192, ~2k shared ops, ties to the lower id.
- Selection is per 64-row tile and per KV group, the reference's `kTile` (:2443) — not per 8-row tile.
- Scoring on `__dp4a` over int8 queries and the 4-bit summaries (per-32 scales kept), not the reference's fp16 `mma`:
  the work is 6 G MAC a layer-chunk, so the old cost was the 8-row tiling and its launches, not the arithmetic.
- Queries quantized once a pass (`zha_pf_q8_kernel`, `store_q8`'s layout, :274); the tail recomputes its own summary
  scores from them rather than keeping a score matrix.
- Picked chunks staged per (group, tile) into `ZHA_PF_TILES * max_sel` VRAM slots inside that kernel (the reference's
  `zha_gather_kernel`, :520), not the LRU pool: a pass cannot thrash and decode's pool is untouched.
- The ring's part starts at `fr` and a picked chunk at `c*C >= fr` is skipped, exactly as `zha_exact_dec_kernel`
  (:952) — no key counted twice.
- Pass = ZHA_PF_ROWS (256) rows: 3 launches a pass, 24 a 2048-row chunk over the 8 full layers, vs ~1280 for the tiles.
- Decode (rows <= 8) and issue #40's dense ring (`STRATA8GB_ZHA_DENSE_PF=1`) untouched; the path needs
  n_head == 3*n_kv, dim 128, chunk 64, sm_8x, else the old routing.

## Measured vs inferred
- Read, not measured: reference 295 (zha_far), 303, 520, 766, 952 (rc0), 1428 (join_group), 1596 (exact),
  1763 (score), 1944 (tail), 2434/2451 (rows == 1 / <= 4 guards); and our store_q4/build_chunk layouts, unchanged.
- Verified by construction: the kernels read `zha_store_q4`/`zha_build_chunk`'s exact bytes and the new self-test
  compares against a CPU reference over those same bytes; whole-file bracket balance, per-hunk counts and a
  `clang++ -fsyntax-only` stub compile of the CUDA text (no Rust toolchain on this Mac, so the branch is unbuilt).
- Inferred (no hardware): a 16K chunk per full layer — scoring 2x0.5, tail 1, exact (17 chunks + ~320 ring keys a
  row) 3, staging 0.2 ms => 5-10 ms a layer, 40-80 ms the attention stage; the target is 400 ms.

## Untested risks
- Compile: Tier 0. `zha_pf_score_sel_kernel` needs its 64 KiB dynamic-shared attribute (set in `CudaKernels::compile`);
  without it a launch past `max_chunks` 12,288 is refused.
- Quality at 2K: `min_chunks` 16 picks 17 of ~28 far chunks, so 11 chunks become summaries where #40 was dense.
  Tier 1's prose gate decides; `STRATA8GB_ZHA_DENSE_PF=1` is the one-var A/B if it regresses.
- A pass is 256 rows, so a 512-row chunk is 2 passes and the last may hold one tile; the self-test covers a partial
  tile (24 of 64 rows), not a partial pass. A wrong `tiles` stride shows as garbage text, not a crash.
- The self-test asserts <= 0.01 against dense attention when every far chunk is picked, and prints the partial case's
  error (the selection's own approximation). The ZHA index's formats are fixed by construction — q4 leaves, Q8_0 ring
  whatever `--kv-format` says — so that one pair is all there is to cover.
- ~19 MB of extra VRAM when ZHA is on (17 MB the tile slots at `--zha-max-sel 64`); if the expert cache loses more
  than expected at 16K, halving `zha_max_sel` halves it.

## Next step
Tier 1 with `STRATA8GB_PHASES=1`: read the `attn` column at 2K and 16K. If attention is inside 400 ms but 16K prefill
is short of 900 tok/s, port `zha_exact_kernel`'s chunk-in-shared form (:1596) next — the exact part's per-key warp
reduce is then the largest term.
