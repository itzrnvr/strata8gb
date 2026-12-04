# Issue 74 — BasinKV PREFILL speed (worker bpf-worker)

Prefill of rows > 8 only; decode's loop, ZHA, MoE and DF2 untouched, hard core B not here. Base master 2c5ffa1, draft PR #77. Worker-built: nothing here was compiled by NVRTC or run on the card.

## Decisions
- Tiles of 64 rows (`BASIN_PF_ROWS`, ZHA's tile size) — 8x fewer launches, and `basin_attend_slab` gets n_head x 64 blocks (was x 8: 13 warps an SM).
- The 8-row limit was never a scratch size — `EngineScratch.d_q` is `max_rows * q_chan * 4`; the 8-row `alloc_sz(8 * n_head * head_dim * 4)` the brief cites (master's main.rs:15056) is the DF2 drafter's. The loop was decode-shaped. New scratch 0.8 MiB, none per row.
- The promote runs on st_main as `basin_pf_promote_plan` (thread 0 of a head: the classic placement loop, the misses listed) + `basin_pf_promote_copy` (a block a miss, every host read of a warp in flight) — the classic one sat on st_swap behind `ev_swap`, so st_main waited for the WHOLE st_swap queue, the stager's expert copies included, once per chunk.
- Default `STRATA8GB_BASIN_PF=1` keeps the CLASSIC scorer and attention — a tile's scores and selection are the classic kernels' and the copy's per-token code is the classic kernel's (`__fmul_rn` pins kept), so =2 (the tiles on the classic kernels) is =1 bit for bit and =0 (the 8-row loop) is master's loop, by construction.
- =3 is opt-in: `basin_pf_qwht` transforms each (row, head) once and `basin_pf_score` scores 8 blocks a warp against it — the classic scorer transforms once per far block, quadratic in context (1.6e9 transforms for 32K, 64x at 256K).
- No TC port for the tile's own keys — `basin_attend_slab` already takes the 256-token tail and the tile's earlier rows from the VRAM ring; `ink_flash_exact` is the SIMT kernel, and `ink_flash_tc` masks with a per-row sliding window and writes a normalized output only (no fixed tail start, no merge with the slab part).
- Ring = 256 + 64 + clamp(prefill_batch, 8, 2048) + 16, was clamped at 512 — the KV store writes every row of a batch at pos % ring BEFORE the attention, so a 2048-row batch overwrote the tail of its first 1519 rows with its own later rows.
- Self-test: three lines in the BasinKV section (score, promote, tile), each the tile kernels against the classic ones.

## Measured vs inferred
- Measured in a CPU emulation of the VERBATIM kernel text, extracted from the committed tree (a fiber a CUDA thread; it passes the existing GPU self-test's scenario within that test's tolerances first): 12288 scores over 36 launches, 0 differ; promote 12 rounds, 3 slab formats, 372 misses, slab/cmap/owner/hand identical; tile 10 chunks x 5 index/slab combinations identical to the classic path, max|out - CPU ref| 0.0066; the same under per-expression FMA contraction.
- Measured there: under CROSS-statement contraction 705 of 12288 scores differ (sphere only in the cases inspected, 1 ulp) and no per-expression fusion reproduces the classic kernel — why =3 is opt-in.
- Measured: whole-crate `cargo check` passes locally (rustc 1.100 on aarch64, the x86_64 AVX2 kernels stubbed in a scratch copy); 38 basin-kernel launches match their kernels' parameter counts; a trial merge onto master 5e82071 (which only added scripts/basin_prefill.ps1) is clean.
- Simulated from the ring formula, not run: 387,544 wrong-key reads a batch a visit at --prefill-batch 2048 with the old ring, 0 with the new one at both tile sizes.
- Inferred, not measured: 32K prefill 61 s -> about 36 s (ZHA's 35 s); the classic scorer is about 0.4 s of it.
- Manager-measured on the card (agent-minmax, 4 Dec 2026, on master `f18abcf` with the ring fix, GPU clock 1,110 to 1,140 MHz): self-test `prefill score` 12,288 of 12,288 exact (0 ulp), `prefill promote` 372 misses identical, `prefill tile` none differ; prefill 16K 21.84 / 21.99 / 29.88 s and 32K 44.98 / 45.06 / 64.02 s in modes 1 / 2 / 0; the texts of 1 and 2 the same at 16K and 32K; KV 204.8 MiB at 16K and 207.2 at 32K, 959 slots; ZHA decode unchanged against master (29.69 against 29.41 tok/s, drafts 390/608 both). The in-stream promote (2 against 1) is not measurable at these sizes.
- The first round failed the promote test on untouched slots (104,448 of 139,264): the test's slab buffers came from unzeroed allocations. Zeroed in the branch; the kernels were right.
- Not measurable inside the owner's thermal stop: the 64K prefill in mode 1 was stopped at CPU 87 C after 71 s. Decode over 64 tokens, single runs: 21.1 / 21.4 tok/s at 16K and 16.9 / 15.8 at 32K (modes 1 / 2), so flatness is not shown by this round.

## Untested risks
- NVRTC has not compiled the four kernels (the text parses as C++17). Tier 0, the new lines: `prefill score ... exact on this card` (a `1 ulp` note = the card contracts across statements, then =3 may flip a rare near-tie), `prefill promote ... identical`, `prefill tile ... none differ` (max about 0.007). Any DIFFER is a defect the emulation did not see.
- The classic scorer stays in the default: about 0.4 s of a 32K prefill, x4 at 64K, x64 at 256K; =3 makes it linear.
- VRAM: +26 MB over the 8 visits at --prefill-batch 2048 (ring 848 -> 2384 cells), so basin_prefill.ps1's KV line reads about 208 MiB instead of 182 with about 8 expert slots fewer; at the default 512 nothing changes.
- =0 differs from master at --prefill-batch 2048 only because the tail is now the right rows; =1 differs from =0 by selection granularity too (64 rows). =1 against =2 must give identical text: set `$env:STRATA8GB_BASIN_PF` before the script for each.
- Decode keeps its own st_swap fence, per token on all 8 basin visits — a cheap first experiment for B.
- Outside this branch: the SWA ring (`let ring = spec.swa + opts.prefill_batch.clamp(8, 512) + 16;`) has the same shape, and the same simulation says 1519 of 2048 rows read overwritten cells at --prefill-batch 2048; falsifier = one 2K prompt, greedy, 512 against 2048.

## Next step
Manager: Tier 0, then basin_prefill.ps1 at =1 with =0 and =2 on the same binary (0 -> 2 is the tiles and the fewer fences, 2 -> 1 the in-stream promote); if the score line says exact, make =3 the default.
