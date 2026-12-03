# Issue #37 — fused int8 TC MoE towards the hardware rate (handoff, worker: moetc)

## Decisions
- Report first, own commit — safe, and `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` is the only way to see a spill; the port never had it (`src/main.rs:9219` method, FFI at `:319`/`:479`, print at `:13027`).
- Grid is now `(row tiles, 64-pick chunk, expert)` at all four launches (`:14797,14805,14859,14885`; body `:5938,5941`) — the chunk varies second, so one expert's chunks are dispatched in one streak and chunks 2..n read its weight bytes from L2 instead of re-reading them from VRAM (the port's own next-step, issue11-fused-tc.md).
- Weight bytes are fetched one stage ahead of the unpack: `fx_decode` split into `fx_fetch` (`:5845`) + `fx_unpack` (`:5872`), `rnext` held across a stage (`:5981`). The reference loads a stage's blocks ahead of `put()` (moe_fused_iq.cu:1119-1147, 1152-1298) because these reads are a 16-row-stride gather; before, they were issued just before `__syncthreads` and every warp waited out the whole latency there, once per stage (36 stages/block).
- Arithmetic untouched — same `mma.sync.m16n8k32` with C = `0x4B400000`, same `__fadd_rn(acc, __fmul_rn(p, dotf(d)))` per 32-value block in ascending K (`:6048`), so gu/SiTU/requant and the delta stay bit-identical; the split was proven equal on the host (below).
- L2 prefetch moved s+2 → s+3 (`:6067`): the real load now covers s+2, so the hint covers the stage after.
- Shape/pipeline kept at the reference's 128 rows x 64 picks, 8 warps (2 wf x 4 pick groups), 80-byte rows, 24 KiB tile, `__launch_bounds__(256,2)` (`:5804,5806,5810`, `:6147`): with an 80-byte stride the 8 rows of an `ldmatrix` 16-byte read hit 8 distinct 4-word bank groups, i.e. all 32 banks exactly once — conflict-free.

## Measured vs inferred
- Verified in the tree, not inferred — live state per thread: `acc[4][2][4]` 32 floats (`:5970`, irreducible: it is the tile's output), `dx` 8 (`:6013`), `bq` 4 (`:6027`), `a` 4 + `q[8]` + `dw` 9 transient, `FxRaw` 6 now live across the stage, plus ~35 of pointers/indices → peak ~80-96 of the 128 regs that `(256,2)` allows. The split adds 6 to the old 74-90; it does not add a spill source of its own.
- Verified by host equivalence test (not on the GPU): old `fx_decode` vs `fx_fetch`+`fx_unpack`, random buffers, IQ3_S/Q5_0/IQ4_NL, 16/8/8 sub-blocks x 400 buffers → 102,400 code words and every `dw` bit-identical. Whole `fx_*` region also passes `clang++ -fsyntax-only -Wall -Wextra` against stubs, 0 diagnostics.
- Inferred, not measured: per visit gu+dn demand 1.73 GB of weight bytes at gz≈2 (0.87 GB with chunk-major reuse) for 130 G MAC; measured 13.5 ms = 128 GB/s, i.e. a third of DRAM peak, so the span is latency/issue-bound, not bandwidth-bound — which is what the two changes attack. Nothing was built or run here (worker rule).

## Untested risks
- +6 live registers: if the report shows `local>0` the fetch is a suspect, but so is the old tile — read `local` before blaming either; `local=0` says the cap was never the problem.
- The grid win rests on blocks being dispatched in linear order (x fastest, then y, then z). The guide does not promise it. If the span does not move, test the grid commit alone (`2c1c33f`) before touching the decode commit.
- Cold L2 on the first visit remains; the reuse shows from a chunk's second chunk and from later visits of the same layer.
- `gz` is the max over the launch, so an expert with fewer chunks now leaves trailing empty blocks inside its own streak (3 loads each, cost unmeasured — it is dispatch, not bandwidth).
- Both kernels and all three formats changed code; the manager's Tier 1 prose gate is the numerics gate, and Tiers 0/1 both run on 3 kernels x 4 launches.

## Next step
- Read the report line first: if `local=0` and regs ≈ 90-100, the next lever is occupancy — `__launch_bounds__(256,3)` (85-reg cap, 24 KiB x 3 = 72 KiB of 100 KiB) so three blocks cover each other's barriers; if regs = 128 with `local>0`, split the block instead (4 warps x 32 picks). If the span is still > 6 ms after that, the remaining structural gap to the reference is its cp.async ring for the raw weight bytes (4 stages deep) — ours decodes straight from a plain gather.
