# Issue #11 — fused int8 tensor-core MoE (handoff, worker: fusedtc)

## Decisions
- Two kernels per pass (gate/up+SiTU+requant, then down+scatter), not one: the down projection needs the whole
  `n_ff` row of H, i.e. all 2·n_ff gu rows of the expert (2.3 MB), which no block can hold; the reference splits on
  its `GU` flag the same way and passes H on in the int8 layout (moe_fused_iq.cu:82-99, 1306-1390).
- One block = 128 weight rows × ≤64 picks of one expert, 8 warps = (2 row groups × 32 features) × (4 pick groups
  of 16); a warp is the reference's work item, 64 rows (32 features) × 16 routed rows as 4 m16 × 2 n8 tiles,
  `acc[4][2][4]` (moe_fused_iq.cu:82-99, 954-958), fitted to 24 KB smem so 2 blocks/SM.
- Weight blocks are decoded to int8 in shared memory once per (tile, 64-value stage, sub-block), double-buffered,
  80-byte rows so `ldmatrix` builds the A fragments (moe_fused_iq.cu:1119-1147, 1152-1298): one decode per 64
  picks instead of one per group of ≤8 — the ~54x weight re-read becomes ~1-2x.
- The products are `mma.sync.m16n8k32.s8` with C = 0x4B400000 and `as_float(D) - 1.5*2^23` for the exact int dot
  (moe_fused_iq.cu:3-21, 76-78, 326-337); `|sum| ≤ 32·127·127 < 2^22` holds for all three of our formats.
- `grid = (row tiles, expert table, 64-pick chunks)`: the table is the pack's own (`d_pf_sort` cnt/off, `eid_tab`
  null) for the resident pass, the window's (`d_bank_gu`/`d_bank_dn` + `d_eid_ids` as global ids) for the miss pass:
  one kernel for both loops, no new scratch, no 768-pick slicing (that was `moe_group_gpu`'s group table). Resident
  is 2 launches for 16 k picks where it was 44.
- The flush is `__fadd_rn(acc, __fmul_rn(d_w·d_x, dot))` per 32-value block in ascending K, not an fma — bit-identical
  to `mmvq`'s `acc += dw*dy*sumi` (int sums are exact in any order), so gu/SiTU/requant can be diffed byte-for-byte.
- B fragments from 4-byte words, not `ldmatrix`, and no activation staged: our activation block is the Q81Block
  (36 B, 4-byte aligned where `ldmatrix` wants 16), shared by 8 warps through L1 (~1.7x) — the one structural
  departure from moe_fused_iq.
- `atomicAdd` for the down scatter — `moe_scatter_add_kernel`'s `+=` loses one of two picks of a row from different
  experts, and the pack only keeps a row's picks apart inside a launch segment.
- The grouped-MMVQ launches stay behind `fx_ok` (types 21/6/20, n_embd%256, n_embd%128, n_ff%64) so another model's
  expert format keeps the old path instead of writing zeros; one print says when it is off.

## Measured vs inferred
- Manager-measured (base 2d246af): prefill 9.17 s, miss_copy 2.6 ms, miss_dma+TC 51.5 ms, MoE compute ~7 s, dense
  1.53 s. This change targets the 7 s only.
- From the tree: n_embd 2304, n_ff 1152, n_expert 128, n_used 8, 48 layer-visits/chunk (6+12·3+6) → 16384
  picks/visit × (2304·2304 + 2304·1152) MAC = 130 G MAC/visit = 6.26 T MAC per 2K chunk.
- Per-op: Sm86 int8 tensor = 1024 MAC/cycle/SM = 87 T MAC/s; dp4a = 512 MAC/cycle/SM = 43.5 T MAC/s. The 7 s is
  0.9 T MAC/s = 1% of the mma pipe, 2% of dp4a — neither pipe was the limit.
- Estimated: a block-stage (128 rows × 64 picks × 64 K) needs 128 mma / 4 partitions × 16 cycles = 512 tensor
  cycles, and its 49 k float ops (3 per output per 32 values) fit under that on the same 4 schedulers; the weight
  traffic, 2·(2.28 MB gu + 1.01 MB dn) per expert × 128 = 845 MB/visit, is 1.9 ms at 448 GB/s. Expect 3-5 ms/visit
  → 150-250 ms for the 6.26 T MAC, i.e. prefill ~2.3-2.7 s ≈ 760-880 tok/s.
- Nothing was compiled or run (no GPU, no Rust toolchain here); the kernel text was only syntax-checked against stubs.

## Untested risks
- 24 576 B static shared memory + `__launch_bounds__(256, 2)`: if NVRTC or `cuModuleLoadData` refuses it, Tier 0
  dies at module load with the NVRTC log — no silent path.
- A wrong sub-block scale or a swapped D column gives plausible but shifted numbers. Tier 0's MoE self-test runs
  `moe_ids_mmvq`, not these kernels, so the signal is Tier 1 text; then dump `d_moe_situ_q8` and diff against the
  old binary — gu is bit-identical by construction if the mapping is right.
- The delta's accumulation order changed (atomics, and the old path raced), so Fibonacci text may move in the last
  bits — a numerics call for the owner, not evidence the port is broken.
- `gz` is the per-segment max of cnt/64 from the host read-back counts; an under-count would silently drop an
  expert's tail picks (text drift, no crash). The mma geometry is hand-checked against moe_fused_iq.cu, not run.

## Next step
Tier 1 with `--profile`: if prefill lands near 2.5 s, time the two launches separately (separable submits) and, if
gu is over ~120 ms, fold the 64-pick chunk into `grid.y` — it is `grid.z` today, so an expert's second chunk
re-reads its weights from VRAM instead of L2. That is the ~1.5x this tiling leaves behind.
