# Issue 79 — the ring store split from the row work; long prefill batches tiled (agent-minmax)

## Decisions
- Tile inside the batch, neither cap it nor enlarge the rings: no VRAM at any batch size. Rings sized for 2,048 rows are
  102 MiB (sliding window) + 25.5 MiB (ZHA), about 30 expert slots, and no measurement says 512 rows prefill as fast as 2,048.
- Two kernels, each one half of `ink_qkv_kv_big_kernel` verbatim: `ink_qkv_kv_norm_kernel` (the row work) and
  `ink_qkv_store_tile_kernel` (the store), 128 threads as before, so `block_sum` keeps its summation tree and every
  stored byte is the old one.
- Below the hold (`VisitKv::ring_hold`) it is master's path, launch for launch: the default batch (512), Studio (64) and
  decode never enter the new code.
- A ZHA visit stores per prompt pass (256 rows) or per 8-row tile. Its leaves and chunk summaries need every row
  normalised before any pass runs, so the store moved, not the row work.
- BasinKV is refused above its hold, not tiled: its prompt loop is PR #77's region, and #77's larger ring lifts the refusal.
- `STRATA8GB_RING_TILED=0` is the enlarged-ring alternative, kept as the A/B.

## Measured vs inferred
- Measured on the PC's CPU, nothing on the GPU: `cargo check`; the engine's CUDA source through NVRTC 12.8 and ptxas with
  the engine's own options (`scripts/nvrtc_check.py`, no driver loaded; it caught a `const float*` error in the first
  store kernel); 205 launch argument counts against kernel parameters (`scripts/launch_check.py`), 0 mismatches;
  `scripts/guard.ps1` with a Python sleep for the engine (`scripts/guard_test.ps1`: quoting, budget kill, thermal kill).
- Read from the code, not run: the hold is `clamp(pb, 8, 512) + 17` rows for the sliding-window ring whatever the window
  size, and 530 for ZHA's (256 keys rounded down to a chunk), so 1,519 of 2,048 rows read overwritten keys at 2,048. The
  handoff's "cap at 1,536" would leave 1,007 of them wrong.
- Inferred: the tiled attention equals one store on a ring that cannot wrap bit for bit (same kernels, same values at the
  same positions); a tile costs nothing measurable (4 launches instead of 1 a sliding-window visit at 2,048 rows).

## Untested risks
- The self-test (2b) has never run. `CUDA ring store` must print 0 and 0 for five formats, `CUDA ring tiles` 0 for two
  kernels, `CUDA ring wrap` more than 0 rows. Any other number is a defect.
- The tiled path's first run is the 2K prompt at 2,048: `[strata8gb] prefill: a batch of 2048 rows on a ring that keeps
  528` must be on stderr once, and absent at 512 and with `STRATA8GB_RING_TILED=0`.
- `scripts/ring_round.ps1`: b512 against b2048 must agree per layer up to rounding (largest relative difference under
  3e-3), at `--max-context` 4096 and 32768. The same round on master shows the bug.
- Tiled against enlarged rings is compared up to rounding, not bitwise: the larger rings hold about 30 experts fewer, and
  which experts sit on the card moves the text by itself. The bitwise proof is the self-test.
- `test_round.ps1` now runs everything through `guard.ps1`; that path has parsed and its parts are tested, not run whole.

## Next step
- The owner's OK for the GPU, then `ring_round.ps1 -Branch master` (the proof: two 2K runs), then
  `ring_round.ps1 -Branch wt/issue79-ring-tiles -Long`. Merge on: the ring lines pass, b512 and b2048 agree up to rounding
  at both contexts, the 2K prefill within noise of master's.
