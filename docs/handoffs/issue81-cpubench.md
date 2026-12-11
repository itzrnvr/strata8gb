# issue81-cpubench — `--cpu-bench`: is the CPU expert path arithmetic-bound or RAM-bound?

## Decisions
- **What the switch does**: `strata8gb.exe --cpu-bench [quick]` (main.rs `main()`, first arg check, before the
  `--qwen4` and model/GPU paths) runs `qwen4_cpu_bench::run` and exits. No model file, no GPU, no env var. Engine
  behaviour is unchanged when the switch is absent: the changes are one module file (`src/qwen4_cpu_bench.rs`),
  its `mod` line, and the switch arm. No new crate dependencies.
- **What it measures, in one run**: (1) `moe` — the engine's own `qwen4_cpu::moe` on made-up experts with the
  model's real shapes/types (blocks 0-23: gate/up IQ4_XS, down Q4_K; blocks 24-39: gate/up Q4_K, down Q5_K;
  gate/up = 512 rows x 2048 weights, down = 2048 rows x 512); sweep E={1,2,4,8,13,18,26,40} x R={1,2,8} x
  T={4,6,8,10,12,16}, quick = E{4,13,26} x R{2} x T{8,16}; (2) `read` — the same bytes touched line-by-line in
  moe's own work split (16-row gate/up items, 32-row down items) at each T; (3) `copy` — the same bytes copied to
  a scratch buffer at T={1,2} (the promotion ring's shape, one contiguous expert region per item).
- **Order of the run** (`run_order`; every point of the grids stays): T=8 opens the thread loop of the `moe` and
  the `read` pass, the largest R opens the `moe` pass, E=40 opens every expert loop, and the rest keep their order.
  The key point comes first because a run that the 20 s limit ends early still has the two RAM rates: the first
  point of a full run is the point of `moe_E40_T8_gbps`, and its `read` point follows that thread block, before
  any other thread count. `quick` keeps its old order: its T=8 is already first, it has one R and no E=40.
- **Threads**: the engine builds its pool with `SpinPool::new(nt)` (unpinned, `nt` from `QWEN4_CPU_THREADS`,
  default 8); the thread count is an argument, not a constant, so the bench builds one `SpinPool::new(T)` per
  T. `SpinPool` was not touched. Worker `tid` is pinned only via `new_pinned(n, step)` (Windows
  `SetThreadAffinityMask`, CPU `tid*step`, tid 0 = caller unpinned) — the engine does not use it.
- **Pairs**: R `CpuExpert` entries per expert sharing that expert's weights, row-major (`x: s / k`), like
  `src/qwen4.rs` builds them. `moe` shares one read of the weights per distinct expert, so bytes/call = E x
  expert bytes; `run` removes `QWEN4_NO_CPUSHARE` at start so nothing in the shell can flip that path.
- **GB/s def** = bytes read per call (E x per-expert bytes: 1,703,936 for blocks 0-23, 1,900,544 for 24-39)
  / median call time; 20 timed calls after 3 warm-ups; median. Each point prints
  `[cpubench] kind=moe E=13 R=2 T=8 pairs=26 us_call=… us_expert=… gbps=…` (read/copy print `R=0`:
  rows do not apply there). Lines after the points: `[cpubench] budget_stop` (only when the 20 s limit
  ended the sweep: it stops at the next loop top, and the lines of points that were not measured say
  `n/a`), then the summary — best moe GB/s, best read GB/s, `moe_E13_T8_gbps` (best R),
  `read_over_moe_E13_T8` (the ratio), `moe_E40_T8_gbps` (largest measured R) and
  `read_over_moe_E40_T8` (same R) — then `logical_cpus` (available_parallelism) — nothing else about the machine.
  **The RAM rates are `moe_E40_T8_gbps` and `read_over_moe_E40_T8`**: 40 experts are 72.1 MB of weights, more
  than the 16 MB level-3 cache holds, while the four earlier summary lines pick the best rate of any point and
  the review of 7 Dec found theirs at E of 8 or less (1.7 to 14.4 MB), which sits in that cache and measures
  cache speed.
- **Weights**: random payload bytes (deterministic xorshift64), f16 scale bytes written sane (d=2^-9, dmin=2^-10,
  the engine's own ignored `bench_cpu_moe` does the same: random scale bytes give denormals/NaN that hit slow FP
  paths). Activations: random f32 in [-1, 1]. Outputs are never inspected (NaN-robust: nothing asserts on them).

## Exact command for the PC (CPU checkout; no GPU, no window needed, ~150 MB RAM, all cores busy ~10 s)
```
strata8gb-q4/ps.sh q_build_cpu.ps1 -Branch origin/wt/q4-cpubench      # build in the CPU-only checkout
D:\strata8gb-cpu\target\release\strata8gb.exe --cpu-bench > cpubench_full.txt   ; ~8-12 s, 208 lines
D:\strata8gb-cpu\target\release\strata8gb.exe --cpu-bench quick        ; sanity run, 18 points, ~2 s
strata8gb-q4/ps.sh q_test_all.ps1 -Branch origin/wt/q4-cpubench       # cargo test: 7 new tests + the old ones
```
Run it with the engine idle (the bench does not touch the GPU but loads all cores; `SpinPool` workers park
3 ms after the last call, so nothing lingers).

## How to read the table — and what says "arithmetic" vs "RAM"
- `us_expert` is directly comparable to the engine's measured ~78 us/expert (12.8 ms / 163 experts at 2 rows,
  39.8 ms / 508 at 8 rows). 40 experts at R=2, T=8 should land near ~3.1 ms/call if the bench reproduces it.
- `read` at the same E and T is the practical RAM-read rate of that byte pattern. Compare with `moe` at the same
  E and T (the summary ratio does it at E=13, T=8):
  - **moe ≈ read (ratio ≤ ~1.2) → RAM-bound**: the dots already read DRAM as fast as a plain walk; a better
    kernel buys little — the fix is fewer/faster bytes (bigger expert store, better promotion).
  - **moe << read (ratio ≥ ~2) → arithmetic-bound**: DRAM has the headroom the kernel does not use; a better dot
    kernel is worth writing. Example numbers: read 40 GB/s vs moe 22 GB/s at T=8 -> ratio 1.8, arithmetic-bound.
- The R sweep separates the two further: **same bytes, R times the dots** — gbps falling as R rises (1 -> 8) means
  the arithmetic per dot is the cost; gbps flat in R means the DRAM read dominates.
- `copy` (read-side rate; its traffic is 2x the printed bytes) is the promotion ring's per-slot copy rate to
  compare with PCIe's ~14-16 GB/s: a copy clearly faster than PCIe means promotion into VRAM is bounded by the
  bus, not by RAM.

## Measured vs inferred
- Measured (mac, dot_ref fallback via a stand-in scratch crate): 9 tests pass — tensor sizes equal the block
  layout (1,703,936 / 1,900,544 bytes; caught one real bug: up/down scales first landed on the gate tensor),
  sweep points = spec (208 full / 18 quick), line format exact, read_pass covers every byte once, copy_pass
  copies every byte at T=1 and T=2, `moe` runs without panic on the made-up experts, engine's own
  `cpu_dots_match_dequant` and `spin_pool_runs_all` still pass. `cargo check --target x86_64-pc-windows-msvc
  --tests`: 0 errors, 16 warnings (the base count, none from this module).
- Measured after the review of 7 Dec (same stand-in crate, `untracked/cpubench-selftest`): 14 tests pass — the
  7 of this module, 5 new ones (the RAM lines at E=40 T=8 take the largest measured R; a sweep without that
  point gets `n/a` and takes no number from another E; the summary after a budget stop, and only the stop line
  with no point; a zero budget stops before the first point and is not an error; the order of the run puts the
  RAM-rate point's values first and leaves `quick` as it was) and the engine's 2.
  `run` end to end on the mac (release build): in full mode with a 6 s budget the sweep stopped at 40 of 208
  points (the T=8 block, then the first row pass of T=4) and the summary held `moe_E40_T8_gbps=2.0 (largest
  measured R=8)` and `read_over_moe_E40_T8=22.74 (largest measured R=8)` (20.79 in a second run); with
  300 ms only the first point (`moe E=40 R=8 T=8`) was measured: the `moe` line held its number, the ratio
  line said `n/a`.
  Stops seen in `quick` (debug build, scalar fallback: after a moe point and at the top of the read loop; release
  build with 2.4 s and 2.46 s budgets: in the copy pass): every stop printed `budget_stop` once, then the
  summary of the points measured so far, and returned `Ok`; a complete run prints no `budget_stop` line. A zero
  budget printed the plan line, `budget_stop` and `logical_cpus`, nothing else. Windows type-check as above:
  0 errors, 16 warnings.
- Inferred (not run anywhere): all timing. est_seconds assumes ~20 GB/s moe, ~30 read, ~12 copy; the 25 s budget
  is from the arithmetic floor (~2 weights/cycle/core, R=8 worst case ≈ 12 s) with thermal margin.

## Untested risks
- AVX2 dot timings on the real PC (this mac has no AVX2; the plumbed run used dot_ref). Numbers on the PC may
  differ per point, but every part the numbers flow through (moe, SpinPool, split, printing) is engine code.
- The bench takes 16 unpinned spinning/parking threads: if the owner's engine generates during the run, both
  the run and the engine slow each other. Windows scheduling variance shows as medians, not outliers.
- If the PC's RAM goes slower than the estimate (thermals), the run exceeds est_seconds but the 20-call spec
  per point stands, until the 20 s limit (`BUDGET` in the module) stops the sweep at the next loop top; a point
  that has started runs to its end. The run measures the points of the two RAM lines first (the whole T=8 block;
  by the rates behind `est_seconds` about 1 s on the target PC, not measured there), so every stop after that
  block leaves both RAM lines with their numbers. Only a stop inside it, before its `read` point of E=40, prints
  `n/a` on the ratio line. The order of the point lines in a full log differs from the logs before this change:
  compare points by kind, E, R and T. `--cpu-bench quick` has no E=40 point at all, so its two RAM lines always
  say `n/a`.

## Next step
Run `--cpu-bench quick`, then full. If the ratio at E=13 T=8 comes out ≥ ~1.5 (read clearly above moe and R=8
below R=1), open the dot-kernel issue (wt/q4-cpudot) with a measured target: close the gap between moe gbps and
read gbps at T=8; if the ratio is ≤ ~1.2, spend the effort on the expert store and promotion instead.
