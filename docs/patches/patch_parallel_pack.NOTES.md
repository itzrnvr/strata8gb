# patch_parallel_pack — notes (issue #6, prefill route+pack)

Deliverable: `patches/patch_parallel_pack.json` (1 pair, verbatim `anchor` / `replacement`,
anchors taken from `src/main.rs` of worktree `strata8gb-pack`, branch `wt/issue6-parallel-pack`,
base commit `af2d0e0`, LF line endings).

Scope: **one kernel**, `moe_pack_prefill_kernel` (`src/main.rs:6681`, 58 lines → 71 lines). It is
launched only from the `rows > 8` branch of `eval_rows` (`src/main.rs:13213`, grid `(1,1,1)` ×
`256` threads) and nothing else in the file changes. The decode path
(`route_rows_ring_kernel`, the `else` branch) is byte-identical by construction: the only changed
bytes sit inside that kernel body, proven by cutting the patched span out of the new file and
comparing the rest to `HEAD` byte for byte.

## Diagnosis

Per visit the base kernel does four things in one 256-thread block:

1. count ~2048 picks into `s_cnt[128]` with shared `atomicAdd` — already 256-parallel, cheap;
2. **one thread** (`tid == 0`) walks all 128 experts twice to build the two-start offsets, writing
   `h_cnt_out[e]` on the way;
3. re-walks all picks, `atomicAdd(&s_cnt[e],1)` per pick, writing `pf_rows/pf_wts/pf_eid` —
   already 256-parallel;
4. `__threadfence_system()` so the host may read `h_cnt_out` / `h_hdr_out`.

Step 2 is the only serial part, and it is worse than "128 iterations": `h_cnt_out` is
`h_pf_ids.dev`, a **zero-copy device pointer into pinned host memory**
(`alloc_pinned` → `cuMemHostAlloc(... DEVICEMAP)` + `cuMemHostGetDevicePointer`,
`src/main.rs:678`). So the base kernel issues **128 separate 4-byte writes to system memory from a
single lane**, each preceded by a dependent 8-byte load of `gu_slots[e]` whose result the next
branch needs. Order of magnitude at 1.4 GHz: ~128 × (400–600 cycle load latency, not overlapped
because the `if` needs the value) ≈ 36–55 µs per call, plus store-queue pressure on the PCIe path.

What I can state as measured vs inferred:

* **Measured (by the manager):** `pf_route_pack_ms` = 2.99 s for a 2K prompt, ~7.8 ms per call over
  384 calls (48 visits × 8 chunks).
* **Inferred from the code:** the serial prefix is ~40–60 µs/call ⇒ ~15–23 ms over 384 calls, i.e.
  about **1 % of 2.99 s**. The pick walk is 6144 scattered stores/call; the gather that is queued
  inside the same measured window moves ~9.4 MB/call. None of that adds up to 7.8 ms.
* **Therefore the 7.8 ms/call is very likely not kernel time.** `t_rp` starts before the
  `route_rows_only` launch (`:13194`) and stops *after* `cu_event_sync(ev_swap)` (`:13230`), so the
  figure is a **wall measurement that includes the drain of everything previously queued on
  `st_main`**, plus a 2 MB memset and the gather. Attribution belongs to the barrier, not to the
  pack.

This patch removes the serial work either way (it is the only part that is definitely wrong and
definitely 256-way parallelisable), but do not expect it to move 2.99 s on its own. See
"Next experiment".

## What changed

* Offsets are computed **one thread per expert** (thread `e` owns expert `e`) instead of serially:
  each thread forms `res = (resident && c>0) ? c : 0` and `mis = (c>0 && !resident) ? c : 0`, a
  32-wide `__shfl_up_sync` inclusive scan runs inside each warp, lane 31 publishes the two warp
  totals into `s_scan[warp*2 .. +1]`, and thread 0 does one **8-iteration** exclusive scan over the
  warp totals, writes `s_rt` (resident total) and both `h_hdr_out` words.
* `h_cnt_out[e]` is written by thread `e`, so 128 system-memory words leave as **4 coalesced
  128-byte bursts** instead of 128 scalar stores from one lane.
* `s_off[]` is gone: the scan result is written straight into `s_cnt[]`, which the pick walk then
  consumes as a cursor exactly as before.
* The pick walk is unchanged (`for (idx = tid; idx < total; idx += blockDim.x)`, same `atomicAdd`,
  same three stores in the same order), the count pass is unchanged, `s_cnt` is still 256 entries.
* The trailing fence is now executed by every thread instead of `if (tid == 0)`; the host-visible
  stores are no longer all issued by thread 0, so the fence is made unconditionally strong rather
  than relying on barrier-implies-causality. One `membar.sys` per thread at kernel exit.

## Invariants preserved (byte-compatibility argument)

The output contract is unchanged because **the per-expert offsets are identical integers**, not
merely equivalent: the scan computes the same exclusive prefix sums of the same `res`/`mis` vectors
that the serial loops accumulated. Verified by modelling both schemes in Python (base two-pass
serial vs this scan) over 4000 randomised cases — `n_expert` ∈ {1, 3, 64, 128, 256}, up to 2048
picks, random residency — **0 mismatches**, including `res_u`, `miss_u`.

Given identical offsets and an unchanged walk, every downstream guarantee holds:

* `pf_rows/pf_wts/pf_eid` = `[resident picks | miss picks]`, resident experts ascending from 0,
  miss experts ascending from `res_u`, each expert's picks contiguous and non-decreasing.
* `h_cnt_out[e]` = per-expert pick count for all `e < n_expert` (zeros included), `h_hdr_out[0] =
  res_u`, `h_hdr_out[1] = miss_u`.
* The miss-bank host build (`miss_segs`, `:13250`) accumulates `cnts[e]` in **ascending `e`** and
  assumes exactly that layout — it still matches, because the miss offsets are still
  `res_u + ascending prefix`.
* Resident picks are order-insensitive on the device side anyway (`moe_group_gpu` re-buckets by
  `eid`, `moe_gather_q8` / `moe_scatter_add` address by `pf_rows`), but the order is preserved
  regardless, so intra-expert `delta` accumulation order — and therefore float rounding — is
  bit-identical to the base.
* `__syncthreads()` + system fence + `cu_event_record(ev_swap)` + `kick` + `cu_event_sync` is
  untouched, so the host still reads `cnts`/`hdr` only after the event.

## Risks for the first run (watch these)

1. **`h_hdr` when a resident expert has 0 picks.** The base wrote `h_cnt_out[e] = 0` and `-1` as the
   cursor for those experts; so does this. The ordering guarantee that matters (`h_hdr_out` before
   any consumer reads it) is unchanged, but if a run shows `res_u + miss_u != rows*n_used`, the
   place to look is `res`/`mis` — a zero-count expert must contribute 0 to both scans, and it does
   (`ec > 0` guard).
2. **`n_expert <= 256` is a hard precondition** (shared `s_cnt[256]`). It was already implicit in
   the base (`if (tid < 256) s_cnt[tid] = 0;` plus a serial loop to `n_expert`); the spec default is
   128 (`src/main.rs:9259`). Nothing new, but now the code is explicit about it.
3. **The all-thread fence.** If the pack kernel measures *slower* than before, this is the line to
   revert (`__threadfence_system();` → `if (tid == 0) __threadfence_system();`). I expect no
   difference: the same drain, 8 warps instead of 1.
4. **`__shfl_up_sync(0xffffffffu, …)` requires a fully converged warp.** The scan region has no
   early return and no divergent branch before it, and `blockDim.x` stays 256; do not add an early
   `return`/`continue` above it.
5. **Expect a small win, not 2.99 s** (see above). If the manager's build/test round shows <2 %
   change, that is the predicted outcome, not a failed patch — the sync attribution is the real
   target.

## Deliberately not changed

* **`route_rows_only_kernel` (`:6637`) — left alone.** Its `(rows,1,1) × (32,1,1)` launch is one
  warp per row; re-gridding to 8 warps per 256-thread block would keep the arithmetic
  bit-identical (all `__shfl` are intra-warp, no `__syncthreads`) but does not add parallelism:
  the job is 256 warps either way and is latency-bound on 8 chained argmax rounds, not
  occupancy-bound. `__launch_bounds__` is absent, register use is ~40, so CTA shape is not the
  limit. Not worth the churn in the same commit as the pack; if it ever shows up in a profile, the
  change is 3 lines (warp-per-row inside a 256-thread block + `((rows+7)/8)` grid).
* **Splitting the pick walk across blocks — rejected.** It needs either a second kernel (the
  offsets must exist before any block writes) or a redundant per-block prefix, and per-block
  `atomicAdd` counters would scramble the **intra-expert** pick order, which changes the
  accumulation order of `moe_scatter_add` into `d_delta` (still correct, no longer bit-identical).
  The walk is 2048 picks / 256 threads with 3 stores each — a few µs. Not the cost.
* **Fusing route into pack — rejected.** Fusing would need a grid-wide barrier (or a cooperative
  launch) between routing and packing; with one block the router would run 8 warps for 256 rows
  instead of 256. No CUDA graphs, per project rules.

## Next experiment (on the existing PC, no new hardware, no graphs)

Measure the kernel instead of the barrier, because the 2.99 s is currently mis-attributed:

1. Wrap only the pack launch with a dedicated `CU_EVENT` pair — record `ev_pk0` immediately before
   `moe_pack_prefill` (`:13213`) and `ev_pk1` on the same stream immediately after it — then
   `cuEventElapsedTime(ev_pk0, ev_pk1)` after the existing `cu_event_sync(ev_swap)`. Same for
   `route_rows_only` around `:13202`. Warm-up pass discarded, then one 2K/256-row run with
   `--profile`.
   * If `ev_pk1 − ev_pk0` is tens of µs: the 2.99 s is stream backlog at `ev_swap`. Then the win is
     **not** in this kernel — the next target is removing that barrier (queue the memset/gather
     behind `ev_swap` and defer the `cnts` read to the first point that needs it) or batching the
     384 sync points into one per visit.
   * If it is genuinely ~7.8 ms: the cause must be the system-scope fence or the mapped-host store
     path on this WDDM queue. Next test then is on the same machine: comment the
     `__threadfence_system()` out for a single instrumented run (correctness of that run is not
     trusted, only its timing) and compare; a 2 ms+ delta means the fence is the cost and the fix
     is to move the host-visible words behind the existing event and drop the fence.
2. A/B this patch against `af2d0e0` with the same harness (`v3s_run.py`, `--cpu-max 88`,
   `--ac-policy abort-after:3`, `--no-graphs`) and compare `pf_route_pack_ms` and prefill tok/s.
   Self-tests first: `res_u + miss_u == rows*n_used` per visit, and `pf_rows` covering each row
   exactly `n_used` times.
