# patch_pipeline_overlap — prefill miss-copy moves off the main thread

Target: `strata8gb/main_batch17.rs` (read-only base). Patch file:
`patches/patch_pipeline_overlap.json` (8 edits, anchors verified to occur exactly once).
Nothing here was compiled or run on this Mac (control desk rule). Every number below is either
read from the source or marked as a hypothesis to be measured on the PC.

## 1. The stall this removes

In the `rows > 8` prefill branch (`eval_rows`, `if rows > 8` at line 13082):

* `fill_bank` called `pool.run(|tid, nt| ...)`, and `WorkerPool::run` executes `f(0, n_threads)`
  **on the calling thread** before it spins on `done < n_threads - 1`.
* The calling thread is the one that queues every kernel (all launches use `self.cu.st_main`).
* So for the whole duration of a bank copy the host is either copying or spinning, and nothing is
  queued. On WDDM a host that stops submitting does not keep the GPU fed (no graphs allowed on this
  PC), so `st_main` drains mid-copy and the GPU idles between banks.

The fix: the copy becomes pool-only work, the main thread keeps queueing.

## 2. Pool change (`mod quant`)

`PoolShared` gains three atomics:

| field | meaning |
| --- | --- |
| `bg_finished: AtomicUsize` | workers that finished the in-flight `run_bg` task |
| `bg_mark: AtomicU64` | the `seq` generation that belongs to a `run_bg` task (0 = none) |
| `bg_done_gen: AtomicU64` | generation of the last `run_bg` task that fully finished |

New API (`impl WorkerPool`), inserted next to `run`:

```rust
pub fn run_bg<F>(&self, f: &F) -> u64 where F: Fn(usize, usize) + Send + Sync
pub fn bg_done(&self, seq: u64) -> bool
```

* `run_bg` publishes `task_fn`/`task_ptr`, sets `bg_mark`, then `seq.store(old + 1)` and returns
  that generation as the token. It never calls `f` on the caller and never waits.
* Workers recognise a bg generation by `cur == bg_mark` and then invoke the task as
  `call(fp, tid - 1, n_threads - 1)`, i.e. worker `tid` 1..=10 becomes logical shard 0..=9 with
  `nt = 10`. A normal `run` generation never equals `bg_mark`, so `run` keeps `f(0, n_threads)` and
  its spin-wait **unchanged** (the existing `done`/`sleepers`/condvar path is untouched; the only
  edit inside the worker loop is the `bg` branch).
* Publication: worker writes its copy, `bg_finished.fetch_add(AcqRel)`, the worker that reaches
  `n_threads - 1` does `bg_done_gen.store(cur, Release)`; the caller's
  `bg_done_gen.load(Acquire) >= seq` therefore sees all shards' stores (release chain through the
  RMW).
* `n_threads <= 1` fallback: `f(0, 1)` inline and a token that is already satisfied, so no caller
  can hang on a pool that has no workers.

Contract the caller must keep (documented on `run_bg`): the closure must stay alive and unmoved
until `bg_done(token)` is true, and no other `run`/`run_bg` may be issued on that pool in between.

## 3. Prefill pipeline (`eval_rows`)

Was: `fill_bank` bank 0 (host-blocking) → DMA bank 0 → resident experts → per bank {compute bank,
then host copy of the next bank, then DMA}.

Now:

1. `fill_bank` is replaced by one closure `bg_fill` whose miss range travels in
   `bg_job = [pin_addr, seg_start, seg_count]` (three `AtomicUsize`). One closure for both banks,
   alive for the whole block, so the pointer handed to `run_bg` never dangles.
2. Bank 0 is dispatched with `run_bg` **before** any bank compute is queued and before the DMA.
   It fills on the 10 workers while `st_main` runs the resident experts.
3. A `self.cu.kick()` right after the resident-expert loop so WDDM starts that work now, not at the
   next host sync.
4. Per bank `bi`:
   * spin `bg_done(bg_seq)` — only waits, never copies;
   * queue the bank DMA on `st_swap`, fenced by `ev_cmp[bank]` (the compute that last read that
     device bank, two batches back) — same fence the old code applied, just expressed against the
     bank being written;
   * `cu_stream_wait_event(st_main, ev_dma[bank])` then the bank's TC compute, then
     `event_record(ev_cmp[bank], st_main)`, then `kick()`;
   * if another bank follows: `ev_dma[nbank].sync()` (pinned buffer must be free), fill the job
     atomics, `run_bg` the next fill — the copy runs while this bank computes;
   * `kick()` again at the end of the body.

Event names and roles are unchanged (`ev_dma[2]`, `ev_cmp[2]`, `ev_pd`/`ev_pc` create,
`wait_pd`, `wait_pc`, `ev_pd_s`, `ev_pc_r`); the first record still uses the `ev_pd_n` label because
the record now lives inside the loop.

Dependencies, checked pair by pair:

* fill `pin[X]` only after the DMA that read `pin[X]` completed (`ev_dma[nbank].sync()`, gated
  `bi >= 1`, which is exactly the DMA queued one iteration earlier for that bank);
* DMA into `d_stream_exp[X]` only after the compute that read `X` finished (`ev_cmp[X]`, gated
  `bi >= 2`; the first two DMAs have no predecessor by construction);
* compute of a bank only after its own DMA (`wait_pd` on `st_main`), which is the original protocol.

## 4. Profile-timer semantics (changed on purpose, read before comparing runs)

* `pf_miss_copy_ms` was "time the main thread spent copying". It is now "time the main thread spent
  **waiting** for a copy it no longer does" (the `bg_done` spins) plus the few µs of bank-0
  dispatch. The part of the copy that is hidden behind GPU work is no longer counted as copy time,
  so this number should drop towards 0 as the overlap starts working.
* `pf_miss_dma_cmp_ms` is still `t_miss - copy_ms_local`, so the two still sum to the miss-loop wall
  time and `pf_wall_ms - (...)` at line 11811 stays consistent.
* `pf_res_moe_ms` now includes the bank-0 copy only through the `kick`/launch path; a rising
  `pf_res_moe_ms` with a falling `pf_miss_copy_ms` is the expected signature of overlap.

## 5. Constraints honoured

* single file, no new crates, no new deps (`AtomicUsize`/`AtomicU64` already imported);
* **no CUDA graphs** — nothing captures, replays or references graphs; ordering is still
  events + `cu_stream_wait_event` + `cu_stream_query` (`kick`);
* decode path (`rows <= 8`) byte-identical: `run`'s body, the doorbell thread and `eligible` paths
  are untouched; the only shared change is the `bg` branch in the worker loop, which is false for
  every `run` task;
* the bell thread's `pool.run` (spawned at 9719) is safe by the existing invariant: prefill never
  rings the doorbell, and prefill's `run_bg` is always awaited before the block ends, so two
  dispatchers never overlap.

## 6. What to check first on the PC

1. Build (`build2.ps1`) — the riskiest construct is the closure lifetime:
   `bg_fill` must outlive every `run_bg`, which holds because `bg_seq` is spun to completion inside
   the same block. If the borrow checker complains, the message will name `bg_job`/`miss_list`.
2. One 64-row prefill via the harness (`v3s_run.py --max-new 512`), `--no-graphs`, `--cpu-max 88`.
   A hang at the first bank means `bg_finished` never reached 10: check `n_threads` of
   `self.moe.pool` (`opts.threads.max(1)`, 11 on this box).
3. Compare `pf_res_moe_ms`, `pf_miss_copy_ms`, `pf_miss_dma_cmp_ms` against the last
   `runs/*.result.json` before the patch — same tag, same prompt length.

## 7. Next experiments if this lands (on the same 8 GB box)

* Shard count: the copy now has 10 threads instead of 11 (about 9 % less copy bandwidth in
  isolation). If `pf_miss_copy_ms` is still the dominant term, try `nt` = `n_threads - 1` replaced by
  a `bg_shards` argument that keeps the main thread out but lets 11 workers run (needs a pool of 12).
* Third bank: `stream_bank_exps` and `d_stream_exp[2]`/`h_stream_pin[2]` — with the copy overlapping
  GPU compute, a deeper pipeline hides the `ev_dma[nbank].sync()` host stall, which is now the
  largest remaining serial point in the loop.
* Replace that host `ev_dma[nbank].sync()` with a device-written flag in mapped host memory (the
  file already uses 512 B mapped-host count buffers) so the host never blocks inside the loop.
