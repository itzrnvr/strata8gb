# patch_overlap_iter — prefill miss-bank copy moves off the calling thread (re-targeted)

Deliverable: `patches/patch_overlap_iter.json` — 8 ordered `{label, anchor, replacement}` entries,
verbatim anchors only (no regex), all taken from **`patches/main_pr4_base.rs`** (16812 lines).
Nothing was compiled or run here (control-desk rule); every statement below is read from the source.

Base line numbers below are the *unpatched* base.

## 1. Shape of the change

| # | label | base lines | what it does |
|---|---|---|---|
| 1 | `pool_fields` | 2880–2883 | `PoolShared` gains `bg_finished: AtomicUsize`, `bg_mark: AtomicU64`, `bg_done_gen: AtomicU64` — **reused verbatim** from `patch_pipeline_overlap.json` |
| 2 | `pool_init` | 2895–2898 | their `AtomicUsize::new(0)` / `AtomicU64::new(0)` initialisers — **reused verbatim** |
| 3 | `worker_dispatch_bg_tid` | 2925–2932 | worker loop: a bg generation runs as `call(fp, tid - 1, n_threads - 1)` and bumps `bg_finished`; the last worker publishes `bg_done_gen` — **reused verbatim** |
| 4 | `run_bg_and_bg_done` | 2967–2970 | new `run_bg(&F) -> u64` (never runs `f` on the caller, never waits) + `bg_done(seq)` — **reused verbatim** |
| 5 | `bg_fill_job_closure` | 13226–13247 | `fill_bank(pool, pin, exps)` → one `bg_job: [AtomicUsize; 3]` record + one long-lived `bg_fill` closure + `fill_exps(&[i32])` shard helper; adds `let mut bg_seq` — **re-authored** |
| 6 | `bank0_fill_kick_before_resident` | 13249–13250 | event creation + bank-0 job publication + `run_bg` are hoisted **above** the resident grouped pass (which keeps its `if res_u > 0 { self.cu.kick(); }` at 13276) — **re-authored** |
| 7 | `bank_spin_dma_queue` | 13282–13307 | deletes the old pre-loop "copy bank 0 → DMA bank 0" block; loop head becomes spin `bg_done` → fence → DMA on `st_swap` → `wait_pd` on `st_main` → grouped chain — **re-authored** |
| 8 | `next_bank_fill_kick` | 13337–13354 | the in-loop `fill_bank` + DMA move-out block becomes: `ev_dma[nbank].sync()` → publish job → `run_bg` next bank — **re-authored** |

Entries 1–4 all still occur exactly once in this base (checked), so they are byte-for-byte the
original text; only their targets were re-verified. Entries 5–8 are the re-authoring the
grouped-prefill notes' *collision note* asked for.

Per-bank order after the patch (unchanged launch chain in between):

```
kick bank0 fill (run_bg)  ->  resident pass (queued)  -> kick()
for bi:  spin bg_done(bg_seq)
         if bi >= 2:  wait_event(st_swap, ev_cmp[bank])      // device bank last read at bi-2
         htod_async d_stream_exp[bank] <- h_stream_pin[bank]   (st_swap)
         record ev_dma[bank] (st_swap) ; query st_swap
         wait_event(st_main, ev_dma[bank])
         moe_group_gpu / grouped_mmvq gu / situ_rows / grouped_mmvq dn / moe_scatter_add
         record ev_cmp[bank] (st_main) ; kick()
         if bi+1 < n:  if bi >= 1: sync ev_dma[nbank]        // pin[nbank]'s reader (DMA at bi-1)
                       publish job ; run_bg fill bank bi+1
```

## 2. Lifetime pattern (the sound one, from the original notes §3)

`run_bg` stores `f as *const F` in the pool and workers dereference it later, so the closure must
outlive every dispatch. Therefore:

* **one** `bg_fill` closure is created for the whole prefill block, inside the `rows > 8` branch,
  and lives until the closing brace of that branch — every `run_bg(&bg_fill)` points at that same
  object;
* **one** `bg_job: [AtomicUsize; 3]` record carries the per-bank parameters `(pin_addr,
  bank_index, np)`; `bg_fill` loads them at call time;
* the expert ids come from `banks[bank_index].3` **inside** `bg_fill` (`fill_exps(pin_a,
  &banks[bi_bg].3, tid, nt)`), never from a slice captured per bank — that was the dangling case;
* nothing per bank is ever constructed, so there is no pointer that dies when a dispatch returns.

`fill_exps` is the closure with the `exps: &[i32]` signature the collision note requires; it is the
only place that touches the copy, and it captures five `usize` copies (`exp_stride`, `gu_host`,
`dn_host`, `gu_len`, `dn_len`), never `self` — so the surrounding `&mut self` calls in the loop do
not conflict with it.

`np` is loaded in `bg_fill` and checked with `debug_assert_eq!(…, banks[bi_bg].1)`: it is the third
field of the record as specified, and it also detects a torn job publication (all three stores
happen-before `run_bg`'s release store of `seq`, so a worker that sees the new `seq` sees all
three; a mismatch can only mean the code wrote them in the wrong order).

Why the closure is `Send + Sync` (required by `run_bg`): it captures `&Vec<(usize, usize,
Vec<i32>, Vec<i32>)>`, `&[AtomicUsize; 3]` and `&fill_exps`, all of whose referents are `Sync`.

## 3. Pool semantics — `run` untouched

`bg_mark` holds the `seq` of the last bg dispatch. A normal `run` uses `seq.fetch_add(1)`, i.e. a
generation strictly greater than any bg generation, so `cur == bg_mark` is false for every `run`
task and workers keep `f(tid, n_threads)` with `done`/`sleepers`/condvar exactly as before. Decode
(`rows <= 8`) never calls `run_bg` and is byte-identical (outside-anchor identity, §6).

`run_bg` contract, documented on the method: the closure stays alive until `bg_done(token)`, and no
other `run`/`run_bg` is issued on that pool in between. The prefill block keeps it: exactly one bg
task is ever in flight (the loop spins before publishing the next), and the last iteration queues
no next fill, so the block ends with the pool idle.

Degenerate cases: `n_threads <= 1` runs `f(0, 1)` inline in `run_bg` and returns the current
`bg_done_gen`, so `bg_done(tok)` is immediately true (no hang on a pool with no workers). With the
box's `opts.threads = 11` the copy runs on 10 workers with `nt = 10`, not 11 — the ~9 % isolation
loss is the price of keeping the calling thread free (same trade the original notes §7 measured
next).

## 4. Fence rules — all preserved, only the actor and the moment changed

1. **pin[X] rewrite vs the DMA that read it.** Kept: `ev_dma[nbank].sync()` before publishing the
   next job, gated `bi >= 1`. Indices are unchanged from the base: at iteration `bi` the buffer
   being rewritten is `nbank = (bi+1)&1`, and its last reader is the DMA queued at `bi-1`, whose
   event is `ev_dma[nbank]`. The workers cannot start before `run_bg`, which is after the sync, so
   no worker can overlap that DMA.
2. **device bank X rewrite vs the compute that read it.** Kept, expressed at the DMA point instead
   of one iteration early: `wait_event(st_swap, ev_cmp[bank])`, gated `bi >= 2`. The base wrote the
   same edge as `wait_event(st_swap, ev_cmp[nbank])` gated `bi >= 1` when queueing bank `bi+1`;
   the two are the same event pair, the new form simply queues the DMA later (as soon as the bank
   is filled) instead of at the previous iteration.
3. **compute of a bank waits for its own DMA.** Kept verbatim: `wait_event(st_main, ev_dma[bank])`
   immediately before `moe_group_gpu`.
4. **grouped passes are serialised on `st_main`.** Untouched, so the single `d_moe_groups` table
   consumed-then-rebuilt ordering and the non-atomic `+=` scatter are unchanged.
5. **Endgame.** Untouched: `ev_cmp[last_b].sync()` then destroy both event pairs.

Worth a second look at review: rule 2 is the only fence whose *position* moved. Its gate changed
from `bi >= 1` to `bi >= 2` because the wait now sits next to the DMA it protects, not next to the
DMA of the other bank. If that reasoning is wrong the symptom is a corrupted `d_stream_exp[bank]`
read by the grouped MMVQ of bank `bi` — visible as wrong logits only when `n_batches >= 3`.

## 5. Profile timers (unchanged wiring, changed meaning — as the original notes §4 said)

* `pf_miss_copy_ms` += (a) the bank-0 `run_bg` dispatch (~µs, `tc0`) and (b) the caller's
  `bg_done` spin per bank (`tw` → `copy_ms_local`). It no longer counts the copy itself, so it
  should fall towards the dispatch+spin cost.
* `pf_miss_dma_cmp_ms` is still `t_miss - copy_ms_local` (tail unchanged), so the two still sum to
  the miss-loop wall time and `pf_other` at 11856 stays consistent.
* Bank-0's copy now elapses inside the resident-pass window, so its duration shows up in
  `pf_res_moe_ms`, not `pf_miss_copy_ms`. A falling `pf_miss_copy_ms` with a flat/rising
  `pf_res_moe_ms` is the expected overlap signature.

## 6. Verification performed (no build, no GPU)

* every anchor occurs **exactly once** in `main_pr4_base.rs` (`str.count`), checked both against
  the pristine base and at apply time in order (so entry 7 stays unique after entry 6 inserts a
  second `if n_batches > 0 {` prefix);
* anchor line ranges do not overlap;
* `(replacement.count(x) - replacement.count(y)) == (anchor.count(x) - anchor.count(y))` for
  `{}`, `()`, `[]` on all 8 entries. The base comments carry stray `)` (`// 1) …`, `// 2) …`), so
  the two re-authored comments were worded to keep the same net count;
* a comment/string-aware delimiter scan of the base and of the fully patched file: 0 unclosed,
  0 mismatches in both;
* **outside-anchor identity**: all 8 anchors removed from the base and all 8 replacements removed
  from the patched file leave byte-identical text (866 161 vs 862 060 bytes before stripping), i.e.
  nothing outside the anchors changed — decode path included;
* round-trip: the JSON re-applied to the base reproduces the patched file exactly;
* no `fill_bank`, `np0`, `np_next` and no `pool.run` left in the prefill region; `self.cu.kick()`
  count identical (4) in base and patched.

## 7. Deviations from `patch_pipeline_overlap.json`, and why

* Its entries 5–8 had zero matches / stale text on this tree (that patch targeted
  `main_batch17.rs` with `run_exp_tc!`); they are replaced by entries 5–8 here.
* The trailing `self.cu.kick()` the original added at the end of the loop body is **dropped**: after
  the `ev_cmp` record + kick, the only remaining work in the body is a host `cu_event_sync` and a
  host dispatch, neither of which queues `st_main` work, so a second `cu_stream_query` would be a
  no-op.
* The old pre-loop `if n_batches > 0 { … }` block is removed rather than rewritten: its event
  creation moved above the resident pass (entry 6), its bank-0 fill and DMA moved into the loop
  (entry 7). `np0` and `np_next` were dead locals and are gone.
* `pool.run`-based `fill_bank` no longer exists at all, so a future reader cannot accidentally
  reintroduce the caller-thread copy.

## 8. Constraints honoured

* single file, no new crates (`AtomicUsize`/`AtomicU64`/`AtomicOrd` already imported at
  lines 16–17);
* **no CUDA graphs** — ordering is still events + `cu_stream_wait_event` + `cu_stream_query`;
* decode (`rows <= 8`) byte-identical; `run`'s body, the doorbell thread and the `eligible` paths
  untouched — the only shared edit is the `bg` branch in the worker loop, false for every `run`;
* `spawn_live`'s bell thread uses the same pool (`pool.run` at 9853/9923) and is safe under the
  same pre-existing invariant the base relied on: prefill never rings the doorbell, and the bg task
  is always spun to completion before the block ends.

## 9. What to check first on the PC

1. Build. Two things can legitimately complain, neither is a design problem:
   * borrow checker naming `banks`/`bg_job` — `bg_fill` holds a shared borrow of both for the rest
     of the block; if it fires, the loop is reading `banks` mutably somewhere I did not see;
   * `unused_assignments` on `let mut bg_seq = 0u64;` (its initial value is always overwritten
     before use when `n_batches > 0`). A warning only.
2. One 256-row prefill (not decode), `--no-graphs`, `--cpu-max 88`. `pf_res_moe_ms` /
   `pf_miss_copy_ms` / `pf_miss_dma_cmp_ms` against the last `runs/*.result.json` at the same
   prompt length.
3. If it hangs at the first bank: `bg_finished` never reached `n_threads - 1`. Check
   `self.moe.pool.n_threads()` is 11 (so 10 workers) and that no other task was in flight on the
   pool. `bg_done` is a plain `>=` on a monotonically increasing generation, so a stale generation
   can only make it *return true early*, never hang.
4. Correctness probe for fence rule 2 (§4): a prompt long enough to produce `n_batches >= 3` miss
   banks (i.e. `> 16` miss experts in one layer), and compare the logits of two consecutive
   prefills of the same prompt. A fence error there is data-dependent, so run it twice.
5. Error-path caveat, accepted: if a `?` inside the loop bails (a failed `cuLaunchKernel`), a bg
   task may still be in flight when the block returns. The engine is already dead at that point,
   and the base had the same exposure via `run`, so it is not handled here.

## 10. Next experiments on this box if this lands

* Bank 0's copy is the only one that gets a full free window (the resident pass). If
  `pf_miss_copy_ms` is still non-trivial, the spin is now the serial point — the original notes §7
  items still apply (more banks, or a device-written done flag instead of the host spin).
* With the caller free, `pf_grp_chunk`/`bank_exps` can be re-tuned for launch count without paying
  a host-copy stall per bank.
