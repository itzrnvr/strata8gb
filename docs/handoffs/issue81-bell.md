# Issue #81 — the bell on the Qwen4 hybrid MoE (the wait for the routing result)

Branch `wt/q4-bell`, base `wt/q4-hybrid8` `5814944`. A port of the Inkling bell of `src/main.rs`: `ExpertBell` (5264), its CUDA mirror
(7340), the pinned buffers and `d_seq` (16090), `route_rows_ring_kernel` (8955), the wait in `bell_sum_fixed_kernel` (9076), the host
loop (16482). Behind `QWEN4_BELL=1`: the load line says `bell on (QWEN4_BELL=1)`. Off, the path is the one before. Line numbers: `src/qwen4.rs`.

## Decisions
- **The bell** (`Q4Bell`, `:331`, `:4186`: pinned, mapped, a cache line a flag): `ring`, `ack`, `abort_flag`; `layer`, `n`, `rows`, `late`;
  `e[64]` (the expert of job j), `w[64]` (its routing weight: the card weights the row, the host never reads it), `row[64]` (the job's
  pair s: its row of `hout`; its row of `x` is s / k). Device words: `d_seq[0]` the ring counter (never 0), `d_seq[1]` the ring that awaits
  an answer (0: none), `d_mask` the 64-bit mask of CPU pairs.
- **`q4_tab_bell`** (`:9070`, one block of 256, right after the router): threads `s < pairs` read `ids[s]` and the layer's
  `slots[ids[s]]`; thread 0 builds the mask, the job list in pair order (lowest first) and the list of rows with a miss; all threads copy
  those rows to `hx`; system fence, barrier; `d_mask`, `layer`, `n`, `rows`, fence, `ring`, fence, `seq[1]`. No job: `d_mask = 0`,
  `seq[1] = 0`, no ring. **The table state is the device table's**, in stream order: what the expert kernels see, and what `snap` held.
- **The wait**: `q4_moe_post_norm_hb` (`:4204`, the fused combine) and `q4_import_rows_bell` (`:9045`). Thread 0 spins
  `while (ack != seq[1] && !abort_flag) { __nanosleep(500); __threadfence_system(); }`; a barrier and a system fence; the mask from
  `d_mask`; the rows read volatile. The old two kernels keep their text. **Not in the Inkling pattern: a bound.** After one second
  (`%globaltimer`, `:4176`) the card goes on and sets `late`; the engine thread fails at its next hybrid layer (`bell_failure`, `:784`),
  where an endless spin (a thread gone or stuck) would have met the Windows watchdog.
- **One layer, in order**: router; `q4_tab_bell`; kick (`:11223` to `:11237`). Engine thread on: the expert kernels of the GPU-held pairs,
  the combine, a second kick (`:10351`: those were queued after the first flush; alone they reach the card with the next layer's ring),
  the next layer. Card: expert kernels, then the combine waits. Bell thread: `ring`; the CPU job; `ack = r`.
- **The bell thread `q4bell`** (`:937`, the Inkling loop: spin, yield after 250,000 turns, sleep 500 us). `answer` (`:877`): `bell_jobs`
  (`:828`) checks the ring; `cpu_expert` (`:852`) builds the list `r_moe_tab` builds today (one function for both threads, `:11320`);
  `qwen4_cpu::moe` on `pool` and `scratch`; rows s of `hout`; release fence; `ack`; then the bookkeeping, off the card's path.
- **The bookkeeping is split.** The thread: `admit` (`admit_in`, `:811`), `pending`, the profile counters. The engine thread in
  `r_moe_tab` (`:11277`), under its cache lock: `peek` for the ids the thread hands over in `touched`. Without it `reserve` would evict
  in promotion order. **`cm.poll` stays on the engine thread**: it calls the driver and writes the mirror there, and one writer keeps
  mirror and table in step.
- **Who touches what.** Engine thread: the mirror, `q4_tab_set`, `pending` and `touched` (takes); `pool`, `scratch`, `hout` only behind
  a stream sync, which cannot pass a combine that still waits. Bell thread: `ack`, `hx` and `hids` (reads), `hout` (writes), `pool`,
  `scratch`, `pending` and `touched` (pushes), the miss counters; never the cache. No two of these locks are held together.
- **Shutdown**: `Drop for CpuMoe` (`:793`) sets the stop flag and `abort_flag = 1`, fences, joins. A job that panics is caught: `ack`
  still goes out, the message is kept, and the engine thread fails at its next `r_moe_tab`.

## Measured vs inferred
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` ends with no error and the base's 16 warnings. apitest: 76 passed.
- Mac, the five unit tests (`bell_tests`, `:13400`: the layout against the CUDA mirror, the pair order against the host's rule over 2,000
  random layers, what a ring may not list, the job both threads build, the counter and the wait) pass in a scratch crate that cuts them
  and their functions verbatim out of `src/qwen4.rs`.
- Mac, the kernel texts cut verbatim and run under a CPU stand-in for their CUDA constructs (clang; **not NVRTC**): `q4_tab_bell` over
  400 launches (1 to 8 rows, 4 and 8 experts: 337 rings, 63 without a job) gives the modelled mask, job list and copied rows every time;
  `q4_moe_post_norm_hb` equals `q4_moe_post_norm_h` bit for bit on 100 cases x 2; `q4_import_rows_bell` equals `q4_import_rows` on 40;
  an unanswered ring sets `late` after the bound; the abort word ends the wait without it.
- Read, not measured: 2^32 rings is about 27 days of non-stop decode at 40 rings a step, hence the counter that skips 0. The bell's
  gain: the host's wake after `cu_event_sync` and the launches before the next flush, about 50 to 100 us a layer. Nothing is known.

## Untested risks
- **NVRTC never compiled the three kernels and the timer** (`asm volatile("mov.u64 %0, %%globaltimer;")`; inline asm with operands is
  in this module already). A fault shows at the first start, on both settings, as `NVRTC compile failed` or a module load error. The
  source hash changed: the first arm gets the 140 s budget.
- **A kernel that spins holds the card** for each CPU job (0.16 to 1 ms a layer by the 7 Dec numbers). Watch the Studio display, and
  `ps.sh q_nv_new.ps1 -Minutes 3` after the round.
- **The memory order is the Inkling pattern, not a run here.** A host read too early would show as wrong text with the bell on only.
- **Greedy ids can differ from the bell-off run with nothing wrong**: with promotion on, a DMA that lands one layer earlier moves an
  expert from the CPU to the card, whose rounding differs. `QWEN4_NO_PROMOTE=1` on both arms is the clean comparison.
- **The LRU stamps lag**: the engine thread makes them a few layers late (it runs ahead of the card).
- **`[prof] moe_upload` is now near 0, `miss_memcpy` is measured on the bell thread**: the buckets no longer add up to the step.
- **`QWEN4_UNFUSED=1`** takes `q4_import_rows_bell`, which never ran on the card.

## Next step
The manager's proof: greedy, 256 tokens, 4K prompt, `QWEN4_MTP_DRAFTS` 1, 2 and 7, bell off and on in one binary: the token ids
identical, then `[qwen4] MTP: ... verify ... ms/step` off against on (29.3 and 73.0 on 7 Dec). If it holds: fuse `q4_tab_bell` into the
last block of `q4_router_fused` (one launch less on the card's path, about 3 us a layer) and drop that router's export of `x`.
