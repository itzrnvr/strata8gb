# Issue #81 — the bell on the Qwen4 hybrid MoE (the wait for the routing result)

Branch `wt/q4-bell`, base `wt/q4-hybrid8` `5814944`. A port of the Inkling bell of `src/main.rs`: `ExpertBell` (5264), its CUDA mirror
(7340), `d_seq` (16090), `route_rows_ring_kernel` (8955), the wait in `bell_sum_fixed_kernel` (9076), the host loop (16482). Behind
`QWEN4_BELL=1` (the load line says `bell on (QWEN4_BELL=1)`); off, the path is the one before. Lines are `src/qwen4.rs`.

## Decisions
- **The bell** (`Q4Bell`, `:331`, `:4188`: pinned, mapped, a cache line a flag): `ring`, `ack`, `abort_flag`; `layer`, `n`, `rows`, `late`;
  `e[64]` (the expert of job j), `w[64]` (its routing weight: the card weights the row), `row[64]` (the job's pair s: its row of `hout`;
  its row of `x` is s / k). Device words: `d_seq[0]` the ring counter (never 0), `d_seq[1]` the ring that awaits an answer (0: none),
  `d_mask` the 64-bit mask of CPU pairs.
- **`q4_tab_bell`** (`:9072`, one block of 256, right after the router): threads `s < pairs` read `ids[s]` and the layer's
  `slots[ids[s]]`; thread 0 builds the mask, the job list in pair order and the list of rows with a miss; all threads copy those rows to
  `hx`; system fence, barrier; `d_mask`, `layer`, `n`, `rows`, fence, `ring`, fence, `seq[1]`. No job: `d_mask = 0`, `seq[1] = 0`, no ring.
  **The table state is the device table's**, in stream order: what the expert kernels see, and what `snap` held.
- **The wait**: `q4_moe_post_norm_hb` (`:4206`, the fused combine) and `q4_import_rows_bell` (`:9047`). Thread 0 spins
  `while (ack != seq[1] && !abort_flag) { __nanosleep(500); __threadfence_system(); }`; barrier, system fence, the mask from `d_mask`, the
  rows read volatile. The old two kernels keep their text. **Not in the Inkling pattern: a bound.** After one second (`%globaltimer`,
  `:4178`) the card goes on and sets `late`, and the engine thread fails at its next hybrid layer (`:784`), where an endless spin (a
  thread gone or stuck) would have met the Windows watchdog.
- **One layer, in order**: router; `q4_tab_bell`; kick (`:11225`, `:11239`). Engine thread on: the expert kernels of the GPU-held pairs,
  the combine, a second kick (`:10353`: those were queued after the first flush), the next layer. Card: expert kernels, then the combine
  waits. Bell thread: `ring`; the CPU job; `ack = r`.
- **The bell thread `q4bell`** (`:939`, the Inkling loop: spin, yield after 250,000 turns, sleep 500 us). `answer` (`:877`): `bell_jobs`
  (`:828`) checks the ring; `cpu_expert` (`:852`) builds the list `r_moe_tab` builds today (one function, `:11322`); `qwen4_cpu::moe`
  on `pool` and `scratch`; rows s of `hout`; release fence; `ack`; then the bookkeeping, off the card's path.
- **The bookkeeping is split.** The thread: `admit` (`:811`), `pending`, the profile counters. The engine thread in `r_moe_tab`
  (`:11279`), under its cache lock: `peek` for the ids handed over in `touched` (without it `reserve` evicts in promotion order), and
  `cm.poll`, which stays there: it calls the driver and writes the mirror; one writer keeps mirror and table in step. No two locks held together.
- **Who touches what.** Engine thread: the mirror, `q4_tab_set`, `pending` and `touched` (takes); `pool`, `scratch`, `hout` only behind a
  stream sync, which cannot pass a waiting combine. Bell thread: `ack`, `hx`, `hids` (reads), `hout` (writes), `pool`, `scratch`, `pending`, `touched` (pushes).
- **Shutdown**: `Drop for CpuMoe` (`:793`) sets the stop flag and `abort_flag = 1`, fences, joins. A job that panics ends the process
  in the release profile (`panic = "abort"`); a debug build catches it, gives the `ack`, and the engine thread fails at its next `r_moe_tab`.
- **A late answer fails the step (review of 7 Dec, applied by the manager)**: `step_fast2` ends with `Model::bell_step_check`, after its
  last GPU sync and before anything is sampled, so a ring the host answered late is an error of that step and none of its tokens goes out.
  The two wait loops also end on `late`: after one late ring no later layer waits. `r_moe` fails before it touches the thread pool after a late ring, checked before its copy and again after its sync (the sync is where `late` can arrive; review of 9 Dec).
  The flag is never cleared, so a late ring is final for the process: that step ends with an error and no token, the next step fails at its first
  layer as before, and the proxy's guard starts the engine again.

## Measured vs inferred
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests`: no error, the base's 16 warnings. apitest: 76 passed.
- Mac, five unit tests (`bell_tests`, `:13402`: layout against the CUDA mirror, pair order against the host's rule over 2,000 random
  layers, what a ring may not list, the job both threads build, the counter and the wait) pass in a scratch crate that cuts them and
  their functions verbatim out of `src/qwen4.rs`.
- Mac, the kernel texts cut verbatim and run under a CPU stand-in for their CUDA constructs (clang; **not NVRTC**): `q4_tab_bell` over
  400 launches (1 to 8 rows, 4 and 8 experts: 337 rings, 63 without a job) gives the modelled mask, job list and copied rows every time;
  `q4_moe_post_norm_hb` equals `q4_moe_post_norm_h` bit for bit (100 cases x 2); `q4_import_rows_bell` equals `q4_import_rows` (40);
  an unanswered ring sets `late` after the bound; the abort word ends the wait without it.
- Read, not measured: 2^32 rings is about 27 days of non-stop decode, hence the counter that skips 0. The gain should be the host's
  wake after `cu_event_sync` and the launches before the next flush (50 to 100 us a layer). Nothing is known about speed.

## Untested risks
- **NVRTC never compiled the three kernels and the timer** (`asm volatile("mov.u64 %0, %%globaltimer;")`; inline asm with operands is
  in this module already). A fault shows at the first start, on both settings. The source hash changed: the first arm gets 140 s.
- **A kernel that spins holds the card** for each CPU job (0.16 to 1 ms a layer by the 7 Dec numbers). Watch the Studio display, and
  `ps.sh q_nv_new.ps1 -Minutes 3` after the round. **The memory order is the Inkling pattern, not a run here.**
- **Greedy ids can differ from the bell-off run with nothing wrong**: with promotion on, a DMA that lands one layer earlier moves an
  expert from the CPU to the card, whose rounding differs. `QWEN4_NO_PROMOTE=1` on both arms is the clean comparison.
- **The LRU stamps lag** by a few layers (the engine thread runs ahead of the card). **`[prof] moe_upload` is near 0 and `miss_memcpy`
  is measured on the bell thread**: the buckets no longer add up to the step. **`QWEN4_UNFUSED=1`** takes a kernel that never ran.

## Next step
The manager's proof: greedy, 256 tokens, 4K prompt, `QWEN4_MTP_DRAFTS` 1, 2 and 7, bell off and on in one binary: token ids identical,
then `[qwen4] MTP: ... verify ... ms/step` off against on (29.3 and 73.0 on 7 Dec). Both runs set `QWEN4_NO_PROMOTE=1` and
`QWEN4_NO_WARM=1`: without them a run moves experts between the CPU and the GPU at a moment of its own, which changes the rounding and so the text.
If it holds: fuse `q4_tab_bell` into the router's last block.
