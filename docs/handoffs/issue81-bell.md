# Issue #81 — the bell on the Qwen4 hybrid MoE (the wait for the routing result)

Branch `wt/q4-bell`, base `wt/q4-hybrid8` `5814944`. A port of the Inkling bell of `src/main.rs`: `ExpertBell` (5264), its CUDA mirror
(7340), the pinned buffers and `d_seq` (16090), `route_rows_ring_kernel` (8955), the wait in `bell_sum_fixed_kernel` (9076), the host
loop (16482). Behind `QWEN4_BELL=1`. Off, the path is the one before.

## Decisions
- **The bell** (`Q4Bell`: pinned, mapped, a cache line a flag, as `ExpertBell`): `ring`, `ack`, `abort_flag` (u32); `layer`, `n`, `rows`
  (i32); `e[64]` (the expert of job j), `w[64]` (its routing weight: the GPU weights the row, the host does not read it), `row[64]`
  (the job's pair s: its row of `hout`; its row of `x` is s / k). Device words: `d_seq[0]` the ring counter, `d_seq[1]` the ring that
  awaits an answer (0: none), `d_mask` the 64-bit mask of CPU pairs.
- **`q4_tab_bell`**, one block of 256, right after the router: threads `s < pairs` read `ids[s]` and the layer's `slots[ids[s]]`;
  thread 0 builds the mask (a bit a pair) and the job list in pair order (row * k + expert, lowest first) into `e/w/row`, and the
  list of rows with a miss; all threads copy those rows to `hx`; system fence, barrier; then `d_mask`, `layer`, `n`, `rows`, fence,
  `s = ++seq[0]`, `ring = s`, fence, `seq[1] = s`. No job: `d_mask = 0`, `seq[1] = 0`, no ring.
- **The table state is the device table's**, read in stream order. That is the state the expert kernels of the layer see, and the
  one today's `snap` holds: only the engine thread writes the mirror, and only before those kernels are queued.
- **The wait**: `q4_moe_post_norm_hb` (the fused combine) and `q4_import_rows_bell` (the unfused one). Thread 0 spins
  `while (ack < seq[1] && !abort_flag) { __nanosleep(500); __threadfence_system(); }`; a barrier and a system fence show the rows
  to the block; the mask is read from `d_mask`. The two old kernels keep their text.
- **One layer, in order**: router; `q4_tab_bell`; kick. Engine thread on: the expert kernels of the GPU-held pairs, the combine, the
  next layer. GPU: expert kernels, then the combine waits for `ack`. Bell thread: `ring`; the CPU job; `ack = r`.
- **The bell thread** (`q4bell`, the Inkling loop: spin, then yield, then sleep 500 us): the job list from `e`/`row`, in job order,
  as the engine thread builds it today; `qwen4_cpu::moe` on `pool` and `scratch`; the rows s of `hout`; release fence; `ack = r`;
  then `peek` (LRU stamps, hit count, under the experts lock), `admit`, `pending`.
- **`cm.poll` stays on the engine thread**, where it is: it calls the driver and writes the mirror under the experts lock, with the
  bell the engine thread has the time for it, and one writer keeps mirror and table in step.
- **Who touches what.** Engine thread: the mirror, `q4_tab_set`, `pending` (takes); `pool`, `scratch`, `hout` only behind a stream
  sync, which cannot pass a combine that still waits. Bell thread: `ack`, `hx` (reads), `hout` (writes), `pool`, `scratch`,
  `pending` (pushes), `peek` and the miss counters under their locks. GPU: writes `ring`, `e/w/row`, `layer/n/rows`, `d_seq`,
  `d_mask`, `hx`; reads `ack`, `abort_flag`, `hout`, `d_mask`.
- **Shutdown**: `Drop for CpuMoe` sets the stop flag and `abort_flag = 1`, fences, joins. A job that panics is caught: it still
  writes `ack`, keeps the message, and the engine thread fails at its next `r_moe_tab`.

## Measured vs inferred
- Design, before the code. Nothing measured. Read: both paths named above.

## Untested risks
- Filled in by the last commit.

## Next step
- Filled in by the last commit.
