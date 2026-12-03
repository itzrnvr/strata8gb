# Roadmap (machine-readable; the manager updates after every merge)

State lives in three places, this file is the durable truth:
- Layer B (this file) = what is done / blocked / ready
- Layer A (GitHub)    = execution: labels `status/*`, Milestones `Phase-*`
- Rule: the manager flips labels AND checkboxes in the SAME action.
- Dependency: `Blocked by: #N` in issue bodies; workers only get `status/ready`.

## Measured state (master `780c0e3`, 3 Dec 2026, RTX 3070 Ti Laptop 8 GB, one fan)

Cold-cache runs. Ours: `scripts/tier1.ps1`, direct runs, `bench/run_chat_ab.ps1`. The C++ reference (`D:\PolyStrata-v3`,
`perf/v3-speed`) through its own harness `D:\perf500k-v3\v3s_run.py` with its best flags
(`STRATA_BELL_THREAD=1 STRATA_BELL_MULTI=1 STRATA_DF2_HEAD=native STRATA_INK_ZHA_POOL=320`, graphs off).
Copy-replay prompts inflate acceptance and are never quoted as acceptance.

| metric | start of 2 Dec | now | C++ reference (measured 3 Dec, same prompts) |
|---|---|---|---|
| 2K prefill | 173 tok/s | **897–949 tok/s** (2.16–2.28 s) | 632–661 tok/s (3.24 s) |
| 16K prefill | ~124 tok/s | 686 tok/s (23.7 s) | **1,050 tok/s** (15.6 s) |
| 32K prefill | not measured | 642 tok/s (51.1 s) | not measured |
| 2K decode, greedy, 512 tokens | 28–32 tok/s (64-token runs) | 41.9 tok/s @ 79.9% accepted | **50.5 tok/s @ 80.0%** |
| 16K decode, greedy | not measured | 32 tok/s (16 tokens) | 13.9 tok/s (16 tokens) |
| generative chat, temp 0.7, 1.1K ctx, 350 tok | 20.6 tok/s | 22–26 tok/s | not measured |

Verdict so far: 2K prefill is won (45% faster than the reference); 2K decode is 17% behind with the same acceptance;
16K+ prefill is behind because the eight full-attention layers fall back to slow tiles beyond a 4096-position ring (#43).

### Per-kernel against the reference (Nsight Compute, 2K prompt, locked clock, `scripts/ncu_*.cmd`, `ncu_compare.py`)
| kernel group | strata8gb (before wave 5) | reference |
|---|---|---|
| MoE expert compute | ~1,004 ms | ~2,285 ms (`i8m_kernel*`, quantize, situ, sum) |
| flash attention (40 sliding-window visits) | ~289 ms | 412 ms |
| full-attention layers in prefill | 1,387 ms (decode-style tiles) → **178 ms** (PR 42) | small (batched sparse prompt path) |
| projections and casts | ~360 ms | ~320 ms |

### Where the 2K prefill time goes now (`STRATA8GB_PHASES=1`, main-stream GPU ms per prompt)
MoE compute and waits 775 · q/k/v projections 252 · pack 246 · attention 178 · input prep 164 · post 147 · KV write 37.
Per chunk at 16K: attention 1555 (the fallback tiles), MoE compute and waits 757, pack 196, projections 187.

### Where the 2K decode time goes now (per token, 23.9 ms)
GPU waiting on CPU expert results 9.8 · MoE on GPU 4.8 · attention projections and mix 3.2 · attention 3.2 · logits 0.4;
CPU expert time 11.7 ms a token (63 jobs a token), almost none of it hidden. The reference reports router wait 0.3 ms and
CPU experts 1.8 ms a token with 90.6% of picks from VRAM.

### Tools every round uses
- `scripts/tier1.ps1` — 2K profile + prose text gate (a sanity check: greedy text is not bit-stable between runs).
- `bench/run_chat_ab.ps1` — generative chat at temp 0.7.
- `STRATA8GB_PHASES=1` — per-stage GPU ms per visit; `STRATA8GB_HOSTT=1` — host sections + two-stream timeline (branch `wt/issue21-host-timers`).
- `scripts/ncu_all.cmd` / `ncu_ref.cmd` + `ncu_compare.py` — per-kernel table of ours and of the reference.
- `scripts/cpp_baseline*.cmd` — the reference on the 2K fixture (default and best flags).

## M1 — Stable harness (DONE)
- [x] Engine baseline, self-tests green, Strata Studio deployed (Tailscale)
- [x] Agent contract (AGENTS.md): orchestration loop, parallel waves, guardrails, testing ladder, attribution, handoffs
- [x] Tier 1 gate with a prose TEXT gate (`scripts/tier1.ps1`) — numbers alone never pass a round

## M2 — Phase-2-Engine (IN WORK)
- [x] wave 2: grouped prefill MoE (#1, PR 4) · draft ladder + taps (#2, PR 5) · pack offsets (#6, PR 8) · warming (#7, PR 9)
- [x] wave 2: stager + multi-block pack (#10, #14, PR 15) · sampled drafts (#13, PR 19) · fused tensor-core MoE (#11, PR 20)
- [x] wave 3: attention tiling (#22, PR 28) · residency 837→959 slots + prompt guard (#23, #24, PR 27)
- [x] wave 4: tensor-core attention port (#34, PR 38) · prep/conv, KV write, MoE grid (#35–#37, PR 39) · planner ranking (#29, PR 31) · verify depth on the sampled path (#25, PR 32)
- [x] wave 5: dense prefill for the full-attention layers up to 4096 positions (#40) · control down-projection on cuBLAS (#41) — PR 42
- [ ] #43 reference batched sparse prompt path for the full-attention layers → **the long-context prefill lever** (in work)
- [ ] #44 decode: overlap the CPU expert work with the GPU, batch it across the draft window, raise the decode VRAM hit rate → **the decode lever** (in work)
- [ ] flash attention kernel: 25% occupancy, latency-bound (ours is already faster than the reference's, low priority)
- [ ] fused MoE kernels: 127 registers, no spill, 32% occupancy; already 2.3x faster than the reference's `i8m_kernel`
- [ ] #21 staging: re-ranked; branch not merged; #26 upstream orchestration ports: queued
- [ ] like-for-like reference runs at 32K and 128K; then the paced 128K / 500K / 1M ladder

## M3 — Phase-3-BasinKV (BLOCKED until M2 nears completion)
- [ ] BasinKV host/NVMe KV offload end-to-end at 1M ctx (kernels verified at 32K)
- [ ] `--kv q4_0` perf A/B at long ctx
- [ ] 128K / 500K / 1M paced ladder runs (Tier 3 only after Tiers 0–2 green on the same binary)

## M4 — Phase-4-Integration (BLOCKED)
- [ ] Strict-faster-than-C++ proof card (all axes, same hardware, like-for-like)
- [ ] Studio: bench-ladder integration, BasinKV toggles

## Incidents that changed the process
- 3 Dec: master did not compile for a few minutes - a fix was built and tested on the PC but never committed before the
  merge (hotfix `beaa57a`). Rule: nothing is tested from a file that is not committed and pushed.
- 3 Dec: the C++ decode baseline was first taken with the harness default flags (26.6 tok/s); the reference's own best
  flags give 50.5 tok/s. Rule: a reference number is its best configuration, and the flags are written next to it.
- 3 Dec: the 64-token gate made our acceptance look 30 points below the reference; over 512 tokens it is 79.9 against 80.0.
  Rule: decode speed and acceptance are compared at 512 tokens on the same fixture.
- 3 Dec: two GPU probes (`moe_span`, `dense_span`) reported ~80 ms of GPU work per 2K prompt; the real figure is ~3.7 s. They
  reused the decode profiler's event slots, which decode re-records after prefill. Rule: a probe owns its own event pool and
  prints before any decode runs (`STRATA8GB_PHASES=1`, `STRATA8GB_HOSTT=1`).
- 2 Dec (evening): the stream-ahead rewrite dropped the host wait before the pack counts are read (`d25fd33` hotfix).
  Every read for about an hour was ordered only by the copy path's fill waits; found by the issue 21 worker by reading.
  Rule: a branch test that changes stager ordering must include the direct/pinned path, where nothing throttles the host.
- 2 Dec: a partial expert fill (each worker copied 1/11 of a window) produced `!` loops at "100% acceptance, 94 tok/s".
  Numbers-only testing passed it; the prose text gate now exists and catches that class in 30 s.
- 2 Dec: replay-mode prompts gave 85–90% "acceptance" at temp 0.7; generative chat (`bench/run_chat_ab.ps1`) is the
  only accepted acceptance/speed benchmark for regular use.

## Label semantics
`status/ready` = worker may take it now · `status/in-worktree` = assigned · `status/blocked` = waiting on
dependency (body says `Blocked by: #N`) · `status/done` = merged, measured, closed
