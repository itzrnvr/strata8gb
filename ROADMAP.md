# Roadmap (machine-readable; the manager updates after every merge)

State lives in three places, this file is the durable truth:
- Layer B (this file) = what is done / blocked / ready
- Layer A (GitHub)    = execution: labels `status/*`, Milestones `Phase-*`
- Rule: the manager flips labels AND checkboxes in the SAME action.
- Dependency: `Blocked by: #N` in issue bodies; workers only get `status/ready`.

## Measured state (master `0516c88`, 3 Dec 2026, RTX 3070 Ti Laptop 8 GB, one fan)

Cold-cache runs of the shipped binary through `scripts/tier1.ps1` or `bench/run_chat_ab.ps1`.
Copy-replay prompts (the model echoing text already in context) inflate acceptance and are never quoted as acceptance.

| metric | start of 2 Dec (`a87bea6`) | now (`0516c88`) | C++ reference (perf/v3-speed) |
|---|---|---|---|
| 2K prefill, 2048-row chunk | 173 tok/s | **498–501 tok/s** (4.09 s) | ~672 (provenance unverified; needs a like-for-like run) |
| 16K prefill | ~124 tok/s | 472 tok/s (34.7 s, measured before PRs 31–33) | not measured here |
| generative chat, temp 0.7, 1.1K ctx, 350 tok | 20.6 tok/s | **22.7–26 tok/s** (mean ≈ 23.5) | not measured |
| 2K decode, greedy, id fixture | 28–32 tok/s | 30–33 tok/s | ~39–50 @ ~69% |
| expert slots resident at 2048 rows | 837 | 966 | — |

### Where the 2K prefill time goes (CORRECTED; `STRATA8GB_PHASES=1`, main-stream GPU time, 48 visits)
| stage | per 2K prompt | per visit | share |
|---|---|---|---|
| **attention kernel** (fp32 SIMD, ~1.6 TFLOPS) | **1598 ms** | 33.3 ms | **43%** |
| MoE compute + waits ("pre") | 789 ms | 16.4 | 21% |
| fused MoE compute itself (C0→C1, ≈10% of int8 TC rate) | ~648 ms | 13.5 | 17% |
| input prep (loop restore, mix, ctrl, norm) | 422 ms | 8.8 | 11% |
| post (attn output, conv, FFN mix/ctrl) | 336 ms | 7.0 | 9% |
| KV write | 253 ms | 5.3 | 7% |
| q/k/v projections (cuBLAS + per-call dequant) | 247 ms | 5.1 | 7% |
| pack + route | 81 ms | 1.7 | 2% |

The expert DMA chain (~26 ms a visit on the copy stream) runs concurrently with the MoE compute, so most of it is hidden;
the fill runs at ~3.6 GB/s on master and ~14 GB/s on the unmerged issue-21 iteration. **The main prefill lever is
attention, then the fused MoE kernels' own efficiency, then the small dense stages.** Staging is re-ranked below them.

### Tools every round uses
- `scripts/tier1.ps1` — 2K profile + prose text gate (numbers alone never pass).
- `bench/run_chat_ab.ps1` — generative chat at temp 0.7 (the only accepted decode benchmark).
- `STRATA8GB_PHASES=1` — per-stage GPU ms per visit, printed at the end of prefill (master).
- `STRATA8GB_HOSTT=1` — host-section timers + two-stream GPU timeline (branch `wt/issue21-host-timers`).

## M1 — Stable harness (DONE)
- [x] Engine baseline, self-tests green, Strata Studio deployed (Tailscale)
- [x] Agent contract (AGENTS.md): orchestration loop, parallel waves, guardrails, testing ladder, attribution, handoffs
- [x] Tier 1 gate with a prose TEXT gate (`scripts/tier1.ps1`) — numbers alone never pass a round

## M2 — Phase-2-Engine (IN WORK)
- [x] #1 grouped prefill MoE (PR 4) · #2/#5 draft ladder + taps (PR 5) · #6/#8 pack offsets (PR 8)
- [x] #7 front-loaded warming (PR 9) · #10 multi-block pack, no system fence (PR 15)
- [x] #14 stager: stream-ahead windows from the resident mask, GPU-gated DMA chain, 4-slot ring, 2048-row chunks (PR 15)
- [x] #11 fused int8 tensor-core MoE, port of `moe_fused_iq.cu` (PR 20): MoE compute 3.5–7 s → 43–73 ms
- [x] #13 speculative sampling with sampled drafts, port of `batch.cpp:105-217` (PR 19)
- [x] stream-ahead fills + per-visit GPU/host span probes + DMA bench (PR 20)
- [x] #29 planner slots ranked by traffic saved per MiB (PR 31): 837→966 slots, staging est. 15→12.3 GiB per 2K prompt
- [x] #25 partial (PR 32): verify depth chosen from measured expected tokens per round-ms on the sampled path; generative 22.4→~23.5 mean; issue open
- [x] #30 task 1 (PR 33): per-stage GPU phase probe — attention is 43% of prefill GPU time
- [ ] #21 staging: RE-RANKED below attention and MoE; the earlier "GPU does ~80 ms" figure came from an invalid probe (event slots reused by the decode profiler); branch `wt/issue21-staging` not merged (not faster); its ticket fill and flag protocol to be rebased on their own merit
- [ ] #34 tensor-core flash attention (port of `ink_flash_kernel`): attn 1598 ms → target < 450 ms → **the 2K prefill lever** (in work)
- [ ] #37 fused MoE kernel efficiency: 13.5 → target < 6 ms a visit (in work)
- [ ] #35 input-prep + post/conv kernels: 758 → target < 400 ms (in work)
- [ ] #36 KV write + projections: 500 → target < 250 ms (in work)
- [x] #22 attention tiling (16-row × 1-key-head blocks, bit-identical) (PR 28): 2K 468→501, 16K 436→472 tok/s; conv left as is
- [x] #23 VRAM residency: dead scratch retired, 837→959 slots (PR 27, bounced once by the text gate); next lever = planner big-slot pool split (#29)
- [x] #24 prompt-length guard (PR 27)
- [ ] #25 drafter accuracy on generative output (22–24 tok/s at temp 0.7)
- [ ] #26 upstream orchestration ports: float recency ranking, expected-value verify depth, one sync per decode round
- [ ] like-for-like C++ re-measurement (cold vs warm, same fixtures) for the proof card
- [ ] after #34–#37 land: 16K / 32K re-measure, then the paced 128K+ ladder

## M3 — Phase-3-BasinKV (BLOCKED until M2 nears completion)
- [ ] BasinKV host/NVMe KV offload end-to-end at 1M ctx (kernels verified at 32K)
- [ ] `--kv q4_0` perf A/B at long ctx
- [ ] 128K / 500K / 1M paced ladder runs (Tier 3 only after Tiers 0–2 green on the same binary)

## M4 — Phase-4-Integration (BLOCKED)
- [ ] Strict-faster-than-C++ proof card (all axes, same hardware, like-for-like)
- [ ] Studio: bench-ladder integration, BasinKV toggles

## Incidents that changed the process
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
