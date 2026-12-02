# Roadmap (machine-readable; the manager updates after every merge)

State lives in three places, this file is the durable truth:
- Layer B (this file) = what is done / blocked / ready
- Layer A (GitHub)    = execution: labels `status/*`, Milestones `Phase-*`
- Rule: the manager flips labels AND checkboxes in the SAME action.
- Dependency: `Blocked by: #N` in issue bodies; workers only get `status/ready`.

## Measured state (master `cb388f0`, 2 Dec 2026, RTX 3070 Ti Laptop 8 GB, one fan)

All numbers are cold-cache runs of the shipped binary through `scripts/tier1.ps1` or `bench/run_chat_ab.ps1`.
Copy-replay prompts (the model echoing text already in context) inflate acceptance and are never quoted as acceptance.

| metric | start of 2 Dec (`a87bea6`) | now (`cb388f0`) | C++ reference (perf/v3-speed) |
|---|---|---|---|
| 2K prefill, 2048-row chunk | 173 tok/s | **468–501 tok/s** | ~672 (provenance unverified: warm cache / graphs era; needs a like-for-like run) |
| 16K prefill | ~124 tok/s | **472 tok/s** (34.7 s) | not measured here |
| 2K decode, greedy, id fixture | 28–32 tok/s @ 45–55% | 25–30 tok/s @ 47–60% | ~39–50 @ ~69% |
| generative chat, temp 0.7, 1.1K ctx, 350 tok | 20.6 tok/s | **22–24 tok/s** | not measured |
| expert slots resident at 2048 rows | 837 | 959 | — |

### Where the 2K prefill wall is (measured with CUDA-event probes, branch `wt/issue21-dma-probe`)
Per visit (48 per 2K prompt): copy-stream DMA chain busy 24.3–25.6 ms (≈13.5 GB/s, near link speed), then IDLE
~25 ms before the next chain; fill 24 ms at ≈14 GB/s while busy (1.14 s total); GPU compute ≈2 ms. Real work ≈1.8 s,
wall 4.2–4.4 s. **The limiter is the host cadence plus the 4-slot device ring**: each chain is enqueued ~25 ms after
the previous one finished and the slot fence (previous compute) keeps the copy engine from running a visit ahead.
Falsified: Windows timer quantization, per-copy event ops, PCIe downtrain under load, scattered pinned source.
The "dense+attn+conv" bucket is host wall (launch back-pressure and pageable uploads forcing stream syncs), not GPU time.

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
- [ ] #21 staging: diagnosis complete (host cadence + 4-slot ring, see issue comment); branch `wt/issue21-staging` (ticket fill 14 GB/s, hang fixed, w+1 flag protocol) is NOT faster than master and not merged; probes on `wt/issue21-dma-probe` → **the 2K prefill lever**
- [x] #22 attention tiling (16-row × 1-key-head blocks, bit-identical) (PR 28): 2K 468→501, 16K 436→472 tok/s; conv left as is
- [x] #23 VRAM residency: dead scratch retired, 837→959 slots (PR 27, bounced once by the text gate); next lever = planner big-slot pool split (#29)
- [x] #24 prompt-length guard (PR 27)
- [ ] #25 drafter accuracy on generative output (22–24 tok/s at temp 0.7)
- [ ] #26 upstream orchestration ports: float recency ranking, expected-value verify depth, one sync per decode round
- [ ] like-for-like C++ re-measurement (cold vs warm, same fixtures) for the proof card

## M3 — Phase-3-BasinKV (BLOCKED until M2 nears completion)
- [ ] BasinKV host/NVMe KV offload end-to-end at 1M ctx (kernels verified at 32K)
- [ ] `--kv q4_0` perf A/B at long ctx
- [ ] 128K / 500K / 1M paced ladder runs (Tier 3 only after Tiers 0–2 green on the same binary)

## M4 — Phase-4-Integration (BLOCKED)
- [ ] Strict-faster-than-C++ proof card (all axes, same hardware, like-for-like)
- [ ] Studio: bench-ladder integration, BasinKV toggles

## Incidents that changed the process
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
