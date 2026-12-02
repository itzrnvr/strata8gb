# Roadmap (machine-readable; the manager updates after every merge)

State lives in three places, this file is the durable truth:
- Layer B (this file) = what is done / blocked / ready
- Layer A (GitHub)    = execution: labels `status/*`, Milestones `Phase-*`
- Rule: the manager flips labels AND checkboxes in the SAME action.
- Dependency: `Blocked by: #N` in issue bodies; workers only get `status/ready`.

## Measured state (master `1d0517a`, 2 Dec 2026, RTX 3070 Ti Laptop 8 GB, one fan)

All numbers below are cold-cache runs of the shipped binary through `scripts/tier1.ps1` or `bench/run_chat_ab.ps1`.
Copy-replay prompts (the model echoing text already in context) inflate acceptance and are never quoted as acceptance.

| metric | before this wave (`a87bea6`) | now (`1d0517a`) | C++ reference (perf/v3-speed) |
|---|---|---|---|
| 2K prefill, 2048-row chunk | 173 tok/s | **459–478 tok/s** | ~672 (provenance to be re-measured like-for-like: warm cache / graphs era) |
| 16K prefill | ~124 tok/s | **436 tok/s** (37.6 s) | not measured here |
| 2K decode, greedy, id fixture | 28–32 tok/s @ 45–55% | 24.5–30 tok/s @ 47–60% | ~39–50 @ ~69% |
| generative chat, temp 0.7, 1.1K ctx, 350 tok | 20.6 tok/s | **22–24 tok/s** | not measured |
| short decode (API, 8 tok) | ~75 tok/s | unchanged path | ~45–47 |

Where the 2K prefill wall is now: the GPU does ~80 ms of real work (MoE 43–73 ms, dense/attn/route/pack 15–37 ms).
The other ~4.2 s is expert staging: 15.9 GB per 2K prompt (48 visits × non-resident experts) at 3.6–3.9 GB/s
in situ, while `STRATA8GB_DMA_BENCH=1` shows the same box moving 12.2 GB/s. Link is PCIe Gen4 ×8, no downtrain.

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
- [ ] #21 staging throughput: in-situ DMA 3.65 vs 12.2 GB/s bench; fix pipeline + pinned-pool ordering race → **the 2K prefill lever**
- [ ] #22 attention tiling port (64-row tiles, per-row conv) → **the long-context lever** (16K dense section ≈ 16 s)
- [ ] #23 VRAM residency: retire dead pick-indexed scratch → more expert slots (837 now)
- [ ] #24 reject prompts > max-context with an error (today CUDA 700)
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
- 2 Dec: a partial expert fill (each worker copied 1/11 of a window) produced `!` loops at "100% acceptance, 94 tok/s".
  Numbers-only testing passed it; the prose text gate now exists and catches that class in 30 s.
- 2 Dec: replay-mode prompts gave 85–90% "acceptance" at temp 0.7; generative chat (`bench/run_chat_ab.ps1`) is the
  only accepted acceptance/speed benchmark for regular use.

## Label semantics
`status/ready` = worker may take it now · `status/in-worktree` = assigned · `status/blocked` = waiting on
dependency (body says `Blocked by: #N`) · `status/done` = merged, measured, closed
