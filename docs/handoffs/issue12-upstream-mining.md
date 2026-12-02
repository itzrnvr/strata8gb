# Issue #12 — upstream-main mining (handoff)

Worker-read only; no builds, no runs. Delta: `reference/polystrata` `4106d1a7c` (upstream `main`, `poly.9-1`, 190 commits past `poly.5`) vs `reference/polystrata-v3speed` `8fc219663` (fork, `poly.5`+56). Our-side numbers re-anchored to `strata8gb-stream/src/main.rs` @17098 lines — that file was edited mid-read, so the symbol is the citation and the number a hint.

## Decisions

**Headline — upstream's 190 commits add nothing at CUDA-kernel level for sm_86 IQ3_S.** The 61-entry file delta is ~48 `poly/*.cpp` orchestration files + 7 kernels; every kernel delta is NVFP4, Q2_0, `sm_89` or HIP/Metal, and `prefill/prefill.cpp` is content-identical (the +9.7 KB in `perf500k/engine-src` is CRLF, not code). Upstream-only value is orchestration policy, and what is not already in flight is wrong for WDDM.

- **K1 kept, top pick: float recency for expert-cache ranking (S)** — upstream `engine.hpp:1544` `recent_` float, +1 per pick (`:6310`, `:6728`), halved every 32 tokens (`inkling2.hpp:180` via `engine.cpp:3672`), vs ours `d_uses` `i32` (`main.rs:9645`), `>>= 1` (`:6814`), integer gate `sc >= 2` (`:10346`); the *resolution* is why issue #7's decay died ("counts 0–2"), not the idea.
- **K2 already in flight: stage ring** — `engine.hpp:88`, `engine.cpp:3568–3590`, `8240–8300`; upstream's +13% at 2K on an RTX 4060 8 GB. Our 4-deep ring exceeds its two halves; only "a layer's first two rounds start under the previous layer's last" is still worth copying.
- **K3 kept, second: expected-value verify depth (M)** — `guesses.hpp:112` `choose_block(p,n,ask_ms)` with online per-position calibration (`:247–249`), vs our probability-blind streak rule (`main.rs:11372`, rule `:11383`). At 72% accept our ladder already sits at max width, so the win is 0–4% and only at the cold end.
- **K4 kept, last: one sync per decode round (L)** — `engine.hpp:1168` `fuse_draft_`; ours is strictly serial `draft_block`→`eval_rows`→`argmax_rows` (`main.rs:14110`/`14128`/`14131`). Est. 5–10% decode, highest risk.
- Killed, `nvfp4_dq8` (`iq_kernels.cu:3622,3644`) — needs FP4 weights; ours are IQ3_S in int8 MMVQ. Killed, Q2_0 `K%64` (`i8_mma.cu:38–39,52`) — adds type 42, no Q2_0 tensor here. Killed, `sm_89` widening (`native_mmvq.cu:1629`) — we are sm_86, already inside. Killed, `q8_ld16_smem` (`fused_gr.cu:2199`) — real C++ smem/`__ldg` bug, but our 10 `__ldg`s all read constant grids.
- Killed, pinned expert mirror (`engine.cpp:7731`, Windows guard `:7749–7764`) — upstream's own Windows numbers make it a regression (1,881 vs 1,906 tok/s mapped; 17,227 vs 9,513 MiB committed); we are WDDM, 31 GB RAM, 13.25 GB model. Killed, pinned *lent* experts (`:7780–7790`) — only pays when staging is a host copy with the card idle; ours is 11 AVX2 workers overlapped with a 4-deep DMA ring (`run_bg(&bg_fill)`, ~`main.rs:13430`).
- Killed, Expert Deferral (`inkling2_kernels.hpp:227–248`) — hides a *CPU* expert; all our MoE is on GPU (`run_prefill_cpu_moe`, `main.rs:10167`, has no call site). Killed, T-MAC cold LUT (`engine.hpp:111–112`, `quant/tmac*.cpp`) and AVX2 IQ3_S CPU rows — same reason, no CPU share to convert.
- Killed, `VirtualLock` working-set tracker (`platform/memory.cpp:45`) — we never `VirtualLock`; pinning is `cuMemHostAlloc` (`main.rs:678`). Killed, `tail_skip` (`engine.hpp:131`) — changes model output, our 72% accept pays first. Killed, Q8_1 scratch fix (`expert_card.cpp:42`) — C++ arg bug, our Rust sizes its own scratch.
- Killed, 128-swap post-prefill refill (`inkling2.hpp:188`) — ours already refills harder (`burst` clamp 64–900, `main.rs:13903`). Killed, DFlash2 top-16 split+merge (`main.rs:8385`, `:8421`) and q4_0 KV — already ours. Killed, LoopCD (`poly/loopcd.*` is fork-only) — already ours. Killed, sparse logits dumper — offline eval tool. Killed, 14 HIP/Metal commits and GDN/GR/Gemma/Qwen — wrong backend, absent arch.

## Measured vs inferred

Verified in code: the 61-entry delta and `prefill.cpp` identity; all 7 kernel deltas classified; upstream `recent_` is float and Inkling 2 halves at 32 tokens; ours is `i32`/`>>= 1`/`sc >= 2`; the decode round is serial; `__ldg` targets are constant tables; no `VirtualLock`. Inferred: every win percentage — K1's 3–6% is arithmetic on the 2–4.5 s staging bucket, not a measurement. Not verified: the right half-life for us. Our cadence is already tighter than 32 (decay every 8 window steps `main.rs:14199` / 32 single `:14241`), so cadence is not the gap — resolution is. Our real hit rate at 2K was not measured and is the first thing the trial should print.

## Untested risks

- K1 changes residency, hence which kernel computes an expert; if resident and miss paths differ in accumulation order, text moves. Gate on byte-identical 40-token temp-0 before reading any speed (Tier 0 naming-diff reveals it).
- Dropping `sc >= 2` to `>= 0.5` without re-tuning `warm_burst` (`main.rs:13876`) and `warm_margin` over-promotes and can make prefill *slower*; Tier 1 shows `pf_swap_ms` rising while `pf_miss_copy_ms` falls.
- K3 moves acceptance accounting, so the reported 72% shifts even when throughput does not (`spec_drafted` vs token count).
- K4 touches the window `rewind_speculative` (`main.rs:12446`) mutates, and WDDM reports a missing dependency as wrong text, not an error — revealed only by the Fibonacci identity check, intermittently. Do it last.

## Next step

K1, one variable (representation), cadence held fixed: `d_uses` reinterpreted `f32` (`main.rs:9645`) → `atomicAdd(…,1.0f)` (`:6569`, `:6683`) → `uses[i] *= 0.5f` (`:6814`) → read as `f32`, `total_cmp` sort, gate `>= 0.5` (`:10326–10357`, gate `:10346`). Ladder: Tier 0 identity, then Tier 1 staging bucket ≥10% down with identical text; else revert and #7's hypothesis dies for a recorded reason. Then K3, which needs probabilities `filter_drafts` (`main.rs:11358`) already holds.
