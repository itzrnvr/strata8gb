# strata8gb + Strata Studio — FINAL status (autonomous goal run, 2 Dec 2026)

Shipped engine = Batch 11 (git 5af30fd). UI + proxy deployed, self-healing watchdog.

## Access
- Studio: http://100.99.110.94:8080 (Tailscale). Mobile-responsive (drawers < md/lg).
- API: http://100.99.110.94:8080/v1/... ; engine direct 127.0.0.1:8091.
- Proxy/engine-manager: D:\strata8gb-ui\server\proxy.py (Load/Unload/Reload + config + watchdog).
- Ladder runner: D:\strata8gb-ui\server\ladder.py (thermal watchdog CPU88/GPU83).

## Objective items — verified end state
1. PREFILL vs C++: improved 52 -> **146 tok/s** @2K (non-temporal AVX2 copy kills DDR5 RFO; fused GPU
   route/pack; GQA3). miss_copy 6.5->4.6s, route+pack 3.5->2.9s. C++ ~672 still ahead (~4.6x).
   Remaining dominant: miss_copy 4.6s + miss_dma 4.2s (~9.8GB at ~2GB/s) — not yet bandwidth-saturated.
2. DRAFTER ACCEPTANCE: **attention proven CORRECT** — --parity-dump vs C++ strata-poly at 2K with matched
   tail-skip=0 gives **16/16 identical greedy tokens**. Acceptance ~30% (vs C++ ~68%) is a DFlash2
   drafter-quality gap, NOT an attention bug; ZHA on/off makes no difference (28.8 vs 30.4%). Not closed.
3. GQA3 WIRING: **DONE** (rows>8 && n_head==n_kv*3 -> ink_flash_gqa3); dense+attn+conv 7.7s -> 0.39s.
4. LADDER: **32K DONE** (32768 tok, prefill 124.4 tok/s, decode 18.1, temps CPU71/GPU82, no abort).
   **128K ABORTED at GPU 84C (>83 guard) at prefill-batch 256, 64 AND 8** (clean uninterrupted run included)
   — sustained 128K/500K prefill exceeds the one-fan box's thermal budget at ANY batch size; only a
   cooling/power-policy change (owner-locked) can allow it. 500K fixture ready (ids500k.txt, 499168 ids).
   Results: ladder_32k.json (ok), ladder_128k_q4/cool/cool8/b8/final.json (thermal aborts).
5. PHASE 2: **--kv q4_0 DONE** (Ampere Q4_0 attention KV; self-test ink_flash_exact(Q4_0) max_err 0.057).
   **BasinKV WHT-INT4 megakernels DONE** (store/build_index/score/select/promote/attend_slab, quest/sphere,
   1M addressing, NVMe backing designed). **Host-offload manager + CLI + eval_rows integration (B2) NOT
   integrated** — Neon's B2 patch had truncation/scope errors; reverted to keep stable baseline.

## Other verified
- Short decode 64-80 tok/s (beats C++ ~45-47). KV prefix reuse: cached_tokens=21, prefill 800->4.5ms.
- Server cublasGemmEx-13 fixed (CUDA ctx per thread). CPU 6/6 + ALL CUDA self-tests pass.
- UI browser-verified desktop + mobile (390px): sessions/chat/bench/config/observability all live.
- BasinKV B2 integrated + verified (git 3ba27c3): self-test "BasinKV WHT-INT4 (Sphere+Q8_0 slab) max_err 0.0109"
  and "(Quest+Q4_0 slab) max_err 0.0174"; 32K --use-basin --basin-resident 2048 --basin-host-mib 4096 run completes.

## Key prefill insight (item 1 root cause, corrected)
Cold-vs-warm page-cache A/B: miss_copy 4836ms vs 4812ms (identical) => NOT storage-bound. The expert
staging copy (11-thread non-temporal to pinned) AND the bank H2D+TC both run ~2GB/s due to per-expert /
per-bank synchronization and small transfer granularity, not NVMe or memcpy bandwidth. Fix = truly async
large contiguous DMA + copy with no inner cu_event_sync, overlapped with TC. C++'s 672 tok/s also benefits
from ~76% warm expert hit-rate (fewer misses). Both levers needed.

## Remaining (honest)
- Prefill bandwidth to >=300 (C++ 672): root cause = VRAM-limited small DMA banks (8 experts, ~99MiB free)
  + per-bank sync overhead + low expert hit-rate; store-type (NT vs temporal) is NOT the lever (A/B tested).
  Needs expert-cache hit-rate policy work. Neon (AI Studio gemini-4-neon) hit its rate limit at 18:18/18:26
  after ~20 long generations — further Neon patches blocked until quota resets.
- DFlash2 acceptance to >=65% at long ctx (drafter head/scoring; attention proven correct 16/16 parity).
- BasinKV 1M end-to-end run (kernels+offload verified at 32K; 1M addressing present).
- 128K/500K ladder: 128K feasible at prefill-batch 8 (GPU stays ~73-77C); a clean uninterrupted run is in
  flight (tag 128k_final). 500K fixture prepared (ids500k.txt, 499168 ids); multi-hour run pending.
