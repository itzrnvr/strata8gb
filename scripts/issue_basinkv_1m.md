# BasinKV at 1M context: add the OasisKV async lookahead prefetch (DF2-driven), verify sphere/WHT-INT4 recall, prove flat decode on this PCIe

**Complexity: HIGH (escalated core).** Companion issue: the ZHA 1M issue. BasinKV and ZHA are ALTERNATIVES for the same 8 full-attention layers (if/else chain, `src/main.rs:16164`), not additive. **BasinKV is the recommended primary 1M path** because it already has 1M addressing and a bounded VRAM working set; ZHA is capped at 512K and its tree is unimplemented. An agent pointed here can start immediately: read this issue, open the cited files, claim, work the checklist.

## Goal
Make BasinKV deliver **1,000,000 tokens at high, flat decode speed** on the fixed PC (RTX 3070 Ti Laptop 8 GB, Ryzen 6800H, 31 GB RAM, PCIe ~11–12 GB/s measured), most KV in host RAM/NVMe, **intelligence-first** (`--tail-skip 0`). The crux: **hide PCIe latency** so decode stays flat as context grows (the OasisKV result), on OUR slow laptop link — not just on A100/L4/H100.

## Design context (why BasinKV is the 1M path)
- Fixed **2,048-token VRAM working set** per full layer + compact block index; full history offloaded to pinned host RAM / NVMe. VRAM stays ~bounded as context grows (vs ZHA's linearly growing summaries).
- **1M addressing already present** (`max_blocks.clamp(1,16384)`, 16384 × 64 = 1,048,576).
- WHT-INT4 host KV (~half the bytes of INT8); SphereIndex 72 B/block or Quest 260 B/block; 1-hop successor co-fetch.
- Estimates at 1M (compute exactly in A3): KV+index VRAM ~150 MB (roughly flat); host ~8.6 GiB WHT-INT4; PCIe read ~14 MB/decode-token (24 blocks + co-fetch) vs ZHA ~38 MB. Measured anchor from the paper: 24 GB L4 holds 256K in **84.75 MiB VRAM**, decode flat **69.86 → 67.12 tok/s**.

## Sources (read these first)
**Papers / primary (BasinKV is NOT in PolyStrata — it is an external project we ported):**
- **OasisKV** (the architecture BasinKV implements/extends): **"Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching"**, arXiv **2608.08097**.
  - abs: https://arxiv.org/abs/2608.08097 · HTML: https://arxiv.org/html/2608.08097v2
  - Key claims: 2,048 KV tokens resident in HBM; **uses speculative decoding to predict important tokens**; **asynchronous prefetch pipeline hides off-GPU transfer latency while bounding per-step traffic to fit available bandwidth**; within 0.61 pts of full attention on LongBench v2; 1.86× throughput on AIME24.
- **BasinKV launch** (Zellige, 2026-11-30): https://zellige.ai/research/basinkv-launch
- **BasinKV technical paper** (19 tables, roofline, §5.8 full-HBM case, §6.1 counting collapse): https://zellige.ai/research/basinkv
- **Repo**: https://github.com/zellige-ai/basinkv (CLI namespace still `oasiskv`)
- **Tuning guide**: https://github.com/zellige-ai/basinkv/blob/main/docs/TINKERING_AND_TUNING.md
- **Benchmark log**: https://github.com/zellige-ai/basinkv/blob/main/docs/summaries/benchmark-track-a-oasiskv.md
- The **five technical pieces** (launch page): (1) partial-RoPE radius weight **alpha=0.25** (Quest scoring); (2) **SphereIndex** 136 B/block (WHT-rotated INT4 centroid + 2 FP16 radii); (3) **WHT-INT4** rotated host KV (1.97× smaller than INT8, 3.9× lower outlier L2); (4) engine plumbing (static slabs, **lazy host slabs**, ring FP8 draft KV, **direct-to-host streaming prefill**, optional **fused block-sparse prefill kernel** −10.5 s at 240K, CRC32 prefix snapshots); (5) **1-hop successor (b+1) co-fetch** for induction heads.
- Tuning: pure-attention deep models W=4096; hybrids W=2048. **int8+Quest(alpha .25) cleanest default; wht_int4+sphere when RAM/VRAM/concurrency binds (our 8 GB case).**

**Reference implementation:** NONE in PolyStrata (confirmed: no basin files in `reference/polystrata` or `reference/polystrata-v3speed`). The reference for BasinKV is the **external repo above**. For the C++ speed baseline we must beat, use `reference/polystrata-v3speed` (`D:\PolyStrata-v3`).

**Our port (the code that runs) — `src/main.rs` anchors:**
- Basin allocation branch: `16177-16218`. `max_blocks.clamp(1,16384)` `16179` (1M); `index_mode` auto (sphere >256K, quest ≤256K) `16182`; `idx_stride` 72 sphere / 260 quest; `slab_fmt`; host budget `visit_host_bytes = basin_host_mib / n_full_visits` `16189`; pinned `h_kc/h_ks/h_vc/h_vs`; `nvme`; VRAM `d_idx/d_slab_k/d_slab_v/d_cmap/d_owner/d_hand/d_sel_ids/d_sel_cnt/d_recent_k/v`.
- Kernels: `basin_store_wht4_kernel` `9702` (WHT-INT4 host store); `basin_score_blocks_kernel` `9833` (sphere/quest, comment `9748-9749`); `basin_select_topk_kernel` `9903` (**successor co-fetch `9939`**); `basin_promote_wht4_kernel` `9954` (**clock-evict cold slots + promote missed host blocks → inverse-WHT → static GPU slab; reads host `h_kc` via UVA zero-copy**); `basin_attend_slab_kernel` `10068` (attend from device slabs).
- Methods: `evict_from` `13023`, `spill_block_if_needed` `13043` (NVMe).
- Flags: `--use-basin` `23173`, `--basin-resident` `23174`, `--basin-host-mib` `23175`, `--basin-index` `23176`, `--basin-nvme` `23185`.
- Defaults: `basin_resident 2048` `12454`, `basin_host_mib 12288` `12455`, `basin_index -1` `12456`, `basin_nvme None` `12457`.

## Current state (verified implemented)
1M addressing ✓ · SphereIndex 72 B / Quest 260 B ✓ · WHT-INT4 host store ✓ · 1-hop successor co-fetch ✓ · NVMe spill ✓ · fixed 2048-token VRAM working set ✓ · static slabs (no CUDA graphs needed) ✓ · `basin_attend_slab` reads device slabs ✓.

## Gaps (verified) — what is missing for flat 1M decode
1. **NO async lookahead prefetch pipeline (THE core gap).** `basin_promote_wht4_kernel` (`9954`) is **demand-fetch on miss via UVA zero-copy** — synchronous PCIe reads inside the kernel — NOT a bulk `cuMemcpyHtoDAsync` overlapped behind layer compute. OasisKV's flat throughput depends on hiding PCIe; on our ~11–12 GB/s link this is **unproven**.
2. **NO DF2-driven lookahead.** OasisKV uses speculative decoding to predict important tokens/blocks ahead. We have DF2 but basin does not use it to prefetch.
3. **No per-step traffic bound** to PCIe bandwidth (OasisKV "bounding per-step traffic"; paper `transfer_cap_c=16`).
4. **Quest alpha=0.25 partial-RoPE radius weighting unconfirmed** for Inkling. Paper tuned for Qwen3 (64 rotary + 192 non-rotary); Inkling head_dim=128 differs. Sphere radii `r_lo/r_hi` exist (`9800` region) but alpha weighting not verified. Measure Top-k recall.
5. **WHT-INT4 quality unverified on our model** (paper: wht_int4 compresses tail logit margins ~5 nats vs int8; int8+quest cleanest default). Confirm V also rotated; inverse-WHT correct.
6. **Host slabs allocated upfront** (`PinnedAlloc::new` at load), not **lazy** (paper piece 4, guarded by meminfo). 12 GiB pinned upfront pressures 31 GB RAM.
7. **Prefill:** verify direct-to-host streaming at 1M without VRAM blowup; **fused block-sparse prefill kernel not implemented** (paper −10.5 s at 240K).
8. **Quality at sub-1% window:** global counting collapses (paper §6.1: RULER cwe 50%→0% at 0.83% window). At 1M, W=2048 = **0.2%**. Mitigate (larger W for counting, or a cheap global-summary tail borrowed from ZHA's estimated-key idea).
9. **No basin self-test** (promote correctness, sphere/quest recall, successor co-fetch, NVMe round-trip).
10. **1M decode test unrun** (phase-2 target C).

## CHECKLIST (work top to bottom; each item has a concrete action + how to verify)
### A. Measure the crux FIRST (bounded — do this before building)
- [ ] A1. Run BasinKV (sphere + WHT-INT4) decode at **128K and 256K**; record tok/s, KV+index VRAM, attention-phase ms (`STRATA8GB_PHASES` ablation; ncu cannot profile host-walking kernels). **Does tok/s stay flat as context grows?** This decides whether the UVA zero-copy already hides PCIe on our card.
- [ ] A2. If flat → proceed to pace 512K/1M (Tier 3). If it falls off → the prefetch pipeline (B) is required; quantify the per-token PCIe stall.
- [ ] A3. Compute exact VRAM/host/PCIe budgets at 128K/256K/512K/1M from the allocation formulas; print them on the load line.

### B. Async lookahead prefetch (HARD — escalated core)
- [ ] B1. Add a **copy stream** + bulk `cuMemcpyHtoDAsync` prefetch of predicted blocks into the static slab, **overlapped with layer compute** (not demand-fetch inside the attend kernel). Keep slab shape static (no CUDA graphs).
- [ ] B2. **Wire DF2 lookahead**: use the drafter's predicted next tokens to score/predict which blocks will be needed, prefetch them ahead. (Read DF2 output; do not modify DF2 internals — coordinate the interface via manager/#65.)
- [ ] B3. **Bound per-step traffic** to the measured PCIe bandwidth (transfer cap, paper `transfer_cap_c`). Verify: no step exceeds the budget; prefetch hit-rate printed.
- [ ] B4. Keep successor co-fetch (`9939`). Verify: boundary-straddling retrieval PASS (paper piece 5).
- [ ] B5. Re-run A1: decode flat 128K→256K→512K→1M (target tok/s drop ≤ ~10% across the ladder). Verify against the OasisKV claim on OUR hardware.

### C. Index & quant correctness (bounded — worker-able)
- [ ] C1. Verify/adopt **alpha=0.25** partial-RoPE radius weighting for Inkling's RoPE split; measure Top-8 recall vs alpha=1.0 (paper piece 1). Verify: recall improves; RULER PASS.
- [ ] C2. Verify **WHT-INT4** rotate/inverse on K and V; measure outlier L2 + logit margins vs INT8 (paper piece 3). Decide int8+quest vs wht_int4+sphere for our 8 GB case; document.
- [ ] C3. Verify sphere auto-switch >256K (`16182`) and recall at 1M.

### D. Host memory & prefill (bounded — worker-able)
- [ ] D1. Make host slabs **lazy** (allocate on first use, guard by available RAM). Verify: 1M load does not pin 12 GiB upfront; RSS within 31 GB.
- [ ] D2. Verify **direct-to-host streaming prefill** at 1M (no VRAM blowup); pace 128K→1M.
- [ ] D3. (Optional, harder) fused block-sparse prefill kernel (paper −10.5 s at 240K). Only if prefill is the bottleneck after A/D.

### E. Quality (intelligence-first)
- [ ] E1. Passkey + RULER-style retrieval at 64K/128K/256K/512K/1M; record accuracy.
- [ ] E2. Measure **global counting** degradation at 0.2% window; mitigate (larger W for counting tasks, or a cheap global-summary tail). Document the trade honestly.

### F. Tests, parity, determinism
- [ ] F1. Add a **basin self-test**: promote correctness (host→slab inverse-WHT bit-check), sphere/quest scoring recall, successor co-fetch, NVMe write/read round-trip. Verify: `--self-test-cuda` green.
- [ ] F2. Keep determinism + tolerance-0 expert parity (issues 52/56/63). Verify: two runs → identical text sha256.
- [ ] F3. Whole-tree conflict-marker grep before merge.

## Allowed Regions (disjoint from the ZHA issue)
The **Basin branch body** (`16177-16218`), `BasinLayerCache` + its methods, all `basin_*` kernels, basin option parsing/defaults, the basin prefetch scheduler in the decode path. **Do NOT touch:** the Zha branch/`ZhaLayerCache`/`zha_*` kernels, the shared if/else skeleton `16164-16177` (manager-coordinated), MoE, DF2 internals (reading DF2 output to drive prefetch is allowed), SWA attention.

## Acceptance criteria (measurable)
- Decode **flat** 128K→256K→512K→1M (tok/s drop ≤ ~10% across the ladder) on THIS PC's PCIe.
- KV+index VRAM bounded at 1M (target ≤ ~200 MiB); host within 31 GB (lazy).
- Passkey/retrieval PASS at depth; counting degradation documented/mitigated.
- Basin self-test + tolerance-0 parity green; determinism intact; NO CUDA graphs.
- 1M prefill completes (paced, thermal-guarded).

## Hardware / process rules (must follow)
- All builds/benchmarks on the PC via `ssh winpc` (cmd.exe). NO CUDA graphs (hard-crash this PC). No power/fan/clock changes, no reboot. Thermal stops CPU 88 °C / GPU 83 °C, cool to 72 between runs. Model + drafter fixed.
- Claim before writing: `ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\claim.ps1 -Issue <N> -Action Claim -Owner <name> -Branch wt/issue<N>-basinkv-1m"`. Renew each round; release when done.
- GPU shared: check premium hold (`events.ps1`); postpone if agent-prem holds it; ask for a window on **#65**; emit bus events.
- Escalation economics: the **async prefetch + DF2 lookahead (B)** is the hard core (agent-prem). A/C/D/E/F bounded items can be handed back to agent-main's workers via #65.
- Handoff (required): `docs/handoffs/issue<N>-basinkv-1m.md`, 4 sections, ≤ 40 lines. Commit author `<slug>-worker` or `agent-prem`; message ends `(issue #<N>)`.

## Definition of done
Flat 1M decode measured on this PC with bounded VRAM; async DF2-driven prefetch implemented and proven to hide PCIe; retrieval PASS + counting trade documented; checklist complete; self-tests/parity green; handoff committed; manager merges with numbers.