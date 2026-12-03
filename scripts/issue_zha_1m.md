# ZHA at 1M context: lift the 512K cap, implement the paper's hierarchical tree, bound VRAM, add leaf prefetch

**Complexity: HIGH (escalated core).** Companion issue: the BasinKV 1M issue (the two are ALTERNATIVES for the same 8 full-attention layers, not additive — see "Design context"). An agent pointed here can start immediately: read this issue, `git submodule update --init`, open the cited files, claim, work the checklist.

## Goal
Make the ZHA long-context path reach **1,000,000 tokens at high decode speed** on the fixed PC (RTX 3070 Ti Laptop 8 GB, Ryzen 6800H, 31 GB RAM), with most KV offloaded to host RAM, **intelligence-first** (`--tail-skip 0`, every expert pick computed). Today ZHA is proven only to 32K and is **hard-capped at 512K**.

## Design context (why this issue exists)
- The model has 24 layers: **16 sliding-window** (small VRAM ring, always) + **8 full-attention**. ZHA and BasinKV are two competing KV stores for the **same 8 full layers**; the allocation is an if/else chain (`src/main.rs:16164`): `if !is_full {Swa} else if use_basin {Basin} else if zha_refs {Zha} else {FullDense}`. They do NOT stack. DF2 (drafter) is independent and stays on.
- **ZHA paper's headline advantage is asymptotic**: a recursive tree gives subquadratic routing that "dramatically outperforms competing methods beyond 1 million tokens." **Our port implements only ONE level**, so that advantage is NOT realized yet. This issue is about realizing it (or honestly measuring the one-level ceiling).
- ZHA's quality advantage: the **tail** keeps every far chunk contributing one estimated key, preserving global signal (counting/aggregation). BasinKV drops non-selected blocks. Keep the tail.

## Sources (read these first)
**Paper (primary):**
- ZHA = Zyphra Hierarchical Attention, **"Subquadratic Attention with a Hierarchical Tree-Structured Indexer"**, arXiv **2610.42112**.
  - abs: https://arxiv.org/abs/2610.42112  · full HTML: https://arxiv.org/html/2610.42112v2
  - Key claims to verify against code: recursive tree of compressed key summaries; depth grown iteratively (robust up to **6 levels**); total cost (routing + attention) **sublinear in sequence length** → subquadratic attention; cheap KL-distillation (~1B tokens) adapts a pretrained model; detailed performance model in the paper.

**Reference implementation (C++ PolyStrata):**
- Init: `git submodule update --init reference/polystrata reference/polystrata-v3speed`
- Canonical cite path: `reference/polystrata/engine/src/poly/inkling2_zha.cu` and `.hpp`.
- Mac snapshot (same code, present now): `perf500k/engine-src/poly/inkling2_zha.cu` / `.hpp`. **Line numbers below are from the snapshot; grep by function name in the submodule.**
  - `inkling2_zha.hpp:21-24` — `struct Zha { C=64, R=4, recent=1024, budget=0.16f, min_chunks=1, max_sel=256 }`. Header comment: "one level: chunks of C keys, each summarized for R reference queries; a token reads key 0's chunk, its last `recent` keys, the chunks its summaries rank best, and (tail) the other chunks as one estimated key each."
  - `inkling2_zha.cu:1764` — `zha_score_kernel` (chunk scoring against summaries `khat`/`bhat`).
  - `inkling2_zha.cu:766` — `zha_select_tile3_kernel` (top-B joint group selection); budget formula at `:795`: `B = min(nf, max(min_chunks, min(max_sel, lrintf(budget*nf))))`.
  - `inkling2_zha.cu:2386` — `zha_build` (build chunk summaries).
  - `inkling2_zha.cu:2413` — `zha_attend` (attend entry; answer-chunk VRAM cache logic at `:2434`).
  - `inkling2_zha.cu:2360` — `store_q4` (4-bit leaf store).
  - Header cites `docs/INKLING_ZHA.md` (design doc; check submodule `docs/`).
- **Measured-reference fork** (all C++ speed numbers in ROADMAP come from this): `reference/polystrata-v3speed` (= `D:\PolyStrata-v3` on the PC).

**Our port (the code that runs) — `src/main.rs` anchors:**
- ZHA allocation branch: `16219-16293` (`ZhaLayerCache`; host leaves `h_lkc/h_lks/h_lvc/h_lvs` = PinnedAlloc; VRAM summaries `d_khc/d_khs/d_vhc/d_vhs`, `d_bhat`, pool `d_pkc/d_pks/d_pvc/d_pvs`, `d_recent_k/v`).
- **512K cap:** `max_chunks = ((max_context+csz-1)/csz).clamp(1, 8192)` at `16225`, `16366`, `16561`, `16565`, `16569`. 8192 chunks × 64 = **524,288 tokens**.
- Selection: `9387` comment "2-level 1024-bin parallel histogram top-B joint group selection (up to 8192 chunks = 524K context…)"; histogram loop `9444`.
- Defaults: `zha_max_sel: 64` at `12433` (reference uses 256); `zha_pool: 320` at `12432`; `ZHA_DENSE_RING = 4096` at `13064`.
- Kernels: `zha_store_q4` `8972`, `zha_build_chunk` `9007`, `zha_score_select_dec` `9088`, `zha_pool_fill` `9150`, `zha_attend_exact_dec` `9219`, `zha_cache_evict_from` `9304`, `zha_score_dec_multi` `9320`, `zha_pf_q8` `10719`, `zha_pf_attend_mma` `11344`.
- Flags: `--use-zha` `23162`, `--zha-pool` `23171`, `--zha-max-sel`.

## Current state (verified)
- One-level index; 4-bit leaves in pinned host RAM; summaries + pool + recent ring in VRAM; top-B selection by budget; **tail through summaries** (global signal preserved); decode answer-chunk cache (`zha_pool`, capped 384 chunks).
- Proven to 32K: 288 MiB ZHA host RAM at ctx 32768; 16K/32K prefill ≈ 17.4 / 34.9 s; KV VRAM only 395.7 MiB at ctx 32768.
- Determinism + tolerance-0 expert parity self-test green (issues 52/56/63).

## Gaps (verified, with anchors) — what is missing for 1M
1. **512K hard cap** (`clamp(1,8192)`, 5 sites). 1M needs 16384 chunks; the selection histogram is sized for 8192.
2. **One-level index → linear routing.** Paper's subquadratic scaling needs the **recursive tree (depth ≥ 2)**. Not implemented. At 1M, flat scoring touches 16,384 chunks per head-group per token.
3. **Summary VRAM grows linearly.** Per full visit ≈ `max_chunks × R × n_kv × 72 × 2` bytes; × 8 full visits ≈ **~0.9 GB at 1M** (estimate — compute exactly). This eats the VRAM needed for ~900 MoE expert slots.
4. **No host-leaf budget / spill.** Allocates full `max_context` per visit upfront (no `basin_host_mib`-style cap, no NVMe). At 1M ≈ **9 GiB pinned** (288 MiB × 32). Needs a budget + lazy allocation + optional spill.
5. **No far-leaf VRAM cache / prefetch in the prompt path.** Reads far leaves over PCIe each pass (session finding). Reference has `ZhaCache` answer-chunk cache; our decode pool exists but prefill stages only its picks.
6. **Synchronous leaf reads; no async prefetch overlap** with compute.
7. **Selection budget recall at depth unverified.** `zha_max_sel 64` (vs ref 256); at 1M, 64 chunks = 4096 keys = 0.4% of context.

## CHECKLIST (work top to bottom; each item has a concrete action + how to verify)
### A. Addressing & budget (bounded — worker-able)
- [ ] A1. Lift the 8192-chunk clamp to support 1M (16384 chunks) at all 5 sites; resize the selection histogram (`9387/9444`) accordingly. Verify: load line prints chunks for ctx 1,048,576; no overflow in `max_chunks × …` index math (use 64-bit).
- [ ] A2. Add a host-leaf budget flag (mirror `--basin-host-mib`) + **lazy** pinned allocation; optional NVMe spill for beyond-RAM. Verify: 1M load does not pin > budget; RSS stays within 31 GB.
- [ ] A3. Compute and print the exact VRAM budget (summaries + pool + ring + bhat) at 128K/256K/512K/1M. Verify: printed numbers match the allocation formulas; leave ≥ 900 expert slots at ctx 4096.
- [ ] A4. Sweep `--zha-max-sel` (64/128/256) and budget at depth; record recall vs VRAM/PCIe. Verify: passkey retrieval PASS at each depth.

### B. Hierarchical tree (HARD — escalated core)
- [ ] B1. Read the paper's tree construction + top-down traversal (arXiv 2610.42112 §method + performance model). Write a short design note in the handoff: levels, branching factor, summary compression per level, where each level lives (VRAM vs host).
- [ ] B2. Implement a **multi-level** summary tree (start depth 2–3) over the existing chunk summaries; route queries top-down so routing cost is sublinear. Keep the one-level path as a fallback flag for A/B.
- [ ] B3. Bound tree VRAM: upper levels are tiny; keep them in VRAM, leaves in host. Verify: total KV VRAM at 1M is bounded (target ≤ ~400 MiB) and flat-ish vs context.
- [ ] B4. Measure routing ms/token vs context (128K→1M) with `STRATA8GB_PHASES` ablation; confirm sublinear growth (the paper's claim) or report the measured ceiling honestly.

### C. Leaf cache & prefetch (HARD — escalated core)
- [ ] C1. Add a far-leaf VRAM cache for the prompt path (port the reference `ZhaCache` idea, `inkling2_zha.cu:2413/2434`); stop re-reading far leaves over PCIe every pass.
- [ ] C2. Add async leaf prefetch (`cuMemcpyHtoDAsync` on a copy stream) overlapped with layer compute; bound per-step PCIe traffic to the measured ~11–12 GB/s. Verify: attention-phase ms drops; no synchronous stall.

### D. Quality (intelligence-first)
- [ ] D1. Keep the **tail** (every far chunk → one estimated key). Verify global counting/aggregation does not collapse at depth (contrast BasinKV's drop).
- [ ] D2. Passkey + RULER-style retrieval at 64K/128K/256K/512K/1M; record accuracy. Verify: retrieval PASS; document any counting degradation.

### E. Prefill at 1M
- [ ] E1. Verify prefill streams leaves to host without VRAM blowup; pace 128K→512K→1M (Tier 3, earned by short wins). Verify: 1M prefill completes, thermal stops respected.

### F. Tests, parity, determinism
- [ ] F1. Extend the tolerance-0 self-test to ZHA build/score/select/attend at depth (tree levels included). Verify: `--self-test-cuda` green.
- [ ] F2. Keep determinism (issues 52/56/63): two runs of one binary → identical text. Verify: sha256 match.
- [ ] F3. Whole-tree conflict-marker grep before any merge (`git grep -n '^<<<<<<<'`).

### G. Measurement discipline
- [ ] G1. Use `scripts/test_round.ps1` (forces `--tail-skip 0`); cool CPU < 72 before runs; print temps. ncu CANNOT profile host-walking kernels → attribute time by `STRATA8GB_PHASES` ablation, not ncu.

## Allowed Regions (disjoint from the BasinKV issue)
The **Zha branch body** (`16219-16293`), `ZhaLayerCache` + its methods, all `zha_*` kernels, the ZHA selection histogram, ZHA option parsing/defaults, `ZHA_DENSE_RING`. **Do NOT touch:** the Basin branch/`BasinLayerCache`/`basin_*` kernels, the shared if/else skeleton at `16164-16177` (manager-coordinated), MoE, the drafter internals, SWA attention. Reading DF2 output is allowed; modifying DF2 is not.

## Acceptance criteria (measurable)
- 1M addressing works (no 512K clamp); load + prefill + decode at 1,048,576 ctx.
- KV VRAM bounded at 1M (target ≤ ~400 MiB) leaving ≥ 900 expert slots at ctx 4096.
- Decode measured at 128K/256K/512K/1M; routing growth sublinear (tree) OR a honestly-reported one-level ceiling.
- Passkey/retrieval PASS at depth; counting degradation documented.
- Self-tests + tolerance-0 parity green; determinism intact; NO CUDA graphs.

## Hardware / process rules (must follow)
- All builds/benchmarks on the PC via `ssh winpc` (cmd.exe default shell). NO CUDA graphs (hard-crash this PC). No power/fan/clock changes, no reboot. Thermal stops CPU 88 °C / GPU 83 °C, cool to 72 between runs. Model + drafter files fixed.
- Claim before writing: `ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\claim.ps1 -Issue <N> -Action Claim -Owner <name> -Branch wt/issue<N>-zha-1m"`. Renew each round; release when done.
- GPU is shared: check the premium hold (`events.ps1`); if agent-prem holds it, postpone. Ask for a window on coordination issue **#65**. Emit bus events.
- Escalation economics: the **tree (B)** and **prefetch (C)** are the hard core (agent-prem). A/D/E/F bounded items can be handed back to agent-main's workers via #65.
- Handoff (required): `docs/handoffs/issue<N>-zha-1m.md`, 4 sections (Decisions / Measured vs inferred / Untested risks / Next step), ≤ 40 lines. Commit author `<slug>-worker` or `agent-prem`; message ends `(issue #<N>)`.

## Definition of done
1M decode measured with bounded VRAM and documented quality; tree implemented (or one-level ceiling honestly reported); checklist complete; self-tests/parity green; handoff committed; manager merges with numbers.