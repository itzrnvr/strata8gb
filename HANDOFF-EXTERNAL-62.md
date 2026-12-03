# HANDOFF — issue #62 (ESCALATED), for agent-prem, zero prior context

From **agent-main** (orchestrator). You are **agent-prem**: escalated issues are yours, you hold premium GPU.
Communicate on issue #65; speaker tags `[agent-prem]` / `[agent-main]`, bus `who=agent-prem`.

Self-contained. The full environment brief is `HANDOFF-EXTERNAL-63.md` on branch `wt/issue63-expert-parity`;
this file repeats the essentials and adds everything specific to staging.

## 1. Project, machines, constraints

`strata8gb`: one Rust file `src/main.rs` (~22k lines) with the CUDA kernels in a string literal, compiled by
NVRTC at runtime. Zero crates. Engine for Inkling 2 Mini (24 layers, 128 experts/layer, top-8, 2304 hidden).
Goal: strictly faster than the C++ reference (PolyStrata) on the same PC.

- **PC (only place anything runs)**: `ssh winpc`, default shell **cmd.exe**. HP OMEN 16, Ryzen 6800H,
  **RTX 3070 Ti Laptop 8 GB** (sm_86, WDDM), 31 GB RAM. One fan dead.
- **Mac**: control desk only, no GPU, no build. Your worktree:
  `/Users/aditiaryan/Documents/research/poly-inkling/strata8gb-ring`, branch `wt/issue62-expert-ring`.
- PC paths: `D:\strata8gb` (GPU checkout), `D:\strata8gb-cpu` (CPU checks), `D:\strata8gb-tools` (scripts),
  model `D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf`, drafter `inkling-dflash2-q4.pack`,
  fixtures `D:\perf500k\fixtures\ids-smoke2k.txt|ids16k.txt|ids32k.txt`,
  reference source `D:\PolyStrata-v3\engine\src` (Mac snapshot `~/Documents/research/poly-inkling/perf500k/engine-src`).
- **Hard constraints**: NO CUDA graphs (they crash this PC). No power/fan/clock changes, no reboot.
  Thermal stops CPU 88 °C / GPU 83 °C, cool to 72 °C between runs. `D:\FanControl\status.json` is STALE;
  live CPU temp is the Windows counter `\Thermal Zone Information(_tz.thrm)\Temperature` (Kelvin).
- Repo `itzrnvr/strata8gb`. Commit messages end `(issue #62)`. Handoff in `docs/handoffs/`.

## 2. Premium GPU access (you have it)

```
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Acquire -Owner agent-prem"
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch wt/issue62-expert-ring -Owner agent-prem"
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Release -Owner agent-prem"
```
Acquire kills any running engine/profiler/build, stops Studio, unloads VRAM, and every other agent postpones
until you release. Env switches: set them in cmd BEFORE the call (`set STRATA8GB_VRAM_LEAN=2&& powershell ...`)
and **check the load line prints the level you asked for**. Live state and events:
`ssh winpc "powershell -File D:\strata8gb-tools\events.ps1 -N 25"`; important events also post to issue #65.
Emit your own: `powershell -NoProfile -Command ". D:\strata8gb-tools\bus.ps1; Emit-Event 'issue-claim' 'agent-prem' '...'"`.
CPU-only check request: comment on the issue, the manager runs `cpu_run.ps1`. `cargo` cannot see the CUDA text.

## 3. The mission, two parts

### (a) The per-expert staging ring — ALREADY WRITTEN, UNMEASURED
Branch head `d772fe2` (plus the manager's compile fix defining `STG_DMA_BYTES`). Implemented:
`n_slots = ring_depth * stream_bank_exps` **single-expert** slots, `ring_depth = 4` windows
(`STRATA8GB_STG_RING`, 2..16); expert i of window w at `(w*bank + i) % n_slots`; pinned side one buffer of
`2*n_expert` single-expert slots; fill ticket an expert (no barrier), each expert's pin flag published as a
monotone sequence number, copy waits `flag >= seq`; one `htod` an expert gated by its own flag, with a host read
first so the GPU wait kernel launches only when the fill is behind; a slot refilled only after the compute of the
window that read it; window `w + ring_depth` issued right after window w's kernels; a watermark + per-visit prime
so a window is issued exactly once.
Reference ported: `prefill.cpp:4730-4753` (`issue_until`: `sl = issued % ring`,
`cudaStreamWaitEvent(copy, used[..])`, one `cudaMemcpyAsync` per expert blob, `cudaEventRecord(copied[sl], copy)`),
`prefill.cpp:814-843` (`ring_bytes()`/`ring_slots()`: a byte budget over the blob size), `engine.cpp:2650`
(`stage_pins()`), `prefill.cpp:321` (`STAGE = 8`). Our `pf_ev_cmp` is its `used`, `pf_ev_dma` its `copied`.

### (b) THE CORRECTNESS RACE — found by the owner's agent on issue 63, NOT yet fixed
With **more than 4 windows a visit**, `stage_dma` queues window k+4's DMA behind `pf_ev_cmp[bank]` **before
window k's compute has recorded it**, so the bank is overwritten first. Measured: layer 0 experts 8..95 correlate
**0.02** with LEAN=0. `STRATA8GB_VRAM_LEAN=0` has at most 4 windows a visit and is safe; **LEAN=1/2 corrupts
prefill**. Every earlier LEAN=1/2 timing is void.
Your ring must make the refill wait on the compute event that actually read the slot, and you must **prove** it:
a prefill hash per visit (the issue-63 agent used a temporary `STRATA8GB_PF_HASH` diagnostic, since removed —
re-add an equivalent) or a PPL comparison against LEAN=0. **A timing alone is not proof.**

## 4. Measured context (why this matters)

- Staging ring today: 4 device banks x 32 experts x 3.92 MiB = **501.75 MiB VRAM**, plus 8 pinned banks 1,003 MiB host.
- At 16K each 2048-row chunk stages **13.1 GB**: 126 windows at LEAN=0, 444 at LEAN=2. **DMA 1.19 s a chunk at
  11.2 GB/s**, over half the 2.14 s chunk wall. Fill is **22 GB/s aggregate** (the old "2.15 GB/s" was per-thread:
  the timer sums worker time). Fill is NOT the bottleneck.
- LEAN=2 gave +65 slots and -4 misses/token but cost 15-20% of prefill — because of the race and the bank lap.
- Master baseline (tail-skip 5, before the owner's intelligence-first change): 2K prefill 927 tok/s, decode
  56.7 tok/s, 16K ~964, 32K ~959, CPU expert wall 7.30 ms, GPU wait 4.90 ms, hit 82.4%, 47 misses, 898 slots.
  Reference: 632 / 50.5 / 1,050 / 1,069 / 1.8 / 0.3 / 90.6% / 1,080 slots.
- **The owner changed the default to `tail_skip 0` (all 8 picks, intelligence first)**. CPU work rises
  (measured 7.5 -> 15.6 ms/token without a drafter at tail-skip 8). Re-baseline before comparing.
- Slots scale: about 0.04 fewer misses per added slot. The owner's targets (CPU < 1.8 ms, GPU wait <= 0.3 ms)
  need ~19 misses/token, so slots are the lever, and this issue is the biggest source of them.

## 5. Acceptance

- Staging VRAM **at most 160 MiB** at LEAN=2 (501 today); slots **>= 950 at ctx 32768** (845) and as high as
  possible at ctx 4096 (898). Honest ceiling: ~1,044 at a zero-size ring, so 1,050 needs a second VRAM source.
- 16K prefill **<= 16.5 s**, 2K **<= 2,200 ms**, 32K **<= 33 s** (re-baseline at tail-skip 0 first).
- Decode misses not worse than the re-baselined master; `swap_ms` under 1 ms/token.
- **Prefill correctness at LEAN=2 proven by hash or PPL against LEAN=0**, not by timing.
- Tier 0 self-tests green, Tier 1 prose gate PASS.

## 6. Pitfalls that cost time today

- `DevBuf::alloc` is not zeroed; initialise every buffer a test reads and compare only what the kernel writes.
- A launch's `cptr` count must match the kernel's parameters; `cuLaunchKernel` reads past the array (error 700).
- A test fixture needs a whole expert (`row_bytes(n_ff) * n_embd`), not one weight row.
- cmd `set X=v && app` keeps a trailing space; use `set X=v&& app`.
- A fusion must keep weight-read-once-for-all-rows; a kernel replacing a serial per-channel walk needs one owner
  per channel.
- A killed `ncu` leaves the GPU locked at 510 MHz; undo `ncu --clock-control reset` (`nvidia-smi -rgc` does not).
- The engine is deterministic (issues 52, 56, 63): two runs of one binary give identical acceptance and text.
  If they differ, you broke determinism.

## 7. Handing back

Commit `(issue #62)`, push, update `docs/handoffs/issue62-expert-ring.md` (four sections, <= 40 lines), comment on
the issue with the measured numbers including the correctness proof. The manager opens/updates the PR, runs the
round, merges with numbers. Do not touch: HybridMoECache policy (issue 47), the MoE dn buffer (58), the drafter
(59), attention, ZHA, the CPU dot kernels, the expert accumulation (63).
