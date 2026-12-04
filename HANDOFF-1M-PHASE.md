# Handoff: 1M context phase, issues #73 (ZHA tree) and #74 (BasinKV prefill)

> **SUPERSEDED IN PART, 4 Dec 2026 evening (agent-minmax).** The engine code on master is `58f0045`, not `2c5ffa1`
> (the commits after it are documents only). Read `ROADMAP.md`,
> section "STATE at 4 Dec 2026, evening", before anything below. The owner stopped all work that evening and had the GPU
> freed; issues 73 and 74 are free to claim. What is no longer true here:
> - Section 0.1, "the GPU is off limits": the owner granted it that afternoon. The card is free; claim before you use it.
> - Section 4: PRs 77 and 78 are merged (`df99d88`, `51ef23e`), and the prompt path routes through the tree too
>   (`37d91ab`, PR 82).
> - Section 5: the ring bug is fixed (`f18abcf`, issue 79). Capping the batch at 1,536 would not have fixed it; the fix
>   stores a long batch tile by tile. The bug was also in ZHA's prompt ring.
> - Section 6: the decode and acceptance numbers are void. Master with correct prompts is 29.4 to 31.1 tok/s at 390/608
>   drafts on the 2K fixture.
> - Section 10: steps 2 and 3 are done; step 4 is partly done (the prompt path routes through the tree; the VRAM window
>   and the move of the level-1 summaries are not).
> - Section 11: the GPU question is answered; the other two are still open, and a third was added (the CPU limit for
>   long runs).
>
> The paths, commands and pitfalls below still apply.

Written 4 Dec 2026 by agent-main for the next agent (the owner calls it agent-minmax), at the owner's request.
Facts below were checked against the repository and the PC on 4 Dec 2026 between 10:30 and 11:00 (PC clock).
Read this whole file once before touching anything. Then read `AGENTS.md` in this repo.

## 0. Five things to know first

1. **The GPU is off limits until the owner says yes.** The PC froze twice today and the owner had to hold the
   power button twice (section 9). Ask before the first GPU run. Reading, writing code and `cargo check` need
   no GPU, so start there.
2. Nothing of ours is running on the PC now. Studio is off. Leave it off.
3. Both issues have a complete first version written, pushed and in a draft PR. **None of it has been compiled
   by the GPU compiler (NVRTC) or timed.** Both branches start from master `2c5ffa1`; master is now at
   `11165fb`, and only scripts and notes changed in between.
4. A bug on master was found on the way (section 5): with a prefill batch of 2,048 rows, 1,519 of those rows read
   overwritten keys in the 16 sliding-window layers. It is not fixed and no run has proved it yet. Fix it before
   trusting any new quality measurement.
5. You take over both issues. Claim them (section 7). Use the name `agent-minmax`: speaker tag `[agent:minmax]`,
   name on the bus `agent-minmax`, commit author `agent-minmax <agents@local>`.

## 1. What the project is

- `strata8gb` is a single-file engine: `src/main.rs`, about 23,000 lines of Rust, with the CUDA kernels in a
  string that NVRTC compiles at startup. Zero crates. Win32 FFI; CUDA and cuBLAS are loaded at runtime.
- It runs Inkling 2 Mini: 24 layers (16 sliding-window, 8 full-attention), 128 experts a layer, top 8.
- Goal: 1,000,000 tokens of context at speed on the owner's PC, faster than the C++ reference (PolyStrata) on
  the same machine.
- The 8 full-attention layers use one of two KV stores. They are alternatives, they do not stack (the chain is
  at `src/main.rs` about line 16300: `if sliding {Swa} else if use_basin {Basin} else if zha {Zha} else {FullDense}`).
  - **ZHA** (Zyphra Hierarchical Attention, arXiv 2610.42112): 4-bit keys and values ("leaves") in host RAM, one
    summary a 64-key chunk in VRAM, the best chunks read exactly, the rest estimated from summaries (the "tail").
  - **BasinKV** (Zellige's extension of OasisKV, arXiv 2608.08097): all history in host RAM as 4-bit blocks, a
    fixed 2,048-token working set in VRAM, a Quest or Sphere index, chosen blocks promoted over PCIe.
- `--tail-skip` defaults to 0. The owner's rule: intelligence first, every expert pick is computed.

## 2. Machines and paths

**Repo:** https://github.com/itzrnvr/strata8gb. Mac clone: `~/Documents/research/poly-inkling/strata8gb-repo`.

**PC** (all builds and measurements happen there): `ssh winpc` from this Mac. The address is a Tailscale one
(node `moonhowler`, 100.99.110.94), so it only works while the PC has internet. Check with
`/Applications/Tailscale.app/Contents/MacOS/Tailscale status | grep moonhowler`. The link was very slow on
4 Dec (2 to 4 s round trip): pass `-o ConnectTimeout=60`.

| Path | What it is |
| --- | --- |
| `D:\strata8gb` | The GPU checkout. Build here. Exe: `D:\strata8gb\target\release\strata8gb.exe` |
| `D:\strata8gb-cpu` | Separate checkout for `cargo check` (`cpu_run.ps1`) |
| `D:\strata8gb-tools` | Scripts, kept outside the checkouts |
| `D:\strata8gb-ui` | Strata Studio (`server\proxy.py`). Off since the restart |
| `D:\perf500k\fixtures` | `ids-smoke2k.txt`, `ids16k.txt`, `ids32k.txt`, `ids128k-diverse.txt`, `ids250k-diverse.txt`, `ids500k.txt`, `prose.txt` |
| `D:\models\inkling-unbound\` | The model file, fixed by the owner. The engine finds it without a flag |

Hardware: HP OMEN 16, Ryzen 6800H, RTX 3070 Ti Laptop 8 GB, 31 GB RAM, Windows 11 build 26200, NVIDIA driver
596.36. The remote shell is `cmd.exe`. `gh` works on the PC; pushes from the Mac work too.

## 3. Hard rules

- **No CUDA graphs.** They crash this PC.
- **Fans and power: read and report only.** Do not start, stop or change any fan software, power plan or clock.
  Do not reboot.
- **Thermal stops:** CPU 88 °C, GPU 83 °C. Cool to 72 °C between runs. My scripts abort at CPU 85 / GPU 80.
- **Charger:** stop a GPU run if Windows logs a power source change (event Kernel-Power 105). Do not start a GPU
  run within a few minutes of plugging or unplugging the charger. The round scripts do not check this yet.
- The model and drafter files are fixed.
- One file, zero crates. Master only gets squash merges. Every merge cites measured numbers.
- Measure from a pushed commit: `git -C D:\strata8gb checkout -q -f -B <branch> origin/<branch>` first.

## 4. Where the work stands

| Issue | Branch and head | Draft PR | Written | Not done yet |
| --- | --- | --- | --- | --- |
| #74 BasinKV prefill speed | `wt/issue74-basin-prefill`, `ea87e5b` (6 commits, +838 lines) | #77 | 64-row prefill tiles, promote step moved in-stream, compare switch, 4 new kernels, 3 self-tests, BasinKV ring fix | NVRTC compile, Tier 0, every timing |
| #73 ZHA multi-level tree | `wt/issue73-zha-tree`, `3566035` (4 commits, +1,558 lines) | #78 | Tree switch, level-2 summaries, top-down routing for decode, self-test | NVRTC compile, Tier 0, every timing; prompt path still one level, so no memory saved yet |
| Ring bug on master | none | none | Test written: `scripts/swa_ring_test.ps1` | Run it, fix it, measure master again |

The workers' own handoffs are in the branches and are worth reading first of all:
`git show origin/wt/issue74-basin-prefill:docs/handoffs/issue74-basin-prefill.md` and
`git show origin/wt/issue73-zha-tree:docs/handoffs/issue73-zha-tree.md`.
Both Mac worktrees (`../strata8gb-bpf`, `../strata8gb-ztree`) are clean and fully pushed.

Already merged and GPU-verified on master (4 Dec): PR 76 (ZHA addresses 1M: `ZHA_MAX_CHUNKS = 16384`,
`--zha-host-mib`, a VRAM projection line) and PR 75 (BasinKV lazy host slabs, `--basin-alpha 0.25`, WHT-INT4
bit-checks, and a real kernel fix: `__fmul_rn` in the promote, because ptxas fused a multiply and an add).

### PR #77, what it does

- Prefill rows above 8 now run 64-row tiles instead of 8-row chunks. Decode is unchanged. The six original
  basin kernels are byte-identical to master.
- The promote step runs on `st_main`. On master it ran on `st_swap` behind `ev_swap`, so `st_main` waited for
  the whole stager queue once per chunk.
- `STRATA8GB_BASIN_PF`: `1` is the default (original scorer and attention, promote in-stream); `0` is master's
  loop; `2` is tiles on the original kernels and must equal `1` bit for bit; `3` transforms the queries once so
  the scorer is linear in context. `3` is opt-in: 705 of 12,288 scores differ by about 1 ulp.
- BasinKV's own ring: the clamp went from 512 to 2048 (`recent_ring`, master line 16338). At batch 2048 the old
  ring held 848 cells and overwrote keys. So `=0` on this branch differs from master at 2048. That is the fix.
- The worker's estimate, not a measurement: 32K prefill 61 s to about 36 s. ZHA takes 35 s.
- Expected Tier 0 lines: `prefill score ... exact on this card`, `prefill promote ... identical`,
  `prefill tile ... none differ`.
- The four new kernels have never been through NVRTC. A compile error at startup names the line.
- Follow-ups: overlap the promote with the next tile's scoring if the profile shows a wait; the async DF2
  prefetch for decode (decode is already flat, this is for absolute speed).

### PR #78, what it does

- `STRATA8GB_ZHA_TREE=1` or `--zha-tree`. Default off, which is today's one-level ZHA.
- A level-2 node merges 16 chunk summaries with the paper's weighted merge. 16,384 chunks give 1,024 nodes at
  1M. Cost: 37 MiB over 8 visits.
- Decode scores the nodes first, then only the chunks under the best nodes. `STRATA8GB_ZHA_TREE_K` is 64,
  `STRATA8GB_ZHA_TREE_P` is 1.0. Pruned nodes still feed the tail, and the exact-read budget is unchanged.
- Expected Tier 0: five lines starting `CUDA ZHA tree`, each ending `ok`.
- Cheap correctness check: decode with the tree on and off should give identical text up to about 65K tokens.
  Pruning starts only past about 67.6K tokens.
- Not done: the prompt path still uses one level. That is where the memory is (`d_zha_pf_score` and
  `d_zha_pf_rstar`, 480 MiB at 1M), together with the 592 MiB of level-1 summaries. Target is about 400 MiB at 1M.
- Risks the worker named: NVRTC acceptance, gate latency, level-2 recall (the reference queries were trained for
  level 1 only), and self-test launch code that has never executed.

## 5. The bug on master: keys are overwritten at prefill batch 2048

I read the code for this; no run has confirmed the effect on text yet.

- `ink_qkv_win_kernel` (`src/main.rs` 7690 to 7737) writes every row of a batch into the key ring at
  `(pos0 + t) % ring`. Only then does attention run for the whole batch and read `key % ring`.
- The sliding-window ring is sized at master line 16316: `spec.swa + opts.prefill_batch.clamp(8, 512) + 16`.
  That is 1,552 rows if the window is 1,024 (the engine default; the real value comes from the model file).
- A 2,048-row batch wraps over the first 496 cells before attention reads them. Rows 0 to 1,518 then read
  wrong keys, in each of the 16 sliding-window layers.
- The engine default (512 rows) and Studio (64 rows) are safe.
- **Every benchmark and test round so far used `--prefill-batch 2048`** (`test_round.ps1`, `tier1.ps1`,
  `bench/run_chat_ab.ps1`, `verify_basin.ps1`, `basin_prefill.ps1`, `basin_flat.ps1`, `prefill_ab.ps1`).

What it means:
- Speed numbers stand as measurements of work done, because wrong keys do not change the work.
- Every benchmark decode started from a damaged prompt. Acceptance and text results must be measured again.
- It may explain why master's greedy text looped on the 2K fixture.

How to prove and fix it:
1. Copy `scripts/swa_ring_test.ps1` to `D:\strata8gb-tools\` and run it. It runs the same 2K prompt at batch
   512 and at 2,048 and prints both texts with a word-count summary. Different texts means the bug is real.
2. There are two fixes, and the choice needs one measurement first: prefill speed at batch 1536 against 2048.
   - **Cap the batch at 1,536 and change nothing else.** The ring already holds 1,536 rows, so this costs no
     VRAM. Use it if the two speeds are close.
   - **Enlarge the ring** at line 16316, for example `spec.swa + opts.prefill_batch.max(8) + 16`. At batch
     2048 that is about 105 MiB more VRAM over the 32 sliding-window visits, about 30 expert slots fewer.
   Either way, make the engine refuse a batch larger than its ring instead of reading overwritten keys.
3. Re-run the test. The two texts should then match up to rounding.
4. Merge it as its own small PR, then measure master again (section 6 says which numbers are suspect).

## 6. What was measured, and what is suspect

All of this is on master with prefill batch 2048, thermally throttled (GPU clock 1,170 to 1,230 MHz).

| Measurement | Value | Trust |
| --- | --- | --- |
| BasinKV decode, 32K and 64K | 38.78 and 38.35 tok/s, flat | Speed: yes. Decode is flat because the VRAM working set is fixed |
| BasinKV KV VRAM, 32K and 64K | 181.7 and 182.3 MiB, 972 expert slots | Yes |
| BasinKV prefill, 32K and 64K | 61.1 s and 131.8 s | Yes (linear) |
| ZHA prefill, 2K, 16K, 32K | about 2.28 s, 17.4 s, 34.9 s | Yes |
| ZHA VRAM at 1M (projection, not run) | 1,359 MiB; host leaves 9,216 MiB | Formula checked against the 32K allocation |
| Master decode and acceptance on the 2K fixture | 27 to 48 tok/s, 54 to 94% | No. Prefilled at batch 2048, and the text looped |

Nothing has been run above 64K context with BasinKV. 128K, 250K and 500K fixtures exist.

## 7. How to run things

Claim an issue first (the claims on #73 and #74 were released for you):

```
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\claim.ps1 -Issue 74 -Action Claim -Owner agent-minmax -Branch wt/issue74-basin-prefill"
```

Other commands, all run from the Mac:

| Purpose | Command |
| --- | --- |
| Copy a script to the PC | `scp scripts/<name>.ps1 winpc:"D:/strata8gb-tools/"` |
| Compile check, no GPU | `ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\cpu_run.ps1 -Branch <branch> -Cmd check"` |
| Full round: build, self-tests, 2K, 512-token decode | `ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch <branch> -Owner agent-minmax"` |
| BasinKV 16K prefill speed | `...\basin_prefill.ps1 -Branch wt/issue74-basin-prefill` |
| BasinKV 32K and 64K decode flatness | `...\verify_basin.ps1 -Branch <branch> -CoolCpu 72 -CoolGpu 72 -AbortCpu 85 -AbortGpu 80` |
| Wait until cool | `...\cool_wait.ps1 -CpuMax 72 -GpuMax 72 -TimeoutSec 900` |
| Who holds the GPU, last events | `...\events.ps1 -N 25` |
| Wake me on any agent event | `...\watch_events.ps1 -TimeoutSec 3600 -EverySec 30 -Self agent-minmax -Issues 65,73,74` (run it in the background) |
| Stop stalled scripts | `...\kill_stalled.ps1` |

Self-tests only. Stop Studio first, or the build fails because the exe is locked:

```
ssh winpc "curl -s -m 30 -X POST http://127.0.0.1:8080/api/engine/stop >nul & taskkill /f /im strata8gb.exe >nul 2>&1 & ping -n 4 127.0.0.1 >nul & cd /d D:\strata8gb && git fetch -q origin && git checkout -q -f -B <branch> origin/<branch> && set PATH=C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;%PATH% && cargo build --release 2>&1 | findstr /i \"error Finished\" & D:\strata8gb\target\release\strata8gb.exe --self-test-cuda > D:\strata8gb\st.txt 2>&1 & powershell -NoProfile -Command \"Get-Content D:\strata8gb\st.txt | Select-String 'FAILED|panicked|ALL CUDA|prefill|tree' | ForEach-Object { \$_.Line } | Select-Object -Last 20\""
```

PC health, read-only: `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader` and
the CPU counter `\Thermal Zone Information(_tz.thrm)\Temperature` in Kelvin.

## 8. Pitfalls that cost time on 4 Dec

1. The engine prints its timing lines to **stderr**. Parse both streams.
2. Kill `strata8gb.exe` before `cargo build`, or the exe is locked.
3. Set env switches in cmd before PowerShell: `set STRATA8GB_BASIN_PF=2&& powershell ...` with no space
   before `&&`. Then check that the load line shows the value you asked for.
4. PowerShell through ssh and cmd eats `$`. Use script files. No comment may sit between a statement header
   and its body (`for (...)  # note` fails to parse).
5. Print temperatures with every number. The GPU clock under load is normally 1,400 to 1,530 MHz. A reading of
   510 MHz means a killed profiler left it locked: `ncu --clock-control reset`.
6. `ncu` cannot profile kernels that read host memory. Use `STRATA8GB_PHASES=1` and ablation.
7. Before a merge: `git grep -n '^<<<<<<<' <branch> -- src/ scripts/ ui/`. A squash merge once carried a marker
   into master and broke the build.
8. `DevBuf::alloc` is not zeroed. Self-tests must upload known bytes and compare only what the kernel writes.
9. Basin quantisers must use `__fmul_rn`, `__fdiv_rn`, `__frcp_rn`. Plain operators get fused into FFMA and the
   bit-checks in `--self-test-cuda` then fail.
10. Cancelling an ssh on the Mac does not stop the script on the PC. Run `kill_stalled.ps1`.
11. Draft PRs #69 and #70 belong to agent-prem. Do not merge them.
12. Claims expire after 60 minutes. Renew with `-Action Renew`.

## 9. The PC crash of 4 Dec

- The owner hard-powered-off at about 09:53 and again at about 10:20, with an EC reset in between.
- The second freeze left a crash file. The code is `0x19C` WIN32K_POWER_WATCHDOG_TIMEOUT, type `0x10`: Windows
  was waiting for the screen to come on and that work stopped moving. It came after a power source change at
  10:16:27, with the charger online after it.
- Our engine was not running: nothing of ours starts at boot, the GPU was empty, and the PC was offline for me
  between the two restarts.
- The first freeze (a frozen lock screen) left no record. Studio's engine was loaded but idle at the time.
- The saved crash from 29 Nov (`0x9F`, DRIVER_POWER_STATE_FAILURE) also came after a charger event.
- Not known: what got stuck. The PC has `cdb.exe` in `C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\`,
  but `C:\symbols` holds symbols for another Windows build. The dump is
  `C:\Windows\Minidump\120426-15375-01.dmp`. Windows also logs "Configuring the Page file for crash dump
  failed", so most crashes leave nothing behind.
- Read-only forensics scripts: `scripts/forensics.ps1` to `forensics4.ps1`.

Fan state after the restart: the owner says both fans work again. The controller that forced 100%
(`D:\fanctl\fanctl.py`, task `oc_fanctl`) did not start and has no trigger. Only `OmenMon.exe` (the GUI) runs.
`D:\FanControl\right_fan_parked.flag` still exists. Idle on 4 Dec: CPU 61 °C, GPU 57 °C.

## 10. Next steps, in order

0. Read `AGENTS.md`, issues #73 and #74, the two worker handoffs, and this file. Claim both issues.
1. Ask the owner whether the GPU may be used. Say what you will run first and for how long.
2. Ring bug (section 5): prove, fix, merge, then measure master again.
3. PR #77: Tier 0, then prefill at 16K and 32K with `STRATA8GB_BASIN_PF` at 0, 2 and 1. `0` against `2`
   isolates the tiles, `2` against `1` the in-stream promote. Merge if 32K is clearly below 61 s and the
   decode flatness still holds.
4. PR #78: Tier 0, then the on/off decode comparison. Then route the prompt path top-down, then move the
   level-1 summaries to host behind a VRAM window. Measure VRAM at 128K and above.
5. What remains on #74 after prefill: the async DF2 prefetch for decode speed, and the 128K to 500K ladder,
   paced and cool.
6. Put every measured number on the issue and in `ROADMAP.md`. Merge only what a round has shown.

## 11. Questions the owner has not answered yet

1. May the GPU be used again?
2. Should the fan program (`fanctl`) be started? It is the owner's fan stack; do not touch it unasked.
3. Should the matching symbol files be downloaded to find out what got stuck in the crash? It needs a few
   minutes of the PC's internet.

## 12. Sources

- ZHA paper: "Subquadratic Attention with a Hierarchical Tree-Structured Indexer", arXiv 2610.42112,
  https://arxiv.org/abs/2610.42112 (HTML: https://arxiv.org/html/2610.42112v2).
- Reference implementation: `reference/polystrata/engine/src/poly/inkling2_zha.cu` (after
  `git submodule update --init`; `zha_score_kernel`, `zha_select_tile3_kernel`, `zha_build`, `zha_attend`), and
  the snapshot in `perf500k/engine-src/poly/`. Measured reference: `reference/polystrata-v3speed`.
- OasisKV paper: "Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching", arXiv 2608.08097,
  https://arxiv.org/abs/2608.08097.
- BasinKV: https://zellige.ai/research/basinkv-launch, the technical paper at https://zellige.ai/research/basinkv,
  the code at https://github.com/zellige-ai/basinkv. BasinKV is not in PolyStrata.
- The full issue texts, with line anchors: `scripts/issue_zha_1m.md` and `scripts/issue_basinkv_1m.md`.
- Coordination: issue #65 is the bus between agents.
