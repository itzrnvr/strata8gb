# HANDOFF — issue #63, for an agent with no prior context

Read this whole file before touching anything. It is self-contained. Everything labelled **measured** was
measured on the target PC today (3 Dec 2026); everything else is a reading of the code or an inference, and is
labelled as such.

---

## 1. What this project is

`strata8gb` is a from-scratch inference engine for the model **Inkling 2 Mini** (a 24-layer MoE transformer,
128 experts a layer, top-8 routing, 2304 hidden, 24 query heads / 8 KV heads, head dim 128, sliding-window
attention on 16 layers and full attention on 8). It is written as **one Rust file, `src/main.rs` (~22,000
lines), with zero crates**: Win32 FFI, and CUDA/NVRTC/cuBLAS loaded at runtime. The CUDA kernels live in one big
Rust string literal inside that file and are compiled by NVRTC at process start.

The goal is to be **strictly faster than the C++ reference engine (PolyStrata)** on the same PC, on prefill,
decode and long context, while copying the reference's recipe rather than inventing a new one. The reference
source is available and is the authority for "how it should work".

GitHub: `https://github.com/itzrnvr/strata8gb` (public). `gh` is authenticated on the PC via `GH_TOKEN`.

## 2. The hardware and the two machines

**The Windows PC is the only place anything runs.** HP OMEN 16, Ryzen 7 6800H (8c/16t), **RTX 3070 Ti Laptop
8 GB VRAM** (sm_86, WDDM), 31 GB RAM, DDR5. One fan is dead (the right one reads 0 rpm); the left fan works.
The GPU's normal load clock is 1,400–1,530 MHz; its power ceiling is the laptop's own ~88–101 W.

**The Mac is a control desk only**: notes, scripts, a clone of the repo. No GPU, no engine build, no model file.
Never build, run, benchmark or serve on the Mac.

Reach the PC with `ssh winpc` (key auth, no password). **The default remote shell is cmd.exe, not PowerShell.**
`cd /d D:\... && git ...` works as written; wrap PowerShell as `powershell -NoProfile -Command "..."` or
`-File script.ps1`. Keep each ssh call to one short chain; long work goes in a background task.

### Paths on the PC
| path | what |
|---|---|
| `D:\strata8gb` | the GPU checkout. Builds and runs here. |
| `D:\strata8gb-cpu` | a separate worktree for CPU-only checks, own target dir, never disturbs a GPU run |
| `D:\strata8gb-tools` | scripts kept OUTSIDE the checkout (a checkout overwrites tracked files) |
| `D:\strata8gb\target\release\strata8gb.exe` | the engine binary |
| `D:\models\inkling-unbound\Inkling-2-Mini-Unbound-v3.1-IQ3_M.gguf` | the model, 13,258,938,528 bytes. **Fixed by the owner, do not swap.** |
| `D:\models\inkling-unbound\inkling-dflash2-q4.pack` | the drafter (speculative decoding) pack |
| `D:\perf500k\fixtures\ids-smoke2k.txt`, `ids16k.txt`, `ids32k.txt` | token-id prompts: 2048, 16384, 32768 tokens |
| `D:\PolyStrata-v3` | the C++ reference engine worktree (branch perf/v3-speed) |
| `D:\perf500k-v3\v3s_run.py` | the reference's harness (locks the GPU, watches charger/temps) |
| `D:\FanControl\v2` | the fan stack v2. **Read only. Never change it.** |

### Paths on the Mac
| path | what |
|---|---|
| `~/Documents/research/poly-inkling/strata8gb-repo` | the main clone, branch master |
| `~/Documents/research/poly-inkling/strata8gb-parity` | **YOUR worktree**, branch `wt/issue63-expert-parity` |
| `~/Documents/research/poly-inkling/perf500k/engine-src/` | a read-only snapshot of the C++ reference source |
| `~/Documents/research/poly-inkling/strata8gb-repo/AGENTS.md` | the operating contract (read it) |
| `~/Documents/research/poly-inkling/strata8gb-repo/ROADMAP.md` | measured state and issue status |

## 3. Hard constraints (owner-set, not negotiable)

- **NO CUDA graphs.** They hard-crash or reboot this PC. No `--graphs`, no graph capture/replay.
- **No changes to power plans, clocks, fans, OmenMon/OmenDash. No reboot.**
- Thermal stops: **CPU 88 °C, GPU 83 °C**; cool to 72 °C between runs. Live CPU temperature: the Windows counter
  `\Thermal Zone Information(_tz.thrm)\Temperature` (Kelvin). Live GPU: `nvidia-smi --query-gpu=temperature.gpu`.
  **`D:\FanControl\status.json` is STALE** (last written 2 Dec 12:32) — do not read it as live.
- Charger: stop a run if AC is gone for more than 3 s.
- Single file `src/main.rs`, no crates. Inline PTX only where the reference has it.
- The model and drafter files are fixed.

## 4. The workflow (who does what)

There is a **manager** agent (owns the repo, the PC, the GPU, merges, PRs, issue states) and **workers** (own
one issue's code regions in their own worktree). You are taking issue #63 as its owner.

- One issue = one worktree = one branch = one PR. Branch naming `wt/issue<N>-<slug>`.
- **The issue is the lock.** Before starting anything, `gh issue view <N>` and read labels + comments.
  `status/in-worktree` or a comment naming a branch = TAKEN. `status/ready` = free. `status/blocked` = parked.
- Workers **never run the GPU**. They may request a CPU-only check (below); the manager runs it.
- The manager opens the PR **as a draft at delivery**, runs the test round, comments the measured numbers,
  marks it ready and squash-merges. Every merge cites numbers.
- Commit messages end `(issue #63)`. Commit author is the entity that wrote it, never the owner's name.
- Every branch commits a handoff `docs/handoffs/issue63-*.md`, four fixed sections, ≤40 lines:
  **Decisions / Measured vs inferred / Untested risks / Next step**.

### Event bus: you are notified, and you must notify
- **Watch coordination issue #65** on GitHub. Important transitions are posted there the moment they happen:
  `gpu-premium-acquire|granted|release`, `round-preempted`, `pr-open`, `pr-merge`, `issue-claim`.
- Read the live state any time (who holds the GPU, the last events):
  ```
  ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\events.ps1 -N 25"
  ```
- **Emit your own events** so others know what you are doing. From the PC, or via ssh:
  ```
  powershell -NoProfile -Command ". D:\strata8gb-tools\bus.ps1; Emit-Event 'issue-claim' 'agent63' 'wt/issue63-expert-parity'"
  ```
  Kinds you should emit: `issue-claim` when you start, `round-start`/`round-end` (the round script does this for
  you), `pr-open` when you hand back. A state change that is not on the bus did not happen.
- Before any GPU action, check the bus and the hold. While a premium hold by another owner exists, do not run.

### Asking for a CPU check (no GPU needed)
Post on the issue:
```
gh issue comment 63 --repo itzrnvr/strata8gb --body "[owner] CPU-RUN REQUEST: branch wt/issue63-expert-parity, commit <hash>, command cargo check"
```
The manager runs `D:\strata8gb-tools\cpu_run.ps1 -Branch wt/issue63-expert-parity -Cmd check` and posts the
output. **`cargo` cannot see the CUDA text** (NVRTC compiles it at runtime), so a green cargo check does not mean
the kernels compile. Delimiter balance and the CUDA self-test are the real check.

### The GPU test round (manager runs it)
```
powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch wt/issue63-expert-parity
```
It stops the live Studio engine, checks out the branch, builds, runs `--self-test-cpu` (kernel A/B) and
`--self-test-cuda`, then Tier 1 (2K prefill + prose gate + **acceptance parity**), then a 512-token decode with
the profile. `-Long` adds 16K and 32K. `-DecodeTokens 64` for a quick iteration. `-EnvVars` is unreliable through
ssh; set env in cmd before the call: `set X=1&& powershell -File ...`, and **check the load line prints the level
you asked for**.

## 5. The issue, in full

### The problem
An MoE layer's output for a token is the weighted sum of its top-8 experts. Experts resident in VRAM are computed
**on the GPU**; the rest are computed **on the CPU** (the "Bell" path) and their results added. The two paths
produce **slightly different floating-point results** for the same expert and the same activation. Therefore
**which experts happen to be resident changes the model's output**.

### Why that is a problem (measured today)
- Issue #59 changed the drafter's weight storage to the pack's 4-bit form. Its arithmetic was verified
  **bit-exact** (every MMA lane, both row groups, against master and against the reference's own kernel).
  It frees 187 MiB → **+52 expert slots**.
- With those +52 slots, draft acceptance on the 2K fixture fell **88.1% → 36.4%** and decode **56.7 → 25.6 tok/s**.
- With `STRATA8GB_DF2_RSV=187` (a diagnostic reserve that gives the VRAM back, restoring master's slot count),
  acceptance is **identical to master again**: 88.1%, 436/495 drafts, 1012 swaps.
- So the entire swing was **residency**, not arithmetic. One early token differs, the greedy continuation
  diverges, and the whole run lands in a different region.

### Consequences
1. Acceptance and misses/token are **not comparable across slot counts**. Three slot levers are held waiting:
   #58 (+21 slots), #59 (+52), #62 (+100..120).
2. The served model's output depends on VRAM pressure. That is a correctness property we do not want.
3. Every decode A/B needs a caveat until this is fixed.

### Your task
Make the GPU and CPU expert paths produce **bit-identical per-expert results**, so residency becomes a pure
performance question. Then two runs with different slot counts give identical text.

### Acceptance (the manager measures these)
- A new self-test compares the same real expert on both paths, **tolerance 0**, for IQ3_S (gu) and Q5_0/IQ4_NL
  (dn), several experts, several activation rows including a multi-row group.
- **Two runs with different slot counts give identical acceptance and identical generated text** on the 2K
  fixture with 512 tokens. Use `STRATA8GB_VRAM_LEAN=0` vs `=2`, or issue 59's branch with `STRATA8GB_DF2_RSV=0`
  vs `=187`.
- Decode not slower than 56 tok/s; 2K prefill not slower than 2,250 ms; Tier 0 green; Tier 1 prose gate PASS.
- If exact parity is impossible for some type without a large rewrite (e.g. fp16 tensor-core accumulation),
  **say which type and which step**, deliver parity for the rest, and state the residual and its size. Do not
  claim parity you have not argued.

## 6. Code map (line numbers on master `2ca1629`; your branch is based on it)

All in `src/main.rs`. The CUDA kernels are inside a Rust raw string; the Rust CPU kernels are ordinary functions.

**GPU side**
| symbol | line | role |
|---|---|---|
| `warp_sum` | 5059 | shuffle reduction tree used by every row dot |
| `mmvq_compute_row_t` | 5601 | per-type row dot: per-32 block partials, `__dp4a`, scale multiplies |
| `moe_sum_rows_kernel` | 5478 | sums a row's picks in fixed k order, `__fadd_rn`/`__fmul_rn` (issue #52 added these to stop FMA contraction) |
| `fx_body` | 6318 | the fused MoE; its down phase plain-stores unweighted at the packed slot |
| `bell_sum_add_kernel` | 8214 | sums GPU picks in fixed k order, then adds the CPU `hy` |
| `moe_grouped_mmvq_kernel`, `moe_ids_mmvq_kernel` | search | the expert GEMVs for decode/prefill |

**CPU side (Rust, AVX2)**
| symbol | line | role |
|---|---|---|
| `dot_iq3_s_q8_K_2row_words` | 2969 | gu IQ3_S, the shipped kernel (issue #46 port) |
| `dot_iq3_s_q8_K_1row_words` | 2915 | gu, one weight row × several activations |
| `dot_iq3_s_q8_K_2row_c1` / `_1row_c` | 2834 / 2795 | older twins kept for the A/B |
| `dot_iq4_nl_q8_0_x4_avx2` | 2378 | dn IQ4_NL |
| `dot_q5_0_q8_0_x4_avx2` | 2423 | dn Q5_0 |
| `..._x4b_avx2` variants | 2487 / 2566 | the two-block forms |
| `gemv_rows_cpu` | 3195 | dispatcher |
| `quantize_for_type` | 2102 | activation quantisation |
| `situ` | 3413 | the activation between gu and dn |

The Bell thread's `hy` accumulation is already fixed-order (one thread owns 32 channels of every row, serial over
experts). `bell_sum_add` and `moe_sum_rows` are fixed k order. **Verify, do not assume.**

**Reference (read-only, the authority)**
- Mac snapshot: `~/Documents/research/poly-inkling/perf500k/engine-src/`
- GPU: `kernels/cuda/iq_kernels.cu`, `poly/inkling2.cu` (`ink_moe_sum_rows_kernel` at :1064)
- CPU: `quant/x86/dot_avx2.cpp` (`dot_iq3_s_q8_K_words` :143-222, `dot_iq4_nl_q8_0_x4_avx2` :1046-1102),
  `poly/cpu_experts.cpp`
- PC copy: `D:\PolyStrata-v3\engine\src\...`

## 7. How to approach it

1. **Diff the two accumulations step by step** and write the table in your handoff. Ordered suspects:
   a. **FMA contraction**: the GPU may emit `fma` where the CPU does mul+add, or vice versa.
      `moe_sum_rows_kernel` uses `__fadd_rn`/`__fmul_rn` deliberately; the row dots do not.
   b. **Reduction tree**: `warp_sum`'s shuffle order versus the CPU's horizontal-sum order.
   c. **Scale multiply point**: weight scale × activation scale × int dot — per block, before or after the partial.
   d. **Per-block partial accumulation order**.
   e. **The pick sum** (both fixed k order now — verify).
2. **Align to ONE order.** Prefer the reference's. Where the reference's own two paths differ, pick the GPU order
   and make the CPU match, and say so. Do not average them.
3. **Self-test at tolerance 0** as in §5. Add a test-only switch to force all picks GPU vs all CPU if needed.
4. Keep the old kernels reachable for an A/B if you change one (issue #46's pattern: the CPU self-test prints
   `old X GB/s, new Y GB/s, max|old-new| = Z`, and Z must be 0).

## 7a. The reading already done (worker commit `af170a9`, `docs/handoffs/issue63-expert-parity.md`)

A worker read both paths end to end before being pulled off. **Six differences, with line numbers on master.**
Start here, do not redo the reading.

1. **`(2*ls+1)` applied in float on the GPU, in the int on the CPU.** GPU `main.rs:5720, 6057, 6263` compute
   `dw_ls = f16(d) * (1+2*ls)` then multiply the float dot. CPU `:2949, :2954` use `madd_epi16(p, scv)`, i.e. the
   scale is applied to the integer products. Differs for every IQ3_S sub-block with `ls != 0` — that is the gu
   kernel, so every layer. **This is the first edit to make.**
2. **Reduction tree.** GPU `warp_sum` xor butterfly 16,8,4,2,1 (`:5059-5063`) over 32 lane partials; CPU
   `hsum256_ps` (`:2356-2365`). The port's hsum also differs from the reference's `hsum_float_8`
   (`x86_helpers.inc:24-29`) by one shuffle: `movehdup` before `movehl` instead of after, giving
   `((0+4)+(1+5))+((2+6)+(3+7))` instead of `((0+4)+(2+6))+((1+5)+(3+7))`.
3. **Float-term granularity, four different ones.** CPU gu: one fma per 256-value block (9 terms/row). CPU dn:
   one per 32-block (72). GPU IQ3_S: one per 32-sub-block in one lane, strided (72). GPU Q5_0/IQ4_NL: each
   32-block split across two lanes, 16 values each (144). Fused TC: serial over 72 half-stages.
4. **THE PARTITION SUM — a second, independent cause, and the one that makes bit-exact dots insufficient.**
   The row delta is literally `(Σ GPU picks) + (Σ CPU picks)`: CPU `hy += wgt*d` in expert-first-appearance order
   (`:13163, :13176`), GPU decode `bell_sum_add` in router k order **FMA-contracted** (`:8236`) then `t + hy`
   (`:8238`), GPU prefill `moe_sum_rows` explicitly non-fused (`:5490-5492`). So changing residency changes both
   the partition and the order **even if every expert dot were bit-identical**.
   **Required design:** the CPU must write its results **per pick** into the same per-pick buffer the GPU uses
   (at each pick's k position), and ONE sum kernel must sum all k in fixed order regardless of where each pick
   was computed. Today the CPU pre-sums into `hy`; that has to change. Without this, item 1-3 parity buys nothing.
5. **The activation quantizer differs upstream of every dot.** GPU `round(x/d)` by float division (`:5117-5120`);
   CPU `round(x*(1/d))` (`:2060-2065`). Different int8 codes, so dot parity cannot hold until this is unified.
   **Prerequisite, not a later step.**
6. **TC SiTU block sum** uses a 4-step shuffle (`:6486-6489`) versus `situ_rows`' own: a prefill/decode mismatch,
   not a residency one. Fix it too or state it as residual.

**Established:** prefill is already path-invariant (resident and miss both run the fused TC pair, `:17896-17936`,
one `moe_sum_rows` over `inv` in k order). So the acceptance gate is **decode-only**; a green 2K run does not prove
the TC path agrees. **Load-bearing assumption:** that rests on `fx_ok` staying true for IQ3_S gu and Q5_0/IQ4_NL dn
at these dimensions (`:17896-17897`); if a layer falls out of `fx_ok`, prefill diverges too and the gate stops
being decode-only. Check it.

**Chosen order (the worker's recommendation, argued):** the **reference's CPU order** — 8 residue accumulators
(`b mod 8`, ascending), one fma per block, the reference hsum tree — reached on the GPU by changing the residue
stride 32→8 (4 rows per warp, same dp4a count). The literal "GPU order" on the CPU was rejected: it needs 32
scalar accumulators per row plus a per-block int hsum, i.e. a rewrite of every gu/dn kernel.

**The exact next edit the worker would have made:** in `moe_grouped_finish_t` (`:6057, :6075-6077`),
`mmvq_compute_row_t` (`:5720`) and `fx_unpack` (`:6263`), replace `dw_ls = f16(d)*(1+2*ls)` with `dw = f16(d)` and
multiply the int by `1+2*ls` before the dp4a result is converted (`sumi * (1 + 2*ls)`, safe by the |sum| < 2^22
bound at `:6173-6174`). Prove it with a tolerance-0 IQ3_S gu test on one real expert and one quantised activation
against `dot_iq3_s_q8_K_1row_words` — **before touching any reduction tree.**

**Suggested order of work:** (5) quantizer → (1) int scale → (4) per-pick CPU results + one fixed-order sum →
(2,3) reduction tree and granularity → (6) SiTU. Items 5 and 4 are prerequisites; 1-3 without them will not move
the acceptance needle.

## 8. GPU tests: PREMIUM access for you, and how to run them

**You have premium, preemptive access.** When you request the GPU you get it immediately: any running benchmark
engine, profiler or build is killed, the Studio engine is stopped and its VRAM unloaded, and every other agent's
round stops and postpones. Nothing else runs until you release.

**Acquire (once, before your first GPU run):**
```
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Acquire -Owner agent63"
```
It prints `PREMIUM GRANTED` and the VRAM now used. If it warns that VRAM is still occupied after 120 s, run
`nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv` and kill the listed pid.

**Release (when you are done, or pausing for a while):**
```
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Release -Owner agent63"
```
Only the holder can release. Release restarts Studio. Use `-NoStudio` to leave it down.

**Status at any time:** `... gpu_premium.ps1 -Status` prints the hold, the round lock, VRAM used, and any running
engine or profiler.

While your hold exists, other rounds print `POSTPONED: premium GPU hold by agent63` and exit without touching the
card, and a round already in flight prints `PREEMPTED`, kills its engine and exits. They do **not** restart Studio
while you hold the GPU. Your own rounds pass `-Owner agent63` so they are recognised as the holder.

**When to run what**
| after | run | cost |
|---|---|---|
| any edit to Rust only | a CPU check (request it, §4) | seconds |
| any edit to the CUDA string, or a kernel's arguments | **Tier 0**: the full round, which builds and runs both self-tests | ~2 min |
| a change that should be bit-exact | Tier 0 + Tier 1 (the round does both) and read `ACCEPTANCE PARITY` | ~3 min |
| a change to the expert accumulation | the round with `-DecodeTokens 512`, read `VRAM hit rate`, `CPU Bell MoE wall`, `bell_wait` | ~4 min |
| before handing back | the round `-Long` (adds 16K/32K) **and the two-slot-count identical-text test below** | ~7 min |

**The round command** (from the Mac, one ssh call; background it if your harness allows):
```
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch wt/issue63-expert-parity -Owner agent63"
```
With an env switch, set it in cmd FIRST (a quoted `-EnvVars` list splits wrong through ssh+cmd):
```
ssh winpc "set STRATA8GB_VRAM_LEAN=2&& powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch wt/issue63-expert-parity -Owner agent63"
```
**Always check the load line prints the level you asked for** (`STG=...`, `MoE GPU=N/3072 slots`, `DF2=... MiB`)
before trusting a number. A whole round was once wasted because the env did not take.

The round takes the normal lock too, so two of YOUR OWN rounds cannot overlap; a lock older than 25 min is stale.
It stops Studio at the start and restarts it at the end unless a premium hold by another owner exists.

**The decisive test for THIS issue** (two runs, different slot counts, identical text):
```
ssh winpc "powershell ... test_round.ps1 -Branch wt/issue63-expert-parity -Owner agent63"
ssh winpc "set STRATA8GB_VRAM_LEAN=2&& powershell ... test_round.ps1 -Branch wt/issue63-expert-parity -Owner agent63 -NoBuild"
```
Compare the two `prompt=` lines: `dflash2=A/B (P%)` and `swaps=` must be **identical**. Also compare the generated
text if you capture it. If they differ, parity is not achieved yet. `STRATA8GB_VRAM_LEAN` changes the staging
width and therefore the slot count (898 → ~1002 at ctx 4096); it is the cheapest way to move residency without
another branch. Issue #59's branch also offers `STRATA8GB_DF2_RSV=0|187` for the same purpose.

Standard flags if you ever run the binary directly (the script uses these; stop Studio and hold premium first):
```
D:\strata8gb\target\release\strata8gb.exe --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96
  --tail-skip 5 --prefill-batch 2048 --no-think --max-new 512 --profile
  --tokens-file D:\perf500k\fixtures\ids-smoke2k.txt
```
Build: `set PATH=C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;%PATH% &&
cargo build --release --manifest-path D:\strata8gb\Cargo.toml` (~35 s).
**Stop the live Studio engine first** (`curl -s -X POST http://127.0.0.1:8080/api/engine/stop`), it shares the GPU.

Useful env: `STRATA8GB_PHASES=1` (per-stage GPU ms), `STRATA8GB_SWAPT=1` (residency per call),
`STRATA8GB_STAGET=1` (staging fill/DMA GB/s), `STRATA8GB_VRAM_LEAN=0|1|2` (staging width → slot count),
`STRATA8GB_S2/S3/S4=1` (residency stages, default off), `STRATA8GB_PF_SKIP=q8|score|attend` (ablation).

Profile lines to read: `prompt=... prefill=...ms | gen=N decode=...ms (X tok/s) | swaps=... | dflash2=A/B (P%)`,
`CPU Bell MoE wall`, `bell_wait (GPU)`, `VRAM hit rate : P% (H of N picks, M misses)`, `MoE GPU=slots/3072`.

## 9. Measurement rules (these cost real time today)

- The engine is **deterministic** now (issues #52 and #56 fixed the two nondeterminism sources: float atomicAdd
  in the prefill MoE, and atomicAdd slot handout in the ZHA decode selection). Two runs of the same binary give
  **identical acceptance, drafts and swaps**; only wall time varies (~1%). If they differ, you broke determinism.
- **Acceptance parity gate**: on the fixed 2K fixture at 64 tokens, master gives `dflash2=46/86`. Tier 1 fails if
  it moves more than ±2. A slot-count change legitimately moves it (that is this issue's subject) — interpret,
  do not auto-bounce.
- **Path-independent metrics** when the path moves: CPU ms per miss, misses per row, prefill time. Not tok/s.
- One cold run per configuration is the number. No repeated/parallel runs on the same binary.
- A reference number is its **best configuration**, with flags written next to it. Reference decode 50.5 tok/s
  uses `STRATA_BELL_THREAD=1 STRATA_BELL_MULTI=1 STRATA_DF2_HEAD=native STRATA_INK_ZHA_POOL=320`, graphs off.

## 10. Pitfalls that already cost time (do not repeat)

- `DevBuf::alloc` is **not zeroed**. Initialise every buffer a test reads; compare only what the kernel writes.
- A launch's `cptr` argument count must match the kernel's parameters exactly. `cuLaunchKernel` reads past the
  array → error 700 or garbage, not a compile error. Count them per site.
- A test fixture must allocate a **whole expert** (`row_bytes(n_ff) * n_embd` ≈ 1.82 MB), not one weight row.
- cmd `set X=v && app` stores `"v "` with a trailing space. Use `set X=v&& app`.
- Env vars through ssh+cmd+PowerShell: a quoted `-EnvVars 'A=1;B=2'` splits wrong. Set them in cmd first and
  **check the load line**.
- A fusion must keep the multi-column kernels' **weight-read-once-for-all-rows** property, or it loses even while
  removing launches.
- A kernel replacing a serial per-channel walk (conv state, snapshots) must keep **one owner per channel**, or
  its reads race the state write.
- The profiler (`ncu`) locks the GPU at 510 MHz and a killed run leaves the lock. Undo: `ncu --clock-control reset`.
  `nvidia-smi -rgc` does NOT release it. A 2K prefill above 3 s means a locked clock.
- `--self-test-cpu` creates a CUDA context, so it is **not** CPU-only.

## 11. Current state (measured, master `2ca1629` + PR 64)

| axis | strata8gb | C++ reference |
|---|---|---|
| 2K prefill | 927 tok/s | 632 |
| 16K prefill | ~964 tok/s (17.1 s) | 1,050 (15.6 s) |
| 32K prefill | ~959 tok/s (34.4 s) | 1,069 (30.7 s) |
| decode, 512 tokens | 56.7 tok/s @ 88.1% | 50.5 @ 80.0% |
| CPU expert wall | 7.30 ms/token | 1.8 |
| GPU wait on experts | 4.90 ms/token | 0.3 |
| hit rate / misses | 82.4% / 47.0 per token | 90.6% |
| resident slots (ctx 4096) | 898 | 1,080 |

Merged today: #43 tensor-core sparse prompt path, #44 recency residency, #46 AVX2 CPU kernels, #51 VRAM audit +
staging switch, #47 hit/miss counters + explicit decode flag, #52 deterministic MoE sum, #56 deterministic ZHA
selection.

**Held waiting on YOUR issue:** #58 (dn buffer halves, +21 slots, correct and tested), #59 (drafter pack form,
+52 slots, verified bit-exact), #62 (per-expert staging ring, +100..120 slots, buildable, unmeasured).
Also open: #47's lead-rule experiment (the SWAPT line shows `cands` 500-650 but `plan` falls to 3-10 once
`recent_sum` saturates ~30, so the lead rule `2*coldest+2` binds), #26 (one sync per decode round).
Bounced with numbers: #45 (attention fusions, a wash), #60 (gu interleave, 16.4 vs 17.6 GB/s), #21's window
implementation (worse at both widths; its finding became #62).

The owner's numeric targets are CPU expert time **< 1.8 ms/token** and GPU wait **≤ 0.3 ms/token**. Measured
scaling: about 0.04 fewer misses per added slot, and 1.8 ms at ~24 GB/s per miss means ~19 misses/token. So the
targets need the policy fix AND the ring AND your parity fix to make the judgement clean.

## 12. Handing back

1. Commit with `(issue #63)`, author yourself, push `wt/issue63-expert-parity`.
2. Update `docs/handoffs/issue63-expert-parity.md` (four sections, ≤40 lines). A longer owner-facing brief is
   already at `docs/handoffs/issue63-OWNER.md`.
3. Comment on issue 63 with what is complete, the measured-or-argued parity status, and the risks.
4. The manager opens the draft PR, runs the round including the two-slot-count identical-text test, and merges
   with the numbers. Then #58, #59 and #62 get judged on a stable path.
