# HANDOFF — issue #63, continuation (written by agent63, 3 Dec 2026)

For the agent taking over issue #63 of `itzrnvr/strata8gb`. Read this whole file before touching anything.

**You are the premium agent for this issue now.** agent63 released the GPU at 16:03:03 +05:30 on 3 Dec 2026
(bus event `gpu-premium-release`; `gpu_premium.ps1 -Status` then printed `GPU now: free`, `PREMIUM: none`; the
release restarted the Studio engine). Nothing of agent63 is running on the PC. **Acquire the hold yourself
before any GPU run** (section 2).

The standing brief is on the branch as `HANDOFF-EXTERNAL-63.md` (commit 89f73a2 plus the addenda 9907013,
517ed43, 4f20515): project, hardware, constraints, workflow, the issue, the code map on master, commands,
measurement rules. Read it, at least its sections 3, 4, 8, 9 and 10. **This file is the delta**: what exists
now, what is measured, what is not, and what to do next. Where the two differ, this file is current.

Everything labelled **measured** was measured on the PC today. Everything else is a reading of the code or an
inference, and is labelled as such.

---

## 0. Where it stands

| | |
|---|---|
| branch | `wt/issue63-expert-parity`, base master `2ca1629`, HEAD = origin = `cdef0c6`, tree clean |
| Mac worktree | `~/Documents/research/poly-inkling/strata8gb-parity` (the main clone `strata8gb-repo` is master; master has moved to `2cd1209`. Do not rebase: the numbers belong to this base) |
| PC checkout | `D:\strata8gb`, on the branch at `cdef0c6` and **built** (`Finished release profile in 40.61 s`) |
| written | the whole parity path (host kernels, card kernels, the decode arm, the Bell worker, one fixed-order sum) and the tolerance-0 self-test |
| measured | one step of the self-test: the Q8_K activation quantiser is byte for byte |
| not measured | every later step of the self-test. The engine itself has **never been run** on this branch. Speed is unknown |
| not done | the test round, the two-slot-count test, the handoff doc, the issue comment, the `pr-open` event |

agent63 stopped here on the owner's instruction, after a kernel fix that is built but not re-run.

## 1. Hard constraints (owner-set, carry over unchanged)

- **NO CUDA graphs.** They hard-crash or reboot this PC. No `--graphs`, no graph capture or replay.
- **No changes to power plans, clocks, fans, OmenMon/OmenDash. No reboot.**
- Thermal stops: **CPU 88 °C, GPU 83 °C**; cool to 72 °C between runs. Live CPU temperature is the Windows
  counter `\Thermal Zone Information(_tz.thrm)\Temperature` (Kelvin), live GPU `nvidia-smi --query-gpu=temperature.gpu`.
  `D:\FanControl\status.json` is STALE.
- Charger: stop a run if AC is gone for more than 3 s.
- Single file `src/main.rs`, no crates. The model and drafter files are fixed.
- **The Mac is a control desk only.** No build, no run, no benchmark, no serving on the Mac. Every measurement
  comes from the PC, from a **committed and pushed** commit.
- Not to be touched: HybridMoECache policy, staging, the drafter, attention, ZHA, the pack.
- The remote shell is **cmd.exe**: `cd /d D:\... && ...`. A local zsh expands `$` inside double quotes, so
  no inline PowerShell with `$` variables through ssh; use `-File script.ps1`.
- Commit messages end `(issue #63)`. **The author is the entity that wrote the commit.** The worktree's git
  config carries someone else's identity (`bellworker`); do not change it. Commit as yourself:
  `git -c user.name=<you> -c user.email=agents@local commit -m "... (issue #63)"`.
- The global rule of this project: never declare a target impossible. A diagnosis is welcome when it is
  followed by the next experiment on this PC.

## 2. The GPU hold: released, and yours to take

agent63 held it as `agent63` from 15:05:34 to 16:03:03 (+05:30). It is free now. **Pick one owner name and use
it for the acquire, for every round's `-Owner`, and for the release** (`agent63` is free again; a new name such
as `agent63b` keeps the bus readable).

```
:: check first (other agents' rounds are postponed while you hold it; the manager's issue 62 round was
:: postponed twice by agent63's hold today)
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\events.ps1 -N 15"

:: acquire: kills engines and profilers, stops Studio, unloads VRAM, emits gpu-premium-acquire / -granted
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Acquire -Owner <you>"

:: status any time
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Status"

:: release when done or pausing (only the holder can; it restarts Studio)
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\gpu_premium.ps1 -Release -Owner <you>"
```

A state change that is not on the bus did not happen. agent63 emitted `issue-claim`; the release is on the
bus; **no `pr-open` and no hand-back were emitted.**

## 3. What is on the branch

agent63's commits, oldest first (all authored `agent63 <agents@local>`):

| commit | what |
|---|---|
| `032844a` `313363b` `ae1e42f` `6a1234c` | the baseline diagnostic (temporary; removed in `c8b5de2`) |
| `66e788d` | the parity path: host quantisers and SiTU, the card kernels, `BellWorker`, the fixed-order sum, the ring's `cpu_job` |
| `420465c` | compile fixes (first green build) |
| `c8b5de2` | the tolerance-0 self-test, in place of the baseline block |
| `1a67f69` `a2aec79` | two compile fixes in that test |
| `cdef0c6` | **the fix for the fault in section 5**: misaligned 32-bit loads in the new kernels. Built, not run |

`git diff --numstat 2ca1629..cdef0c6 -- src/main.rs`: +1,538 / −293. The only other change is the earlier
worker's `docs/handoffs/issue63-expert-parity.md`.

### The design in one paragraph

The brief said: align both paths to ONE order, prefer the reference's. **The card now follows the host's
arithmetic** (the order of strata8gb's CPU kernels, which is the reference CPU order up to one shuffle in the
horizontal sum). Every step of a decode pick is the same fixed sequence of IEEE single operations on both sides:

1. **Activation.** IQ3_S gate/up reads a Q8_K activation: `quantize_q8_K_kernel` on the card makes the bytes
   `quant::quantize_row_q8_K` makes (largest magnitude with first-of-equals tie-break, `iscale = -127 / max`).
   The SiTU row is quantised to Q8_0: `q8_0_put_warp_rn` makes the bytes `quant::quantize_row_q8_0` makes
   (`x * (1/d)` with IEEE division, round half away from zero, scale in f16 by round-to-nearest-even).
2. **SiTU.** `det_exp` and `det_tanh` on both sides (Cody-Waite plus a polynomial, every constant a bit
   pattern): two libms cannot be made to agree in the last bit, and that bit moves a quantised code now and then.
3. **Dots.** A warp takes 4 weight rows, a lane owns one of the 8 residue lanes (values 4j..4j+3 of each
   32-value group), a serial fma chain per 256-block (gate/up) or per 32-block (down), then
   `((c0+c4)+(c1+c5))+((c2+c6)+(c3+c7))` by three shuffles. The IQ3_S scale `(2ls+1)` is applied in the int,
   as the host does. The dp4a count per row should be the same as in the kernels it replaces (576 for
   gate/up): reasoned from the lane layout, not timed.
4. **The pick sum.** The host writes one **unweighted** down row per CPU job, at the job's index, into pinned
   `hy`. The ring kernel records `cpu_job[pick]` (job index, or -1). `bell_sum_fixed_kernel` walks a token
   row's picks in router order and takes each from where it was computed, with two roundings a term
   (`__fadd_rn(t, __fmul_rn(w, v))`).

**Why the card follows the host, not the other way round (a deviation from the brief's wording; it must be
stated in the handoff doc and the issue comment):** the host is the critical path (7.30 ms/token against 4.85
on the card, of which 4.90 is waiting). The card's old order on the host needs one float term per 32-value
sub-block and a 32-lane butterfly, which is a rewrite of every host kernel with a slowdown.

### Code map (line numbers at `cdef0c6`, all in `src/main.rs`)

**Host (Rust)**
| symbol | line | role |
|---|---|---|
| `f32_to_f16_rne` | 1338 | f32 to f16, round to nearest even (the old `f32_to_f16` truncates below 2^-14; it is kept and still used by `quantize_row_q5_0`) |
| `quantize_row_q8_0` | 2099 | now converts the scale with `f32_to_f16_rne` |
| `det_exp`, `det_tanh` | 3473, 3503 | the fixed exp and tanh |
| `situ`, `situ_body`, `situ_fma`, `has_avx2_fma` | 3534–3558 | SiTU in the fixed operations; `mul_add` must sit in an FMA-enabled context (`situ_fma`), or it becomes a libm call per operation |
| `situ_libm` | 3569 | the old SiTU, kept so the self-test can report the distance |
| `layer_takes_parity_path` | 12980 | true for IQ3_S gate/up with Q5_0 or IQ4_NL down, at sizes the path divides |
| `engine::BellWorker` (`new`, `process`) | 12991, 13052 | the Bell thread's loop, lifted out of the thread so the self-test runs the production code; a parity layer is answered in the unweighted per-job form, any other in the old weighted form (`layer_par`) |
| `strata_bell_all` | 19721 | `STRATA8GB_BELL_ALL=1`: every pick goes to the host (engine-level A/B) |
| decode arm, parity path | 18729 on | `par`, the ring launch (18 arguments), the card kernels, `bell_sum_fixed` |
| `EngineScratch` `d_dec_*` | 15641 on | Q8_K rows, Q8_0 SiTU rows, `cpu_job`, a zero slot table; carved from the tail of `d_moe_dn_y` past the 64 rows a decode visit uses (about 100 KB), or a block of their own at a small `--prefill-batch` |
| `hy_pin` | 13350, 13414 | now 64 × n_embd floats |

**Card (inside the CUDA strings)**
| kernel or helper | line | arguments |
|---|---|---|
| `quantize_q8_K_kernel` | 6348 | 4 |
| `q8_0_put_warp_rn`, `det_exp`, `det_tanh`, `situ_det` | 6396–6456 | device helpers |
| `situ_rows_det_kernel` | 6463 | 7 |
| `moe_iq3s_rows4`, `moe_dn_rows4`, `hsum8_store` | 6481, 6521, 6552 | device helpers: the dots in the host's order |
| `moe_ids_expert_kernel` | 6568 | 11 (one pick a `blockIdx.y`; as a one-token visit launches it) |
| `moe_grouped_expert_kernel` | 6618 | 7 (one group a `blockIdx.y`) |
| `route_rows_ring_kernel` | 8569 | now 18: it also writes `cpu_job` |
| `bell_sum_fixed_kernel` | 8726 | 10 |

`CudaKernels` gained `quantize_q8_K`, `situ_rows_det`, `moe_ids_expert`, `moe_grouped_expert`,
`bell_sum_fixed` (11522, 11676).

**Kept for any layer that does not take the parity path:** the old kernels (`moe_ids_mmvq`,
`moe_grouped_mmvq`), the old `bell_sum_add_kernel` and the old weighted host answer. The prefill path (the
fused tensor-core MoE and `moe_sum_rows_kernel`) is untouched.

## 4. Measured, and not measured

**Measured, before any change (master's kernels, commit `6a1234c`; 4 experts, 4 synthetic activation rows):**

| step | values that differ | size |
|---|---|---|
| gate/up, IQ3_S | 36,864 of 36,864 | RMS 7.9e-3, correlation 0.99997 |
| SiTU on one identical gate/up input (the two libms) | 4,094 of 18,432 (22 %) | 1.26e-7 relative |
| down, Q5_0 and IQ4_NL | about 32,200 of 36,864 (87 %) | RMS 1.47e-2, correlation 0.99989 |
| host Q8_0 bytes moved by the SiTU libm difference alone | 0 of 19,584 | |

**Measured during the build-up:**

| commit | result |
|---|---|
| `420465c` | `=== ALL CUDA SELF-TESTS PASSED ===` with every new kernel compiled under NVRTC. PTX cache: 35.2 ms warm, **54 s on the first run after a change to the CUDA text** (not a hang) |
| `a2aec79` | step (a) of the new test **passed**: `EXPERT PARITY issue-63 (a) Q8_K activation: 8 rows, byte for byte`. Then the first launch of `moe_ids_expert_kernel` faulted: `CUDA error 716 in cuStreamSynchronize`. The card was healthy afterwards (58 °C, 1515 MHz) |
| `cdef0c6` | builds, `Finished release profile in 40.61 s`. **Not run.** The one warning (`copy_ms_local` does not need to be mutable) is on master too |

**Not measured, and it matters:** nothing is known about steps (b) to (f) of the test, about the engine's own
decode arm on this branch, about decode tok/s, about 2K prefill time, about VRAM (the carve should cost no
slot, which the load line's `MoE GPU=N/3072 slots` will confirm or refute), or about the host Bell's time with
the fixed SiTU.

agent63's logs are in `D:\strata8gb-tools\agent63\`: `selftest_1.txt` (420465c), `selftest_2.txt` (a pass,
then the fault), `build_*.txt`.

## 5. The fault and its fix (so it is not repeated)

CUDA error 716 is `CUDA_ERROR_MISALIGNED_ADDRESS` (by the CUDA error codes). The cause is plain in the
code: an IQ3_S block is 110 bytes and a Q5_0 block 22, so a weight row starts at an **even** address only,
and the new kernel read the four-byte words at bytes 66, 70, 74 + 4·ib and 106 of a block with
`*(const uint32_t*)`, which is aligned on odd rows only. `cdef0c6` reads them through the file's existing
`ld_i32_b2` (two 16-bit loads). The same slip in the down kernel's Q5_0 high-bit word is fixed in that
commit. **That this was the only fault is not yet confirmed by a run.**

**Rule for weight memory in these kernels:** no `*(uint32_t*)` on a weight row. Use `ld_i32_b2` (even
addresses) or `ld_i32_b1` (any). On the activation side the Q8_K block is 292 bytes and the Q8_0 block 34, so
float and 16-bit fields are aligned there.

## 6. The self-test (test 3c, lines 20608 to 21135)

It runs inside `--self-test-cuda`, after test 3b. Any mismatch returns `Err`, and the process prints
`CUDA SELF-TEST FAILED: <what>: N of M differ, the first at i (card x, host y)`. On success it prints one
`EXPERT PARITY issue-63 (a)` … `(f)` line a step, then `SELF-TESTS: issue-63 expert parity at tolerance 0 PASS …`
(the only line the test round's filter keeps).

Real experts of layer 0: 3, 17, 40, 66, 77, 98, 120, 125. Eight activation rows: four pseudo-Gaussian rows at
scales 1.0, 0.25, 0.02, 0.001; two with a tie for the largest magnitude, in either order; one of zeros; one
at 1e-5 (it takes Q8_0's f16 scale into the subnormal range).

| step | card | host (the function the Bell thread calls) | must be |
|---|---|---|---|
| (a) | `quantize_q8_K_kernel` | `quantize_row_q8_K` | bytes equal — **passed** |
| (b) | `moe_ids_expert_kernel`, IQ3_S, 8 experts × 8 rows | `gemv_2rows_col1_cpu` | bits equal |
| (c) | `moe_grouped_expert_kernel`, IQ3_S, groups of every size 1..8 (36 picks) | `gemv_1row_cols_cpu` | bits equal |
| (d) | `situ_rows_det_kernel`, on the card's 64 gate/up rows and on a 16-row sweep built on the branch points (g = ±β/2 and one ulp either side, u = ±lb/2 likewise, ±0, ±1e4, 1e-30) | `quant::situ`, then `quantize_row_q8_0` | f32 bits and Q8_0 bytes equal; it also prints how far the old `situ_libm` is |
| (e) | `moe_ids_expert_kernel` and `moe_grouped_expert_kernel`, for each down type the model has (Q5_0 in blk.0, IQ4_NL in blk.6), over the card's own Q8_0 rows | `gemv_4rows_cpu`, `gemv_1row_cols_cpu` | bits equal |
| (f) | one whole visit: 3 token rows × 8 picks, synthetic router, through the real `route_rows_ring_kernel` (`skip_from` = 8), the card's kernels, a thread running the production `engine::BellWorker::process`, and `bell_sum_fixed_kernel`; **four ways**: experts 0..63 resident, 64..127 resident, none resident, all 128 resident | | the four `acc` results bits equal; it prints how many picks went to the host each way |

**The test itself is unproven from step (b) on.** It was reviewed twice against the production launch sites
but never ran past (a). When a step fails, rule out the test first:

- An address fault again: alignment (section 5), then the argument count of every launch. Counted at each
  site: ring 18, `bell_sum_fixed` 10, `moe_ids_expert` 11, `moe_grouped_expert` 7, `quantize_q8_K` 4,
  `situ_rows_det` 7, `moe_group_gpu` 6.
- (b) or (c) differ: take the first differing value and follow it by hand against
  `dot_iq3_s_q8_K_1row_words`. Suspects, in order: the sign mask (`n`, the `__vcmpne4` expression), the grid
  index's high bit `qh`, the scale nibble `ls`, `__int2float_rn`, then `__fmul_rn(dw, d)` followed by the fma.
- (d) differs: `det_exp` and `det_tanh` are the same operations in CUDA and in Rust; look at `rintf` against
  `round_ties_even`, the two thresholds (88.7, −103.6), the subnormal scale, then `f32_to_f16_rne`.
- (e) differs: the Q5_0 high-bit mapping `vh`, and which half of `table16_lookup` a lane takes.
- (f) differs while (b) to (e) pass: the `cpu_job` mapping, the `hy` row index (job index × n_embd), or a host
  path the step tests do not cover (a group of two or more picks goes through `gemv_1row_cols_cpu`, a lone pick
  through the 2-row and 4-row kernels).
- (f) hangs in `cuStreamSynchronize`: the sum kernel is waiting for an ack the Bell thread never wrote. The
  thread panicked; its message is on stderr.

## 7. What to do, in order

The loop for every change: edit on the Mac, commit as yourself, `git push -q origin wt/issue63-expert-parity`,
then on the PC check out, build and run. Build is about 40 s.

```
:: check out and build (one call)
ssh winpc "cd /d D:\strata8gb && git fetch -q origin && git checkout -q -f -B wt/issue63-expert-parity origin/wt/issue63-expert-parity && set PATH=C:\Users\babys\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin;%PATH% && cargo build --release --manifest-path D:\strata8gb\Cargo.toml > D:\strata8gb-tools\agent63\build.txt 2>&1 & findstr /C:\"error\" /C:\"Finished\" D:\strata8gb-tools\agent63\build.txt"
```
`D:\strata8gb-tools\agent63\` exists and you may write your logs there, or make your own folder.

**Step 1. Acquire the hold (section 2).** Then confirm `D:\strata8gb` is still on the branch at `cdef0c6`
(a round of another branch checks its own branch out there).

**Step 2. Run the self-test.** The first run compiles the CUDA text (about 54 s) before anything prints.

```
ssh winpc "D:\strata8gb\target\release\strata8gb.exe --self-test-cuda > D:\strata8gb-tools\agent63\selftest_3.txt 2>&1 & findstr /C:\"EXPERT PARITY\" /C:\"SELF-TEST\" /C:\"issue #63\" /C:\"panicked\" /C:\"NVRTC\" D:\strata8gb-tools\agent63\selftest_3.txt"
```
Pass: the six `EXPERT PARITY` lines, the `SELF-TESTS: issue-63 … PASS` line and `=== ALL CUDA SELF-TESTS PASSED ===`.
Watch the temperatures (section 1).

**Step 3. The test round**, the first time the engine runs on this branch:

```
ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\test_round.ps1 -Branch wt/issue63-expert-parity -Owner <you>"
```
Read: the build, both self-tests, `prompt=` (2K prefill), `TEXT GATE`, `MoE GPU=N/3072 slots` (master: 898
slots at ctx 4096), `ACCEPTANCE PARITY`, decode tok/s, `moe_gpu`, `bell_wait`, `CPU Bell MoE wall`.
Gates: Tier 0 green, prose gate PASS, decode ≥ 56 tok/s, 2K prefill ≤ 2,250 ms.

**Step 4. The decisive test for this issue.** Two runs with different slot counts must give the same
`dflash2=A/B` and `swaps=` on the `prompt=` line, and the same text. **Run the binary directly with
`--tail-skip 8`** (the round passes `--tail-skip 5`; see section 8):

```
ssh winpc "set STRATA8GB_VRAM_LEAN=0&& D:\strata8gb\target\release\strata8gb.exe --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 8 --prefill-batch 2048 --no-think --max-new 512 --profile --tokens-file D:\perf500k\fixtures\ids-smoke2k.txt > D:\strata8gb-tools\agent63\lean0.txt 2>&1 & findstr /C:\"prompt=\" /C:\"MoE GPU\" /C:\"swaps\" D:\strata8gb-tools\agent63\lean0.txt"
```
Then the same with `set STRATA8GB_VRAM_LEAN=2&&` (log `lean2.txt`), cool to 72 °C in between, and once more
with `set STRATA8GB_BELL_ALL=1&&` (every pick on the host; log `bellall.txt`). **Check the load line prints
the level you asked for** before you trust a run.

**Step 5. Speed.** Compare with master's table in the brief (56.7 tok/s, 88.1 %, CPU expert wall 7.30 ms/token).
If decode is below 56 tok/s, find where the time went (the new dots, the fixed SiTU on the host, the extra
quantiser launch) and optimise **without moving a rounding**: `moe_iq3s_rows4` and `moe_dn_rows4` are the
places to look on the card, `situ_fma` on the host.

**Step 6. Hand back** (section 9).

## 8. Decisions that belong to the owner or the manager

1. **`--tail-skip 5` makes the output depend on residency by design, and it is the default.** In the ring
   kernel a pick of rank `k >= skip_from` never becomes a CPU job; the card computes it only if the expert is
   resident, and a non-resident one reads as zero. So with the default, the three lowest-ranked experts of a
   token contribute only when they happen to sit in VRAM. With `--tail-skip 8` (or `0`, which also gives
   `skip_from = n_used`) every pick is computed on one side or the other, and parity can hold. Making the
   default 8 costs up to three more CPU jobs a token. The policy is outside the regions this issue may touch;
   it was not changed. **Raise it in the issue comment.**
2. **The acceptance numbers will probably move from master's.** After this change every decode pick is in the
   host's arithmetic, where on master the resident picks were in the card's. The round's `ACCEPTANCE PARITY`
   gate (46/86 ± 2 at 64 tokens) may therefore fail while the issue is solved. For this issue the test is
   that **two slot counts agree**, not that the old number is kept. (This is an inference; no run has been made.)
3. **The card follows the host's order** (section 3). The brief asked for the reference's order and, where the
   reference's own paths differ, the card's. State the deviation and its reason.
4. **Host results change slightly too, on purpose:** `quantize_row_q8_0` now rounds the f16 scale to nearest
   even (the old converter truncated below 2^-14), and SiTU on the host is now the fixed `det_exp`/`det_tanh`
   sequence instead of the libm (about one ulp; the self-test's step (d) prints the measured distance).

## 9. Untested risks, and handing back

**Untested:** everything in the last row of section 4. Specific ones:

- The carve of the decode scratch out of `d_moe_dn_y`'s tail: a prefill overwrites it, and every decode visit
  is written to rewrite what it reads. Reasoned, not run.
- `STRATA8GB_BELL_ALL=1` has never been run.
- The self-test covers layer 0 only. The other 23 layers take the path through `layer_takes_parity_path`.
- **Prefill is not touched.** The tensor-core SiTU requant still differs from the decode SiTU (item 6 of the
  earlier worker's list). That is a prefill-versus-decode difference, not a residency one; it stays as a
  residual to state, not to claim.
- The accuracy of `det_exp` and `det_tanh` (about 5e-7 relative composed) comes from a Python emulation on the
  Mac, not from a measurement.

**Handing back:**

1. Commit with `(issue #63)`, author yourself, push `wt/issue63-expert-parity`.
2. Rewrite `docs/handoffs/issue63-expert-parity.md`. It is still the earlier worker's analysis. Four sections,
   ≤ 40 lines: Decisions / Measured vs inferred / Untested risks / Next step. Put the four points of section 8
   under Decisions.
3. Comment on issue 63: what is complete, the parity status per type and per step (measured, or argued and
   labelled so), the risks, and the `--tail-skip` question for the owner.
4. Emit `pr-open` on the bus, then release the hold (section 2). The manager opens the draft PR, runs the
   round, and merges.

## 10. Pitfalls added today

- Weight rows are aligned to 2 bytes only (section 5). CUDA error 716 is a misaligned address.
- After any change to the CUDA text the first process start spends about 54 s in NVRTC.
- A grouped kernel writes its answer at the pick's **slot** (up to 8 per expert), not at its ordinal. A buffer
  sized by the pick count is too small: size it for 8 × experts.
- `cu.alloc_pinned` memory has undefined content: zero the `ExpertBell` before use (`abort_flag` must be 0).
- When the ring finds no CPU job it returns before it sets `bell->n` and before it copies `hx`, and sets
  `seq[1]` to 0: `bell->n` is stale after an all-resident visit.
- A `for` pattern cannot carry a type annotation (`for (a, b: &[f32], c) in …` does not compile).
- Each ssh call prints a post-quantum warning of three lines; filter it (`grep -v "WARNING\|store now\|openssh"`).
- On the Mac, the Edit tool refuses a file that a script changed: read it again first.
