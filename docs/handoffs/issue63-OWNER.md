# OWNER HANDOFF — issue #63: make the CPU and GPU expert paths bit-identical

You own this issue. A worker was pulled off it; its findings (if any) land in
`docs/handoffs/issue63-expert-parity.md` on this branch. Everything below is measured, not guessed.

## Where you work

```
cd /Users/aditiaryan/Documents/research/poly-inkling/strata8gb-parity
git status                 # branch wt/issue63-expert-parity, base master 2ca1629
```

Single file: `src/main.rs` (~22k lines, Rust + one big CUDA string). No crates. **CUDA graphs are banned on
this PC** (they hard-crash it). The Mac has no GPU and no engine build; all measurement is on the Windows PC.

## Why this issue exists (the measured evidence)

The GPU expert path and the CPU Bell path round differently, so **which experts are resident changes the model
output**. Proof, from today:

- Issue #59's drafter change is bit-exact (verified every lane against master and against the C++ reference's own
  kernel). With the +52 slots it gives, acceptance on the 2K id fixture fell **88.1% → 36.4%** and decode
  **56.7 → 25.6 tok/s**. With `STRATA8GB_DF2_RSV=187` restoring master's slot count, acceptance is **identical**
  again (88.1%, 436/495 drafts). So the whole swing was residency, not arithmetic.
- Consequence: acceptance and misses/token are **not comparable across slot counts**. Every slot lever
  (#58 +21, #59 +52, #62 +100..120) is blocked on a clean judgement until this is fixed.
- It is also a correctness property we want: the served output should not depend on VRAM pressure.

## The code map (line numbers on master 2ca1629)

GPU side (inside the CUDA string):
- `warp_sum` :5059 — the shuffle reduction tree used by every row dot.
- `mmvq_compute_row_t` :5601 — per-type row dot, per-32 block partials, `__dp4a`, scale multiplies.
- `moe_grouped_mmvq_kernel` / `moe_ids_mmvq_kernel` — the decode/prefill expert GEMVs (search the names).
- `fx_body` :6318 — the fused MoE; its down phase now plain-stores unweighted at the packed slot.
- `moe_sum_rows_kernel` :5478 — fixed k order, `__fadd_rn`/`__fmul_rn` (issue #52, deliberately no FMA contraction).
- `bell_sum_add_kernel` :8214 — sums the GPU picks in fixed k order and adds the CPU `hy`.

CPU side (Rust, AVX2):
- `dot_iq3_s_q8_K_2row_words` :2969 and `_1row_words` :2915 — the gu IQ3_S kernels (issue #46 port).
- `dot_iq3_s_q8_K_2row_c1` :2834, `_1row_c` :2795 — the older twins, kept for the A/B.
- `dot_iq4_nl_q8_0_x4_avx2` :2378, `dot_q5_0_q8_0_x4_avx2` :2423, and the `x4b` variants :2487/:2566 — dn.
- `gemv_rows_cpu` :3195 — the dispatcher; `quantize_for_type` :2102; `situ` :3413.
- The Bell thread's `hy` accumulation is already fixed-order (one thread owns 32 channels of every row).

Reference (read-only): `/Users/aditiaryan/Documents/research/poly-inkling/perf500k/engine-src/`
- GPU: `kernels/cuda/iq_kernels.cu`, `poly/inkling2.cu` (`ink_moe_sum_rows_kernel` :1064).
- CPU: `quant/x86/dot_avx2.cpp` (`dot_iq3_s_q8_K_words` :143-222, `dot_iq4_nl_q8_0_x4_avx2` :1046-1102),
  `poly/cpu_experts.cpp`.

## What to do

1. **Diff the two accumulations step by step** and write the table in your handoff. The candidates, in the order
   I would check them: (a) FMA contraction — the GPU may emit `fma` where the CPU does mul+add or vice versa
   (`__fadd_rn`/`__fmul_rn` in `moe_sum_rows_kernel` exist precisely to stop contraction; the row dots do not have
   them); (b) the reduction tree — `warp_sum`'s shuffle order versus the CPU's horizontal sum order; (c) where the
   two scales multiply the int dot (per block, before or after the partial sum); (d) the per-block partial
   accumulation order; (e) the pick sum (both are fixed k order now — verify, do not assume).
2. **Align to ONE order.** Prefer the reference's; where the reference's own two paths differ, pick the GPU order
   and make the CPU match, and say so. Do not "average" them.
3. **Self-test, tolerance 0:** same real expert (IQ3_S gu and Q5_0/IQ4_NL dn), same quantised activation, both
   paths, bit-for-bit, several experts and several activation rows including a multi-row group. Then the full
   per-row delta (sum over picks) with all picks forced GPU versus all forced CPU — add a test-only switch if the
   code cannot force it today.
4. If exact parity is impossible for some type without a large rewrite (e.g. fp16 tensor-core accumulation),
   **say which type and which step**, deliver parity for the rest, and state the residual and its size. Do not
   claim parity you have not argued.

## Tools and commands (the manager runs the GPU; you can request CPU checks)

- CPU check, no GPU needed: post on the issue
  `gh issue comment 63 --repo itzrnvr/strata8gb --body "[owner] CPU-RUN REQUEST: branch wt/issue63-expert-parity, commit <hash>, command cargo check"`
  and the manager runs it in `D:\strata8gb-cpu` and posts the result. `cargo` cannot see the CUDA text (NVRTC
  compiles at runtime), so delimiter balance and the self-test are your real compile check.
- Full round (manager): `scripts/test_round.ps1 -Branch wt/issue63-expert-parity` on the PC. It runs the CPU kernel
  A/B, the CUDA self-tests, the 2K prefill + prose gate, an **acceptance-parity gate** (the 64-token draft count
  must be 46/86 ± 2 on the fixed fixture), and a 512-token decode with the profile. `-Long` adds 16K/32K.
- The decisive acceptance test for THIS issue: two runs with **different slot counts**
  (`STRATA8GB_VRAM_LEAN=0` vs `=2`, or `STRATA8GB_DF2_RSV=0` vs `=187` on issue 59's branch) must give **identical
  acceptance and identical generated text**. That is the whole point.
- Useful env: `STRATA8GB_PHASES=1` (per-stage GPU ms), `STRATA8GB_SWAPT=1` (residency per call),
  `STRATA8GB_STAGET=1` (staging fill/DMA), `STRATA8GB_PF_SKIP=q8|score|attend` (ablation).

## Acceptance

- The bit-exact self-test passes.
- Two runs with different slot counts give identical acceptance and identical text on the 2K fixture, 512 tokens.
- Decode not slower than 56 tok/s; 2K prefill not slower than 2,250 ms; Tier 0 green; Tier 1 prose gate PASS.

## Pitfalls that already cost time today (do not repeat them)

- `DevBuf::alloc` is **not zeroed**. Initialise every buffer a test reads, and compare only what the kernel writes.
- A launch's argument list must match the kernel's parameter count exactly; `cuLaunchKernel` reads past the array
  and you get error 700 or garbage, not a compile error. Count `cptr` entries per site.
- A test fixture must allocate a **whole expert** (`row_bytes(n_ff) * n_embd`), not one weight row.
- cmd `set X=v && app` stores a trailing space; use `set X=v&& app`. Env vars through ssh+cmd+PowerShell are
  safest set in cmd before the call, and **check the load line prints the level you asked for**.
- A fusion must keep the multi-column kernels' **weight-read-once-for-all-rows** property, or it loses even while
  removing launches.
- Greedy text is now reproducible (issues #52, #56). If two runs of the SAME binary differ, something you changed
  broke determinism — treat that as a bug, not noise.

## Handing back

Commit with `(issue #63)`, push `wt/issue63-expert-parity`, update `docs/handoffs/issue63-expert-parity.md`
(four sections: Decisions / Measured vs inferred / Untested risks / Next step, ≤40 lines), and comment on the
issue. The manager opens the PR as a draft, runs the round, and merges with the numbers.
