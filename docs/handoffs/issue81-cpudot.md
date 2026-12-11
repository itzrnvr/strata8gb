# Issue 81: faster CPU dot for the experts not in VRAM (`QWEN4_CPU_DOT`)

Worker: `cpudot-worker`; branch `wt/q4-cpudot`, from `origin/wt/q4-hybrid8` (5814944); the review of 7 Dec applied.
Lines: D = `src/qwen4_cpu_dot.rs`, Q = `src/qwen4_cpu.rs`, M = `src/main.rs`. The block layouts and the engine's order of
accumulation are in D's twins and tests (`twin_iq4xs`, `twin_k45`, `kernel_iq4xs`, `kernel_k45`).

## Decisions
- **Behind `QWEN4_CPU_DOT=<int8|ntload|rows|hidden>`**, read once a process; unset, empty or an unknown name runs the
  engine's kernel (`moe` is then `moe_engine`). A known name prints `[cpudot] QWEN4_CPU_DOT="..." -> kernel <name>` at the
  first call; an unknown one prints its own line without `-> kernel`; with the variable unset there is no line at all.
  So a window checks for `-> kernel` and reads the name after it to know which kernel ran.
- **One text per kernel, two providers**: `x86::X86` (the AVX2 and FMA intrinsics, inside `kernel_entry`) and `Soft` (a
  scalar emulation on every target), so the kernel text itself is tested on a Mac; the scalar twins are the tests' reference.
- **`int8`**: the engine's arithmetic with the eight scales of a block from one vector (`scale_vec`).
- **`ntload`**: `int8` plus prefetch (`prefetcht0` six blocks ahead in a row, `prefetcht2` on the next rows); no MOVNTDQA.
- **`rows`**: `int8`, a weight row decoded once for two tokens of one expert, the hidden stage (silu and quantise) on the pool.
- **`hidden`**: `int8` with only the hidden stage on the pool; it tells the two parts of `rows` apart.
- **The bias form is not used**: `vpmaddubsw` would overflow its 16-bit lanes; the engine's `|y| x sign(v, y)` form is exact.
- **The pass rule (review of 7 Dec)**: on x86 where the candidates run as hardware instructions, a kernel passes only when
  its result is identical to the engine's bit for bit (`max_abs_diff = 0` on every output). Elsewhere (the `Soft` provider,
  or an engine on its scalar kernel) `max_rel_diff` up to `TOL_REL` = 2^-17 = 7.6e-6 of the rms passes; a wrong scale or min
  shows as 1e-3 or more. The rule is `Diff::passes`, and the check prints which rule it used.
- **Each kernel has its own output buffer and its own line** (review of 7 Dec): the first version compared one shared buffer
  once, so three of the four kernels were never compared. `a_kernel_with_a_wrong_result_fails_the_check` fails if that returns.
- **The L1 loop prints the fastest of two timed rounds after a warm-up round**; it kept the slower of two before.
- **`--cpu-dot-check`** (M:29223, handled before `--qwen4`): no model file, no GPU. One line a kernel and shape
  `[cpudot] name=... max_abs_diff=... max_rel_diff=... us_engine=... us_candidate=...`, `[cpudot-l1]` lines for the
  arithmetic alone on a row in L1, then `[cpudot] OK` or `FAIL`; the exit code follows (0 or 1).
- **`cfg(target_arch = "x86_64")`, not `cfg(target_feature = "avx2")`**: a plain build has that feature off, so the brief's
  predicate would compile the kernels out of the binary.

## Measured vs inferred
- Mac, this worktree, `sh scripts/cpudot-mac-test.sh <dest> test`: **20 passed, 0 failed, 2 ignored** (the engine's benches)
  under `Soft`, including the two tests of the comparison and the pass rule.
- `~/.cargo/bin/cargo check --target x86_64-pc-windows-msvc --tests`: no error, the base's 16 warnings; code generation for
  the Windows release profile completes (`sh scripts/cpudot-mac-test.sh <dest> asm-x86`).
- apitest: 76 passed (before this review; the module does not touch `qwen4_api.rs`).
- Inferred, not measured: every x86 instruction and every speed number. By instruction count the candidates are not ahead of
  the engine's kernel (IQ4_XS 166 against 168, Q4_K 206 against 106, Q5_K 183 against 133), so the PC's timings decide.

## Untested risks
- **No x86 instruction ran anywhere.** The PC's `cargo test --bin strata8gb -- --ignored qwen4_cpu_dot` runs 6 tests on the
  real instructions against the twins; a wrong instruction fails there, or shows a non-zero `max_abs_diff` in the check.
- **Speed unknown**: compare `us_engine` against `us_candidate` per candidate on the PC, and read the `[cpudot-l1]` lines.
- **`rows` and `hidden` move the hidden stage to the pool**: an identical output is required, and the check covers 1 and 8 tokens.

## Next step
On the PC: `cargo test --bin strata8gb`, then `target\release\strata8gb.exe --cpu-dot-check` (exit 0 is OK), then one live
request per candidate with `QWEN4_CPU_DOT` set, its `-> kernel` line proving the setting. Keep a candidate only when its time
on the PC beats the engine's.
