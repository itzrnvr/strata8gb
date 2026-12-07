# Issue 81: faster CPU dot for the experts not in VRAM (`QWEN4_CPU_DOT`)

Worker: `cpudot-worker`. Branch `wt/q4-cpudot`, from `origin/wt/q4-hybrid8` (5814944).
Nothing ran on the PC, and no x86 instruction ran anywhere. Lines: Q = `src/qwen4_cpu.rs`, M = `src/main.rs`,
D = `src/qwen4_cpu_dot.rs`. "Reference" is the layout record the brief asked for; the other four are the fixed sections.

## Reference: how the engine's kernel decodes and accumulates (read from the code)

Call path: `moe` (Q:600) returns `qwen4_cpu_dot::moe` when a kernel is selected (Q:602). Otherwise `moe_engine` (Q:609),
the engine's body, calls `dot_a` (Q:379) for gate/up (Q:664, Q:668) and for down (Q:705). On x86 with AVX2
(`has_avx2`, Q:363) that is `avx::dot_iq4xs_abs` (Q:299) for IQ4_XS and `avx::dot_k45` (Q:170) for Q4_K and Q5_K.
Without AVX2 it is the scalar `dot_ref` (Q:89). The layouts below agree with the dequantiser `dequant_row`.

| type | bytes per block of 256 | layout of block `i` (row offset = i x size) | where |
| --- | ---: | --- | --- |
| IQ4_XS | 136 | `d` f16 [0..2), `scales_h` u16 [2..4), `scales_l[4]` [4..8), `qs[128]` [8..136) | M:1267, M:2003; Q:117 |
| Q4_K | 144 | `d` f16 [0..2), `dmin` f16 [2..4), `scales[12]` [4..16), `qs[128]` [16..144) | M:1258, M:1973; Q:93 |
| Q5_K | 176 | as Q4_K for [0..16), `qh[32]` [16..48) (the 5th bit of each weight), `qs[128]` [48..176) | M:1259, M:2022, M:2047; Q:93 |
| Q8_K (activation) | 292 | `BlockQ8K { d: f32, qs: [i8; 256], bsums: [i16; 16] }` | M:1261; Q:14, Q:28 |

**IQ4_XS.** Eight sub-blocks `k` of 32 weights. Scale of sub-block `k`: `d * (ls - 32)` with
`ls = ((scales_l[k/2] >> (4*(k%2))) & 0xF) | (((scales_h >> (2*k)) & 3) << 4)` (Q:123). Weight `32k + j` is
`K[qs[16k + j] & 0xF]` and weight `32k + 16 + j` is `K[qs[16k + j] >> 4]`, `j` in 0..16, `K = KVALUES_IQ4NL` (Q:62).
Accumulation, AVX2: per block `db = y.d * f16(d)` (f32). Per sub-block: `v = vpshufb(K, nibbles)`;
`p = vpmaddubsw(|y|, vpsignb(v, y))` (16 x i16, each the sum of two products); `s = vpaddd(s, vpmaddwd(p, ls - 32))`
(8 x i32, exact); even sub-blocks in `s0`, odd ones in `s1`; `acc = vfmadd(db, cvtepi32_ps(s0 + s1), acc)` (8 f32 lanes,
one fma a block). Result `hsum(acc)`: low 128 + high 128, then `+ movehl`, then `+ movehdup` (Q:214).
Scalar path: `si = sum (ls-32)*p_k` in i32, `sum += y.d * d * si` (Q:130).

**Q4_K.** Four groups `j` of 64 weights. Six-bit scales and mins from `scales_k4` (Q:70): `j < 4`: `sc[j] = s[j] & 63`,
`mn[j] = s[j+4] & 63`; `j >= 4`: `sc[j] = (s[j+4] & 0xF) | ((s[j-4] >> 6) << 4)`, `mn[j] = (s[j+4] >> 4) | ((s[j] >> 6) << 4)`.
Weight `64j + l` = `(qs[32j + l] & 0xF) * d * sc[2j] - dmin * mn[2j]`; weight `64j + 32 + l` the same with the high
nibble, `sc[2j+1]`, `mn[2j+1]` (`l` in 0..32). Accumulation, AVX2: `db = y.d * f16(d)`, `dminb = -y.d * f16(dmin)`.
Per group: `pl = vpmaddwd(vpmaddubsw(low nibbles (u8), y[64j..64j+32]), sc[2j])`, `ph` likewise with the high nibbles,
`y[64j+32..64j+64]` and `sc[2j+1]`; `sumi += pl + ph` (8 x i32, exact). Min term: `vphaddw` gives the 8 pair sums
`bsums[2s] + bsums[2s+1]`; `vpmaddwd` with the mins gives 4 lanes, `prod[s] = mn[2s] * (bsums[4s] + bsums[4s+1]) + mn[2s+1] *
(bsums[4s+2] + bsums[4s+3])` (Q:182, Q:183); `accm = vfmadd(dminb, cvtepi32_ps(prod), accm)` (4 f32 lanes).
`acc = vfmadd(db, cvtepi32_ps(sumi), acc)`. Result `hsum256(acc) + hsum128(accm)` (Q:209).

**Q5_K.** As Q4_K, with the 5th bit `((qh[l] >> (2j + h)) & 1) << 4` OR-ed into the nibble of weight `64j + 32h + l`
before `vpmaddubsw` (Q:197). Same accumulators and the same float operations as Q4_K.

**Q8_K activations.** `qs[i] = min(round_ties_even(iscale * x[i]), 127)` with `iscale = -127 / max(x)` and `d = 1/iscale`
(Q:46). `bsums[j] = sum of qs[16j .. 16j+16]`: **signed** sums, two for each 32-weight sub-block, range +-2032 (Q:51).
`abs_blocks` (Q:387) keeps `|qs|` in a second array; only `dot_iq4xs_abs` reads it.

## Decisions

- **What exists** — `D` behind `QWEN4_CPU_DOT=<name>` (`select` D:71; read once a process, `selected` D:76). Unset, empty or unknown gives the engine's kernel, unchanged: one `if` at the top of `moe` (Q:602), whose body is now `moe_engine` (Q:609). The test `the_dot_functions_are_the_known_ones` names every function of Q and D that starts with `dot_` (the engine's seven, and `dot_tokens`) and fails when one is added. No binary is inspected.
- **One text per kernel, two providers** — `kernel_iq4xs` (D:853) and `kernel_k45` (D:907) are written once over a private set of 29 instructions (`Isa`, D:290). `x86::X86` (D:659) is the intrinsics; `Soft` (D:420) is a scalar emulation of them on every target, so the kernel text itself is tested on a Mac. On x86 it runs inside `kernel_entry` (D:1029, `#[target_feature(enable = "avx2,fma")]`): the intrinsics of `std` are inlined only inside a function that has the features.
- **Scalar twins** (`twin_iq4xs` D:177, `twin_k45` D:224, `twin_dot` D:276), compiled on every target — they decode the way the engine does, and they are the reference of every kernel test.
- **`int8`** (`kernel_dot` D:1004, one token, no prefetch) — the engine's arithmetic with fewer operations: the eight scales of a block come from one vector (`scale_vec`, D:835) instead of about eight instructions per sub-block.
- **`ntload`** — the same arithmetic plus prefetch: `prefetcht0` six blocks ahead in a row, `prefetcht2` on the first two lines of the four rows after a work item (D:828, D:830). No MOVNTDQA: the alignment of a block is not fixed, and its effect on ordinary memory is not determined.
- **`rows`** (`dot_tokens` D:1105, `moe` D:1166) — `int8`, a weight row decoded once for two tokens of one expert, and the hidden stage (silu and quantise, the engine's Q:676) on the pool instead of in the calling thread.
- **`hidden`** (not in the brief; added to tell the two parts of `rows` apart) — `int8` and only the hidden stage on the pool.
- **The bias form of the brief is not used** — `vpmaddubsw` saturates its 16-bit lanes, and with the bias the largest pair sum is `2 * (113 + 128) * 127 = 61214 > 32767`. The engine's form (`|y|` x `sign(v, y)`, at most `2 * 127 * 127 = 32258`) is exact. `bsums` are signed sums (Q:51).
- **Every candidate keeps the engine's integer groups and its order of float operations** — its output is meant to be identical bit for bit, so `--cpu-dot-check` expects `max_abs_diff=0.000e+00`.
- **`--cpu-dot-check`** (M:29223, then `cpu_dot_check` D:1407) — handled before `--qwen4` and before the server's argument parser; no model file, no GPU. Random experts with the real shapes, 1 and 8 tokens; one `[cpudot] name=... max_abs_diff=... max_rel_diff=... us_engine=... us_candidate=...` line a kernel and shape, `[cpudot-l1]` lines for the arithmetic alone on a row in L1, then `[cpudot] OK` or `FAIL`; exit code 0 or 1.
- **Tolerance `TOL_REL` = 2^-17 = 7.6e-6 of the rms of the engine's outputs** (D:1357) — the scalar and the AVX2 order of summing differ by up to 2.6e-6 here; a wrong scale or min gives 1e-3 or more.
- **`cfg(target_arch = "x86_64")`, not the brief's `cfg(target_feature = "avx2")`** — a plain build has that feature off (the probe below), so the brief's predicate compiles the kernels out of the binary.
- **The selection prints one line a process**, at the first `moe` call: `[cpudot] QWEN4_CPU_DOT="int8" -> kernel int8`; with the variable unset it prints nothing.

## Measured vs inferred

- Worker-measured on this Mac, in the scratch crate (`sh scripts/cpudot-mac-test.sh <dest> test`; the engine crate does not compile on ARM, 29 Windows-only errors): **18 passed, 0 failed, 2 ignored**. That is 16 tests of `D` under `Soft` and 2 tests of the engine; the 2 ignored are the engine's benches.
- What those cover: the twins against an f64 reference that decodes as the engine does (144 dots, 2.2e-8 of the term sum); the twins against the engine's dot; the scale route against the engine's formula (2,319,936 block headers); kernel against twin, bit for bit (144 row-dots; 1 and 2 tokens; prefetch on and off; 36 calls through `dot_tokens`); every kernel through `moe` against the engine and against the others; `moe` is `moe_engine` while the variable is unset; the check runs and passes; the selection; the bias form.
- apitest (`apitest/sync.sh <this worktree>`, run from a copy of the harness): **76 passed, 0 failed**. This branch does not touch `qwen4_api.rs`.
- `~/.cargo/bin/cargo check --target x86_64-pc-windows-msvc --tests`: exit 0 on rustc 1.100.1 and on 1.94.1 (the PC's compiler), with ``warning: `strata8gb` (bin "strata8gb" test) generated 16 warnings``: the same list as the untouched tree.
- Code generation for the Windows target in the release profile completes (`sh scripts/cpudot-mac-test.sh <dest> asm-x86`, exit status only; it keeps no file). It is a build step: `cargo check` accepted a negative shift amount that code generation refused (fixed in d159e12).
- Read once in the assembly that the Mac's compiler (1.100.1) emits, instructions per block of 256 weights, mine / the engine's: IQ4_XS 166 / 168, Q4_K 206 / 106, Q5_K 183 / 133. By instruction count these kernels are not ahead of the engine's. The PC's compiler emits its own code, and an instruction count is not a time.
- Probe: a plain build has `target_feature = "avx2"` off; it is on with `RUSTFLAGS=-C target-feature=+avx2,+fma,+f16c`.
- Not determined: whether the PC sets `RUSTFLAGS` or `~/.cargo/config.toml`. It does not matter for this module: the kernel runs under `target_feature` in a plain build.
- Inferred, not measured: every speed number.

## Untested risks

- **No x86 instruction ran anywhere.** The 29 one-line methods of `x86::X86` (D:659) were type-checked and generated, never executed. The PC's `cargo test --bin strata8gb -- --ignored qwen4_cpu_dot` runs 6 tests on the real instructions, 5 of them against the twin bit for bit. A wrong instruction fails there, or gives a `max_abs_diff` other than 0 in `--cpu-dot-check`.
- **Speed is unknown, and the counts above say `int8` may not be faster than the engine.** `--cpu-dot-check` prints `us_engine` and `us_candidate` through `moe`, and `[cpudot-l1]` for the arithmetic alone: compare per candidate.
- **`rows` and `hidden` move the hidden stage to the pool.** The output is meant to be identical; the check covers 1 and 8 tokens. A wrong result shows as a `max_abs_diff` other than 0.
- **A `max_abs_diff` other than 0 fails the check by design**: it means a float operation is not in the engine's order.

## Next step

One round on the PC, in this order, from a checkout of `origin/wt/q4-cpudot`:

```
cargo test --bin strata8gb                                11 tests of D run by default
cargo test --bin strata8gb -- --ignored qwen4_cpu_dot     6 tests on the real instructions
cargo build --release
target\release\strata8gb.exe --cpu-dot-check              no model, no GPU; exit code 0 is OK
```

Then the live server once per kernel, with `QWEN4_CPU_DOT` set to `int8`, then `ntload`, `rows`, `hidden`, and proven by the `[cpudot]` line at the first request. Keep a candidate only when its time is below the engine's on the PC.
