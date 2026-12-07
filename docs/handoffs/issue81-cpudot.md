# Issue 81: faster CPU dot for the experts not in VRAM (`QWEN4_CPU_DOT`)

Worker: `cpudot-worker`. Branch `wt/q4-cpudot`, from `origin/wt/q4-hybrid8` (5814944).
Nothing here ran on the PC. Lines are `src/qwen4_cpu.rs` (Q) and `src/main.rs` (M) unless a file is named.

## Reference: how the engine's kernel decodes and accumulates (read from the code)

Call path: `moe` (Q:600) calls `dot_a` (Q:379) for gate/up (Q:655, Q:659) and for down (Q:696). On x86 with AVX2
(`has_avx2`, Q:363) that is `avx::dot_iq4xs_abs` (Q:299) for IQ4_XS and `avx::dot_k45` (Q:170) for Q4_K and Q5_K.
Without AVX2 it is the scalar `dot_ref` (Q:89). The layouts below agree with the dequantiser `dequant_row`.

| type | bytes per block of 256 | layout of block `i` (row offset = i x size) | where |
| --- | ---: | --- | --- |
| IQ4_XS | 136 | `d` f16 [0..2), `scales_h` u16 [2..4), `scales_l[4]` [4..8), `qs[128]` [8..136) | M:2001, Q:117 |
| Q4_K | 144 | `d` f16 [0..2), `dmin` f16 [2..4), `scales[12]` [4..16), `qs[128]` [16..144) | M:1981, Q:93 |
| Q5_K | 176 | as Q4_K for [0..16), `qh[32]` [16..48) (the 5th bit of each weight), `qs[128]` [48..176) | M:2018, Q:93 |
| Q8_K (activation) | 292 | `BlockQ8K { d: f32, qs: [i8; 256], bsums: [i16; 16] }` | Q:14, Q:28 |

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

- The engine's x86 kernel is already the int8 form (`vpshufb` + `vpmaddubsw` + `vpmaddwd`, Q:170 and Q:299). So `int8`
  cannot be "several times" the engine by changing the number format. It is the same arithmetic with fewer operations.
- The bias form of the brief (table + 128, subtract 128 x the activation sum) is not used: `vpmaddubsw` saturates its
  16-bit lanes, and with the bias the largest pair sum is `2 * (113 + 128) * 127 = 61214 > 32767`. The engine's form
  (`|y|` x `sign(v, y)`, at most `2 * 127 * 127 = 32258`) never saturates and is exact. `bsums` are signed sums (Q:51).
- Every candidate keeps the engine's integer groups and its order of float operations, so its output is meant to be
  **identical bit for bit** to the engine's kernel. The PC check therefore expects `max_abs_diff = 0`.
- Vector code is under `cfg(target_arch = "x86_64")` with `#[target_feature(enable = "avx2,fma,f16c")]`, as the engine
  does it (Q:140), not under the brief's `cfg(target_feature = "avx2")`: a plain `cargo build --release` compiles for the
  baseline (SSE2), so that predicate leaves the kernels out of the binary (probe on this Mac, below).
- `moe` branches once per call, at its top, to the selected kernel. The engine's loops are not touched.

## Measured vs inferred

- Measured on this Mac (no x86 run): `cargo check --target x86_64-pc-windows-msvc --tests` on the untouched tree:
  exit 0, 16 warnings, 6.9 s. A probe crate: plain build has `target_feature = "avx2"` off; on with
  `RUSTFLAGS=-C target-feature=+avx2,+fma,+f16c`.
- Not determined: whether the PC has a global `RUSTFLAGS` or `~/.cargo/config.toml` (no script on this desk sets one).
- Inferred, not measured: the count of operations per block (uops), and every speed number below.

## Untested risks

- Nothing was executed on x86 here. The vector kernels are type-checked (Windows target) and read in the emitted
  assembly; their first run is the manager's `--cpu-dot-check` on the PC.
- A nonzero `max_abs_diff` on the PC fails the check by design: it means a float operation is not in the engine's order.

## Next step

(filled in with each step; see the final commit)
