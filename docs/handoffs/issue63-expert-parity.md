# issue #63 — CPU and GPU expert paths bit-identical (ANALYSIS ONLY; owner took the issue)

Branch `wt/issue63-expert-parity`, base 2ca1629. `src/main.rs` is UNCHANGED — this file is the only commit. Nothing below is implemented.
`N` = `src/main.rs`. `ref:` = `reference/polystrata-v3speed/engine/src/quant/x86/x86_helpers.inc` (:24-29 = `hsum_float_8`).

## 1. Decisions
- **Canonical order: the reference's CPU order** — 8 residue accumulators (block `b` → lane `b mod 8`, ascending), one fma per block, then `((0+4)+(2+6))+((1+5)+(3+7))`. It is the only order both sides reach at zero cost, and it is what the C++ reference's own CPU kernels do (ref).
- Read literally, "take the GPU order" (32 lanes, block `l mod 32`, `warp_sum` butterfly) costs the CPU 32 scalar accumulators per row plus a per-block int hsum — a rewrite of every gu/dn kernel. Cheaper equivalent: keep the GPU's **tree shape** and move its **residue stride 32 → 8** (4 rows per warp instead of 1, same dp4a count, no tail).
- Prefill needs no change and is already path-invariant: resident and miss experts both run the fused TC pair (17896-17936, `fx_ok` window branch) and one `moe_sum_rows_kernel` sums every pick by `inv` in router k order (5479-5492). Only the decode arm diverges — so the 2K acceptance gate is a decode-only gate.

## 2. Measured vs inferred — the two orders side by side
| step | GPU decode expert (`moe_ids_mmvq` 5971-5996, `moe_grouped_finish_t` 6034-6141) | CPU Bell (`gemv_*` → AVX2 2356-3108, called 13080-13176) |
| --- | --- | --- |
| block partials | whole 32-value sub-block int-summed in ONE lane, 8 dp4a (6075-6077) | int sum over a 256-value block's 8 sub-blocks, one fma per BLOCK (2954, 2959); dn: one fma per 32-block (2525/2549) |
| lane mapping | lane `l` takes blocks `l, l+32, …` (strided) | vector lane = value group `4j..4j+3`, every block ascending |
| scale order | `dw_ls = f16(d)·(1+2ls)` in **f32** (6057), then `(dw_ls·dy)·sumi` | `(2ls+1)` folded into the **int** (2949, 2954) — exact; then `d = dw·dy`, fma |
| rounding | `acc += a*b*c` contracted by nvcc (FMA, 1 rounding) | `_mm256_fmadd_ps(set1(dw·dy), cvt(pr), acc)` (2959, 3060) — same shape |
| reduction | `warp_sum` xor butterfly 16,8,4,2,1 (5059-5063) | `hsum256_ps`: +hi, +movehdup, +movehl (2356-2365) = `((0+4)+(1+5))+((2+6)+(3+7))` |
| fused TC, prefill only | `acc = __fadd_rn(acc, __fmul_rn((dw·(1+2ls))·dx, dot))` (6263, 6434) — NOT fused, serial over 72 half-stages | n/a |

Steps that differ, in the order they bite:
1. **`(2ls+1)` in f32 on all three GPU paths** (5720, 6057, 6263) vs **exact int on the CPU** (2954): differs for every sub-block with `ls≠0`. Parity needs the int multiply on the GPU — `sumi·(2ls+1)` stays inside i32 by the |sum| < 2^22 bound the TC comment already relies on (6173-6174).
2. **Tree shape**: 32-lane butterfly vs 8-lane hsum — and the port's hsum already differs from the reference by one shuffle (`movehdup` before `movehl`).
3. **Float-term granularity**: CPU gu 9 terms/row (per 256-block), CPU dn 72 (per 32-block), GPU IQ3_S 72 (one lane a sub-block), GPU Q5_0/IQ4_NL 144 (two 16-value halves a block, 5638-5664 / 5686-5710), TC 72 serial. Four granularities.
4. **Pick sum**: CPU `hy += wgt·d` in expert-first-appearance order, mul+add (13163, 13176); GPU decode `bell_sum_add` in router k order **FMA-contracted** (8236) then `t + hy` (8238); GPU prefill `moe_sum_rows` non-fused in k order (5490-5492). The delta is `(Σ GPU picks) + (Σ CPU picks)`, so the partition moves with residency **even if every expert dot were bit-exact** — a second, independent cause.
5. **Activation quantizer, upstream of every dot**: GPU `q8_1_put_warp` computes `round(x/d)` by float division (5117-5120); CPU `quantize_row_q8_0` computes `round(x·(1/d))` (2060-2065). Codes differ for some values, so dot parity cannot hold until this is unified too.
6. TC SiTU requant sums 32 features over a 4-step shuffle (6486-6489), `situ_rows` over its own: a prefill/decode mismatch, not a residency one (decode uses only `situ_rows`).
- Inferred, not measured: which FMA contraction fires in the shipped SASS (nvcc `-fmad=true`; Rust does not contract) — no disassembly; and that residue-8 keeps the GPU's dp4a count (reasoned from 72 units/row over 32 lanes vs 4 rows over 32 lanes, not timed).

## 3. Untested risks
- No code landed, so nothing here is falsified yet. The residue-8 rework changes rows-per-warp 1→4: if the grouped gu/dn kernels lose coalescing, decode falls under 56 tok/s with no CPU slowdown to blame.
- `cargo check` cannot see any of this: NVRTC compiles the CUDA text at runtime, so the 6 steps above are invisible to the compiler and only a tolerance-0 self-test on a real expert (both quant types, multi-row group) can catch them.
- The structural pick-sum fix (CPU publishing per-pick unweighted down rows for one fixed-order sum) touches the `hy` buffer sizing, i.e. issue 58's region — needs re-scoping before anyone writes it.
- A green 2K run proves only the decode arm agrees; prefill's TC path is out of that gate.

## 4. Next step
Write only step 1 as one patch: move `(2ls+1)` from f32 into the int dot in `moe_grouped_finish_t`/`mmvq_compute_row_t`/`fx_unpack`, then prove it with a tolerance-0 IQ3_S gu test (same expert, same activation, GPU vs `dot_iq3_s_q8_K_1row_words`) before touching any reduction tree.
