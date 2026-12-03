# Issue #59 — DF2 drafter weights stay in the q4_0 pack form (worker: df2pack-worker)
## Decisions
- Storage as in iteration 1 and unchanged: `d_wq` holds the pack's 16 code bytes a 32-weight block, `d_wd` its fp16 scale, 18 B per 32 weights against the expanded int8 tile's 34. Plane order, tile slots and the scale plane are master's.
- **Falsifier (manager, 2K id fixture, 512 greedy tokens): DF2 252.8 MiB and 954 slots, every CUDA self-test green, but draft acceptance 88.1 -> 36.4 percent and decode 56.7 -> 25.6 tok/s, identical in two runs.** Storage confirmed; the read path is accused.
- **The mapping error the falsifier asks for is not there, and this is the proof.** Packed byte j holds value j (low nibble) and value j + 16 (high nibble) — exactly where master's tile kernel put them (byte j and byte 16 + j of the 32-byte block). So `a0 = u4x4(w0)` at k = tid4*4..+3 and `a2 = u4x4(w0 >> 4)` at k = 16 + tid4*4..+3 land the same four int8 values in the same register as master's two loads at block byte tid4*4 and byte 16 + tid4*4, for rows group (a0/a2) and group + 8 (a1/a3, from the group + 8 block). Same for every tid4.
- Verified on the real pack bytes (CPU on the PC, no GPU): fc, o_proj, gate_proj, down_proj, attention_conv.kernel_projection, hidden_projection — three tiles each (first, second, last, so the compact last tile too), every lane (8 groups x 4 tid4 x both row halves), every block: `lane_diff=0 scale_diff=0 product_diff=0`, the scale each block multiplies is still that block's own scale, the accumulation order is untouched.
- And a third, independent witness: the C++ reference engine's own `q4_tile_kernel` + `gemm_tc_kernel<Q4>` (which re-packs each block so a lane's two halves are two separate words) emulated on the same pack blocks puts the same four A values in the same lane — every lane, both row groups, 0 differences. The shipped engine agrees with this read.
- New here, and what Tier 0 must run: `df2_q4_tile_ref_kernel` and `df2_gemm_tc_ref_kernel` are master's int8 path, kept test-only. The self-test now drives **both paths from the raw pack bytes through the GEMM and compares the FULL output tile — every row of every 16-row tile (both row groups), every column, so every lane and every k — over four tensors (nb 72/216/288, n_out 576/2304/6912, ncols 6/7/8), failing above 1e-6 absolute**. The old single-lane check could not see a lane error; this one cannot miss one.
- `STRATA8GB_DF2_RSV=<MiB>`: a diagnostic reserve held inside the drafter, 0 by default so the shipped saving is untouched. At 187 it hands the MoE master's free-VRAM level (~902 slots) while the drafter still reads packed weights.

## Measured vs inferred
- Measured (pack index, read-only CPU): 47 q4_0 weight tensors, 12,248,064 blocks, tiled 416,434,176 B (397.12 MiB) against 220,465,152 B (210.25 MiB) packed = 186.89 MiB freed, `DF2=252.7 MiB` in the load line, ~52 slots at 3.60 MiB.
- Measured (manager, this round): `DF2=252.8 MiB`, 954 slots — the storage claim holds.
- Inferred, and now the only candidate inside this change: the 187 MiB of extra free VRAM bought 52 slots, so the target's verifier runs at 954 slots against ~902. If its residency path mis-slots an expert there, the verifier's logits move and a bit-identical drafter still loses acceptance.
- In the load order the drafter is followed only by `HybridMoECache::new` (the slot planner) and `KvSessionStore::new(&opts)` (`main.rs:15768-15773`), and `df2.vram_bytes` is only reported, never used to size anything: the freed 187 MiB reaches the slot count and nothing else.
- Not measured yet: the A/B tile comparison on the GPU, and the RSV bisect.

## Untested risks
- Nothing built or run here (no Rust toolchain, no GPU); `cargo check` is requested in the issue. NVRTC compiles the two reference kernels at run time; they are master's text verbatim, renamed.
- If the A/B prints 0 differences and `STRATA8GB_DF2_RSV=187` restores acceptance, the drafter is exonerated and the fault is the slot count (planner/MoE, outside this region). If the A/B prints differences, its line names the tensor and the count and that is the lane error to fix next.
- Worth one run in the same round: the 88.1 percent baseline may predate a master merge (`#61` ZHA selection, `#52` MoE sum). The 64-token acceptance fingerprint on plain `origin/master` and on this branch would settle drafter-vs-rest in two fast runs.

## Next step
- Tier 0 `--self-test-cuda`: expect `bit_diffs=0 max_abs=0.000000000` on all four tensors. Then the 2K round twice — plain (expect 36.4 percent, DF2 252.8 MiB, 954 slots) and with `STRATA8GB_DF2_RSV=187` (expect ~902 slots) — and the fingerprint on plain master.
