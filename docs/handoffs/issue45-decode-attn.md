# issue #45 — decode attention: a chain of launches to a few

## Decisions
- `MixedMatDesc::x[8]` (a row base a mat): Q/Gate/Rel/Sink read the Q norm, K/Kconv and V/Vconv their own, so a full-layer visit's three `mmvq_mixed` launches were three only because one `x` was shared — now one; each block's dot and `warp_sum` are untouched, so 8 projection results are bit-identical.
- `ink_attn_out_conv_kernel` = the attention output projection + `ink_conv_update`'s conv in one launch: warp `w` owns output row `4b+w` exactly as `mmvq_q8_0_c1`/`mmvq_mixed_c1` (same `q8_0_row_dot_c1` / `mmvq_compute_row_t<1>` branch), then lane 0 runs `conv_val_dev` for that channel and does the state/snap/d_r writes once (`t == 0` block).
- gate into `ink_flash_exact`'s epilogue (`ink_flash_exact_gate_kernel`; body in `ink_flash_exact_body`, so the ungated kernel is the same code with `gate == 0`): warp `w` quantises block `w` of the head with `q8_1_put_warp` — the call `ink_mul_sigmoid_q8_1` makes — after the same merge; `out` keeps the ungated value.
- `ink_ctrl_gate_rms_q8_kernel` = the controller's rank dots + the gate/RMS/Q8 pass: the gate needs all rank outputs, so one block makes them in `o` order with `ink_ctrl_down`'s exact reduction (thread stride, `warp_sum`, warp-order tree, same `ia`/`ib`), then `ink_control3_gate_rms_q8`'s body reads `s_ch` from shared. 64 serial dots on 3 blocks ≈ 2 µs against the ~11 µs a launch costs.
- Reused, not rewritten: `mmvq_mixed_c1`/`mmvq_mixed`, `q8_0_row_dot_c1`, `mmvq_compute_row_t`, `conv_val_dev`, `q8_1_put_warp`. Prefill (`rows > 8`) keeps every original launch; `launch_proj_batch_x` is `rows <= 8` only.
- Self-tests: 4 new bit-exact checks (tolerance 0) — per-mat x vs one launch a mat at ncols 1 and 2; `ink_attn_out_conv` vs projection + `ink_conv_update` (delta/out/acc/keep/state/snap) at rows 1 and 3; `ink_flash_exact_gate` vs the ungated kernel + `ink_mul_sigmoid_q8_1` (out + all Q8_1 blocks); `ink_ctrl_gate_rms_q8` vs the pair (ch, norm_out, q8) at rows 1 and 3.

**Launch table, one decode visit (rows == 1), attention side only**
| launch before | where | after |
| --- | --- | --- |
| `ink_mix` (cur), `ink_ctrl_down`, `ink_control3_gate_rms_q8` | control chain, pass > 0 | `ink_mix`, `ink_ctrl_gate_rms_q8` |
| `mmvq_mixed` ×3 (full layer) / ×1 + `mmvq` ×2 (SWA pass > 0) | projections | `mmvq_mixed` ×1 (per-mat x) |
| `ink_rms_norm` ×2 (full, pass 0; k and v) | norms | unchanged (next step) |
| `ink_qkv_win` | Q/K clips, K/V conv, KV write | unchanged |
| `ink_flash_exact`, `ink_mul_sigmoid_q8_1` | attention + gate | `ink_flash_exact_gate` |
| `mmvq`, `ink_conv_update` | attn out proj + conv | `ink_attn_out_conv` |
- Per visit: SWA pass 0 **7 → 5**, SWA pass > 0 **11 → 6**, full pass 0 **11 → 8**, full pass > 0 **15 → 11** (the ZHA decode tiles are untouched). 8 of the 48 visits are full layers, the rest sliding-window: **512 → 312 launches** a token, 10.7 → 6.5 a visit, 200 fewer.

## Measured vs inferred
- Verified against the tree: every line above from the code, the arg lists of all six replaced launches, `conv_val_dev`'s per-channel order (state written once, after the tap read), `q8_1_put_warp`'s full-warp max/sum, and that `rows <= 8` always selects `ink_flash_exact` in the non-ZHA arm.
- Verified by tool: the whole CUDA source parses (clang `-fsyntax-only` against stubs); `cargo check` on this tree is clean (the 3 `*_avx2` errors are pre-existing on non-x86_64); `python count()==1` on every anchor.
- Inferred, **worker measured nothing** (no hardware): the bucket is launch-bound at ~11-12 µs a launch, so 6.5 ms → 6.5·312/512 ≈ **4.0 ms**, not counting the 64-dot serialisation (≈ +0.1 ms a token) or the extra 3 µs `ink_attn_out_conv` spends reading `d_delta`.

## Untested risks
- A per-mat `x` that is not the row the group used would show as a Q/K/V swap: Tier 1 prose gate (alpha share, repeats) is the first check; the new ncols=2 self-test covers the multi-row mapping.
- `ink_attn_out_conv`'s `mode`/`keep` handling at a block start (`d_bl` write, mode 1) is only exercised by the real loop, not by the self-test's mode 1 + rows 3 — Tier 1 parity covers it, and a broken `d_bl` shows as a text gate failure within a few tokens.
- `STRATA8GB_ANALYSE`-style A/B is not wired: to falsify a fusion, set `ao_conv_fused`/`gate_ok` to `false` in `eval_rows` (one line each) and re-measure.
- The 64-dot serialisation may cost more than 2 µs at rank 64 on a 256-thread block; `STRATA8GB_PHASES=1` b1 minus its neighbours answers it, and the fallback is to keep `ink_ctrl_down` parallel and fuse only `ink_control3_gate_rms_q8`.

## Next step
- Fuse the pass > 0 `ink_mix` into `ink_ctrl_gate_rms_q8_kernel` (nq == 1 fast path, 6 states, coefficients in shared): one more launch a loop visit (30 of 48), ≈ 0.35 ms a token at 11 µs a launch; after that the ZHA decode tile chain (store_q4 + build + score/select/promote/attend ≈ 5.5 launches a full-layer visit) is the largest item left in this bucket.
