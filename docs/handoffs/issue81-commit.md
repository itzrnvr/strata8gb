# Issue #81 — rollback by replay for the check window (`QWEN4_COMMIT`)

Branch `wt/q4-commit`, base `wt/q4-hybrid8` `5814944`. Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **Port, do not invent.** `commit_rows` is the reference's `commit(n_keep)` (`reference/polystrata-v3speed/engine/src/qwen35/q36_engine.cu:3099`): after the
  acceptance the kept rows run again through the conv and the GDN kernels over the rows the pass kept for them (`v_qkv`, `v_hc`, `v_alpha`, `v_beta` there;
  llama.cpp PR 31669 keeps k, v, g and beta and replays them in its op). The reference has no PLE: its history gets the same rule here.
- **Slot 0 changes meaning under the switch.** `nsnap = -1` (`snap_mode`): `q4_gdn_conv_l2`, `q4_gdn_rec2_body` and `q4_ple_apply` write slot 0 as they start,
  from the state each thread has just read (already in its registers), and no row after. `nsnap >= 0` is issue #120's (slot c after row c).
- **The pass runs on the live state, as every step does.** All rows kept: nothing to do (no copy, no swap). Fewer: `rollback_to(0)` (the old rollback's device
  copies, from slot 0), then `rl_gdn_conv` and `rl_gdn_rec` over rows 0..keep-1 of every recurrent layer, and `q4_ple_apply` over the same rows.
- **Kept a row: the projection row [qkvz | beta alpha] of each recurrent layer**, 12,352 floats = 49,408 B (8,192 conv inputs, 32 z gates of 128, 32 betas,
  32 alphas), 30 layers = 1,482,240 B. It is written straight into the layer's rows of `Resident::keep` ([layer][row][nq], 8 rows: 11,857,920 B) by the `rmv`
  that computed it: the pass copies nothing. The PLE's `value`, `pg`, `pmv` of the row (8,212 B) stay in the pass's own buffers.
- **The replay is the pass's own launches**: `r_gdn` and `commit_rows` both call `rl_gdn_conv` / `rl_gdn_rec`, with the same weights and the same bytes.
- **Both loops, one rule**: `rollback_rows(st, k - a)` is `commit_rows(st, a + 1, k + 1)`, `rollback1` is `commit_rows(st, 1, 2)`. The commit is queued behind the
  pass and ahead of the next `mtp_forward_seed`, which touches none of `keep`, the PLE buffers or the snapshots.
- **The PLE replay adds to `r.gate`** (scratch) instead of the residual: the kernel is used as it is, so its history is the pass's own.

## Measured vs inferred
- Mac, clang: the kernels' own text cut out of `src/qwen4.rs` and run as C++ (one OS thread a CUDA thread, `__syncthreads` a barrier, a shuffle an exchange
  over the warp, the host's float functions). 570 comparisons, 0 differ. Windows of 2 to 8 rows, nk 2 / nv 3 and this model's nk 16 / nv 32: `nsnap` 0, 1, 3, T
  gives the base branch's bytes in outputs, states and snapshots; `nsnap -1` leaves slot 0 equal to the state before the window and the outputs and the final
  state equal to the base's; restore slot 0 and run rows 0..keep-1: conv state, recurrent state, conv output and layer output equal the pass's own after row
  keep-1. PLE history likewise. 13 planted defects (11 in the kernel lines, 2 in the commit's steps) each fail a named comparison.
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` clean, the base's 16 warnings; apitest 76 passed; the unit tests (`commit_tests`) pass in a scratch
  crate that cuts them and the helpers verbatim out of `src/qwen4.rs`; 22 mutations of the helper lines each fail a named test.
- Read, not measured: this model's shapes (30 recurrent layers; `nq` 12,352 = 8,192 + 32 x 128 + 64; a 9-row PLE history, from the 0.295 MB the load line
  prints). Nothing is known about speed.

## Untested risks
- **NVRTC never compiled the three changed kernels.** The first start of this binary compiles about 47 s (the source's hash changed). A syntax error shows at
  once (`NVRTC compile failed`); `strata8gb-q4/nvrtc_offline.py` compiles the source with no GPU context, before any window.
- **The card's floats are CUDA's.** The replay is exact there for the reason it is on the host: the same kernel on the same bytes. Any other divergence (a
  wrong keep offset, a layer's rows overwritten) shows as text that drifts from the first rejected draft on: greedy D 1, 2, 4 with and without the switch.
- **A rejection costs more than before**: 61 device copies as before, then 2 x 30 x keep kernel launches. `rollback ms/step` rises by design. With 8 rows and
  keep near 8 it is the price of the 66 MB a row; the hit rate of the store must repay it.
- **D = 1 gains nothing and pays that replay** (row 0 again on each refusal): the switch is for windows of 3 rows and more.
- **The first start compiles the PTX into `%TEMP%\strata8gb_ptx_cache`**: a window's first arm needs the 140 s budget (`q_win_h.ps1 A`).

## Next step
The proof on the card (seven arms, ids equal), then the store's hit rate and `verify ms/step` at D 2, 4 and 7 with the slots given back. Then the cheaper
commit: kernels that read slot 0 and write the live state, which drops the 61 copies of a rejection.
