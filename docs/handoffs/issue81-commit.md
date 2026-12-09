# Issue #81 — rollback by replay for the check window (`QWEN4_COMMIT`)

Branch `wt/q4-commit`, base `wt/q4-hybrid8` `5814944`. Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **Port, do not invent.** `commit_rows` is the reference's `commit(n_keep)` (`reference/polystrata-v3speed/engine/src/qwen35/q36_engine.cu:3099`): after the
  acceptance the kept rows run again through the conv and the GDN kernels over the rows the pass kept for them (`v_qkv`, `v_hc`, `v_alpha`, `v_beta` there;
  llama.cpp PR 31669 keeps k, v, g and beta and replays them in its op). The reference has no PLE: its history gets the same rule here.
- **Slot 0 changes meaning with the switch.** `nsnap = -1` (`snap_mode`): `q4_gdn_conv_l2`, `q4_gdn_rec2_body` and `q4_ple_apply` write slot 0 as they start,
  from the state each thread has just read, and no row after. `nsnap >= 0` is issue #120's (slot c after row c).
- **The pass runs on the live state, as every step does.** All rows kept: nothing to do (no copy, no swap). Fewer: `rollback_to(0)` (the old rollback's device
  copies, from slot 0), then `rl_gdn_conv` and `rl_gdn_rec` over rows 0..keep-1 of every recurrent layer, and `q4_ple_apply` over the same rows.
  `rollback_rows(st, k - a)` is `commit_rows(st, a + 1, k + 1)` and `rollback1` is `commit_rows(st, 1, 2)`: both loops, one rule.
- **Kept a row: the projection row [qkvz | beta alpha] of each recurrent layer**, 12,352 floats = 49,408 B (8,192 conv inputs, 32 z gates of 128, 32 betas,
  32 alphas), 30 layers = 1,482,240 B of new VRAM. Its `rmv` writes it straight into the layer's rows of `Resident::keep` ([layer][row][nq], 8 rows:
  11,857,920 B): the pass copies nothing. The PLE's `value`, `pg`, `pmv` of the row (8,212 B) stay in the pass's own buffers.
- **The replay is the pass's own launches**: `r_gdn` and `commit_rows` both call `rl_gdn_conv` / `rl_gdn_rec`, with the same weights and the same bytes. The
  commit is queued behind the pass and ahead of the next `mtp_forward_seed`, which touches none of `keep`, the PLE buffers or the snapshots.
- **The PLE replay adds to `r.gate`** (scratch) instead of the residual: the kernel is used as it is, so its history is the pass's own.
- **One snapshot row at load and in the budget, whatever the draft count** (`snap_rows_alloc`, `mtp_extra_bytes`): the expert cache gets the other rows back
  and pays for `keep`. The load line keeps its form and prints 1 row.
- **`QWEN4_COMMIT_CHECK=1`: the check on the card** (`Roll::CommitChecked`). The window keeps issue #120's snapshots too, one slot up (`Resident::snap_off`);
  the host copies the state before the window into slot 0 ahead of the pass (`snap_pre_pass`). After every commit `commit_check` compares the live state with
  the snapshot of the row it kept, word for word on the host.

## Measured vs inferred
- Mac, clang, `scripts/q4commit/host.py check`: the kernels' own text cut out of `src/qwen4.rs` and run as C++ (one OS thread a CUDA thread). 570 comparisons,
  0 differ. Windows of 2 to 8 rows, nk 2 / nv 3 and this model's nk 16 / nv 32: `nsnap` 0, 1, 3, T gives the base's bytes in outputs, states and snapshots;
  `nsnap -1` leaves slot 0 equal to the state before the window; slot 0 back and rows 0..keep-1 again give the base's state after row keep-1 (what issue #120's
  snapshots hold), conv state, recurrent state and outputs; the PLE history likewise. `host.py mutate`: 13 planted defects, each fails a named comparison.
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` clean, the base's 16 warnings; apitest 76 passed; `scripts/q4commit/pure.py`: the 15 unit tests
  (`commit_tests`) pass in a scratch crate that cuts them and the helpers verbatim, and 39 planted defects in the helper lines each fail a named test.
- Bytes, from this model's shapes (30 recurrent layers, `nq` 12,352; read, not measured): a snapshot row is 66,158,592 B. Given back to the store, less the
  kept rows: 2 rows of a window (1 draft) -11.86 MB; 4 rows (3 drafts) 120.46 MB; 8 rows (7 drafts) 385.09 MB. About -6, +63 and +203 slots at 1.90 MB a slot.
- Nothing is known about speed.

## Untested risks
- **NVRTC never compiled the three changed kernels.** The first start of this binary compiles for about a minute. A syntax error shows at once; the arm
  after it must not be skipped for the time it takes.
- **The card's floats are CUDA's.** The replay is exact there for the reason it is on the host: the same kernel on the same bytes. A wrong keep offset or a
  layer's rows overwritten shows as text that drifts from the first rejected draft on.
- **A rejection costs more than before**: the 61 copies, then 60 x keep kernel launches. `rollback ms/step` rises by design. By the store replay of 7 Dec the
  slots given back are worth about 1.4 points of hit at 8 rows (7 points per 1,000 slots): whether they repay the replays is the measurement to make.
- **D = 1 gains nothing and pays the replay** (row 0 again on each refusal): the switch is for windows of 3 rows and more.
- **The check does not run the kernels' own `nsnap -1` write**: its pass is issue #120's, with the host's copy of the state before the window. The arms with
  `QWEN4_COMMIT=1` cover that line, by their ids.
- **The check takes a snapshot row more than before** (8 rows at 7 drafts: 0.98 GB of MTP take): it is a test setting.

## Next step
The proof on the card, one request a process (the command line, or the first request of a server): the 4K prompt, `--temp 0 -n 256`, `QWEN4_IGNORE_EOS=1`
and `QWEN4_GEN_IDS=1`. Arms: no `--mtp`; `--mtp` with `QWEN4_MTP_DRAFTS` 1, 2 and 4, each with nothing, with `QWEN4_COMMIT=1`, and at 2 drafts with
`QWEN4_COMMIT_CHECK=1`. All end in the same `[qwen4] generated 256 ids, hash ...`; the check arm ends in `QWEN4_COMMIT_CHECK: N commits compared ..., 0 of them
differ (bit for bit the same)`. Then speed and hit rate at 2, 4 and 7 drafts. Then the cheaper commit: keep the state after row 0 (`nsnap = 1`, kernels as
they are) and replay rows 1..keep-1: one row less on every rejection, and D = 1 as before.
