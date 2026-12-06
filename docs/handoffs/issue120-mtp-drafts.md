# Issue #120 — chained MTP drafts, 1 to 7 a step

Branch `wt/issue120-mtp-drafts`, base master `55c5e10`. Worker-measured numbers: none (no hardware in this worktree).

## Decisions
- **Port, do not invent.** `mtp_step` is `spec_step` of `reference/polystrata` with this engine's calls: draft 1 from the
  previous call, drafts 2..k chained, one verify window of k + 1 rows, acceptance position by position, snapshot rollback.
- **Chain seed = the block's head-normed output row** (`r.xn` after `r_norm(..., headn, 1)` in `mtp_forward`), kept in one
  extra device row (`Resident::mtp_seed`) and applied by the next call's `hnorm` — as the reference copies `hmtp` into `seeds`.
- **One snapshot a row, no replay.** The three recurrent snapshot writes take the slot `c` of the window row; `rollback_rows(st, r)`
  copies slot `k - r` back and `rollback1` is that with slot 0. Allocated only from 2 drafts on (D = 1 is byte-identical).
- **D = 1 untouched.** Both old loops keep their code; a `--mtp-drafts` of 2 or more goes through `mtp_chain_generate`, which
  both the server and the command line call. `QWEN4_MTP_MARGIN` stays a one-draft experiment.
- **No signature changes.** `step_fast2`, `mtp_forward`, `serve_generate`, `prefill_lm2` keep theirs: the snapshot count rides
  in `State::snap_rows`/`Resident::snap_n`, and the chain row is `h_row0 == MTP_SEED_ROW` of `mtp_forward`.
- **Window logits in chunks of four** (`r_norm`/`r_hc_mix`/`head_logits` per chunk): `head_logits_n` asserts `nl <= 4` because
  `out_logits`/`h_logits` hold four rows. D = 4..7 therefore does the head projection in two chunks, the state in one pass.
- **Early stop between the chain's drafts only**, as the brief's pseudo-code: the first draft is not gated (`QWEN4_MTP_PMIN`).

## Measured vs inferred
- Measured on this Mac: `cargo check --target x86_64-pc-windows-msvc --tests` clean, 16 warnings all pre-existing; the six new
  unit tests pass against a host build of the pure helpers (`window_accept`, `top1_prob`, `mtp_pos_line`).
- Read from the code (not measured): `ch = 8192`, snapshot row = 36 × (98,304 + 2,097,152) B = 79.0 MB a draft, plus
  `(ple_conv-1) * ple_ngram * 8192 * 4` B (not readable here — no GGUF); `--ctx`/`n_gen` cuts; the 4-row logits buffer.
- Inferred, unverified: that a 5..8-row window keeps the per-row cost of the 2-row verify (the issue's 8.5 ms a row was measured
  at two rows, and `r_moe` leaves its 2-row decode path above that).

## Untested risks
- **Kernel launch arguments**: `q4_gdn_conv_l2`, `q4_gdn_rec2` and `q4_ple_apply` gained an `int nsnap`. A wrong arg count or
  type is an NVRTC/launch failure at engine start — the manager's Tier 0 build and first start show it at once.
- **Snapshot slots**: every row must land in its own slot (a wrong stride silently restores a wrong state → garbage text, not a
  crash). `scripts/tier1.ps1`'s prose gate at `--mtp-drafts 2` is the first check; D = 1 with the same binary must reproduce
  master's acceptance and speed.
- **Head-normed seed**: if the chain seed is wrong the drafts get worse, never wrong output (the target verifies). A low
  position-2 acceptance in the new `by position:` field is the symptom.
- **VRAM**: the budget now subtracts (D − 1) snapshot rows; an over-full card shows as launch errors or a much slower run.
- **`r_moe` above 2 rows**: D ≥ 4 verifies 5..8 rows in one pass, outside the tuned decode path; watch `verify ms/step`.

## Next step
Sweep D = 1..4 at 1,024 tokens after a 4K prompt at temperature 0.7 and compare the new `by position:` acceptance with the
per-row verify time; promote a default only if a longer draft wins on prose and speed.
