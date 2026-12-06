# Issue #81 — GPU time of a decode step by phases (`QWEN4_GPUTIME=1`)

Branch `wt/q4-gputime`, base `wt/q4-hybrid8` `5814944`. Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **Events on the main stream, read after the sync the step already had.** A layer has five (`src/qwen4.rs:221`): before `r_norm`, before `r_moe`,
  after the router launch, after the expert launches, after `r_moe_post_norm`. A step: before the embedding and after the head's last kernel
  (`gt_head_end` in `head_logits_n`, `:9614`, before its copy and sync). A draft call: one pair (`gt_draft_begin`, `:283`).
- **No sync is added.** `cuEventElapsedTime` runs in `gt_read` (`:314`). A CUDA call that fails turns the measurement off (`gt_die`, `:263`),
  prints `stopped`, and leaves the engine alone.
- **A fifth event, after the expert launches** (the brief names four): the experts split into the kernels the GPU holds (`exp_k`) and the rest
  (`exp_w`: the wait for the CPU's experts, the combine). One record a layer more.
- **Dense split by the layer's kind at read time** (`d_gdn`, `d_attn`, from `hp.recr`): no event.
- **A step is 1 to 8 rows whose head follows** (`want_logits || snap`). The chained-draft window has no head in `step_fast2`; `mtp_step` reads
  it after its own head loop (`:9891`).
- **u64 microseconds, rounded, a counter set a row count** (`GT_ACC`, `:143`). The gap is the difference of the printed values, so the line
  adds up as it reads. `QWEN4_GPUTIME=0` is off. The report zeroes the counters: command line after `[qwen4] decode` (`:3404`), the server
  at the end of `serve_generate` (`:10066`).

## Measured vs inferred
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` clean, the base's 16 warnings and no other; apitest 76 passed.
- Mac: the 3 tests of `gputime_tests` (`:13232`) pass in a scratch crate that cuts them and the pure part verbatim out of `src/qwen4.rs`.
  10 planted defects in those lines each fail a named test.
- Read, not measured: every decode step ends with a stream sync, so its events are complete when read. The wrapper already had
  `cu_event_elapsed_time` (`src/main.rs:346`, `:507`). In decode the main stream waits on nothing from `st_swap` unless the VRAM block
  cache or `QWEN4_KVC_PF` is on. Nothing is known about what a record costs on this PC.

## Untested risks
- **The probe slows the step it measures.** 202 records and 162 `cuEventElapsedTime` calls a step; on WDDM a record may flush the launch
  batch. Reveal: `host wall` against `verify ms/step` and the tok/s of the same arm without the switch.
- **An interval is timeline time, not GPU-busy time**: where the GPU has caught up it is the host's own launch time, and the start of a step
  is such a place (the stream is idle after the last sync). `router` carries the dense backlog in front of the router; `wait` carries idle.
- **No CUDA call of this change ran.** A failed record or an event read too early shows as a `stopped` line, as `layers not ready` above 0,
  or as a span that does not cover dense + router + experts.
- **The staging path** (`QWEN4_TAB=0`, more rows than `QWEN4_HYB_ROWS`) records its two MoE events elsewhere: `wait` holds its kernels.
- **A last prefill chunk of 8 rows or fewer wants logits and counts as a step**: one odd row count in its line.
- The window scripts' `Show` filter does not match `gputime`: read the arm's `.err` file or add `|gputime` to the pattern.

## Next step
One arm with `QWEN4_GPUTIME=1` at 1, 2 and 8 rows (the arms of `q_win_r.ps1`): `dense` a layer of each kind against the 2.05 ms a row of
7 Dec, `kernels` against `wait`, `head` against the gap. Then put events inside the phase that holds the most timeline time.
