# Issue #81 — GPU time of a decode step by phases (`QWEN4_GPUTIME=1`)

Branch `wt/q4-gputime`, base `wt/q4-hybrid8` `5814944` (`6cb6b6b`, then the review fixes `2a2f155`, `d4b5cda`, `067fa4e`, and this one).
Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **Events on the main stream, read after the sync the step already had.** A layer has five (`src/qwen4.rs:237`): at the start of its
  dense part, before `r_moe`, after the router launch, after the expert launches, after `r_moe_post_norm`. The first is before `r_norm`
  only where that runs (the first layer and the PLE layer): in the other 38 the previous layer's `r_moe_post_norm` applied the
  attention-side norm, so that norm is in the previous layer's `wait`. A step: before the embedding and after the head's last kernel
  (`gt_head_end` in `head_logits_n`, `:9688`). A draft call: one pair (`gt_draft_begin`).
- **No sync is added.** `cuEventElapsedTime` runs in `gt_us` (`:368`), which `gt_read` (`:377`) and `gt_draft_end` (`:358`) call.
  `gt_elapsed` (`:306`) tells the results apart: 600 (not ready) leaves the step out, any other failure ends the measurement.
- **A step counts whole or not at all** (`gt_read`): one unread interval and it adds to the left-out count only. "us a layer" divides
  by the layers read (`n_gdn`, `n_attn`).
- **A step is a decode window after the prefill** (`GT_DECODE`, `:265`, set in `cli` and `serve_generate`, cleared when a generation
  starts and in `gt_report`) of 1 to 8 rows whose head follows (`gt_counts`, `:269`). The prefill's last chunk wants logits too.
- **An error return closes the step** (`GtStep`, `:293`; `gt_abandon`, `:285`). The chained-draft window leaves it open for `mtp_step`.
- **A fifth event, after the expert launches** (the brief names four): the experts split into the kernels the GPU holds (`exp_k`) and
  the rest (`exp_w`). **Dense splits by the layer's kind at read time** (`d_gdn`, `d_attn`): no event.
- **u64 microseconds, rounded, a counter set a row count** (`GT_ACC`). A draft call goes to the counters of its own row count
  (`gt_draft_add`, `:277`). The gap is the difference of the printed values. `QWEN4_GPUTIME=0` is off.
- **The distinct experts the CPU computed**: `qwen4_cpu::moe` returns its units (`src/qwen4_cpu.rs:602`), `CpuMoe::cpu_distinct`
  (`:661`) adds them, and the end-of-run summary prints them (`:3516`).

## Measured vs inferred
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` clean, the base's 16 warnings and no other; apitest 76 passed.
- Mac: the 6 tests of `gputime_tests` (`:13313`) pass in a scratch crate that cuts them and the GPU-free part verbatim out of
  `src/qwen4.rs`; 20 planted defects in that part each fail a named test. The tests of `qwen4_cpu.rs` pass in a second scratch crate
  (the module verbatim beside the engine's `quant` module): 3 passed, 2 benches ignored; 3 planted defects in `moe`'s return value fail
  the new one.
- Read, not measured: every decode step ends with a stream sync, so its events are complete when read. The wrapper already had
  `cu_event_elapsed_time` (`src/main.rs:346`, `:507`). In decode the main stream waits on nothing from `st_swap` unless the VRAM block
  cache or `QWEN4_KVC_PF` is on. Nothing is known about what a record costs on this PC.

## Untested risks
- **The probe slows the step it measures.** 202 records and 162 `cuEventElapsedTime` calls a step; on WDDM a record may flush the launch
  batch. Reveal: `host wall` against `verify ms/step` and the tok/s of the same arm without the switch.
- **An interval is timeline time, not GPU-busy time**: where the GPU has caught up it is the host's own launch time, and the start of a
  step is such a place (the stream is idle after the last sync). `router` carries the dense backlog in front of the router; `wait` carries idle.
- **No CUDA call of this change ran.** A failed record or a failed read shows as a `stopped` line, a non-zero "left out", or a span that
  does not cover dense + router + experts.
- **The staging path** (`QWEN4_TAB=0`, more rows than `QWEN4_HYB_ROWS`) records its two MoE events elsewhere: `wait` holds its kernels.
- **`cpu_distinct` counts the units of the scalar and the AVX2 path alike** (the grouping is before the kernels); the AVX2 path was not
  run here.
- The window scripts' `Show` filter does not match `gputime`: read the arm's `.err` file or add `|gputime` to the pattern.

## Next step
One arm with `QWEN4_GPUTIME=1` at 1, 2 and 8 rows (the arms of `q_win_r.ps1`): `dense` a layer of each kind against the 2.05 ms a row of
7 Dec, `kernels` against `wait`, `head` against the gap; and `distinct experts` against the 0.86 and 0.70 of the trace.
