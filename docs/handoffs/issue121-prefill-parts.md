# Issue 121 — a per-part timing of one prefill (QWEN4_PPT)

## Decisions
- `QWEN4_PPT` unset or `0`: today's code path (no sync, no timer, no line); `1`: the totals over the whole prompt; `2`: the totals plus the same parts split by kind of layer. A set value that does not parse, or 3 and above, counts as 2 so a typo still prints.
- Counters of their own: a thread-local `Ppt` (qwen4.rs, above the thread pool) reset by `ppt_begin`, printed and cleared by `ppt_end`. The decode profile's `PROF`/`PROF_NAMES`/`[prof]` block is untouched.
- Timed only from the callers `prefill_lm2` and `step_fast`; `r_moe`, `r_gdn`, `r_attn`, `r_ple`, the kernels, `step_fast2`, `serve_generate` and the MTP loops are not edited (issue #120's regions). No public signature changes.
- Every part is drained by `g.cu.sync()` (the main stream) on both sides, so a part is its own work; `wall` is printed so a run with the switch compares with one without it.
- `other` is computed, not timed: the super-chunk loop's span (with the final GPU sync) minus the parts inside it — sorting, slot tables, `dtod` copies, waits on the expert staging, launch overhead. `gap` = wall − (parts + other) = setup before the loop, the expert-cache reset and the decode warm start, which the block prints in ms.
- `moe_miss_cpu` / `moe_upload` on the layer-major path are the prefill's own expert staging: `r_moe` is not called there (so PROF 9/10 stay 0). `moe_miss_cpu` = the wait for the helper thread's host gather of the layer's experts, `moe_upload` = the H2D of them plus the wait at the `ev_dma[b]` join.
- The chunked path (`step_fast`, prompts under 256 tokens or `QWEN4_NO_LM`) times the wall of one call plus the four counters `step_fast2`/`r_moe` already fill (3 `moe`, 5 `ple`, 9, 10); 9 and 10 are inside `moe`, so they print but do not enter the sum; every other line prints `-`.
- With `2` the parts that belong to one layer are summed twice (recurrent, attention); `embed`, `mtp_fill`, `logits` and `other` once.

## Measured vs inferred
- `cargo check --target x86_64-pc-windows-msvc --tests` clean after each of the three commits; 16 warnings, the same 16 as master.
- Read from the code (line numbers in this branch's file, after the additions above): counter 9 (`miss_memcpy`) is the host work for the experts VRAM lacks — the parallel copy from the mapped file into the pinned host tier (qwen4.rs:10404) or into the staging heap (qwen4.rs:10490), and the CPU MoE of those experts in the 1-2 row path (qwen4.rs:10599, 10733). Counter 10 (`miss_dma`) is the H2D of those experts (qwen4.rs:10409, 10499) and is never filled on the 1-2 row path.
- The block's text was rendered off the engine from a copy of the same print code, to check its columns.
- Not known: every number. Which part owns the 9.2 s of a 16K prompt is what the switch is for; no comment in the code names a slow path.
- Inferred: the wall under the switch will be clearly above master's 9.2 s at 16K (the syncs end the overlap), and my syncs also give the expert-staging helper thread more wall time than it gets in a normal run, so `moe_miss_cpu` under the switch is a lower bound.

## Untested risks
- The switch's own cost: ~8 syncs per layer per sub-chunk per super-chunk. If a 16K run takes far longer, `wall` in the block against the `[qwen4] prefill N tok in X s` line of the same binary with the switch unset shows it.
- A part could be missing: read `gap` (and the warm-start figure in the note); a gap well above 10 % with a small warm start means a part is not measured.
- The staging split is a measurement choice, not a code path: if `moe_upload` comes out near zero while `moe` is huge, the experts are affordable on the GPU side and the GEMMs are the target.
- Short prompts and `QWEN4_NO_LM` print one block per `step_fast` call, mostly `-` lines; not a per-prompt figure.
- If the run is stopped (charger, temperature) before `prefill_lm2` returns, no block prints: it is printed once, at the end.
- Nothing arithmetic is touched, so text and the `QWEN4_PFHASH` logits hash should be identical with and without the switch; a difference would mean a kernel raced on a stream my syncs do not drain (`st_swap` DMAs are not synced by `g.cu.sync()`).

## Next step
Manager's round on the PC: `QWEN4_PPT=1` on a 4K and a 16K prompt, then `2` on the 16K, plus one 16K run with the switch unset for the wall comparison. Then attack the largest line: a big `moe_upload`/`moe_miss_cpu` means the expert stream per super-chunk is the cost (fewer, larger super-chunks or a resident expert set), a big `moe` means the expert GEMMs.
