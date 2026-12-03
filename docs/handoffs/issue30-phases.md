# issue #30 task 1 — prefill phase probe (STRATA8GB_PHASES=1)

## Decisions
- Private pool `EngineScratch.ph_evs` (1 base + 8x64 events, `cu_event_create(flags 0)`), created lazily in eval_rows — never `prof_events`: the decode path re-records those slots after prefill, which is why the older prefill probe read zero.
- Slots re-recorded per eval_rows call, index `1 + 8*v_idx + k`; visits > 63 are skipped (`get()` returns None). The table therefore always describes ONE chunk — the last one prefilled — and never mixes two chunks' events.
- Boundaries follow the real st_main order, not the brief's numbering: the KV write (ink_qkv_win) is BEFORE the attention kernel, so it is b3 and attention is b4.
- `pre` (previous visit's pack -> this visit's start) is a separate column because the whole MoE compute and its pack wait are enqueued in that window: `dense` (b0..b7) is the manager's ~36 ms section, `pre+dense` is the whole visit.
- Report at the end of prefill_prompt after `self.cu.sync()`, before `capture_prompt_checkpoint`, gated on the env var as well as on a non-empty pool, so an unset run prints and reads nothing. Decode (rows <= 8) untouched: `ph_on = rows > 8 && env`.
- All stages are on st_main by construction (launch_mix / launch_rms_norm / launch_proj_* / gemm_f16_f32, and cuBLAS is `cublasSetStream(st_main)` at src/main.rs:593).
- Boundaries chosen (src/main.rs lines in this branch), stage = interval from the previous line:
  base 13511 = chunk zero; b0 13518 = **visit start**, before the first visit enqueue (loop-carried dtod / loop_msg mix);
  b1 13629 = **in0**: 13522-13627 — loop-carried dtod restore + loop_msg mix (13522-13540), AttnRes mix + ink_ctrl_down/ink_control3_gate_rms_q8 + RMSNorm/Q8 (13555-13626);
  b2 13671 = **qkvp**: q/gate/rel/sink + k/v (with k_conv/v_conv) launch_proj_batch lanes, f16 cast kernels + cuBLAS GemmEx;
  b3 13733 = **kvwr**: ink_qkv_win — K/V ShortConvs, Q/K/R clips, V rms, and the KV cache store;
  b4 14051 = **attn**: ink_flash_gqa3_tile (or gqa3/exact); under --use-zha the Basin arm is inside this stage (basin_store_wht4, pool index build, zha_exact_dec_multi);
  b5 14107 = **post**: ink_mul_sigmoid + attn_output projection, ink_conv_update, FFN AttnRes mix + FFN ink_ctrl_down/ink_control3;
  b6 14128 = **rout**: launch_proj_one(ffn_gate_inp) + route_rows_only;
  b7 14170 = **pack**: moe_pack_count + moe_pack_prefix + moe_pack_emit + both DtoH to the pinned ids/header, immediately before the ev_swap record;
  report 14993-15031 = per-visit row, TOTAL, MEAN over `self.visits.len().min(64)` visits.

## Measured vs inferred
- Verified by reading the code: every boundary sits between the last launch of one stage and the first launch of the next, and no st_main launch is missed between boundaries (all launch helpers and cuBLAS use st_main).
- Verified: only one `EngineScratch` literal exists, so the new field is initialised once; whole-file bracket balance is unchanged (`()`, `[]`, `{}` all balance to 0 exactly as on master).
- Inferred, not measured (no hardware here): with `--prefill-batch 2048` a 2K prompt is one chunk of 48 visits, so all 48 rows belong to the same chunk.

## Untested risks
- Compile: this branch was not built (no Rust toolchain on the Mac worktree); manager Tier 0. Anchors were applied with `count()==1` and the diff is additive only.
- Nonzero check: all 513 events are timing events (`flags 0`) and the read follows a sync; a row of zeros would point at the record/read path, not at a free stage.
- Sum vs 36 ms: the manager's window starts at the previous visit's MoE compute END, mine at the visit start, so the difference is the previous visit's ffn_post_conv + taps — those land in `pre`, not in `dense`. Expect `dense` slightly BELOW 36 ms and `pre+dense` ~50 ms.
- Overhead with the var set: 8 records/visit + 513 event creations, not measured; nothing runs on the decode path.
- ZHA/Basin prefill would fold the basin store and pool index into `attn`; if that stage is large, re-run without --use-zha to separate it.

## Next step
Run Tier 1 with STRATA8GB_PHASES=1 and read the MEAN line: whichever of `attn` / `post` / `pack` exceeds ~5 ms per visit is the next thing to instrument finer (they are the only stages whose contents were never isolated), then brief task 2 on the largest one.
