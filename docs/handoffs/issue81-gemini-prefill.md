# Handoff: expert windows in the layer-major prefill (issue #81, the Gemini round)

Branch `wt/issue81-gemini-prefill`, 15 Dec 2026. Numbers: the owner's PC, 4 GB VRAM flag, 14 GB RAM, live-tuned
profile, no drafter, the 4,041-token prose prompt, temperature 1.0, warm request.

## Decisions
- A window's pass runs on a filtered tile list (`q4_tiles_window`) — the GEMM kernels stay as they are, and each output lands at the sorted row it had before.
- The window is a GPU-side filter, so it is off with `QWEN4_HOST_SORT`, `QWEN4_MOE_SUB`, `QWEN4_NOTILES`, `QWEN4_MOE_MMA1`, `QWEN4_MMA8`, `QWEN4_MMA6` — those launches cover every expert.
- One GPU buffer unless `QWEN4_LM_WINBUF=2` — a second 64-expert buffer cost the piece a quarter of a layer (2 pieces instead of 1) and gave nothing measurable.
- The pinned staging keeps the size of two whole layers — the decode warm start stages whole layers in it (first run: access violation).
- The size of the carve is one function (`lm_required_cache_bytes_for`) for the gate, the plan and the tests — three copies had drifted.
- The piece takes one fewer split at the prompt's own length — pieces were sized in steps of 256.
- The unfused output rows are not carved with the fused combine — they were never read.

## Measured vs inferred
- Measured: prefill 3.99 s (1,014 tok/s) with `QWEN4_LM_WIN=32`, one piece; 10.50 s with the switch off; 5.30 s with 64-expert windows (2 pieces); decode 29.5 to 31.7 tok/s in all (store unchanged).
- Measured: the live profile's `QWEN4_MOE_IQ4XS=1` switches its own `QWEN4_PREFILL_DIRECT_X` off; removed: 10.75 s against 13.7 s.
- Measured (`QWEN4_PPT=2`, switch off): the upload is 2.60 s of 10.46 s; the dense part is 6.4 s.
- Measured: sampled text is not reproducible run to run with the same seed and binary.
- Inferred: a piece's exposed upload (1.29 s) could overlap the dense part; not tried.

## Untested risks
- Parity is statistical: at temperature 0.05 the switch-off and the windowed path agree for 87 characters, as two runs of one path do (the engine's numerics are not reproducible run to run, and the API returns no logprobs). A logit-level comparison in one process is still open; it would show a wrong window as a gap at the first token.
- Long prompts: nothing ran past 4,041 tokens; a piece at its largest carve is where an overrun would show (the engine returns "expert cache too small" or faults).
- The unfused gate|up path (`QWEN4_NO_SILUFUSE`) with windows: compiles, never run.
- `QWEN4_LM_WINBUF=2` ran once (2 pieces); its event handshake between two buffers is exercised only there.
- The unit tests (`lm_cache_tests`) run on the PC through `strata8gb-q4/q_test_gem.ps1`; `q_test_all.ps1` points at the removed `D:\strata8gb-cpu`.

## Next step
Overlap the uploads of the later windows with the dense part of the layer: the exposed upload is 1.29 s of the 3.93 s piece.
