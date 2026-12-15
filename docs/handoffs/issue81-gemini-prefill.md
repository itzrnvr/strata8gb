# Handoff: expert windows in the layer-major prefill (issue #81, the Gemini round)

Branch `wt/issue81-gemini-prefill`, 15 Dec 2026. Numbers: the owner's PC, 4 GB VRAM flag, no drafter, temperature 1.0,
warm request; the profile of each number is named with it. Since `5fd3487` the switches are on by default (the owner:
"set them enabled by default why tf re they off", "also add yours one"); the table of that change is in `ROADMAP.md`.

## Decisions
- A window's pass runs on a filtered tile list (`q4_tiles_window`) — the GEMM kernels stay as they are, and each output lands at the sorted row it had before.
- The window is a GPU-side filter, so it is off with `QWEN4_HOST_SORT`, `QWEN4_MOE_SUB`, `QWEN4_NOTILES`, `QWEN4_MOE_MMA1`, `QWEN4_MMA8`, `QWEN4_MMA6` — those launches cover every expert.
- One GPU buffer unless `QWEN4_LM_WINBUF=2` — a second 64-expert buffer cost the piece a quarter of a layer (2 pieces instead of 1) and gave nothing measurable.
- The pinned staging keeps the size of two whole layers — the decode warm start stages whole layers in it (first run: access violation).
- The size of the carve is one function (`lm_required_cache_bytes_for`) for the gate, the plan and the tests — three copies had drifted.
- The piece takes one fewer split at the prompt's own length — pieces were sized in steps of 256.
- **Five switches are on by default; exactly `0` turns one off** (`on_unless_zero`). `QWEN4_LM_WIN` unset is 32, `0` is a
  whole layer, a number is always windows. A value that is no number is the default, as before it was "off".
- **The default window is taken only when the prompt needs it** (`lm_plan_for`): whole layers while the prompt fits one
  piece with them. Windows alone cost a 449-token prompt 0.15 s (1.93 against 1.78 s) and saved a 1,319-token prompt
  1.24 s (2.38 against 3.62 s). `QWEN4_LM_WIN=N` keeps the window for every prompt, which is what the windows were
  measured as.
- **The settings of the live Studio were changed through the proxy's API, not the file**: the proxy holds them in memory
  and writes the file itself, so an edit to the file alone would be undone by the next save from the browser.
- **The checks run on the PC when this Mac is busy**: `strata8gb-q4/q_check_gem.ps1` runs Studio's registry test and
  the engine's pure switch functions (`strata8gb-q4/puretest`, cut verbatim out of `src/qwen4.rs`), then the build.
  Both found a real fault before the first build (a brace lost in the registry; a test that said what the code did).
- The unfused output rows are not carved with the fused combine — they were never read.

## Measured vs inferred
- Measured: prefill 3.99 s (1,014 tok/s) with `QWEN4_LM_WIN=32`, one piece; 10.50 s with the switch off; 5.30 s with 64-expert windows (2 pieces); decode 29.5 to 31.7 tok/s in all (store unchanged).
- Measured: the live profile's `QWEN4_MOE_IQ4XS=1` switches its own `QWEN4_PREFILL_DIRECT_X` off; removed: 10.75 s against 13.7 s.
- Measured (`QWEN4_PPT=2`, switch off): the upload is 2.60 s of 10.46 s; the dense part is 6.4 s.
- Measured: sampled text is not reproducible run to run with the same seed and binary.
- Inferred: a piece's exposed upload (1.29 s) could overlap the dense part; not tried.
- Measured, windows on and none of the four switches (4,041 tokens): 5.60 s; plus direct rows 5.58 s; plus compact
  3.95 s. At 6 GB VRAM windows alone 3.39 s against whole layers 3.45 s.
- Measured, the new binary with nothing set, the environment of the live settings file, 12 GB RAM, 10 threads:
  449 tokens 1.79 s; 1,319 tokens 2.01 s; 4,041 tokens 3.99 s (1,012 tok/s), decode 32.0 to 33.0 tok/s; at 6 GB 3.39 s.
- Measured, a soak with the defaults in one process (Bell and MTP on): 7 requests of a client's shapes, 7 answered, the
  second turn of a conversation read 503 of 526 tokens from the prefix cache; no late ring, no panic. The same seven on
  the live master binary with the four switches set to `1`: 7 answered, no late ring, no panic.
- Measured on 6 Dec and true again here: the first start of a process pays the cold file cache (4,041 tokens: 7.4 to
  14.8 s); every number above is the second request of a window.

## Untested risks
- Parity is statistical: at temperature 0.05 the switch-off and the windowed path agree for 87 characters, as two runs of one path do (the engine's numerics are not reproducible run to run, and the API returns no logprobs). A logit-level comparison in one process is still open; it would show a wrong window as a gap at the first token.
- Long prompts: 32,652 tokens ran with windows asked for (36.75 s, 8 pieces); nothing ran past that. A piece at its largest
  carve is where an overrun would show (the engine returns "expert cache too small" or faults).
- The prompt rule is measured at three lengths (449, 1,319 and 4,041 tokens) at 4 GB and at one at 6 GB; between about
  1,300 and 4,000 tokens the defaults take the window path, which ran there as 2.01 s for 1,319 tokens only.
- The bell has now served 16 soak requests in two processes, and nothing longer. A ring the host answers more than a
  second late ends that step and the process (the proxy's guard starts the engine again); a CPU busy for that long was
  not tried. On the live server the bell had served no request before 15 Dec.
- Older harnesses (`q_win_n.ps1`, `q_win_verify5.ps1`) turn the bell off by removing the variable: on this binary that
  leaves it on, and their "bell off" arm would be mislabelled.
- The unfused gate|up path (`QWEN4_NO_SILUFUSE`) with windows: compiles, never run.
- `QWEN4_LM_WINBUF=2` ran once (2 pieces); its event handshake between two buffers is exercised only there.
- The unit tests (`lm_cache_tests`) run on the PC through `strata8gb-q4/q_test_gem.ps1`; `q_test_all.ps1` points at the removed `D:\strata8gb-cpu`.

## Next step
1. The owner's go to put this binary on the live Studio (the engine and the pages together: the old pages show a toggle
   that is on by default as off). Until then the live engine has the four switches through its settings and runs 6.21 s
   against 7.47 s for 4,041 tokens; the windows are not live.
2. A logit-level parity check in one process (open item 1 of the roadmap).
3. Overlap the uploads of the later windows with the dense part of the layer: the exposed upload is 1.29 s of the 3.93 s piece.
