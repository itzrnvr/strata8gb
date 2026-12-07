# Issue #81 — hybrid MoE for 3 to 8 rows (the cost of a check pass)

Branch `wt/q4-hybrid8`, base `wt/issue120-mtp-drafts` `934dcfb`. Worker-measured numbers: on this Mac only (no GPU here).

## Decisions
- **Widen the gate, add no path.** `r_moe_tab` and the hybrid branch of `r_moe` take 1 to 8 rows through `hybrid_ok(t, k)`
  (`t <= HYB_ROWS && t * k <= HYB_PAIRS`, `src/qwen4.rs:70`): their kernels already loop over `t`.
- **A 64-bit mask.** `CpuMoe::mask` is an `AtomicU64`; `q4_moe_post_norm_h` and `q4_import_rows` take `unsigned long long mask`.
  One bit a pair: bit `s` is row `s / k`, expert `s % k`. A 32-bit mask has no bit for pair 32 and up.
- **Pinned buffers by the constants** (`:538`): `hx` 8 rows (64 KB), `hout` 64 rows (512 KB), `hids` 64 ints. They were 2, 16 and 16: a 3-row call would have written past `hx` and `hids`.
- **One condition at both ends of the mask** (`hybrid_fused`, `:72`): `r_moe_tab` stores it, `r_moe_post_norm` consumes it. **`QWEN4_HYB_ROWS`** (1 to 8, 8 by default): 2 is the engine before this change for 3 to 8 rows, in the same binary.
- **`CPU_HIST`** has 65 bins (16 before): the profile's `N experts/call` lines stay true from 17 to 64 pairs.
- **Left as it is**: `qwen4_cpu::moe` (generic in rows and pairs); the synchronous staging path (an unsupported tensor type, `QWEN4_TAB=0`, more than 8 rows); the MTP layer (`QWEN4_MTP_CPU=1` stays opt-in); `QWEN4_VERIFY_SHARE_EXPERTS` (`t == 2` only).

## Measured vs inferred
- Mac: `cargo check --target x86_64-pc-windows-msvc --tests` clean, the base's 16 warnings and no other; apitest 76 passed; the 8 new unit tests (`hybrid_moe_tests`, `:12853`) pass in a scratch crate that cuts them and the helpers verbatim out of `src/qwen4.rs`; 10 mutations of those lines each fail a named test.
- Mac, scalar dots (no AVX2 here): the engine's `qwen4_cpu::moe` in place, 1 to 8 rows, 8 experts a row, 2 to 64 CPU pairs, groups of up to 8 rows on one expert. Every CPU pair is bit-identical to the same pair computed alone and within 1.1e-6 of a dequantized reference, with `QWEN4_NO_CPUSHARE` unset and set; three planted defects in the module are caught.
- Mac: the two mask kernels, cut verbatim and compiled as C++ in clang (`-Wall -Wextra -Wshadow`): they parse, and the mask parameter is 8 bytes where the Rust side passes a `u64`. That is not NVRTC.
- Read, not measured: the resident buffers are sized by `tb.max(8)`, so rows 3 to 8 have room; the PTX cache is keyed by a hash of the source, so the changed kernels are compiled, not loaded from an old file. Nothing is known about speed.

## Untested risks
- **NVRTC never compiled the two kernels.** A syntax error shows at the first start (`NVRTC compile failed`); a wrong argument size would not: wrong text at 3 to 8 rows only (the prose gate at `--mtp-drafts 2`), never at 1 draft.
- **A write past a pinned buffer** by a kernel that still assumes 2 rows: garbage or a crash from 3 rows up. Same gate.
- **`q4_router_fused` above 2 rows never ran on the card.** It reads a router weight row once per row. Watch `[prof] moe_upload`; `QWEN4_NO_FUSE2=1` is the other router (`rmv`, `q4_route2`, `q4_export`).
- **The fused combine reads `HC` copies of each CPU row from host memory** (about 512 KB a layer at 8 rows). `QWEN4_UNFUSED=1` imports each row once instead. Compare `verify ms/step`.
- **Routing may differ from the old 3 to 8 row path** in a near-tie (that path took `rmv` and `q4_route2`): acceptance stays in its band, the text may differ. **About 4 times the misses a step** queue more promotions: the hit rate of the 1-row steps after a long window may drop (the `expert cache:` line).
- **1 and 2 rows**: only the width of the mask argument, the buffer sizes and the bin of a call with exactly 16 CPU pairs changed. D = 1 must give master's `verify ms/step`, acceptance and text.

## Next step
One 3-minute window of the `q_win_r.ps1` kind on this binary: D = 1 as the control, then D = 2 and D = 7 with and without `QWEN4_HYB_ROWS=2`. Then the CPU experts, which bound a long window (72 us a miss by the 6 Dec logs): a call quantizes all 8 rows of x although few have a CPU pair; quantize those only, and measure what a miss costs with 8 rows in flight.
