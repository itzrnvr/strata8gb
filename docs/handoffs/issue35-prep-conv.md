# issue #35 — prefill input-prep and post stages (mix, control, norm, conv)

## Decisions
- `ink_conv_update_kernel` (src/main.rs:6845) → for rows > 8, `ink_conv_rows_kernel` (6884, a thread an output element) + `ink_conv_state_kernel` (6917, a thread a channel) — why: 9 grid blocks walked all 2048 rows serially; the reference splits exactly this way (reference/polystrata-v3speed engine/src/poly/inkling2.cu:885-890 flat product, :941-948 state, launched flat at :3664-3678).
- `ink_ctrl_down_kernel` (6366) → `ink_ctrl_down_rows_kernel` (6406), 4 outputs x 4 tokens a block — why: one output a block re-reads the token's 18 KB for each of 192 outputs and its 9 KB down row for each of 2048 tokens = 10.6 GB a visit; the reference makes the same rows-batched trade for 2..8 rows (:670-678).
- `ink_control3_gate_rms_q8_kernel` (6536) → `ink_control3_gate_rms_q8_rows_kernel` (6602), 8 tokens a block — why: 590 KB of gain/forget weights re-read per token (3.6 GB a visit), one 2-byte load per multiply, a load-throughput wall.
- Token count travels in `CtrlKernelArgs.pad` (read by no other kernel) — why: a new struct field would edit a shared type outside this issue's region.
- New kernels only at `rows > 8` launch sites (conv 14562/15198, control 14070/14108/14602); decode and every other stage keep the old launches line for line.
- `ink_mix_kernel` (6218) and `rms_norm_kernel` (5011) untouched — why: already a block a row with coalesced strided threads, term for term the reference's mix_row (:268-320); only a different reduction tree would help, which is a numerics change.
- control3 variant gated on `n_embd == 2304` (its loop is unrolled 9 x 256) — the model's only width; other widths fall back to the old kernel.

## Measured vs inferred
| kernel (this branch) | why it is slow at rows = 2048 | change |
| --- | --- | --- |
| `ink_conv_update` 6845, launch 14563/15201 `((n_embd+255)/256,1,1)` = 9 blocks x 256 | one thread a channel, `for t < rows` serial (6853): 4 taps loads + acc RMW + 3 snap stores a row, 2304 threads on 48 SMs, so every row's latency is exposed 2048 times | 18432 blocks, one element a thread, state in its own launch |
| `ink_ctrl_down` 6366, launch `(3*rank, rows)` = 393216 blocks | a block sums 2304 values for ONE output of ONE token: 192 blocks re-read the same 18 KB of cur+msg and each 9 KB bf16 down row per token, 27 KB a block, 10.6 GB a visit | 48 x 512 = 24576 blocks, 4 outputs and 4 tokens share one read (2.6 GB) |
| `ink_control3_gate_rms_q8` 6536, launch `(count, rows)` | a block a token: `for k < rank` 2 bf16 loads + 2 FMA (6560-6566), 1152 loads a thread, whole 590 KB gain/forget matrix a token, 3.6 GB a visit | 8 tokens a block: the same loads serve 8 tokens (453 MB) |
| `ink_mix` 6218, launch `(rows,1,1)` | 5 states x 9 KB a row read twice (184 MB a visit) but the shape is the reference's | none — flagged below |
| `rms_norm` 5011, launch `(rows,1,1)` | 2 passes over the row (2nd from L1) + block_sum, ~0.1 ms a launch | none |
| `ink_mul_sigmoid` 6822, launch `n/256` blocks | already flat and coalesced | none |
- Verified by reading: every grid/block/smem above, the per-row order of every sum, and that the old kernels stay on the decode path unchanged.
- Inferred, no hardware in this worktree: in0 8.8 -> 1.5-2.5 ms and post 7.0 -> 2-3.5 ms a visit (post then holds little but the attn_output GEMM), i.e. in0+post ~250 ms per 2K prompt against 758 ms now.

## Untested risks
- Compile: no Rust toolchain here; anchors applied with `count()==1`, added text is bracket-balanced (290/290, 141/141, 43/43). Tier 0 build is the first real check.
- Bit-identity is argued, not measured: per-element sums keep the same thread stride, warp tree and 8-warp order. Tier 1 greedy prose text vs master is the gate; it catches drift, not a 1-ULP change — a `--self-test-cuda` kernel-parity case is the missing check.
- control3 rows writes `out[j]` (d_cur_buf) as its scratch; that buffer is written and never read elsewhere, but a future reader would see the gate values instead of zeros.
- Register pressure: control3 rows holds cv/mv/gsum/fsum/ss = 40 floats on top of 8x64 smem `s_ch`; spills would show as a stage no better than before.
- `ink_conv_rows` reads the state and `ink_conv_state` writes it in a second launch: correct only because both are on st_main in that order. A `rows > 8` path that ever reorders them breaks the first taps-1 rows of the chunk.
- grids assume `rows <= 65535*4`; `max_rows` is far below, but `bench` with a huge prefill batch would need a guard.

## Next step
Re-measure with STRATA8GB_PHASES=1; if `in0` is still above ~3 ms, the next 1 ms sits in `ink_mix_kernel`'s generic path (5 states re-read for the second pass) — that needs a numerics gate because holding the states in registers changes no sum but caching `coef` earlier would.
