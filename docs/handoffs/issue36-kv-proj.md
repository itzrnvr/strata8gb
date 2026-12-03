# issue #36 — prefill KV write (and the q/k/v projections)

## Decisions
- KV write: three row-parallel launches for `rows > 8` (`ink_qkv_win_big` clip Q|R, `ink_qkv_kv_big` conv+clip/rms+store, `ink_qkv_kvstate` ring state+snapshot) — on master the whole K/V arm is `2*n_kv = 16` blocks that walk every row in a serial loop with two `__syncthreads()` per row (src/main.rs:6587-6631, master), on a grid sized for `rows <= 8`; 30 of 46 SMs idle, and each iteration is a dependent global round trip. A chunk's rows are independent (the ShortConv re-reads `x` from global for every `t >= taps`; the ring state is read only by `t < taps`), so one block per (row, head) does the same work with the full GPU.
- 128 threads, one element per thread in all three kernels — load-bearing: it keeps `block_sum`/`block_max` (blockDim.x/32 = 4 warps, part[0..3] summed in order) and `store_kv_head`'s `warp_max` on exactly the tree they had, so every value is bit-identical. No store/clip/rms/conv math edited.
- Ring state + snapshot moved to their own launch AFTER the row blocks — rows with `t < taps` read the old state and the tail overwrites it; one block got that order for free, a parallel grid needs the launch boundary.
- `rows <= 8`, `dim > 128` and the two self-test launches keep `ink_qkv_win_kernel` untouched — decode path unchanged, Tier 0 still tests the old kernel.
- No f16 weight cache: 41.6 MB per layer (q 13.5 + attn_output 13.5 + k/v 4.5+4.5 + rel 1.7 + gate/sink/conv 0.5 MiB) x 24 layers = 953 MiB; 60 MiB holds 1.5 sets and the loop layers are 12 visits apart, so it never hits. Dequant is 12.9M elements (25.9 MB f16) per visit = 3-4% of the 5.1 ms stage, and 60 MiB would cost ~18 of the ~130 expert slots (3.4 MB each). Nothing allocated, planner untouched.
- Rejected, listed: stacking q+gate+rel+sink into one m=3504 GEMM (cuBLAS may pick another kernel for the stacked shape -> not provably identical, and the stacked copy costs more than the dequant); any compute-type change; a 2-stream dequant pipeline on `st_swap` (would hide ~0.2 ms/visit but no hardware here to validate the event fencing).
- f32->f16 cast is already shared per `launch_proj_batch` call (master 13656-13663) and cannot be shared further: q/gate/rel/sink, k, v read three different `x_norm[*]` buffers, and `attn_output`/`ffn_gate_inp` two more.

## Measured vs inferred
- Read, not measured: old grid `2*rows*n_head + 2*n_kv` with block 128 and the serial row loop (master 6580-6612); the reference parallelises this (perf500k/engine-src/poly/kernels.cu:820 `store_f16_at_kernel`, :940 `store_q8_at_kernel`, launched over all rows at :3672/:3802), so the shape is a port, not an invention.
- Arithmetic, not measured: kvproj is 53 GFLOP/visit (q 29 + k/v 19.3 + rel 3.6 + the rest 0.7), so 5.1 ms = 10.4 TFLOPS = ~60% of this card's ~17.5 TFLOPS f32 ceiling at `CUBLAS_COMPUTE_32F`; the brief's "28 GFLOP / 5.6 TFLOPS" is the q GEMM alone. kvproj is therefore at its floor for a bit-identical change; I changed no projection code.
- Expected after: kvwrt 5.3 -> ~0.6 ms/visit (store 4.8 -> ~0.25, clips 0.3-0.35 unchanged, +2 launches), i.e. 253 -> ~28 ms; kvproj 247 unchanged; the pair 500 -> ~275 ms.
- Nothing was built or run in this worktree (no rustc, no nvcc, no GPU).

## Untested risks
- NVRTC compile of the three kernels: checked as C++17 with clang++ against stubbed CUDA builtins (clean, -Wall). Tier 0 catches anything the stub hid.
- A `cuLaunchKernel` arg/param mismatch is silent: counted 13 / 23 / 10 params by hand against the arg arrays; a wrong one gives non-prose text at Tier 1, not a crash.
- If kvwrt lands above 60 ms the remainder is the q/r clip traffic (56 MB/visit, unchanged) — the phase probe splits kvwrt from kvproj but not clips from store.
- The pair may land 270-285 and miss the issue's 250 line: that gap is the 32F GEMM, not this change.

## Next step
- The 250 line needs the GEMM: run one Tier 1 with `gemm_f16_f32` (src/main.rs:797) using `CUBLAS_COMPUTE_32F_FAST_16F` (add `= 74` beside the `CUBLAS_COMPUTE_32F = 68` at src/main.rs:272) to see whether greedy prose still matches master; if it does, kvproj drops ~2-4x and the pair goes to ~110 ms. The only bit-identical alternative left is issue #35's norm kernels emitting an f16 copy of their output, which removes the 0.22 ms/visit of casts.
