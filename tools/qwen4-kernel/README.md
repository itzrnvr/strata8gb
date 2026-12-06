# Expert GEMM v8 for the Qwen4 prefill (issue 81), and how its source is kept

`src/qwen4.rs` carries the compiled-in CUDA text of the v8 expert GEMM family (opt-in with `QWEN4_MMA8`), inserted by
`patch1_mma8.py`. The text itself is generated:

- `mma8.cu.txt`: the schedule of 5 Dec (packed weights copied with `cp.async` into a shared ring, three stages ahead).
- `mma9.cu.txt`: the schedule of 6 Dec (weights read by ordinary loads into registers two stages ahead, unpacked from
  registers into a double-buffered int8 tile, one barrier per stage). `make_mma9.py` writes it from `mma8.cu.txt`.

Both are bit-identical to mma3 for IQ4_XS, Q4_K and Q5_K (standalone bench, 0 differing values). Interleaved A/B
against mma3 under sustained load (`KB_AB=1`): the 6 Dec schedule is 13 to 48 % faster, by shape; numbers in ROADMAP.md.

To re-apply the text to a `qwen4.rs`:

    MMA8_SRC=mma9.cu.txt python3 tools/qwen4-kernel/patch1_mma8.py src/qwen4.rs

Every anchor must occur exactly once; the script aborts without writing otherwise. The standalone bench that proves
bit-exactness and times the kernels lives on the control desk (`strata8gb-q4/kbench`), not in this repository.
