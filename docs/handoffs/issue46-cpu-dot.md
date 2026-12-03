# Issue #46 — the CPU expert dot kernels (worker: bellworker)

## Decisions
- **S1 gu IQ3_S done.** Ported `dot_iq3_s_q8_K_words` (quant/x86/dot_avx2.cpp:143-222): the 8 nine-bit indices of a
  32-value group as 16-bit lanes (`_mm_cvtepu8_epi16` of the qs bytes ORed with `kIq3sHigh[qh]`'s 0x100 lanes,
  table at :161-172), each grid word one `vmovd` and four joined by unpacks (`iq3s_word4`, :174-181) so no index
  vector is stored or gathered, the sign mask of 32 values one dword (`set1+pshufb+and+cmpeq`, :196-200) instead of
  four LUT loads, the scale a broadcast of `2*ls+1` instead of a 32-byte load, the next block prefetched: 13 loads
  a group → 7. Kept OUR negation (mask ORed with 1) and OUR reduction order → bit-identical; the old kernels stay
  for the A/B and the self-test checks every row pair.
- **S2 dn IQ4_NL/Q5_0 done.** The two-block unroll and four-block prefetch of `dot_iq4_nl_q8_0_x4_avx2`
  (dot_avx2.cpp:1046-1102), with ONE accumulator a row so the float order, and every `out[r]`, is the replaced
  kernel's.
- **S3 quant done.** Only the rows a pick of the ring falls on are quantized, on the caller for ≤ 4 rows as the
  reference's `kRowsOnCaller` does (:335-347), else in the pool. The dn rows already quantize inside the gu pass's
  tiles for Q8_0 activations — Q5_0's and IQ4_NL's type — so that barrier never runs for this model.
- **Threads.** Pool `--threads 12` = 11 workers + the calling bell thread; a ring's gu work is `n_uniq × n_ff/32`
  32-row tiles stolen from one atomic counter, the dn work 72 column tiles looping the ring's experts in 4-row
  calls. Reference: same shape (workers-1 + caller, no affinity), `kRowsPerTask 32`, `kRowsPerDownTask 16`,
  `per = clamp((n_run·n_ff)/(4·threads), 4, 32)`, `thread_local` scratch (:328-334).

## Measured vs inferred
- Measured, #44 (manager): CPU wall 8.73 ms a token — gu 6.35, quant 0.30, dn 2.05 — for 38.6 unique experts of
  ~3.77 MB, i.e. **16.7 GB/s**; the reference reports 1.8 ms and 0.3 ms of wait.
- Inferred, not measured (no hardware here): gu **24-30 GB/s** (6.35 → 4.0-4.5 ms), dn **26-30 GB/s** (2.05 → 1.6),
  quant → ~0.05: CPU wall **8.73 → 5.7-6.2 ms a token**. After the port both are load-port bound, not bandwidth
  bound: IQ3_S is ~7 loads and ~28 uops a 32 values (13.75 weight bytes).
- The 1.8 ms target cannot come from the kernels alone: 145 MB a token at DDR5's 40-45 GB/s is 3.2-3.6 ms, and
  1.8 ms would need 81 GB/s — it also needs ~20 unique experts (75 MB → 1.9 ms). Read, not run: the lane-by-lane
  index/sign/scale mapping, the two-block order, the old kernels still reachable for the self-test.

## Untested risks
- Unbuilt here: a wrong intrinsic or lane order fails Tier 0 loudly (Rust + AVX2); the new self-test lines must
  print `max|old-new| = 0` and cost ~1 s (4 × 64 MB) plus a second `WorkerPool(12)`.
- Stage 3 is numerically inert (same quantizer, same rows); a stale `xq_buf` row would shift a pick — falsifier: a
  greedy run whose text moves when nothing else did. `need_rows` relies on the existing `rows ≤ 8` guard.

## Next step
Read the two new self-test lines first. If gu stays under ~24 GB/s, the one load left above a value is the 8 grid
words a group: interleave two groups' `vmovd`+unpack chains to shorten that dependency chain before anything else.
