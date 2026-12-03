# Issue #44 — Bell overlap, round batching, decode residency (worker: bellworker)

## Decisions
- **S1a complete** (already in master): all 1+w rows route in one `route_rows_ring` per layer — patch8_bell_multi.py,
  `bell_job()` engine.cpp:5981-6040. **S1b, the stall is not a scheduling bug**: per layer the card's only post-ring
  work is its own resident MoE and the CPU chain is strictly serial (`x_norm(L+1)` needs L's FFN delta), so
  ring(L+1) waits behind `bell_sum_add(L)` and the host can never run ahead. Double-buffering hx/hy was
  **rejected** as dead code; the wait stays the device-side spin on the host-mapped `ack` (bell.cuh:44-49).
- **S1b changed instead** (ring→CPU latency): `kick()` every decode layer (the ring used to be submitted once in
  four visits), 16-byte activation stores into pinned, `bell_sum_add` at 768 threads. Expected **0.5-1.5 ms/token**;
  falsifier: `bell_wait` plus `quant` in the decode profile drop by that much.
- **S2 complete** (already in master): `grp_jobs` groups every row of the window per expert (cap 8 = rows, 64 jobs)
  and gu/dn read a weight row once for the whole group — the reference's multi-row kernels (cpu_experts.cpp:25-40);
  the 1.34× is the true duplicate rate. Added: the ring's activation rows and each job's dn row are quantized in
  the pool, not serially. Expected **0.4-0.6 ms/token** (`quant` 0.62 → ~0.1).
- **S3 complete, the real lever**: decode scored swaps by `h_uses`, one counter a 2K prefill fills with
  hundreds-to-thousands of counts that decode only halved every 8 steps, so a resident expert prefill liked and
  decode never picks held its slot. Ported `follow()`: recent += picks since the last call, halved every 128 rows,
  slot at `recent ≥ 2*coldest + 2` (engine.cpp:3194, 3264, 3278; runtime.hpp:43-47). Prefill's plan stays
  bit-identical (same rule, f32-exact counts), so 949 tok/s is untouched.

## Measured vs inferred
- Measured, reference (V3_SPEED_LOG.md §9-11): multi-row bell took route_wait 3.128 → 0.000 ms and 36.16 → 45.56
  tok/s; its 1.8 ms/token of CPU experts fits inside 4.78 ms/token of resident GPU MoE.
- Measured, master: 21.6 ms/token eval, bell_wait 9.80, CPU wall 11.66 (gu 8.33, quant 0.62, dn 2.69), 63 jobs /
  47 uniq / 1.34×, 966 slots. Read, not run: the group cap, f32 exactness of counts, prefill's bursts ≥ 64.
- Inferred, not measured (no hardware here): ~0.25 ms of CPU work against a ~0.10 ms resident-MoE shadow per
  layer; S1+S2 **0.9-2.1 ms/token**; S3 at 90 % resident **~4 ms/token** (63 → ~36 jobs ≈ 19 ms → 52 tok/s), at
  94 % ~33 jobs ≈ 15 ms → 63 tok/s. Falsifier: `jobs`/`uniq`, `bell_wait`, `swap_ms` in the decode profile.

## Untested risks
- S3 moves which experts are resident, so the greedy text moves (atomic MoE scatter); any prose-gate failure has this as its first suspect.
- `decode_rule = warm_margin <= 0 && max_swaps <= 32` keys decode off the burst size — a prefill caller with a
  burst ≤ 32 would flip it; `pf_swap_ms` and 949 tok/s must not move.
- 24 swaps a call cost 3.42 MB of in-line PCIe each: `swap_ms`/token past ~1 ms with `jobs` high = thrash.

## Next step
`jobs`/`uniq` must fall from 63/47 and `bell_wait` from 9.80 ms/token while `swap_ms` stays under ~1 ms/token. If
`jobs` falls and `bell_wait` does not, the leftover is per-layer CPU latency (one expert ≈ 0.25 ms) against a
0.10 ms shadow, and the next lever is the CPU dot kernels (mod quant, ~2.7× slower per byte than bell.cuh).
