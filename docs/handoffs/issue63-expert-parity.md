# issue #63 — CPU and GPU expert paths bit-identical (agent63, agent63b; 3 Dec 2026; head 93d943f)

## Decisions
1. **The card follows the host's order**, not the reference's: Q8_K gate/up activation, fixed `det_exp`/`det_tanh` SiTU,
   Q8_0 down activation, a per-256 (gate/up) or per-32 (down) fma chain over 8 residue lanes, `((c0+c4)+(c1+c5))+((c2+c6)+(c3+c7))`,
   and the pick sum `bell_sum_fixed_kernel` in router order. Reason: the host is the critical path; moving it to the card's order
   is a rewrite of every host kernel with a slowdown.
2. **No expert is skipped by default (owner, 3 Dec; 93d943f)**: `--tail-skip` defaults to 0, so every pick is computed and
   parity holds. `--tail-skip N` stays as an opt-in that warns at load and is documented as not recommended (picks of rank
   >= N are then computed only when resident). Studio (`ui/`), the repo's scripts and README follow. Cost on the 2K fixture,
   512 tokens: decode 29.3 tok/s @ 54.0% (CPU Bell wall 16.6 ms/token, bell_wait 12.7) against 47.5 @ 70.1% with skip 5.
3. **Acceptance moved from master's**: every decode pick is now in the host's arithmetic, so the greedy text differs. 2K
   fixture, 512 tokens, tail-skip 5: 413/589 (70.1%) against master's 88.1%. The round's 64-token gate is still OK (45/93).
4. **Host results move slightly on purpose**: `quantize_row_q8_0` rounds the f16 scale to nearest even; host SiTU is the fixed
   sequence (step d: up to 4.3e-7 relative from the old libm form).

## Measured vs inferred (all measured on the PC, 3 Dec)
- Self-test 3c, tolerance 0, steps (a)-(f) PASS, incl. one visit four ways (0, 11, 13, 24 of 24 picks on the host).
- **Residency test (the issue's criterion)**: 512 greedy tokens, `--tail-skip 8`, LEAN=0 — 898 slots, 814 slots
  (`--vram-reserve-mib 400`) and `STRATA8GB_BELL_ALL=1`: byte-identical text (sha256 038d1823…), dflash2=362/670 all three;
  repeated on 290895d at 898 and 814. `swaps=` differs (1492/1448): it counts the residency policy's own moves.
- Prefill: all 48 visits' input, SiTU, down rows (router order) and delta hashes identical at 898 vs 814 slots, with 36 of 48
  visits having a different resident set (diagnostic in 2 commits before 290895d).
- Round on 290895d: Tier 0 green, prose PASS, 2K prefill 2,180 ms, decode 47.5 tok/s @ 70.1%, moe_gpu 4.78 ms/token
  (7.14 before the load fixes), bell_wait 5.88, CPU Bell wall 7.94.
- Speed vs master, no drafter (256 tokens; the texts differ after ~100 chars): card expert time 5.90 -> 6.85 ms/token at tail_skip 0.
  With the drafter both cost 24.4-24.6 ms per verify row; the tok/s gap is master's text looping (issue 65, 3 Dec 16:57Z).

## Untested risks
- **Found, not fixed (staging, out of scope): STRATA8GB_VRAM_LEAN=1/2 corrupts prefill.** With >4 windows a visit, stage_dma
  queues window k+4's DMA behind `pf_ev_cmp[bank]` before window k's compute has recorded it, so the bank is overwritten
  first: layer 0 experts 8..95 correlate 0.02 with LEAN=0. LEAN=0 has at most 4 windows a visit and is safe. Needs its own issue.
- Self-test 3c now covers all 24 layers (steps a-e per layer, f on layer 0; PASS 4 Dec on 8f31a79). Prefill SiTU (tensor cores) still differs from
  decode SiTU: a prefill-vs-decode difference, not a residency one.

## Next step
The host is now the bottleneck: at the no-skip default it computes ~120 misses a token (CPU Bell wall 16.6 ms/token, GPU
waits 12.7). Next experiment on this PC: more resident slots (#58, #59, #62 are now comparable across slot counts) and the
host kernels' throughput; then the card kernels' ~1.1 ms/token (`moe_iq3s_rows4`, `moe_dn_rows4`; the integer sums are
order-free, so the lane split can change without moving a rounding). The PC's `D:\strata8gb-tools\test_round.ps1` still
passes `--tail-skip 5`; the manager should drop it so the round measures the default. A saved Studio config may also hold 5.

## One-pick kernel: one row a warp was tried and dropped (4 Dec)
moe_ids_expert_kernel with one weight row per warp (branch wt/issue63-ids-kernel, 83bbb67) passed the self-test but was slower:
moe_gpu 8.18/8.39 vs 6.74/6.72 ms/token (no drafter, 256 tokens, LEAN 0). Decode wall was equal (60-62 ms/token):
without the drafter the host Bell (17.4 ms/token, bell_wait 14.7) is the critical path, so the card kernel is not what limits tok/s.
