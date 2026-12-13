**Status: the residency test passes.** Branch `wt/issue63-expert-parity` at 9524b8b; a draft PR follows. The `--tail-skip` default is left at 5 and is still undecided.

### What is complete
Every decode pick is now computed in one fixed IEEE order on both sides, the host's order: the Q8_K activation, SiTU through a fixed exp and tanh, the Q8_0 down activation, the dot products, and the pick sum in router order (`bell_sum_fixed_kernel`).

### Parity, measured on the PC (3 Dec)
| check | result |
|---|---|
| self-test 3c, tolerance 0: (a) Q8_K, (b)/(c) IQ3_S gate/up one pick a row and grouped 1..8, (d) SiTU + Q8_0, (e) Q5_0 and IQ4_NL down, (f) one visit with 0/11/13/24 of 24 picks on the host | all bit for bit |
| 512 greedy tokens, `--tail-skip 8`: 898 slots, 814 slots, every pick on the host (`STRATA8GB_BELL_ALL=1`) | byte-identical text, dflash2 = 362/670 in all three; repeated on the final commit |
| prefill, 48 layer visits at 898 vs 814 slots (36 visits with a different resident set) | input, SiTU, down rows and delta hashes identical |

The first run also turned up one bug in the branch: the host down pass sized its output by token rows instead of jobs. It is fixed.

### Speed (test round on 290895d)
Tier 0 green, prose gate PASS, acceptance gate OK (45/93). 2K prefill 2,180 ms. Decode 47.5 tok/s at 70.1% acceptance, against master's 56.7 at 88.1%. The text is different now, so acceptance is not comparable. With the same text and no drafter, the card's expert time is 7.12 ms/token against master's 6.00, and host time is equal. I cut the new kernels from 8.54 to 7.12 by replacing byte loads with wider ones, which moves no rounding.

### For the owner
1. **`--tail-skip 5` (the default) cannot give parity.** A pick ranked below `skip_from` is computed only when its expert is resident. Parity holds at `--tail-skip 8`. Without a drafter, that change doubles the CPU expert time (7.5 to 15.6 ms/token). Should the default change?
2. The card now follows the host's arithmetic, not the reference's. The host is the critical path, so moving the host to the card's order would mean rewriting every host kernel and slowing it down.
3. Host results also move slightly on purpose: the Q8_0 f16 scale now rounds to nearest even, and host SiTU uses the fixed sequence (up to 4.3e-7 relative from the old libm form).

### Found, outside this issue: `STRATA8GB_VRAM_LEAN=1/2` corrupts prefill
When a visit has more than 4 staging windows, `stage_dma` queues the DMA for window k+4 behind `pf_ev_cmp[bank]` before window k's compute has recorded that event. The bank is therefore overwritten before window k is computed. In layer 0, experts 8 to 95 correlate 0.02 with the LEAN=0 run. LEAN=0 has at most 4 windows a visit and is safe. This needs its own issue; staging was out of scope here.

### Risks
The self-test covers layer 0 only, but every layer took the new path in the engine runs above. Prefill SiTU (tensor cores) still differs from decode SiTU. That is a difference between prefill and decode, not a residency one.
