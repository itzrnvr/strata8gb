<!-- claude-projects-attribution: {"github_login":"itzrnvr"} -->
_Requested by **stupid** · [project thread](https://claude.ai/code/project/chan_01GAcbR32DjBPpPDvL9cPUAW?thread=cmsg_01GAcbR32DjBPpPDvL9cPUAW2ZB1qi3egDw9Y8oCk3VSMR)_

Closes #63 once the `--tail-skip` question below is settled.

## What changes
Every decode pick is now computed in one fixed IEEE order on the card and on the host, so the model's output no longer depends on which experts are resident in VRAM. The card follows the host's order: a Q8_K gate/up activation, SiTU through a fixed `det_exp`/`det_tanh`, a Q8_0 down activation, the dot products in the host's lane order, and the pick sum in router order (`bell_sum_fixed_kernel`). The prefill path is unchanged.

The old kernels stay in place for any layer that does not take this path (`layer_takes_parity_path`). A tolerance-0 self-test (test 3c in `--self-test-cuda`) checks every step against the host functions.

Handoff: `docs/handoffs/issue63-expert-parity.md`.

## Measured on the PC (3 Dec 2026)
- Self-test 3c, steps (a) to (f), bit for bit. Step (f) runs one decode visit with 0, 11, 13 and 24 of 24 picks on the host.
- **Residency test:** 512 greedy tokens at `--tail-skip 8` and LEAN=0, run three ways: 898 slots, 814 slots (`--vram-reserve-mib 400`), and `STRATA8GB_BELL_ALL=1`. The text was byte-identical and dflash2 was 362/670 in all three. The 898 and 814 runs were repeated on 290895d with the same result.
- Prefill: all 48 layer visits hash identical at 898 and 814 slots, although 36 of them had a different resident set.
- Test round on 290895d: Tier 0 green, prose gate PASS, acceptance gate OK (45/93), 2K prefill 2,180 ms, decode 47.5 tok/s at 70.1%.
- Speed against master on the same text (no drafter, 256 tokens): the card's expert time is 7.12 ms/token against 6.00, and host time is equal.

## Not decided: the `--tail-skip` default
**The default stays at 5, and at 5 parity does not hold.** A pick ranked at or below `skip_from` is computed only when its expert is resident, so those picks still depend on residency. Parity holds at `--tail-skip 8` (or 0). Without a drafter, that change raises the CPU expert time from 7.5 to 15.6 ms/token. The owner has not decided yet.

## Other notes for review
- Decode tok/s is below the 56 gate. The greedy text changed, so draft acceptance fell from 88.1% to 70.1%, and the two figures are not directly comparable.
- Host results also move slightly on purpose: the Q8_0 f16 scale now rounds to nearest even, and host SiTU uses the fixed sequence (at most 4.3e-7 relative).
- **Found, not fixed (staging is out of scope):** `STRATA8GB_VRAM_LEAN=1/2` corrupts prefill on master. When a visit has more than 4 windows, window k+4's DMA overwrites a bank before window k's compute runs. LEAN=0 is safe. This needs its own issue.
