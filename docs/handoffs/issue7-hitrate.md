# Issue #7 — hit-rate via warming (handoff)

## Decisions
- Front-load warming: budget per chunk = `3S/8, S/3, S/4, clamp(S/8,96,160)` — early chunks pay back over all remaining chunks; late ones barely pay back.
- New `warm_margin: i64` on the cache instead of loosening the gate for everyone — decode keeps today's `cold_u+1/+2` hysteresis byte-identical (`0` = old rule).
- Gate override: `warm_margin > 0` accepts when a candidate beats the coldest resident by `margin` (margin grows with chunks_done/chunks_remaining), else keeps the count-lead rule.
- Rejected `decay_uses` mid-prefill (hypothesis died on mechanism: `>>= 1` on both sides; decode leaves counts 0–2, so prefill never starts "seasoned").

## Measured vs inferred
- Measured (from base code): staging is per (chunk,layer,expert) with 2×8-expert banks overwritten immediately → same expert re-copied per chunk and per loop visit; miss bucket ≈ 52 GB / 13.5k events at ~0.58 ms.
- Inferred: hit 45%→~52% → miss hours ≈6.9 s at 2K/256-row. **Not < 4.0 s** — warming fixes *which* slots, it cannot add slots.

## Untested risks
- Promotion still must pass `best_u >= cold_u + margin` at count≈equality early in prefill (counts 0–1) — if the histogram starts too flat, early bursts may under-deliver: visible as unchanged miss_copy on the first profile.
- Fibonacci text must not change (promotions cannot change math) — the falsifier for a whole class of bugs, run it every round.

## Next step
The remaining ~3.3 s is `miss_copy` re-copying the same bytes because banks are only 8 experts. Host-side pinned staging cache (256–512 experts, 1–2 GB of the 31 GB, zero extra VRAM) → ~6.9 s → ~3.3 s. Together with this patch that clears the < 4.0 s target. File as a new issue once this one measures.
