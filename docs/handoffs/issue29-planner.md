# Issue #29 — traffic-aware MoE slot split (handoff, worker: planner-worker)

## Decisions
- Rank slots by bytes saved per MiB of VRAM = `visits[layer] * layer_expert_bytes / slot_cost`, compared exactly (u128 cross-multiply, no float) — prefill streams every non-resident expert of a visit exactly once (`stage_visit` builds its windows from the resident mask, src/main.rs:14271-14296; `stage_dma` copies all of them, src/main.rs:14381-14425), so visits is the only per-layer weight that pays.
- `n_big` is now the plan's big-class total and `n_small` its tight total; the three seed loops are plan-driven (src/main.rs:10258-10264, 10354-10394). Pool machinery untouched: same `slot_stride` classes, `slot_cap`, `d_gu_slots`/`d_dn_slots` tables, `resident[]` bookkeeping.
- Floor = `spec.n_used` = 8 residents/layer (src/main.rs:9798, 10221): one token picks 8 experts per visit, so every layer keeps `has_gpu_exps` true (src/main.rs:14725) and no visit can miss more than 8. The old 22/layer share is what starves the 3x-visited layers. `floor_per_layer` is the single knob: 22 reproduces the pre-#29 split exactly, 0 squeezes a further ~5%.
- New load-time line `MoE split (issue #29): ... est staging X GiB, N expert copies` (src/main.rs:10424); the old 959-slot planner line is unchanged (src/main.rs:10319) so existing greps still parse.

## Measured vs inferred
- Visits/token from `visits()` (src/main.rs:9820-9834) with loop 6..18 x3 (src/main.rs:9802-9804): **L0..L5 = 1, L6..L17 = 3, L18..L23 = 1**, 48 visits over 24 layers. The brief's "48 visits for 24 layers, two per layer" is only the mean (48/24); no layer is visited twice. Claim (a)'s counts are confirmed by the code; which layers are Q5_0 vs IQ4_NL is load-time from the GGUF (src/main.rs:12359-12360), and the ranking reads those byte counts directly, so nothing is baked in.
- Estimates (arithmetic only; this worker runs no hardware). Budget = free 3,591 - reserve 96 = 3,495 MiB, big slot 3.92 MiB, tight 3.60 MiB (the manager's print). Old: 132 big + 827 tight = 959 slots (22/22/57.9 per layer) -> 36x70 + 6x106 + 6x106 = 3,795 copies = 13,882 MiB = 15.6 GB at a flat 3.92 (matches the manager's 15.9 GB).
- New (floor 8): 48 big + 918 tight = **966 slots** (big 8/layer, outer 8/layer, core 73 or 72/layer) -> 36x55.5 + 6x120 + 6x120 = **3,438 copies = 12,607 MiB = 13.2 GB** per 2048-token prefill chunk (-9.1% bytes, -9.4% copies). Tier 1 runs one chunk per 2K prompt, so that is the per-prompt figure too.
- Self-check: the same allocator with floor 22 yields 132 big + 827 tight and core 58/57, i.e. it reproduces the manager's planner line exactly, so the arithmetic is anchored to a measured print.
- `STG_BYTES` is declared (src/main.rs:12304) and printed (src/main.rs:12919) but never incremented: "staged 0.00 GB" in `--profile` is dead, so every staging byte figure here and in the brief is arithmetic, not measurement.

## Untested risks
- Decode: modelled misses/token 237 -> 215 (-9%), but the six 1x layers drop from 22 to 8 residents; if the bell thread or `moe_ids_mmvq` does worse than the model, decode falls under 22 tok/s. `bench/run_chat_ab.ps1` at temp 0.7 shows it.
- Seeding is now layer-by-layer instead of expert-round-robin; the resident sets are identical (experts 0..k per layer) for the same counts, so a text change means a seeding bug — the Tier 1 prose gate is what catches it.
- A floor below 3 makes Sum(plan over big layers) < 16 and the `while n_big >= 16` pool builder then allocates no big pool, leaving all six big layers without a resident expert; src/main.rs:10396 prints a warning when that happens.
- The `n_extra` WDDM-reclaim pass can add slots past the plan; they are seeded by rank (core to 128, then outer), so that path can only add residents, never steal them.
- No toolchain on the worker box and no hardware: this branch is not compiled or run.

## Next step
Tier 1 on this branch. If prefill is still under 488 tok/s, set `floor_per_layer` to 4 (core 77/76, outer/big 4 -> 12.84 GB, -11.7%) or 0 (12.47 GB, -14.3%) and re-run decode: the model says decode improves at every step down, but that is the one number no worker can measure.
