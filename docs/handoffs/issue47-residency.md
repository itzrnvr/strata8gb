# Issue #47 — decode expert residency (worker: bellworker)

## Decisions
- **S1 counters** (`86ab5d7`): `route_rows_ring_kernel` counts the window's CPU-eligible picks (rank < skip_from)
  and how many the slot table did not answer, in two spare words of `d_seq` (8 → 16 B); the profile prints
  `VRAM hit rate : X % (H of N picks a tok from VRAM, M misses)`, read then zeroed.
- **S2 decay** (`bd6ba79`): rows = `added / (skip_from × visits().len())` = /240, not /192, so the half-life is the
  reference's 128 rows instead of 64 (runtime.hpp:43-47, engine.cpp:3194-3195); and the ring's use counter skips
  ranks ≥ skip_from, as `count_picks` does (engine.cpp:5388-5397) — ranks 5..7 never become CPU jobs and only
  inflated usually-resident experts. Prefill keeps its rule and its own counter kernel.
- **S3 cadence, budget, async** (`bd6ba79`, `b7c0420`): `maybe_swap_hot` runs every decode step with 64, the
  1,600-swap cap gone (engine.cpp:7941, :2654-2658); a trade clears the outgoing expert from the table at once and
  copies into a slot no entry points at, on st_swap, installing the incoming expert next call once
  `cuStreamQuery` says the stream is empty (the reference's `Swap::kSent` arrival, engine.cpp:3152-3190) — no
  `cu.sync()`/`sync_swap()` in decode; histograms are read only when that stream is idle.
- **S3 budget — the non-obvious call**: the pinned-bank copy is on the calling thread, and 64 experts is 220 MB of
  PCIe (~19 ms in one round) — `swap_ms` would break. A call stages at most `STRATA8GB_SWAP_MIB` (24 MiB ≈ 7
  experts ≈ 2 ms) and the rest wait a round; decode only, prefill's warm bursts keep their budget (`b7c0420`).
- **S4 seeding** (`7b820be`): each layer's slots fill by value per slot byte, ties by expert id, as the reference
  ranks and fills (engine.cpp:2409-2417, :2533-2538); the value is the router's expert bias, the only per-expert
  hotness a cold load has. Per-layer totals stay the planner's (issue #29), so prefill staging is untouched.
- **S5 slot gap** (`94a97ed`): `STRATA8GB_SLOT_MIB=<MiB>` (default 0 = off) gives that much of the VRAM reserve to
  the pools — +190 slots ≈ +0.70 GiB, ~+6 points, paid by prefill, hence opt-in for the A/B.

## Measured vs inferred
- Measured (#44): 47.3 jobs, 38.6 unique, ~80 % of picks from VRAM, CPU wall 8.73 ms, bell_wait 6.22 ms, 51 tok/s
  (the reference: 90.6 %, 1,080 slots, follow() every step).
- Inferred (no hardware here): S2 ~80 → 83-85 %; S3 → 88-90 % and ~25-30 jobs (adaptation in ~2 rounds, not ~8);
  S4 ±0-2, cold start only; S5 ~94 % at +0.7 GiB. CPU wall scales with jobs: 8.73 × 25/47.3 ≈ 4.6 ms ≈ 58 tok/s.

## Untested risks
- The deferred install keeps a traded-in expert off the card one round; a lagging hit rate shows in `jobs` at once.
- A wrong `cu_stream_query` reading leaves slots unowned: fewer residents, never wrong output (`uniq` falls).
- S4 reseeds which experts hold the slots, so a cold run's text may move (residency, not arithmetic); if prefill
  passes 2,202 ms it is that order, not the trade count. `swap_ms` over 1 ms/token → `STRATA8GB_SWAP_MIB` 12.

## Next step
Read `VRAM hit rate` and `jobs` first. If the rate is under 88 % while `swap_ms` is small, the rule binds, not the
budget: widen the candidate floor from `recent >= 2` to "picked this round" and let the 2× lead alone decide — the
one parameter of follow() this port still tightens.
