# Issue #47 — the residency lead rule (worker: bellworker)

## Decisions
- **No accounting bug: one array, one add, one decay.** `recent[i] += picks since the last call` (main.rs:13527) and
  `recent[i] *= exp2(-rows/128)` on every (layer, expert) (:13546-13548), residents and candidates alike — same units,
  same rate. What binds is the ratio, not the accounting.
- **What the rule compares against is the COLDEST resident, not the mean**: `cold_big`/`cold_small` sorted ascending
  (:13583-13584), `pick` takes `.get(ib)`/`.get(is)` (:13590-13593), so the bar is `LEAD x res_min + ADD` (:13611),
  not `2 x 31.7`. The new `res_min` field prints the real number.
- **Why candidates stop qualifying is arithmetic, not a defect.** The recursion's steady state is `R = p/(1-keep)`,
  proportional to the pick rate on both sides. With ~890 residents taking ~80 % of the 240 eligible picks a token and
  ~2,000 non-residents ~20 %, a mean candidate's rate is ~1/13 of a resident's, so `2x coldest + 2` stops qualifying
  once the residents are the top-890: the reference's own rule, self-terminating at convergence.
- **Tunable, no rebuild**: `STRATA8GB_SWAP_LEAD` / `STRATA8GB_SWAP_ADD` (defaults 2.0 / 2.0), read once, printed on
  the load line. `LEAD=1.0 ADD=0` reads "any candidate the coldest resident is not beating"; the defaults stay the
  reference's 2x+2.
- **SWAPT gains the three fields that make the binding visible**: `cand_max` (best candidate), `res_min` (coldest
  resident), `blocked` (above the floor but short of the lead) — a value where `cand_max < LEAD*res_min + ADD` trades
  nothing, and the line says so.
- **In-flight trades bounded at 16 slots.** A traded slot has no owner until its batch installs at the NEXT call — a
  round after a copy that takes milliseconds. The measured run carried 3-17 unowned (881-895 of 898 residents), worth
  ~1.6 points; the bound caps that at 1.8 % of the arena.

## Measured vs inferred
- **Measured (manager, S3=1, 2K/512)**: cands 500-650 a call, plan 64 -> 3-10 after ~20 rounds, traded=plan,
  installed tracking, residents 881-895, recent_sum 28,400 mean 31.7, hit **80.78 %**, 51.9 misses, 8.14 ms, 54.63
  tok/s — against master's 82.43 / 47.0 / 7.30 / 56.74.
- **Inferred (no hardware here)**: with the bound and a lower lead the cadence finally buys trades — `LEAD=1.0` is
  where `cand_max`/`res_min` say trades exist at all. Whether any value clears 84 % is what the sweep decides, so the
  sweep table is the deliverable, not a claimed win.

## Untested risks
- Tier 0 is the first build; the load line and every SWAPT line print `lead=`, so a sweep cannot silently run default.
- A very low lead trades warm residents for marginal candidates: the hit rate, not the trade count, is the judge, and
  `traded` pinned at the 16 bound shows a lead that is too low. The bound also slows the first ~15 rounds. Prefill's rule is untouched there, so 2,250 ms is not at risk.

## Next step
Sweep `STRATA8GB_S3=1` with `SWAP_LEAD=2.0, 1.5, 1.2, 1.0` (ADD 2.0), reading `cand_max`, `res_min`, `blocked`,
`traded` per run. If 1.0 does not beat 82.43, this arena (898 slots, 3,072 experts) is at its rule's equilibrium and
the lever is slots or the pick distribution, not the lead.
