# Roadmap (machine-readable; the manager updates after every merge)

<!-- State lives in three places, this file is the durable truth:
     Layer B (this file) = what is done / blocked / ready
     Layer A (GitHub)    = execution: labels status/*, Milestones Phase-*
     Rule: the manager flips labels AND checkboxes in the SAME action.
     Dependency: `Blocked by: #N` in issue bodies; workers only get `status/ready`. -->

## M1 — Stable harness (DONE)
- [x] Engine baseline committed, self-tests green (master a9b2f38)
- [x] Strata Studio deployed (Tailscale, engine manager, watchdog)
- [x] Agent contract in AGENTS.md (worktrees, rebase, cleanup, handoffs, attribution)
- [x] Zero-context-loss shell: docs/FINAL_STATUS.md, tools/neon-patch/, reference/polystrata submodule

## M2 — Phase-2-Engine (IN WORK; target: strictly beat C++ on every axis)
Milestone: `Phase-2-Engine`
- [x] #2 DFlash2 draft ladder + taps alignment → PR #5 merged; 2K decode 22.2→28.2 tok/s
- [x] #5 → closed via PR #5 (same work)
- [ ] #1 Grouped prefill MoE ≥300 tok/s → PR #4 merged at 174 tok/s (not yet 300) — **remaining: see #6/#7 follow-ups**
- [ ] #6 Parallel route+pack → PR #8 open, built, self-tests green — **awaiting board test round**
- [ ] #3 (superseded: overlap iteration merged in PR #4; residual idea = pinned staging cache) → **re-scoped into #8**
- [ ] #7 Hit-rate via warming → PR #9 open, built, self-tests green — **awaiting manager test round** (Blocked by: none; prediction ~6.9s, not <4s on its own)
- [ ] NEW: pinned host staging cache (256–512 experts, zero VRAM) — follow-up from #7 handoff. `Blocked by: #7 merge` → flips `status/blocked`→`status/ready` on merge.
- [ ] NEW: barrier-drain instrumentation (event-pair around route_rows_only + pack launch) — follow-up from #6 handoff. `Blocked by: #6 merge`.
- [ ] 128K/500K/1M paced ladder runs — `Blocked by: prefill ≥300` (currently paced-run feasible; full single-burst not, thermal).

## M3 — Phase-3-BasinKV (BLOCKED until M2 nears completion)
Milestone: `Phase-3-BasinKV`
- [ ] BasinKV host/NVMe KV offload end-to-end at 1M ctx (kernels exist; integration verified at 32K; CLI flag `--use-basin` live)
- [ ] `--kv q4_0` Ampere attention cache → **DONE as feature** (self-test passes) — needs perf A/B at long ctx
- [ ] 1M-context decode + prefill measurement

## M4 — Phase-4-Integration (BLOCKED)
Milestone: `Phase-4-Integration`
- [ ] Strict-faster-than-C++ proof card (all axes, burst + long-context, same hardware)
- [ ] Studio: bench-ladder integration (run ladder from UI, charts)
- [ ] BasinKV toggles in Studio Config

## Label semantics (enforced on every issue)
`status/ready` = worker may take it now · `status/in-worktree` = assigned, branch exists ·
`status/blocked` = waiting on dependency (body says `Blocked by: #N`) · `status/done` = merged, measured, closed

## Reference pins (for every worker brief)
- `reference/polystrata` = upstream main (architecture contract)
- `reference/polystrata-v3speed` = perf/v3-speed (**the code our C++ numbers came from**) — cite this when a target says "beat C++ X"

## Reference pins (for every worker brief)
- `reference/polystrata` = upstream main (architecture contract)
- `reference/polystrata-v3speed` = perf/v3-speed (**the code our C++ numbers came from**) — cite this when a target says "beat C++ X"
