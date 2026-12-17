# Agent Operating Contract (this repo)

**Mandatory for every agent (manager, worker, external, subagent).** These rules are enforced by the
build and the test harness. A change that bypasses them is rejected. If a brief and this file conflict,
the brief wins for that task's scope; this file wins for process.

## Non-negotiable engineering rules

1. **Dead code is a compile error.** `src/main.rs` has `#![deny(dead_code)]`. Never add `#[allow(dead_code)]`
   and never remove the deny. Test-only code lives under `#[cfg(test)]`; non-x86 paths under
   `#[cfg(not(target_arch = "x86_64"))]`; truly unused code is deleted. Both builds must be clean:
   `cargo check --target x86_64-pc-windows-msvc --release --bin strata8gb` and `--tests`.
   `python3 scripts/check_agent_rules.py` checks this plus the rules below; run it before every commit.

2. **Every path and every switch is visible at runtime. The engine must scream.**
   - Startup prints `[qwen4] PATH AUDIT: decode = ... [why]` (the path that will actually run) and one
     `[qwen4] SWITCH AUDIT: NAME=value -> ACTIVE|INERT|OFF|...` line for every set `QWEN4_*` variable.
   - A switch that is set but cannot run on the active path must say `INERT` and why. If there are two
     code paths (for example `r_moe` vs `r_moe_tab`), both the active one and the trapped switches are named.
   - Every server request logs `FEATURE COUNTERS:` (also in `timings.feature_counters`) and every feature
     adds a counter that increments only where its code actually executes. A counter at 0 means it did not run.
   - **Never call a switch or feature enabled, working, or measured from config or code alone.** Quote the
     `PATH AUDIT`/`SWITCH AUDIT` line and a non-zero `FEATURE COUNTERS` value after a request. If an A/B arm
     is identical to its control, treat it as a dead path until proven otherwise — do not call it noise.
   - New switches/paths extend the audit and the counters in the same change. The harness refuses to send
     requests when a requested switch is `INERT` and fails the arm if its counter stays 0.

3. **Measure honestly.** Record exact model/build hashes, command line, switches, seeds, sampling, context,
   prompt, output length, failures and timings. Current Qwen4 checks use the owner's live sampling
   (temperature 1.0, top_p 0.95, top_k 20) unless the brief says otherwise; never compare across settings.
   No uncommitted files in a measured build. One change at a time; a measured speed gain ships on by default
   (exactly `0` turns it off; Studio registry gets `defaultOn: true`).

4. **Hardware limits are fixed.** No CUDA graphs. No changes to CPU/GPU power, clocks, power plans, fans,
   OmenMon/OmenDash, or the microphone watchdog. No PC shutdown/reboot for a fix. Use only the named model
   file. Precision rule: attention projections, routers, embeddings and output heads stay FP16/BF16
   (only weights outside that list may be quantized lower). No sparkle icon anywhere in UI/mockups/assets
   (not lucide `Sparkles`/`Sparkle`, not ✨, not four-point stars); show the model name as plain text.

   **The bell (Qwen4 hybrid decode; read before touching streams, copies or the bell thread).** Each layer the card
   finds which routed experts are not in VRAM, writes them to pinned memory and "rings" (a counter). The bell thread
   (`q4bell`, `bell_thread`/`BellShared::answer`) computes them on the CPU and writes `ack`; meanwhile the card runs
   the experts it has, then the combine (`q4_moe_post_norm_hb`) **spins on the card until the ack**, bounded at 1 s
   (then `late`, and the engine fails "the host did not answer"). The engine thread queues layers ahead of the card.
   Rules, all measured on the owner's PC (WDDM driver; issue #145, `scripts/bellprobe.py`):
   - Every copy of the context goes through **one in-order queue**: a copy queued behind a spinning kernel (in stream
     order, or behind `cuStreamWaitEvent`) holds up every later copy of every stream, both directions. On the bell
     decode path queue no copy after a combine (no `htod/dtoh/dtod_async`, no copy behind an event wait): use a kernel
     on mapped pinned memory, or wait on the host for the event first (promotion does: `free_ev`).
   - A kernel on another stream **never runs while a kernel spins**. Nothing the ack depends on may be a kernel on another stream.
   - The ack is the critical path: work added before it slows every layer; do it after the ack or on another thread.
   - Any change near this: run `QWEN4_BELL_COPY_CHECK=1` (FEATURE COUNTERS `stalls` must be 0).

5. **Never declare a target impossible, unreachable, or blocked.** A diagnosis must end with the measured
   number, the gap, what could close it, and the next experiment that runs on the current PC.

6. **Hardware is shared and single-instance.** Every GPU test or build runs in the foreground inside
   `moon-slot run inference --seconds 300 -- ssh winpc '<command>'` (600 for a build); never detach a queued
   run, never start a tool timeout shorter than the slot, never touch queue files or other clients.
   Test windows: one at a time, **3 minutes max** (start+stop included), start below 80 C CPU, stop at 88 C
   CPU / 83 C GPU, engine back inside the window. Live Studio engine is stopped/started only through the proxy
   (`POST http://127.0.0.1:8080/api/engine/{stop,reload,start}`). The GPU lock is taken by the harness.

7. **Everything lives on GitHub.** Push every branch; no local-only copies. Never commit to `master`
   directly except the manager's squash merges. Never commit into the read-only submodules.

## Workflow (short)

- **Manager** owns issues, worktrees, GPU rounds, PRs, merges, ROADMAP.md and the live PC. **Worker** edits only
  its issue's Allowed Regions in its own worktree/branch, commits as `<slug>-worker`, pushes, commits a short
  `docs/handoffs/issue<N>-<slug>.md` (Decisions / Measured vs inferred / Untested risks / Next step), and stops.
  Workers never run hardware, merge, or open/close issues.
- One issue = one worktree = one branch = one PR; disjoint Allowed Regions; claim work atomically before
  writing (`D:\strata8gb-tools\claim.ps1`), emit bus events on state changes, and comment state on the issue.
  Branch naming `wt/issue<N>-<slug>`; run `sh scripts/init-worktree.sh` after creating a worktree; rebase
  before opening a PR; manager removes worktree/branch after squash merge.
- Build/test gate on the PC: `strata8gb-q4/q_check_gem.ps1` or `q_df2s_check.ps1` (inside the queue) runs
  `scripts/check_agent_rules.py`, unit tests and the release build. `q_win_df2.ps1` is the measurement window:
  it enforces the startup audit/counter rules, fixed VRAM/RAM, sampling, temperature gates and traces.
  Test ladder: Tier 0 build + self-tests; Tier 1 short prefill + prose gate; Tier 2 16K only on a real gain;
  Tier 3 long context only when the change targets it. Never explore with long runs.
- **Reference** submodules (`reference/polystrata`, `reference/polystrata-v3speed`) are read-only; cite
  `path:line`. Port behavior from the reference; do not invent.
- **Identity:** manager `manager <agents@local>`, worker `<slug>-worker <agents@local>`; comment prefixes
  `[manager]`, `[worker:<slug>]`, `[owner]`, `[external:<name>]`. The owner's personal name is never a commit author.
- **PowerShell:** helper names must not collide with built-in aliases (`cli`, `rd`, ...); use long prefixed
  names. No trailing comment between a statement header and its body. Env vars via `set "A=1"` before ssh/cmd
  calls and prove the switch fired from the log.
- **Live settings:** change only through `POST /api/config` (the proxy keeps them in memory and writes
  `studio-qwen4.json` itself). Back up the file first. Studio registry (`ui/src/lib/qwen4Env.ts`) mirrors every
  switch; add `defaultOn: true` for default-on features.
- **After every round:** comment status on issue #81 (or parent issue) with measured numbers, update
  `ROADMAP.md`, emit bus event (`Emit-Event`), clean worktrees. If an issue is closed, its sub-issue gets its
  own comment and the ROADMAP reflects it.

## Where things are

- PC: `D:\strata8gb\{main,<worktree>,ui,tools}`; live engine `D:\strata8gb\main\target\release\strata8gb.exe`,
  pages `D:\strata8gb\ui\dist`, proxy `D:\strata8gb\ui\server\proxy.py`; model, harness scripts and fixtures under
  `C:\Users\babys\qwen4-issue81\`; control-desk scripts under `~/Documents/research/poly-inkling/strata8gb-q4/`.
- Repo `ROADMAP.md` is the measurement record; the control-desk `AGENTS.md` holds the owner/hardware facts.
