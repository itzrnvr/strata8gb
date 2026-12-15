# Agent Operating Contract (this repo)

Manager = the orchestrating agent (owns merges, hardware, PRs). Worker = any agent
(subagent or external) assigned an issue.

## READ THIS FIRST: which section applies to you
- **If you are a WORKER (you were handed an issue + a worktree path):** you do exactly four things -
  edit your Allowed Regions in YOUR worktree, commit as `<slug>-worker`, push YOUR branch, commit your
  handoff file. Then STOP and report. You do not build, benchmark, test, merge, open/close issues or PRs,
  or read further into the orchestration loop - it is the manager's state machine, not yours. Your complete
  rule set is "The four guardrails" + "Standing worker rules" below. If your brief and this file conflict,
  your brief wins for your task's scope; this file wins for process.
- **If you are the MANAGER:** run the Orchestration Loop below as your state machine; you own everything
  the workers are forbidden (hardware, merges, PRs, issue states, ROADMAP.md).

## Windows PC Workspace & Folder Layout (Updated 12 Dec 2026)
All `strata8gb` folders on the Windows PC live under **one parent folder `D:\strata8gb\`**:
```text
D:\strata8gb\
├── main\       # Main checkout on master — open THIS folder as your workspace
├── <worktree>\ # Any active feature/experiment worktrees (e.g. ab-dec12)
├── ui\         # Live Studio deploy (dist\ + server\proxy.py) — NOT a git repo
└── tools\      # Helper scripts (bus.ps1, guard.ps1, events.jsonl)
```
Rules when working in `D:\strata8gb\main`:
- **Never edit `master` directly for multi-step work or concurrent agents:** create a worktree **inside `D:\strata8gb\`** (e.g. `git -C D:\strata8gb\main worktree add D:\strata8gb\<name> -b wt/<name>`), and delete merged worktrees with `git -C D:\strata8gb\main worktree remove D:\strata8gb\<name>`.
- **Never edit `D:\strata8gb\ui` directly:** it is a deploy copy of `ui\dist` and `ui\server\proxy.py` from `main` (launched by `C:\Users\babys\qwen4-issue81\studio_qwen4.cmd`). Edit in git and redeploy.
- **Building while the server is running:** `D:\strata8gb\main\target\release\strata8gb.exe` may be in use by Studio. Rename the running `.exe` to `strata8gb.running.exe` before running `cargo build --release` (or use `strata8gb-q4/q_build_nodown.ps1`).
- **Restarting / reloading the engine:** use the Studio proxy (`POST http://127.0.0.1:8080/api/engine/reload` or `/stop` + `/start`), never kill `strata8gb.exe` directly while managed. If the proxy itself is down, launch `C:\Users\babys\qwen4-issue81\studio_qwen4.cmd` via WMI (`Win32_Process.Create`) so it persists after SSH exits.
- **GitHub DNS on PC:** if `winpc` cannot resolve `github.com`, push/pull from the Mac checkout and sync `D:\strata8gb\main` via `git bundle` + `scp`.

## Orchestration loop (THE workflow - locked; MANAGER ONLY)
State machine the manager runs; nothing else is a valid flow.
1. **Plan**: manager updates ROADMAP.md, then opens one GitHub issue per well-scoped task with:
   measurable acceptance criteria, `Allowed Regions` (source regions, never shared with another open issue),
   the reference citation (which submodule + file:line the answer lives in), and `status/ready` label.
2. **Dispatch**: for each `status/ready` issue up to the concurrency limit (~3), the manager creates a
   per-worker worktree+branch (`wt/issue<N>-<slug>`) and spawns ONE worker with a brief that contains
   the issue body + worktree path + "port from the reference, do not invent". Label flips to `status/in-worktree`
   AND the manager comments on the issue: who (worker slug, or `manager` when the manager does it itself),
   branch, base commit, Allowed Regions, handoff path. Marking happens at dispatch, not at delivery.
3. **Deliver**: worker edits ONLY its Allowed Regions, commits (author `...-worker`), pushes its branch,
   opens NOTHING (manager opens the PR), commits its REQUIRED handoff file, and reports commit hash + risks.
   **The manager opens the PR as a DRAFT at delivery** (not at dispatch: an empty draft is noise, and the branch
   plus the issue label already prevent duplicate work). The draft carries the diff, the handoff link and the
   worker's expected numbers; the manager's test-round numbers go in as comments. Ready + merge only when green.
   Stacked branches (one issue based on another's branch) go through ONE integration PR per wave, as in wave 5.
4. **Test**: batch test rounds - the manager accumulates finished worker branches, then runs ONE round:
   Tier 0 build+self-tests per branch, Tier 1 2K bench + text-parity, only promotions reach Tier 2/3.
   Workers NEVER run hardware; a test round is a shared resource consumed in batches, one build per branch.
5. **Decide**: measured better + self-tests green + parity intact -> manager merges (squash, delete branch),
   comments the measured numbers on the issue/PR, closes the issue, updates ROADMAP.md, cleans the worktree.
   Measured worse or broken -> manager comments the falsifier, either reverts (branch dies silently after
   the comment) or dispatches an ITERATION worker (same worktree, new brief referencing the handoff).
6. **Repeat** until the milestone's issues close; new follow-up issues get filed from the handoffs' "Next step"
   sections before the next dispatch wave.

Hard rules of the loop: one issue = one worktree = one branch = one PR; master only ever receives the
manager's squash merges; two open issues never claim the same Allowed Region; every merge cites numbers.

### Event bus: everyone emits, everyone reads (3 Dec 2026)
- State changes go to `D:\strata8gb\tools\events.jsonl` via `. D:\strata8gb\tools\bus.ps1; Emit-Event <kind> <who> <what>`.
  Kinds: `gpu-premium-acquire|granted|release`, `round-start|end|preempted|postponed`, `cpu-check`, `pr-open`,
  `pr-merge`, `issue-claim`. The important ones are also posted to the **coordination issue #65**, so any agent
  watching GitHub is notified immediately.
- Read the live state before acting and after any idle period:
  `ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb\tools\events.ps1 -N 25"`
  prints who holds the GPU plus the last events.
- **Premium GPU access (the owner's agent):** `gpu_premium.ps1 -Acquire -Owner <name>` kills any running
  engine/profiler/build, stops Studio, unloads VRAM and grants immediately. Every other round checks the hold
  before starting and between steps, prints `POSTPONED`/`PREEMPTED`, and does not restart Studio until
  `-Release`. Only the holder may release. Workers keep writing code (CPU-only) while the hold exists.
- The manager emits `pr-open`, `pr-merge` and `issue-claim`; workers emit `issue-claim` when they take an issue
  and `cpu-check` requests. A state change that is not on the bus did not happen.

### Escalation and communication with the owner's premium agent
- **agent-prem is EXPENSIVE (owner, 3 Dec 2026).** Escalate only work that is genuinely hard or complex and would
  otherwise take many iterations: deep correctness work, multi-path numerical parity, redesigns with an ordering
  or race hazard, anything where a cheap worker would bounce repeatedly. The point is to finish the hard part
  faster so the whole thing finishes faster.
- **Everything else stays with agent-main's workers**: bounded ports with a clear reference, single-kernel
  optimizations, test fixtures, instrumentation, sweeps and re-judgements. Do not escalate a task merely because
  it is open or blocked.
- If an escalated issue turns out to contain a low-complexity remainder, agent-prem hands that part back to
  agent-main on issue #65 rather than spending premium time on it. agent-main then dispatches a worker.
- Current escalation (reviewed against this rule): **#62** (per-expert ring redesign + a bank-overwrite correctness
  race, verification by hash not timing) and **#63** (multi-path numerical parity across CPU/GPU and prefill/decode).
  Both qualify. #47's lead sweep, #58/#59 re-judgement and the re-baseline are NOT escalated: they are measurement
  and judgement, which agent-main does itself.
- Heavy/complex issues carry the **`escalated`** label: the owner's premium agent picks them up; workers do not
  take an escalated issue. Each escalated issue has a self-contained `HANDOFF-EXTERNAL-<N>.md` on its branch.
- **GitHub is the communication channel.** The coordination issue **#65** is the bus: post requests, offers and
  status there as `[manager]`, `[owner]` or `[agent:<name>]` comments. The premium agent reads it.
- To ask for the GPU: post on #65 what you need to run and how long, and ask for a release window. Do not take the
  card while a premium hold exists; the round script postpones automatically. When the hold releases, run, then
  say so on #65.
- The premium agent may ask for CPU checks, decisions or measurements the same way; answer on the issue.

### Taking work: ATOMIC CLAIM first, then the issue (no duplicate jobs)
- **Claim before you write a line.** The claim file is the authority; labels and comments are a mirror.
  ```
  ssh winpc "powershell -NoProfile -ExecutionPolicy Bypass -File D:\strata8gb-tools\claim.ps1 -Issue <N> -Action Claim -Owner <agent-name> -Branch <wt/...>"
  ```
  Creation is atomic (`CreateNew`), so two agents reading "free" at the same moment cannot both win: the loser
  gets `REFUSED ... claimed by <owner>` or `lost the race`. Tested: agent-main claimed 47, agent-blue was refused.
- **Heartbeat**: `-Action Renew` at every round or every ~20 min. A claim older than `-TtlMin` (default 60) is
  stale and may be taken over; a live claim may not. `-Action Release` when you hand back or finish (holder only).
  `-Action Status` lists every claim with its age.
- **Escalated issues are first-come-first-served among premium agents** (agent-prem, agent-blue, ...). The claim,
  not the escalation label, decides who works on it. If refused, pick another escalated issue or ask on #65.
- Every claim/release emits a bus event and mirrors to the issue as a `[claim]` comment plus the label.
- Before ANY agent starts an issue: claim it, then `gh issue view <N>` and read its labels and latest comments.
  `status/in-worktree`, or a comment naming a branch or a worker, means TAKEN: do not start it and do not
  create a second worktree for it; report back instead. `status/ready` means free. `status/blocked` means
  parked; the comment says why and what would resume it.
- The manager marks an issue the moment it dispatches a worker OR takes the work itself: the label plus a
  `[manager]` comment naming branch, base commit, who is on it, and the handoff path. A delivered branch
  under test stays `status/in-worktree` until the merge.
- On merge: a `[manager]` comment with the measured numbers, close the issue, `status/done`, delete the
  branch and the worktree. On bounce: a `[manager]` comment with the falsifier; the issue stays open and
  `status/in-worktree` while an iteration worker is on it.
- An external agent pointed at this repo reads this file first. The issue labels and comments are the single
  source of truth for who is doing what; a branch that exists but is not named on its issue is a process bug.

## Parallel waves (how work runs FAST)
The loop is wave-parallel, not one-issue-at-a-time:
- The manager dispatches up to ~3 workers per wave, each on a pairwise-DISJOINT Allowed Region, so
  their branches never textually collide and all merge mechanically.
- All workers in a wave start from the SAME base commit named in their brief - usually master, or an
  explicitly named unmerged branch when the issue EXTENDS that branch's work (iteration on an open PR).
  The brief's base is authoritative; never guess or rebase onto a different base.
- Workers never wait on, review, or coordinate with each other - the manager is the only coordination
  point. Their only synchronization is the batched test round at wave end.
- ONE test round per wave: the manager builds and Tiers each finished branch serially (hardware is
  single-instance), worst branch first if timings matter. No branch gets a second round before every
  branch in the wave got its first.
- A wave's issues may be filed before the previous wave merges when their Allowed Regions are disjoint
  from every open issue's; the roadmap's `Blocked by:` links are the only serialization edges.


## Roles
- **Manager**: writes issues with explicit Allowed Regions, assigns one worker + one worktree per issue,
  opens PRs, runs ALL builds and benchmarks on the target hardware (one round per merge wave),
  merges or bounces, cleans up.
- **Worker**: owns its issue's Allowed Regions inside its own worktree/branch. Never runs the GPU.
  **May REQUEST a CPU-only run** (see below); the manager executes it and posts the result on the issue.

### CPU-only runs: workers request, manager executes (deadline rule, 3 Dec 2026)
- A worker that needs a compile check or a CPU test posts a comment on its issue:
  `[worker:<slug>] CPU-RUN REQUEST: branch <wt/...>, commit <hash>, command <cargo check | --self-test-cpu>`
  and continues working. It does not wait idle and it does not run anything itself.
- The manager runs it in the CPU checkout `D:\strata8gb-cpu` (a separate worktree with its own target dir, so a
  CPU build never disturbs a GPU round in `D:\strata8gb`), and posts the output back on the issue.
- CPU-only means: `cargo check`, `cargo build`. Note `--self-test-cpu` creates a CUDA context (main.rs:11021),
  so it is NOT CPU-only: it is a GPU-side run the manager schedules between GPU rounds.
- **Runs are quick and small.** `cargo check` before `cargo build`; a 64-token decode for iteration, 512 only for a
  merge decision; 16K only when Tier 1 shows a real gain; 32K and beyond only before a long-context merge.
  A round that exceeds its tier budget is killed and shrunk, not repeated.

## Worktree lifecycle
```
git fetch origin
git worktree add ../<name> -b wt/issue<N>-<slug> origin/<base>
cd ../<name> && sh scripts/init-worktree.sh      # guardrail 1: bootstrap
# ... edit inside Allowed Regions ...
git add -A && git commit -m "<one line> (issue #N)"
git push origin wt/issue<N>-<slug>
```

## The four guardrails
1. **Bootstrap**: run `sh scripts/init-worktree.sh` after `git worktree add` — it restores ignored
   files (.env etc.) and installs deps. Do not debug missing-dependency errors by hand.
2. **Rebase before PR** (any worker opening a PR via `gh pr create`):
   `git fetch origin && git rebase origin/<base>`; re-run the test suite that your worktree can run
   (UI: `npm run build` + tests; engine: annotate "not re-run after rebase" — hardware tests run on the
   PC). If the rebase hits a non-trivial conflict, post a comment on your issue naming the conflicting
   region and exit — do not guess the resolution.
3. **Cleanup on merge** (manager step, every PR):
   `gh pr merge <N> --squash --delete-branch`
   `git worktree remove ../<name> && git worktree prune` (Mac clone)
   `git worktree prune && git remote prune origin` (PC build checkout)
4. **Mutually exclusive issue scopes**: the manager groups issues by module boundary and lists exact
   **Allowed Regions** in each issue body. In this single-file engine the boundary is source regions
   (named functions/kernels/blocks), not files. Two open issues never list the same region. If a task
   needs two regions, it becomes two issues or one issue with one worker.

## Identity & attribution (who is speaking on GitHub)

**Names (owner-set, 3 Dec 2026):**
- **agent-main** — the orchestrating agent: owns the repo, the PC, the GPU schedule, merges, PRs, issue states,
  ROADMAP. Has workers. Speaker tag `[agent-main]`, bus `who=agent-main`, commit author `agent-main <agents@local>`.
- **agent-prem** — the owner's premium agent: takes **escalated** issues, holds preemptive GPU access.
  Speaker tag `[agent-prem]`, bus `who=agent-prem`. It may use a session suffix (agent63b) on the bus; address it
  as agent-prem.
- **workers** — `<slug>-worker`, one issue each, never the GPU. Speaker tag `[worker:<slug>]`.
- **owner** — the human. Speaker tag `[owner]`.
Escalated issues belong to agent-prem; agent-main's workers do not take them. agent-main asks agent-prem for a GPU
release window on issue #65 rather than taking the card.
All API activity uses the owner account. NEVER imply the account holder personally wrote code or made a call.
- Every issue/PR comment starts with a speaker tag: `[manager]`, `[worker:<slug>]`, `[external:neon]`, `[owner]`.
- Labels carry the origin: `agent/manager` (issues+merges+test reports), `agent/worker` (PRs), `source/external` (patches relayed from external models).
- Commit author = the entity that authored it, not the account: workers commit as `<slug>-worker <agents@local>`, manager as `manager <agents@local>`. The owner's name never appears as commit author.
- Handoff files + PR bodies name the origin explicitly ("Worker-measured...", "Manager test round...", "Neon proposed...").
If a bot/machine account is later provided, switch `git push` + `gh` to it wholesale; until then this convention section is the attribution system.

## Testing ladder (fast and cheap; hard rule)
Benchmarks are gates, not exploration. Every loop is short; big runs are EARNED by short wins.
- **Tier 0 (~30s)**: `cargo build --release` + `--self-test-cuda`. Runs on every change; any fail = stop.
- **Tier 1 (~30s)**: `scripts/tier1.ps1` = 2K prefill profile + PROSE TEXT GATE (greedy 48 tokens on `bench/prose.txt` must read as prose: alphabetic share, no 6+ identical-char run, >=10 distinct words). The ONLY benchmark during iteration. Numbers alone NEVER pass a round: a garbage loop looks like 100% acceptance at high tok/s (2 Dec incident). Acceptance/speed claims for regular use come from prose at temp 0.7, not synthetic id files.
- **Tier 2 (~1 min)**: 16K run. Only before a merge decision, and only if Tier 1 shows a real gain.
- **Tier 3 (long)**: 32K, paced 128K/500K/1M. Only after Tiers 0+1+2 are all green on the same binary, and only when the change targets long-context behavior. Never as exploration.
- Hard rules: no repeated/parallel benchmark runs on the same binary (one cold run is the number); never launch a long run to "see what happens"; if a test exceeds its tier budget, kill it and shrink the test first.

### Hardware rules for the manager (each one cost a test round)
- **Windows on the owner's server (owner, 6 Dec 2026).** "You can stop the engine and test anytime" means: one window at a
  time, **3 minutes at most** (the owner: "3 mins max"; the stop and the start of the engine included), the engine back
  inside the same window, and the CPU cooled to 72 C before the next one. A
  build heats the PC too. Never chain windows into one longer run, and ask before anything longer than a few minutes
  (on 6 Dec a chained sweep of about 8 minutes was stopped by the owner after one arm; issues 73 and 74 say the same:
  runs over 2 minutes are the owner's to allow). After a restart of the Studio proxy, `POST /api/engine/reload`: the proxy
  does not own the running engine until then (`engine_proc.managed` must read true).
- **What the owner wants measured, and how (owner, 6 Dec 2026, night).** After the drafter research
  (`docs/DRAFTERS_QWEN4.md`) the owner set the order: first the cost of one extra check position on the Qwen4 path down
  to 2 to 3 ms (8.5 ms on 6 Dec), then a block drafter with 8 positions a pass as the DFlash paper does, measured on
  every kind of work, prose included, and on more than decode (the prompt read and the whole request too). **Sampling
  for every measurement from now on: temperature 0.5 to 0.6 with sampling on (not greedy, not 1.0)**, the model card's
  top_p 0.95 and top_k 20. A number taken at 1.0 or at 0.7 is history: do not compare it with a new one.
- **A window needs a CPU under 72 C first, and the PC can idle above it.** On 6 Dec from 23:05 the CPU idled at 73 to
  76 C with `omp.exe` and `SearchIndexer` each on one core (not ours to stop). A window script waits for the temperature
  (up to 45 min, a read every 15 s) and stops nothing before it has it.
- **One script per round**: `scripts/test_round.ps1 -Branch wt/issue<N>-<slug>` does Tier 0, Tier 1, the 512-token
  decode and the temperature checks, and it stops the live Studio engine first (it shares the GPU).
- **Nothing is measured from an uncommitted file** (3 Dec: a fix was built but never committed; master did not compile
  for a few minutes). Commit and push first, then `git checkout -f -B <branch> origin/<branch>` on the PC, then build.
- **The profiler locks the GPU clock.** `ncu` pins the card at its 510 MHz base clock while profiling and restores it
  on a clean exit. If ncu is killed (a hang), the lock STAYS: every later run takes about 1.8x longer (2K prefill
  3.98 s instead of 2.2 s) and looks like a real regression. `nvidia-smi -rgc` does NOT release it (it resets a
  different interface). The undo is `ncu --clock-control reset` (prints "Resetting GPU clocks on device 0"), then
  prove it with a 2K prefill. Always profile through `scripts/ncu_timed.ps1`, which kills the whole process tree
  on a timeout and runs the reset. Symptom to recognise: `nvidia-smi` shows 510 MHz under load (normal: 1,400-1,530).
- **Clock canary**: a 2K prefill above 3,000 ms on code that should be near 2.2 s means a locked clock, not slow code.
  `test_round.ps1` prints `CLOCK CANARY` for it.
- **Temperatures**: `D:\FanControl\status.json` is NOT live (last written 2 Dec 2026 12:32; the fan stack moved to
  `D:\FanControl\v2`). Read CPU with the Windows thermal zone and GPU with nvidia-smi: `scripts/pc_temps.ps1`
  (the `_tz.thrm` zone). Stops: CPU 88 C, GPU 83 C; cool to 72 C between runs.
- **cmd `set` keeps trailing spaces**: `set X=attend && app` stores `"attend "`. Write `set "X=attend" && app` or
  `set X=attend&& app`, and prove the switch worked (3 Dec: an ablation silently skipped nothing four times).
- **Env vars through ssh + cmd + PowerShell**: a quoted list like `-EnvVars 'A=1;B=2'` arrives with the quotes and
  splits wrong, and the run silently uses the defaults. Set them in cmd before the call: `set A=1&& set B=2&&
  powershell -File ...`, and CHECK the load line prints the level you asked for before trusting the round.
- **Kernels that walk host-mapped memory cannot be profiled** with ncu here (the profiler hangs at the first
  launch). Attribute time by ablation instead: an env switch that skips one launch, run on the 16K prompt.
- **A reference number is its best configuration**, with the flags written next to it; decode speed and acceptance
  are compared at 512 tokens on the same fixture.

## Standing worker rules
- One issue = one worktree = one branch = one PR. Branch naming: `wt/issue<N>-<slug>`.
- **No sparkle glyph in any UI.** Never use lucide `Sparkles`, `Sparkle`, `WandSparkles`, the ✨ emoji, or any four-point "AI magic" star in this project's interface, mockups or images. Show the model name as plain text instead.
- Commit message ends with `(issue #N)`. All anchors/claims must be verified against the actual tree
  (python `count()==1` for any patch you apply).
- Hardware (engine binary execution, benchmarks, GPU lock) is manager-only, on the PC, via SSH.
- **A measured speed gain ships on by default.** An opt-in switch is for measuring one change against the run before
  it; once it is measured, the default flips and exactly `0` turns it off. The owner, 15 Dec 2026: "set them enabled
  by default why tf re they off" (`QWEN4_BELL` and three prefill switches had stayed opt-in after they were measured).
  A switch that is on by default goes into Studio's registry with `defaultOn: true`, so the page shows it ON when
  the variable is unset and writes `0` when it is turned off.
- Never edit: `master`, `.github/`, other workers' branches, or regions outside your Allowed Regions.
- **Handoff file (required)**: every worker branch commits `docs/handoffs/issue<N>-<slug>.md` — max ~40
  lines, four fixed sections, no prose beyond them:
  1. **Decisions** — each one line: `decision — why` (alternatives only if the "why" needs them).
  2. **Measured vs inferred** — what you verified against real data/code vs what you reasoned about.
  3. **Untested risks** — and how the manager's test round would reveal each.
  4. **Next step** — the single most valuable follow-up for whoever inherits this issue.
  The squash merge preserves it in master; it is how the next worker (and the manager) picks up
  context without re-reading your whole session. Branches ARE deleted with their worktrees — if a
  decision is not in this file, it is gone.
- Report back: commit hash, what changed, risks for the manager's test round.
- **Self-test buffers**: `DevBuf::alloc` is NOT zeroed. Every buffer a test reads must be uploaded with known bytes
  first, and a comparison must cover only the elements the kernel actually writes (a 1-column launch writes one
  column, not the whole 2-column buffer). Three issue #45 tests failed on this, not on the kernels (3 Dec 2026).
- **PowerShell: no trailing comment between a statement header and its body.** `for (...)  # note` and
  `[int]$X = 1  # note,` both fail to parse (the comment swallows the body or the comma). Comments go on their own line.
- **Fusions must keep the weight-read-once property.** The multi-column kernels (`mmvq_finish_row_t<NCOLS>`,
  `moe_grouped_finish_t`) read a weight row ONCE for all rows of the call. A fused kernel that computes one dot per
  (row, output) reads it once per row: up to 8x the weight traffic in a verify round. Issue #45's first fused conv did
  this and cost +1.5 ms a row even though it removed 200 launches a token. Count weight bytes per visit before and
  after a fusion, not only launches. Also: a kernel that replaces a serial per-channel walk (conv state, snapshots)
  must keep one owner per channel, or its reads race the state write.

## Reference code (C++ PolyStrata upstream)
The canonical C++ reference engine is pinned as a **git submodule** at `reference/polystrata`
(upstream: simplexai-labs/PolyStrata). Workers `git submodule update --init` after bootstrap.
- Allowed: read any file, cite line numbers in handoffs/PRs as `reference/polystrata/engine/src/poly/<file>:<line>`.
- Forbidden: never commit changes into the submodule, never fork/branch it, never push to upstream.
- When an issue says "match the C++ behavior of X", the citation target is this submodule.

## Reference code — TWO pinned submodules, different roles
1. `reference/polystrata` — upstream `main` branch (the API contract, stable architecture).
2. `reference/polystrata-v3speed` — the fork's `perf/v3-speed` branch (**the measured-reference**).
   All C++ comparison numbers in ROADMAP.md / docs/FINAL_STATUS.md / legs were measured against this
   branch's code (`D:\PolyStrata-v3` on the PC). Cite it when an issue says "beat the C++ number X".
   Key files: engine/src/poly/inkling2.{cpp,hpp} (note_draft_accept ladder), core/dflash2.cpp
   (specs/ring/theta semantics), kernels/cuda/dflash2.cu (rounding), engine/src/poly/generate.cpp (MoE
   doorbell). Read-only for all agents; never commit into either submodule.
