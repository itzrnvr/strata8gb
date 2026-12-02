# Agent Operating Contract (this repo)

Manager = the orchestrating agent (owns merges, hardware, PRs). Worker = any agent
(subagent or external) assigned an issue.

## Roles
- **Manager**: writes issues with explicit Allowed Regions, assigns one worker + one worktree per issue,
  opens PRs, runs ALL builds and benchmarks on the target hardware (one round per merge wave),
  merges or bounces, cleans up.
- **Worker**: owns its issue's Allowed Regions inside its own worktree/branch. Never builds the engine
  (no hardware), never runs benchmarks, never touches master or other branches.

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
All API activity uses the owner account. NEVER imply the account holder personally wrote code or made a call.
- Every issue/PR comment starts with a speaker tag: `[manager]`, `[worker:<slug>]`, `[external:neon]`, `[owner]`.
- Labels carry the origin: `agent/manager` (issues+merges+test reports), `agent/worker` (PRs), `source/external` (patches relayed from external models).
- Commit author = the entity that authored it, not the account: workers commit as `<slug>-worker <agents@local>`, manager as `manager <agents@local>`. The owner's name never appears as commit author.
- Handoff files + PR bodies name the origin explicitly ("Worker-measured...", "Manager test round...", "Neon proposed...").
If a bot/machine account is later provided, switch `git push` + `gh` to it wholesale; until then this convention section is the attribution system.

## Testing ladder (fast and cheap; hard rule)
Benchmarks are gates, not exploration. Every loop is short; big runs are EARNED by short wins.
- **Tier 0 (~30s)**: `cargo build --release` + `--self-test-cuda`. Runs on every change; any fail = stop.
- **Tier 1 (~15s)**: 2K smoke prefill (`ids-smoke2k.txt`, `--profile`) + short Fibonacci text check. The ONLY benchmark during iteration. One run decides keep/revert.
- **Tier 2 (~1 min)**: 16K run. Only before a merge decision, and only if Tier 1 shows a real gain.
- **Tier 3 (long)**: 32K, paced 128K/500K/1M. Only after Tiers 0+1+2 are all green on the same binary, and only when the change targets long-context behavior. Never as exploration.
- Hard rules: no repeated/parallel benchmark runs on the same binary (one cold run is the number); never launch a long run to "see what happens"; if a test exceeds its tier budget, kill it and shrink the test first.

## Standing worker rules
- One issue = one worktree = one branch = one PR. Branch naming: `wt/issue<N>-<slug>`.
- Commit message ends with `(issue #N)`. All anchors/claims must be verified against the actual tree
  (python `count()==1` for any patch you apply).
- Hardware (engine binary execution, benchmarks, GPU lock) is manager-only, on the PC, via SSH.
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
