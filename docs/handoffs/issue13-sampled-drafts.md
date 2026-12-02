# Issue #13 — speculative sampling with SAMPLED drafts (handoff, worker: drafter)

## Decisions
- Draft drawn from the drafter's own q, not its argmax — the reference's `samp_drafts` (batch.cpp:105-119):
  `draft_block` gained `want_cands` and returns the head's per-position candidates (`d_topv`/`d_toptok`, logit
  desc / id asc on ties); the loop builds `q = make_sampler_dist(cands, temp, top_k, top_p)`, draws
  `dr = q.draw(u)` and keeps q per position. Drawing in the loop keeps `draft_block` sampling-free.
- Verify is `min(1, p/q)` plus the residual (batch.cpp:188-217, session.cpp:502-521): accept iff
  `u*q(dr) < p(dr)` (:199); else draw from `max(0,p-q)` over p's ids renormalized (:203-212), falling back to p
  when the residual is `<=1e-12` (:211-212); the window ends (:214-217). Bonus row = a plain draw from the last
  row (session.cpp:524 with `n+1==T`). `q = None` is the reference's `fixed`: a point mass (batch.cpp:198,206).
- Exactness — why the tokens are still target-distribution samples:
  `P(emit m) = q(m)·min(1,p/q) + R·max(0,p−q)/R = min(p,q) + max(0,p−q) = p(m)`, `R = Σ max(0,p−q)`, for any
  two normalized p,q over the same vocabulary (ids outside a list are 0, session.cpp:34). Truncation keeps the
  identity — both are normalized *within* their lists — so the sample is exact for the truncated p, which is
  what the reference's p is too (TOPK_N = 64, kernels.hpp:405).
- p and q come from one function (candidates → top_k → temp softmax → top_p → renormalize). Exactness needs the
  same rule, not a particular order, so our sampler's order is kept (reference: top_p untempered, temp last,
  session.cpp:40-74). Payoff: for `2 <= top_k <= 32` the verify p is *identical* to today's non-spec p, so no
  distribution change at all in that range; only `top_k==0` (server default) or `>32` truncates to 32.
- Target candidates: `TargetTopK` runs the existing df2_topk_part/df2_topk_merge over the verify rows
  (n_keep=n_unpadded, stride=n_vocab, k=32, 98 blocks) and takes ONE 2 KB DtoH for the whole window incl. the
  bonus row, into pinned memory. The 800 KB per-row download and its 200k-element host sort leave the spec path.
  The same kernels already run at stride != n_keep for the drafter's selector (src/main.rs:11320); new is only
  topk=32 and up to 8 rows.
- k=32 because df2_topk_merge holds `sv[4096]; si[4096]`, i.e. `n_blocks*k <= 4096` (98*32 = 3136; 64 would need
  6272). `TargetTopK::new` refuses a config that breaks it, at load, naming the numbers.
- The confidence filter reads `q.prob(drawn)` as the brief asked. At temp>0 that is *anti*-correlated with
  acceptance (the test is p/q, so a low-q draw is the one most likely to stand), so a nonzero `--draft-conf`
  would cut the drafts that would have been accepted. Shipped default is 0.0, where it is inert.
- Greedy and non-spec untouched: `sub_greedy = temp <= 0 || top_k == 1` gates the drawing *and* the fetch — no
  copy, no rng draw, same `draft == argmax` compare (batch.cpp:186-187); `sample_row` passes `cand = None` and
  keeps its full-row branch byte for byte (first token and every non-spec fallback).

## Measured vs inferred
- Verified in the reference source (read, no GPU here): the scheme and its order (batch.cpp:105-119 the draft,
  186-187 greedy, 188-217 the sampled window; session.cpp:34/40-83 `Dist::prob`/`make_dist`/`draw`, 490-524 the
  single-lane version); `fixed` = empty ids = a point mass, reused by the reference for lookup/argmax drafts;
  that the reference truncates the target to TOPK_N=64, so its p is a truncated distribution too; that its
  `make_dist` tempers last, ours first.
- Simulated offline (python, 400k draws mirroring the Rust branch line for line): the emitted distribution
  matched p with max |z| = 2.8 over 40 ids; the old `q = 1` scheme on the same p could only emit the argmax on
  accept. That checks the scheme, not the Rust.
- Inferred — acceptance **55-75%** (from 39.3%): the per-position accept probability becomes
  `1 - TV(p,q) = Σ min(p,q)` instead of `p(drafter argmax)`.
- Inferred — decode **30-45 tok/s** (from 20.6), two terms: tokens/round `(1-α^(w+1))/(1-α)` is x1.35-1.7 at
  α 0.393 → 0.65; and the round's host work disappears — today every verify row at temp>0 downloads 200058 f32
  and sorts 200058 `(f32,i32)` pairs (~3.5M compares, 20-40 ms per row), which at 20.6 tok/s and ~1.5 tokens
  per round *is* the ~75 ms round. `sample_ms` in `--profile` is the falsifier for that term.
- Inferred — at `top_k = 0` today's p is the full 200058 softmax and ours is its top-32 truncation; the mass
  beyond 32 at temp 0.7 is not measurable here. So a like-for-like A/B must use `--top-k 32` (anything in 2..32
  makes both sides sample the same p); at default settings the branch's text will read slightly more peaked.

## Untested risks
- Greedy-prose identity: nothing was built or run here. Tier 0 (`--self-test-cuda`) then greedy prose
  character-identical to master, twice. A moved rng stream or a signature slip shows there first.
- Distribution correctness: the algebra is exact and the scheme checked in simulation, but its Rust is
  unverified — a wrong truncation order, `u <= cum` where the reference has `u < cum`, or a misfiring 1e-12
  fallback biases silently. Falsifier: at `--top-k 32` and a fixed seed the branch stream must differ from
  master's (the drafts are drawn now) while the histogram over several seeds matches; the measured acceptance
  must track `1 - TV(p,q)`, not `p(dr)`.
- If the target top-k mis-sorts: part keeps each 2048-chunk's max (ties to the lower id), merge takes the
  highest (ties to the lower id), so a mis-sort yields a non-descending list. If a row's *head* is dropped,
  `p(draft) = 0` for every draft → acceptance ~0, ~2x slower, text degrades to the 32nd-best neighbourhood
  (the prose gate catches it). A wrong order with the right set only perturbs the residual's draw order →
  looks like "acceptance lower than expected" with correct text. Tier 0's df2_topk test covers topk=16,
  stride==n_keep, 2 rows; production covers stride != n_keep at 16; the untested delta is topk=32 (3136 of the
  merge's 4096 entries) and 8 rows. One-line Tier 0 addition: row 0's candidate 0 == `argmax_rows()[0]`.
- temp>0 consumes 7 extra rng draws per round, so no temp-0.7 run is seed-reproducible against master. Greedy
  and `top_k == 1` are bit-identical. `--draft-conf` changed meaning at temp>0 (see Decisions).
- +200 KB VRAM and one 2 KB pinned allocation at load, draft model present only; an over-wide configuration
  fails at load with a named error instead of reading past the merge kernel's shared arrays.

## Next step
1. Branch vs master, same prompt/seed, `--profile`: `--temp 0.7 --top-k 32 --max-new 256` → acceptance, tok/s,
   `sample_ms` (should go from tens of ms per row to <1 ms). Then at the server's default settings for the
   manager's own number.
2. Acceptance under ~50% means q is off, not the scheme: compare one row's p and q top-10. Our q comes from the
   drafter's *raw* logits while p comes from soft-capped target logits (`ink_softcap`, cap 30.0): a cap
   flattens differences, so at the same temperature q is sharper than p. Capping the drafter's candidates is one
   line — measure both ways instead of assuming which the DF2 head was trained against.
3. Then the width ladder, the remaining cap on tok/s: `observe`'s "fewer than 2 accepted → narrow by 2" is a
   greedy-era rule; at α=0.65 it fires 58% of rounds and pins the width at 3-4 where 7 pays. Make it
   temperature-aware behind the same flag (separate issue).
4. Only if the `top_k = 0` truncation turns out to matter: k=64 with a dynamic-shared merge (49 blocks x 4096).
