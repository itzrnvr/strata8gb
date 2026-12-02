# DFlash2 acceptance at long context — diagnosis and patch set

Base file: `strata8gb/main_batch17.rs` (all anchors verbatim, each `count() == 1`; brace depth at EOF is
0 before and after, and every pair keeps its own `()/{}`/`[]` counts balanced).
Reference read: `perf500k/engine-src/core/dflash2.cpp`, `kernels/cuda/dflash2.cu`,
`poly/inkling2.{hpp,cpp}`, `poly/main.cpp`, `poly/engine.cpp`, `split/src/df2_bridge.hpp`,
plus the real pack header dump in `antigravity-sessions/transcript.md:2007`.

Patch file: `patches/patch_drafter_accept.json` (4 pairs).

---

## 0. What the pack actually is (settles several candidates at once)

`antigravity-sessions/transcript.md:2007` prints the first 200 bytes of
`D:\models\inkling-unbound\inkling-dflash2-q4.pack`:

```
cfg hidden 2304      cfg layers 5       cfg heads 32        cfg kv_heads 8
cfg head_dim 128     cfg inter 6912     cfg window 2048     cfg rope_theta 10000.0
cfg eps 1e-06        cfg block 8        cfg conv_group 16   cfg conv_kernel 2
cfg mask_token 200056 cfg rank 256      cfg top_k 16        cfg taps 5,23,41,48
cfg vocab 201024     cfg source incoai/Qwen3.8-Flash-Next-DFlash2
```

So, against the candidate list in the task:

* **`window` = 2048 and `rope_theta` = 10000.0.** `theta` is not a key the pack carries at all, so the
  `pack.cfg_f32("rope_theta", pack.cfg_f32("theta", 10000.0))` fallback in
  `Dflash2Drafter::load` can never pick a different value than the reference's `rope_theta` read
  (`core/dflash2.cpp:216`). **Candidate (b) is dead** — not a patch.
* `ring_slots = window + 16 = 2064`, which is exactly what the reference uses
  (`df2_attention(..., 2064, 2048, ...)` in `core/dflash2_small_bench.cpp:78`, and the load-time check
  `window_ + 16 > kRing` at `core/dflash2.cpp:234` admits 2064). **Rust matches.**
* **Candidate (d) `block_guess` is unrelated to DFlash2.** `STRATA_BLOCK_GUESS` is
  `poly/engine.cpp:3564` — the *model* guessing its own block through `block_mask()` with no drafter at
  all (`draft_ || (block_guess_ && ...)` in `poly/engine.hpp:406`). It is off in a drafter run, and it
  has no token-probability substitution to port. Nothing to do.
* **Softcap: do not add it.** `record_block` (`core/dflash2.cpp:598-624`) runs `native_mmvq` over the
  drafter's rows and hands `logits_` straight to `df2_topk` / `df2_select`. The main model's
  `softcap = 30` (applied in `eval_rows` → `ink_softcap`) never touches drafter logits anywhere in the
  reference. The Rust drafter already matches (`d_logits_shared` is read by `df2_topk_part` with no
  softcap). **Leave as is.**

## 1. The lower bound, the mask and the ring window are already identical

* Reference attention, `kernels/cuda/dflash2.cu:201` (and `:391`, `:610` for the other two variants):
  `const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0; const int nctx = s - lo;`
* Reference request start, `core/dflash2.cpp:1025`:
  `const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;`
  (`core/dflash2_ring_test.cpp:7` states the same window as `[n - 2047, resume)`).
* Rust: `ensure_ring_window`: `let lo = s_ctx.saturating_sub(self.window - 1);` → identical.
  `df2_attn_bf16_kernel`: `int nctx = max(0, s_ctx - lo_ctx);` → identical.
* Mask: reference `ok = (lo + k) > (s + row - window)` for context keys, no mask on block keys; Rust
  `if (kp <= s_ctx + r - window) continue;` → algebraically the same predicate, same block-key
  treatment. **Candidate (a) is dead** — there is no off-by-one here, and at 2048 positions the ring has
  not wrapped (2048 < 2064), so the wrap case is not what is being measured either.
* Context/Tap feeding is also equivalent: reference feeds every prompt row in 8-row chunks at its true
  position (`poly/inkling2.cpp:2477-2489`) and each later round re-feeds only the committed rows at
  `pos_ - nctx` with the anchor at `pos_` (`df2_guess`, `poly/inkling2.cpp:683-714`); Rust does the same
  through `feed_context_dev(ta.ptr, accepted_rows, start_pos)` and `draft_block(.., self.pos, cur)`.
  **Candidate (c) as stated (pos vs pos-1) is dead** — the taps end at anchor-1 in both.

## 2. Finding 1 (primary): the 30%-vs-68% is the draft width, not drafter quality

This is the one that explains the numbers, and it is a real behaviour to port.

Reference, `poly/inkling2.cpp:781-785`:

```cpp
void Inkling2::note_draft_accept(int accepted) {
    if (accepted < 2) df2_width_ = std::max(3, df2_width_ - 2);   // a cold round: narrow toward 3
    else df2_width_ = std::min(7, df2_width_ + 1);                // a paying round: widen back to the cap 7
```

and the acceptance it prints is `guessed_right / guessed` where `poly/main.cpp:683` does
`r.guessed += use.t - 1`, i.e. **the denominator is the number of drafts that round actually proposed**,
which is `min(window-1, df2_width_)`. So the reference's "68%" is 68% *of about three drafts*.

Arithmetic, with no assumptions beyond the two reported rates:

| | drafts/round | rate | accepted/round |
|---|---|---|---|
| C++ reference | `w` | 68% | `0.68 w` |
| Rust today | 7 | 30% | `2.10` |

`0.68 w = 2.10` gives `w = 3.1` — precisely what `max(3, w - 2)` settles at on text where a round keeps
one or two of seven. **The two engines accept the same number of tokens per round; only the denominator
differs.** (The earlier round-21 note measured the reference at "~2.6 drafts/round, 65-70%", which is the
same statement.) The drafter is not worse than the reference at 2K — the metric was comparing 7-draft
rounds against 3-draft rounds.

The Rust `SpecController` ladder is far slower to narrow and almost never widens:

* `accepted >= proposed` is required to widen — at 7 drafts that needs a perfect round, so on diverse
  2K text it never happens;
* narrowing needs **two consecutive** rounds with `accepted < 2` and moves **one** step, so it takes 8
  cold rounds to walk 7 → 3, and any single round with 2-3 kept resets the streak.

Result: the Rust engine sits at width 7 forever at 2K, which is the 30%, and at width 7 it also pays a
full 8-row verify for the same 2.1 accepted tokens.

**Patch 1** replaces `observe` with the reference ladder (narrow by 2 to floor 3 on a cold round, +1
otherwise, still capped by `max_draft` so `--max-draft` keeps working, still floored at 1). On the
36-token prompt every round keeps ≥ 2, so it widens and stays at 7: the 96% path does not move.

Two effects, both wanted: the reported rate lands where the reference's is, and the verify shrinks from
8 rows to ~4 on diverse long prompts for the same accepted tokens (real speed, not just a metric).

`accepted/round` is the invariant to watch across this change; `accepted/drafted` is not comparable
before and after.

## 3. Finding 2: the three layer taps are one layer late

Reference, `poly/inkling2.cpp:1839-1841` (`head_part`, i.e. **before** the layer's mix/attention runs):

```cpp
const int visit = visit_of(il, pass_of(il));
for (int k = 0; k < 3; ++k)
    if (visit == ds_visit_[k]) copy_rows(r_, ds_tap_ + (size_t) k * buf_rows_ * n_embd_, n);
```

`ds_visit_ = {5, 23, 41}` for a `.pack` (`poly/inkling2.cpp:384`), and the header states what these
blocks are (`poly/inkling2.hpp:396`):

```cpp
static constexpr int kDsTaps = 4;  ///< ds_tap_'s blocks of rows_ rows: three layer runs' inputs, the final state
```

So the reference hands the drafter the residual **entering** visits 5/23/41 plus the post-`output_norm`
state; the pack's `taps 5,23,41,48` are hidden-state indices in that same convention
(`hidden_states[5]` = output of layer 4 = input of layer 5, and `hidden_states[48]` is the last layer's
output, whose normed form is tap 4).

Rust copies `d_r` at the **end** of the visit (`main_batch17.rs:13330-13334`), after that layer's
attention conv and FFN conv have already accumulated into `d_r` — so slot 0 receives the residual
entering visit **6**, slot 1 entering **24**, slot 2 entering **42**. Every draft is conditioned on
hidden states one layer deeper than the drafter was trained on. That is exactly the kind of error that
still looks fine on easy text (the residual turns slowly, the 36-token prompt stays at 96%) and decays
badly on diverse text.

**Patch 3** moves the three captures to the end of visits 4/22/40, which is bit-identical to the
reference's start-of-5/23/41 for these three visits (the loop-pass bank restore only fires at visits 18
and 30, i.e. `il == loop_start && pass > 0`, so it never sits between 4/22/40 and 5/23/41). The fourth
tap is `d_x_norm[0]` after the last visit — the post-`output_norm` state — and is already what the
reference takes, so it does not move.

If a measurement disagrees, the revert is the three numbers only: `4 → 5`, `22 → 23`, `40 → 41`.

## 4. Finding 3: the RoPE angle is not range-reduced (long-context precision)

Reference, `kernels/cuda/dflash2.cu`, `rope_table_inv_kernel`:

```cpp
double ang = (double) pos[r] * inv;
ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
sincosf((float) ang, &s, &c);
```

i.e. the angle stays in `double` and is reduced into `[-pi, pi]` **before** it becomes a `float`.
Rust (`df2_norm_rope_qk_kernel`) does `float ang = (float)((double)p * inv_f); cosf(ang);` with no
reduction. Honest size of the difference: a `float` holds 2.4e-4 rad at position 2048, so at the prompt
being measured this is worth ~1e-4 of a cycle and **cannot** be the 30% — at position 500000 it is
0.03 rad, a tenth of a cycle of the fastest frequency, which the 500K target would feel. **Patch 2**
does the reduction in `double` and keeps `cosf`/`sinf` on the reduced angle (no `sincosf`, no new
dependency); at the self-test's positions 0..8 it is numerically the same call and the 0.004 tolerance
in `--self-test-cpu` is untouched.

## 5. Finding 4 (guard): a forward log gap was padded with zero rows

`feed_context_dev` restarted the log only on a backward move; a position past the log's end was silently
padded by `resize(.., 0)`, and Rust's log has no per-row "ok" flag (the reference keeps `ok[]`,
`core/dflash2.cpp:783-786`). `ensure_ring_window` would then rebuild those positions from a zero hidden
row: `rms_norm(0) = 0` → a key of zeros → score 0 against every query, so the 2047-row window at 2K
quietly gains handfuls of bogus keys. Reachable when a checkpoint restores without its tail log
(`restore_tail_log(None, pos)` → `truncate_log` does not move `log_pos_start` forward) and the next feed
starts at `pos`. **Patch 4** restarts the log on any discontinuity; a shorter window is strictly better
than fabricated keys.

This is a guard, not the cause of the current numbers — say so in any report.

## 6. Differences found and deliberately *not* patched

* **Ring precision.** The reference ring is `float` (`core/dflash2.cpp:331`, `dev(&kring_[l], ...)`;
  `df2_kv_ring` writes `float`). Rust stores bf16 (`uint16_t* kring`) — a documented optimisation
  (`STRATA_DF2_KV_BF16`). ~0.4% per element; it is the only systematic numeric difference left in the
  drafter, but it is not length-dependent (a convex average of perturbed V is not worse at 2047 keys
  than at 35) and making it fp32 costs +42 MB VRAM and touches three kernels. Not worth it on an 8 GB
  box with ~99 MiB free — but if the owner wants one more A/B after patch 1 and 3, this is the next
  candidate, not the taps.
* **Drafter attention bandwidth.** Rust is one block per (head, row): 32 heads × 8 rows × 2047 keys × 128
  dims × 2 tensors × 2 B ≈ 268 MB of ring reads per draft round. The reference's tile kernel shares each
  key tile across 32 queries (4 heads × 8 rows), so it reads ~8× less. This is speed at long context,
  not acceptance, and it is a kernel rewrite — out of scope for a minimal patch, but it is why drafting
  at 2K costs what it costs.
* **`df2_width_` also shrinks the drafter's own work in the reference** (`set_max_drafts(width)` recaptures
  the round over `width` rows, so head/top-k/selector run over 3 rows instead of 7). Patch 1 only filters
  the proposals; making `draft_block` take a width is a perf follow-up, not needed for the rate.

## 7. How to measure it

1. `--self-test-cpu` first (patch 2 touches a kernel that the DF2 self-test compares against a CPU
   reference at 0.004; patch 1/3/4 are host-side).
2. Short prompt (the 36-token one): `accepted/drafted` must stay ≥ 0.95 and the width must climb back to
   7 after the first rounds. If it does not, patch 3 is the suspect → revert `4/22/40 → 5/23/41`.
3. 2K diverse prompt: expect `accepted/drafted` ≈ 0.6-0.7 **and** `accepted/round` unchanged at ≈ 2.0-2.1
   versus the pre-patch run; decode should get faster because the verify drops to ~4 rows. If
   `accepted/round` *rises*, patch 3 fixed real drafter quality; if it falls, revert patch 3 and keep 1,
   2 and 4.
4. Report both numbers. A rate without `accepted/round` is not comparable to the reference's 68%, which
   is measured over ~3 drafts a round.
