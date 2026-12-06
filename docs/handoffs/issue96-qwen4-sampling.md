# Issue #96 — Qwen4 per-request sampling and an MTP switch (worker: sampling-worker)

## Decisions
- `Sampling` (temp, top_k, top_p, min_p, repeat/presence/frequency_penalty) is the one input of `sample`/`spec_accept`; `serve_generate` takes `&Sampling` in place of `temp, top_p`; the CLI passes `Sampling::plain(temp, 20, 0.95)`, so its sampler is unchanged.
- The penalty context is the model's own token list `st.tokens`, not a counter kept in the loop: it is by construction the prefix the row was computed from, `rollback1` pops it for free, and there is no bookkeeping to desync. The MTP verify row `l0` gets `st.tokens[..len-1]` because its prefix ends at `x` and the draft `d` is not in it.
- `penalised()` returns `None` when repeat_penalty == 1, presence == 0, frequency == 0: no copy and no arithmetic on the logits then, and the rest of `sample`/`spec_accept` is the old code path — that is the bit-identity at the defaults.
- Order is penalties, top-k, temperature, min-p, top-p, draw. `min_p_keep` returns a prefix length, so at min_p = 0 the top_p loop is `take(len)`, i.e. the loop it replaced. min_p is a ratio to the best candidate, so the normalisation it is measured against cancels out.
- `spec_accept` shares `penalised` and takes top_k/top_p/min_p from the same `Sampling` (its hardcoded 20 and 0.95 moved into the struct), so the accept test and the draw use one distribution. Greedy keeps `cands(logits, 1)` argmax, now over the penalised row. The MTP head's draft pick is not penalised: a proposal need not follow the target, the accept test does.
- Whole row per request: `FULL_ROW` (a `static AtomicBool` next to `Sampling`) is set by `FullRow::set` at the top of `serve_generate` when the request penalises or asks for `top_k > TOPK`, and `head_logits_n`'s one condition line honours it — a penalty then reaches every context token and a `top_k` above 32 is not capped. `FullRow` restores the flag in `Drop`, so every `?`/return path in `serve_generate` clears it. `head_logits_n` applies it only to calls that asked for the whole vocabulary, so MTP draft rows (`nv < n_out`) stay compact — they are only argmaxed.
- Penalty counts: one `Counts` per request (`Vec<u32>` of `logits.len()` entries + the ordered `Vec<i32>` of counted tokens), built on the first penalised token and synced to each context slice by the difference only (pop/decrement, push/increment) — one increment and at most one decrement per token instead of a walk over the context. At the defaults `cnt` stays `None`: no allocation.
- Request parsing: `repetition_penalty` is the alias of `repeat_penalty`; repeat is forced to 1 unless finite and > 0; min_p is clamped to [0,1]; top_k to >= 1; `mtp` overrides the server flag for that request only.

## Measured vs inferred
- Read in the tree at 2b1415d (nothing compiled or run here): `st.tokens` is appended by `step_batch` (2239) and `prefill_lm2` (10993), popped by `rollback1` (9266), untouched by `mtp_forward`; `cands` takes both a full row and the GPU's 65-value compact row; `head_logits_n` is reached from `head_logits` (full vocabulary) and `mtp_forward` (`nv` = 32768 by default).
- The `Counts` invariant (the counted list is always a prefix of the next context slice) holds on every path of the two loops: `sample` → `spec_accept` without the appended draft → `sample` with it; a rollback is never followed by a shorter slice.
- Inferred, for the card: default fields give the same tokens as before for the same seed; greedy text is identical with `mtp` true and false. No Rust toolchain here; every type and borrow read by hand, brackets checked mechanically. `cargo check --release` is the manager's (it was clean at f173ebb; the two new commits are 40 and 80 changed lines).

## Untested risks
- Whole-row cost with a penalty on: ~1 MB of DtoH per decode token plus a 1 MB copy and a 248K-entry scan of the count array per sampled token. Reveal: tok/s at 2K with and without `repeat_penalty`.
- The flag is process-wide because the server is single-request; a future parallel server must make it per thread or per request.
- `Counts` sizes itself from the first penalised row (`logits.len()`); it is the vocabulary thanks to `FULL_ROW`, and `bump` still grows the array if a token id is ever past it. A caller that passed a non-prefix context would leave the counts wrong (no crash): only the two loops and the CLI (no penalties) call `penalised`.
- If the output matrix is Q8R, `head_logits_n` forces `nv = n_out`, so MTP draft rows are whole rows too when the flag is set: correct, more bytes per draft.
- A non-default `top_p` now also moves the MTP accept test, which used the constant 0.95 before: framing acceptance changes by design.

## Next step
Studio should send these fields and A/B `mtp:false` against `mtp:true` on the prose gate. Then measure the whole-row path (repeat_penalty on, 2K and 32K) to see what the full row costs per token; if it dominates, the next fix is a penalty applied on the GPU before the top-K, not a wider host row.
