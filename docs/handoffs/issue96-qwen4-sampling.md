# Issue #96 — Qwen4 per-request sampling and an MTP switch (worker: sampling-worker)

## Decisions
- `Sampling` (temp, top_k, top_p, min_p, repeat/presence/frequency_penalty) is the one input of `sample`/`spec_accept`; `serve_generate` takes `&Sampling` in place of `temp, top_p`; the CLI passes `Sampling::plain(temp, 20, 0.95)`, so its sampler is unchanged.
- The penalty context is the model's own token list `st.tokens`, not a counter kept in the loop: it is by construction the prefix the row was computed from, `rollback1` pops it for free, and there is no bookkeeping to desync. The MTP verify row `l0` gets `st.tokens[..len-1]` because its prefix ends at `x` and the draft `d` is not in it.
- `penalised()` returns `None` when repeat_penalty == 1, presence == 0, frequency == 0: no copy and no arithmetic on the logits then, and the rest of `sample`/`spec_accept` is the old code path — that is the bit-identity at the defaults.
- Order is penalties, top-k, temperature, min-p, top-p, draw. `min_p_keep` returns a prefix length, so at min_p = 0 the top_p loop is `take(len)`, i.e. the loop it replaced. min_p is a ratio to the best candidate, so the normalisation it is measured against cancels out.
- `spec_accept` shares `penalised` and takes top_k/top_p/min_p from the same `Sampling` (its hardcoded 20 and 0.95 moved into the struct), so the accept test and the draw use one distribution.
- Greedy keeps `cands(logits, 1)` argmax, now over the penalised row. The MTP head's draft pick (argmax) is not penalised: a proposal need not follow the target, the accept test does.
- Request parsing: `repetition_penalty` is the alias of `repeat_penalty`; repeat is forced to 1 unless finite and > 0; min_p is clamped to [0,1] (a value above 1 would keep no candidate); top_k is clamped to >= 1; `mtp` overrides the server flag for that request only, and `serve_generate` still forces MTP off when the MTP weights are not loaded.

## Measured vs inferred
- Read in the tree at 2b1415d (nothing was compiled or run here): `st.tokens` is appended by `step_batch` (2239) and `prefill_lm2` (10993), popped by `rollback1` (9266), and untouched by `mtp_forward`; `cands` takes both a full row and the GPU's 65-value compact top-K row.
- Inferred, for the manager's card: default fields give the same tokens as before for the same seed; greedy text is identical with `mtp` true and false (both are the argmax of the same row).
- No Rust toolchain on this Mac. Bracket balance checked mechanically; every type and borrow read by hand. `cargo check --release` is the manager's.

## Untested risks
- The default GPU path returns a compact 32-candidate row, so a penalised candidate can drop below a token the row does not carry; the kept set can then differ from a full row's. Reveal: `repeat_penalty` on the prose gate, and the same request with `QWEN4_FULL_LOGITS=1`.
- `top_k` above 32 behaves as 32 on that row (`cands` caps at TOPK). Same reveal.
- With a penalty on, the count map is rebuilt from `st.tokens` at every sampled token (O(context), ~0.5 M inserts at 500K); the defaults cost nothing. Reveal: 128 tokens with `repeat_penalty` at a 32K prompt vs the same run without it.
- A non-default `top_p` now also moves the MTP accept test, which used the constant 0.95 before: framing acceptance changes by design, default text parity does not.
- `mtp:false` should leave `dflash2_drafted`/`accepted` at zero because `serve_generate` returns 0/0; not yet seen in a live response.

## Next step
Studio should send these fields (sliders for top_k/min_p/penalties, an MTP toggle) and A/B `mtp:false` against `mtp:true` on the prose gate. If the compact-row truncation shows on real text, the fix is to return a full logits row when a penalty is set (a flag into `r_logits`), not a wider compact row.
