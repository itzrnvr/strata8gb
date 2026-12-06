# Issue #110 handoff: an error for a tool loop without its reasoning, and the model card's sampling as the defaults

## Decisions
- The marker sits on the id, not in a server-side table: `marked_tool_call_id` writes `call_r`/`toolu_r` + the same 24
  hex, and `Scanner::next_call_id` picks it when its reasoning is not empty at the moment it emits the call (the answer
  path and the recovery of an open think block both) — the server is stateless and ids come back unchanged.
- The chat check takes `reasoning_content` **or** the `reasoning` alias the response also sends: the issue names only
  the first, and a client that keeps one of the two must not get a false 400. An empty think block left in `content`
  is empty reasoning and is refused.
- The Messages check runs on the request's own blocks after the turn-conversion loop (it still reads the original
  list), because the conversion keeps only a thinking block's text; a `redacted_thinking` block counts as kept.
- Sampling is `ApiRequest.sampling: SamplingValues`, resolved by `resolve_sampling`; `ApiRequest.temperature` is gone
  so there is one source of truth, and `default_temperature` is replaced by `qwen_recommended_sampling`.
- `POST /v1/completions` keeps the pre-#110 sampler and its guards: its branch in `handle_job` is now written out in
  full instead of sharing the chat path's values.
- A value that is not a finite number counts as not sent; `top_k` (at least 1), `repeat_penalty` (above 0) and `min_p`
  (0..1) keep today's guards.

## Measured vs inferred
- Measured here: 69 unit tests green in the apitest harness (63 before the change), all 82 goldens byte-identical
  (8 error cases), `cargo check --target x86_64-pc-windows-msvc --tests` clean.
- Inferred (no engine on this Mac): every HTTP path and every real generation — in particular whether OpenCode,
  Claude Code and Crush really pass a marked turn's reasoning back when the model did reason.

## Untested risks
- Claude Code may drop an earlier turn's thinking block (its `display: "omitted"` or its `clear_thinking` context edit)
  and then get the 400; the live two-tool round shows it as a request that fails where it used to work.
- A client that reassembles a stream and keeps only `content` deltas (never `reasoning_content`) gets the 400 on its
  second tool round; visible in the same round.
- The defaults change sampled text: `presence_penalty` 1.5 with thinking off and `temperature` 0.7 are sampler
  changes, so a thinking-off round at the same seed will not match the pre-#110 text.
- A call made with whitespace-only reasoning (`reasoning_content: "\n"`) is marked, and a client that trims it gets the
  400; no test covers a client-side trim.
- `preserve_thinking: false` is not exempt from the check (the issue's rule names thinking and tools only), so a client
  that asks for its earlier reasoning to be dropped and then drops it still gets the 400.

## Next step
Run the live round: two tool rounds each with OpenCode (both endpoint styles), Claude Code and Crush, plus one request
that drops a marked turn's `reasoning_content` (and one that drops its thinking block) that must return the issue's 400.
