# Issue #106 handoff: the Qwen4 server's thinking and tool-call format as DeepSeek's

## Decisions
- One level resolver per API, both returning a word from `EFFORTS`, with `thinking.type` parsed once and outranking
  everything: OpenAI `thinking.type` > `enable_thinking` > `reasoning_effort` > default; Anthropic `thinking.type`
  (enabled/adaptive) > `output_config.effort` > `enable_thinking`/`reasoning_effort` > default. DeepSeek's words map
  to model levels before `resolve_effort`, so the template keeps its four words and the goldens cannot move.
- `thinking.type: enabled` with `reasoning_effort: none` (or `output_config.effort: none`) is on at the default level,
  not a 400: the toggle selects the mode and `none` names no level. `enable_thinking` vs `reasoning_effort` keeps the
  template's conflict error, as the issue says. `QWEN4_EFFORT_DEFAULT` unset/unknown is now `high`.
- Defaults live in the request (`max_tokens` resolved, `temperature` as sent); the server applies
  `default_temperature(thinking)` (1.0 on, 0.0 off). `max_completion_tokens` still wins over `max_tokens`.
- One usage builder per API, used by the plain response and the stream; `add_usage_timings` keeps the four timing
  fields in their old order. `/v1/completions` keeps its old usage and text_completion shapes.
- `reasoning_tokens` counts decoded tokens while `Scanner::in_reasoning()` (the close-tag token counts, the first
  answer token does not). The scanner keeps the reasoning it emitted, so section F's recovery reads the whole block
  and `saw_call` is found even when `<tool_call>` is split across deltas. `finish_of` returns `ToolCalls` for
  `Stop::ToolCall` before `Length`, so a call recovered at the `max_new` cut is `tool_calls`.
- `anthropic_stream_head` returns `message_start` + `ping` as one list (its place is tested), and
  `openai_frame`/`anthropic_frame` are the SSE frames, shared by the server and the tests.
- Anthropic tools: an entry with `function` passes through (this server's OpenAI-shaped tolerance), no `type` or
  `type: "custom"` is a client tool, any other `type` is a server tool and is skipped; a `tool_result` block that is
  not text or image is skipped, never refused.

## Measured vs inferred
- Measured here: 56 unit tests green in the apitest harness, all 82 goldens byte-identical (8 error cases), and
  `cargo check --target x86_64-pc-windows-msvc --tests` clean with no warning in `qwen4_api.rs` or `qwen4_serve.rs`.
- Checked against the recorded Claude Code request: its `system` array, its `messages[1]` system turn, its
  `defer_loading` ToolSearch entry and its `thinking: adaptive` + `output_config.effort` parse in one unit test.
- Inferred (no engine on this Mac): every HTTP path, and every number a real generation produces.

## Untested risks
- A chat request with thinking on and no `max_tokens` now defaults to 65536 (was 1024), capped only by the context: a
  runaway answer is much longer and slower live. The manager sees it as wall clock, not as a failure.
- Temperature now defaults to 1.0 with thinking on (the model card) instead of 0.0: sampled answers differ from every
  pre-#106 round at the same seed.
- The recovered call leaves the `<tool_call>` XML inside the reasoning, so a client that renders thinking shows the
  call twice (as text and as a call); visible in Claude Code's thinking block.
- `reasoning_tokens` is a decoded-token count, so it does not sum with a separately tokenized reasoning string.
- Beyond the first request: the `tool_reference` loop and deferred tools are unit-tested only, and a client tool that
  names a `type` other than `custom` is silently treated as a server tool and not offered.

## Next step
Run the live round with Claude Code (two tools) and DeepSeek's sample flow, then read `[qwen4-serve] request N: a tool
call inside the reasoning was not emitted`: if it appears, the model wrote calls in the think block and the recovery
found no complete one, which is the next parser case to fix.
Stale and outside this issue's regions: `docs/QWEN4_NOTES.md:37` still says thinking is off by default (now `high`).
