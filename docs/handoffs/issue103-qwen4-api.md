# Issue 103 handoff: the Qwen4 server's API for agentic clients

## Decisions
- One message list for both APIs: an Anthropic request becomes system turn + `tool_calls` + `tool` turns first, then one `render_template` (decision 1). The prompt rules are `docs/qwen4-chat-template.jinja:94-227`.
- `tojson` is Jinja's (keys sorted, `", "`/`": "`, ensure_ascii, `\u003c \u003e \u0026 \u0027`), not `json::write_compact` (decision 3).
- Normalisation before the template: ` thinking...</think>` at the start of assistant content becomes its reasoning, legacy `function` role renders as `tool`, arguments given as a JSON string are parsed (decision 2).
- Tool choice is the server's own line after the tools block: `You must call a function now.` / `You must call the function NAME now.` (decision 5); the template has none.
- The scanner stops when a call is complete and the next non-whitespace text is not another `<tool_call>`, and on a request stop sequence (never sent out); a call cut by max_tokens is dropped (decision 6). Ids: `call_`/`toolu_` + 24 hex from the request id and a counter.
- Effort default is `off` unless `QWEN4_EFFORT_DEFAULT` is xhigh/high/low/off (unknown ignored); the template's `high` default applies only with `enable_thinking: true` (decision 4).
- No 529 path: a busy engine keeps requests queued in the channel (decision 11); `overloaded_error` exists only as a tested error body.
- OpenAI sends `reasoning` next to `reasoning_content`; `content` is null when the answer is only tool calls (decision 9).
- The thinking block's `signature` is the literal `strata8gb` (decision 7): this server cannot sign.

## Measured vs inferred
- Measured here: `cargo check --target x86_64-pc-windows-msvc` clean (also `--tests`), 40 unit tests green, and all 82 goldens byte-identical: the manager's 17, 5 hand-written for the paths clients hit (non-ASCII tojson, non-string content, reasoning blocks, a call without the function wrapper, an unsupported content part) and 60 randomised conversations rendered by Jinja (`gen_golden.py`, fixed seed).
- Checked line by line against the template: tool-result ordering, preserve_thinking, effort errors, tojson escaping, the generation prompt.
- Inferred, not run: every HTTP path (no engine on this Mac) and the model's real output.

## Untested risks
- First live tool request: if the model writes a call the parser cannot read it comes back as text with finish `stop` (never a broken call) — the manager sees a text answer starting with `<tool_call>`.
- A call emitted inside the thinking block is treated as reasoning — visible as a thinking block containing the call and no `tool_calls`.
- Streamed tool calls are one delta per call, not incremental argument fragments (legal, but not what some clients log).
- Anthropic clients that drop the thinking block lose the reasoning on replay (the template's rule, not a server choice).
- A stop sequence inside a call body does not fire until `</tool_call>`.

## Next step
Run the four live checks (OpenAI plain/stream + tool result, Anthropic plain/stream + `tool_result`); if the model's call bytes differ from the parser's form, add those exact bytes as a scanner test in `src/qwen4_api.rs` and loosen only that parser.
