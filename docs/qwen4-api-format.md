# Thinking and tool calls on the Qwen4 server's two APIs (issues #106 and #110)

What `POST /v1/chat/completions` (OpenAI format) and `POST /v1/messages` (Anthropic format) accept and return, after
copying DeepSeek's API as documented on 6 Dec 2026:
<https://api-docs.deepseek.com/guides/thinking_mode>, <https://api-docs.deepseek.com/guides/anthropic_api>,
<https://api-docs.deepseek.com/api/create-chat-completion>, <https://api-docs.deepseek.com/api/create-message>.
Since issue #110 the server also refuses a tool loop that drops a turn's reasoning, and its sampling defaults are the
Qwen4-35B-A3B model card's.
The logic is `src/qwen4_api.rs`, the HTTP wiring `src/qwen4_serve.rs`, the model's prompt `docs/qwen4-chat-template.jinja`.

## Thinking controls

### `/v1/chat/completions`, in this order of precedence
1. `thinking.type`: `enabled` turns thinking on, `disabled` off. It selects the mode over `reasoning_effort`.
2. `enable_thinking` (also accepted inside `chat_template_kwargs`).
3. `reasoning_effort`: `none` turns thinking off, every other effort word turns it on at that level. A conflict
   between `enable_thinking` and `reasoning_effort` is the template's 400, as before.
4. Nothing given: `QWEN4_EFFORT_DEFAULT`, else `high`.

### `/v1/messages`, in this order of precedence
1. `thinking.type`: `enabled` and `adaptive` turn thinking on, `disabled` off; `budget_tokens` and `display` are
   ignored.
2. `output_config.effort`: `none` turns thinking off, every other effort word turns it on at that level.
3. `enable_thinking`, `reasoning_effort` (this server's extras).
4. Nothing given: `QWEN4_EFFORT_DEFAULT`, else `high`.

When thinking is on and the request names no level, the level is the default (`high`).

### Effort words
`none` -> `off`; `minimal`, `low` -> `low`; `medium`, `high` -> `high`; `max`, `ultra`, `xhigh` -> `xhigh`. The
model's own words (`xhigh`, `high`, `low`, `off`) are accepted as they are; anything else is a 400 that lists the
words. `QWEN4_EFFORT_DEFAULT` names the level of a request that says nothing: `xhigh`, `high`, `low` or `off`; unset
or any other value is `high`.

## Defaults when a request leaves a value out
- `max_tokens` (or `max_completion_tokens` on the chat side): 8192 with thinking off, 65536 with it on, always capped
  by the context. The field is optional on `/v1/messages`.
- The sampling values are the Qwen4-35B-A3B model card's ("Best Practices"), by mode. A value the request sends is
  used as sent, with today's guards: `top_k` at least 1, `repeat_penalty` above 0 and finite, `min_p` clamped to
  0..1, and a value that is not a usable number counts as not sent.

  | | thinking on | thinking off |
  | --- | --- | --- |
  | `temperature` | 1.0 | 0.7 |
  | `top_p` | 0.95 | 0.80 |
  | `top_k` | 20 | 20 |
  | `min_p` | 0.0 | 0.0 |
  | `presence_penalty` | 0.0 | 1.5 |
  | `repeat_penalty` (`repetition_penalty`) | 1.0 | 1.0 |
  | `frequency_penalty` | 0.0 | 0.0 (the card names none) |

  `POST /v1/completions` (the raw prompt) keeps its own defaults (1024 output tokens, temperature 0.0, and its old
  response and usage shapes).
- `model`: any name is accepted and the responses give that name back; a request that names none gets the server's
  model id (`qwen4-35b-a3b`).

## What a request may contain (never refused for these)
Chat: `thinking`, `stream_options.include_usage`, the effort words above.
Messages: a `system` message between turns (a string or an array of text blocks; `cache_control` ignored, other
blocks skipped) becomes a system turn at its place; tools with no `type` or `type: "custom"` are client tools, and
`defer_loading`, `strict` and `cache_control` are ignored (every client tool is offered); a tool with any other `type`
(web search, code execution, tool search, ...) is a server tool and is not offered; a `tool_result` content block the
server cannot render (`tool_reference`, a document, ...) is skipped; unknown top-level fields (`metadata`,
`context_management`, `container`, `service_tier`, ...) are ignored.

## The reasoning of a tool loop is passed back, or the turn is refused
DeepSeek answers 400 when a request that carries `tools` in thinking mode passes back an assistant turn without its
reasoning: the omission changes the prompt of every later turn, so a prefix cache breaks and context the model was
trained to keep is lost (the Qwen template keeps earlier reasoning, `preserve_thinking`). This server refuses the
same omission, and only the omission that changes the prompt.

It is stateless, so it marks the turns that matter. A tool call the server produced on a turn **with non-empty
reasoning** gets the id `call_r` + 24 hex (Messages: `toolu_r` + 24 hex); every other call keeps today's id (`call_` /
`toolu_` + 24 hex). An empty reasoning changes nothing in the prompt (the template writes the same empty think block
for it either way) and OpenCode, measured on 6 Dec, leaves `reasoning_content` out exactly when the model reasoned
nothing, so such a turn is never refused. Ids are opaque to clients and come back unchanged with the tool results.

A request whose thinking is on and that carries `tools` gets a 400, `invalid_request_error`, when
- chat completions: an assistant turn holds a `call_r…` tool call and no non-empty `reasoning_content` — the
  `reasoning` alias is accepted too, and an opening think block at the start of `content` counts, as it always did:
  `messages.{i}: reasoning_content is missing. This assistant turn was produced with thinking on, so its reasoning
  must be passed back: send the message as the response gave it, reasoning_content included.`
- Messages: an assistant turn holds a `toolu_r…` `tool_use` block and no `thinking` block with text and no
  `redacted_thinking` block:
  `messages.{i}.content: the thinking block is missing. This assistant turn was produced with thinking on, so pass
  back the assistant's complete content, the thinking block included.`

Nothing else is refused: turns without tool calls, calls with today's ids, requests with thinking off, requests without
tools. `POST /v1/messages/count_tokens` parses a body the same way and refuses it the same way.

## `/v1/chat/completions` responses
- Message: `role`, `content` (a string, or null when the answer is only tool calls), `reasoning_content` when the
  model reasoned, and the same text in `reasoning`; `tool_calls` as `{id, type: "function", function: {name,
  arguments}}` with `arguments` a JSON string and `id` = `call_` + 24 hex, or `call_r` + 24 hex when the turn
  reasoned (see above).
- Completion: `id` (`chatcmpl-qwen4-<n>`), `object: "chat.completion"`, `created`, `model`, `choices[0] = {index: 0,
  message, logprobs: null, finish_reason}` (`stop`, `length`, `tool_calls`), `usage`, `system_fingerprint`
  (`fp_strata8gb_qwen4`) and the existing `timings`.
- `usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details: {cached_tokens: 0,
  prompt_cache_hit_tokens: 0, prompt_cache_miss_tokens: prompt_tokens}`, `prompt_cache_hit_tokens: 0`,
  `prompt_cache_miss_tokens: prompt_tokens`, `cached_tokens: 0`, `completion_tokens_details: {reasoning_tokens}`,
  then the timing fields (`prefill_seconds`, `decode_seconds`, `decode_tokens_per_second`,
  `prefill_tokens_per_second`). `reasoning_tokens` counts the tokens generated while the think block was open.
- Stream (`"stream": true`): every frame is `data: {id, object: "chat.completion.chunk", created, model,
  system_fingerprint, choices: [{index: 0, delta, logprobs: null, finish_reason}], usage?}`. The first delta is
  `{"role": "assistant", "content": ""}`, reasoning deltas carry `reasoning_content` and `reasoning`, a tool call is
  two frames (the id, type and name with `"arguments": ""`, then the arguments), and the last frame is
  `delta: {"content": ""}` with the finish reason, `usage` and `timings`, followed by `data: [DONE]`. With
  `stream_options.include_usage` every other frame carries `"usage": null`; without it they carry no `usage` field.

## `/v1/messages` responses
- Message: `id` (`msg_qwen4_<n>`), `type: "message"`, `role: "assistant"`, `model`, `content`, `stop_reason`
  (`end_turn`, `max_tokens`, `stop_sequence`, `tool_use`), `stop_sequence` and `usage`.
- Content blocks: `thinking` (`thinking`, `signature: "strata8gb"`; this server cannot sign), `text`, `tool_use`
  (`id` = `toolu_` + 24 hex, or `toolu_r` + 24 hex when the turn reasoned, `name`, `input`).
- `usage`: `input_tokens`, `cache_creation_input_tokens: 0`, `cache_read_input_tokens: 0`, `output_tokens`,
  `output_tokens_details: {thinking_tokens}` when thinking was enabled, `service_tier: "standard"`.
- Stream: `message_start` (the message with no content, `stop_reason: null`, `stop_sequence: null`, usage with
  `output_tokens: 0`), one `ping`, then per block `content_block_start`, its deltas (`thinking_delta`,
  `signature_delta`, `text_delta`, `input_json_delta`), `content_block_stop`, then `message_delta` whose `usage` is
  the whole usage object with the final `output_tokens`, then `message_stop`. There is no `data: [DONE]`.

## The scanner, when a call sits inside the reasoning
The model writes its calls after the close tag. Two additions for the case where it does not: a complete
`<tool_call>...</tool_call>` that parses inside an open think block is emitted as a tool call when the generation ends
(the reasoning text stays as it is, and the finish reason is `tool_calls`), and the server logs
`a tool call inside the reasoning was not emitted` when it saw a call there and emitted none.

## What the tool-call parser tolerates
The model writes a call as the template asks. For its slips: a value written as a tag (`<parameter=Hangzhou>` on the
value's line) is the bare value; a missing `</parameter>` ends the value at the next parameter when the schema knows
that parameter's name (a value that merely mentions such a tag is kept whole); a missing `</function>` is fine; CRLF
line ends are fine; a JSON object inside `<tool_call>` is read too. After a finished call a sentence may follow
before the next `<tool_call>`: it is content, and the second call is read. More than 400 bytes of prose after a call
end the generation in that call. When an argument value still starts with the call markup, the engine log gets one
line with the model's raw text (`a tool call argument starts with markup`).

## DeepSeek behaviours that are not copied
- Dropping earlier turns' reasoning when a request has no `tools`: the template keeps it (`preserve_thinking`).
- The 400 for `tool_choice: required` or a named tool with thinking on, and the 422 for `type: "custom"`: accepted.
- Ignoring `temperature` in thinking mode: a temperature the request sends is used; only the default follows the
  model card.
- Server tools, deferred tool loading, `tool_addition` loading, files, web search and the Responses API: the server
  tools are not offered to the model and a `tool_reference` is dropped, because the model cannot call them here.
