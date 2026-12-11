# Thinking and tool calls on the Qwen4 server's two APIs (issues #106, #110 and #115)

What `POST /v1/chat/completions` (OpenAI format) and `POST /v1/messages` (Anthropic format) accept and return, after
copying DeepSeek's API as documented on 6 Dec 2026:
<https://api-docs.deepseek.com/guides/thinking_mode>, <https://api-docs.deepseek.com/guides/anthropic_api>,
<https://api-docs.deepseek.com/api/create-chat-completion>, <https://api-docs.deepseek.com/api/create-message>.
Since issue #115 the server also refuses any earlier assistant turn whose reasoning is dropped, and its sampling
defaults are the Qwen4-35B-A3B model card's.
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

## `spec.drafts`: the drafts a step of this request (this server's addition, issue #120)
Both `/v1/chat/completions` and `/v1/messages` take `"spec": {"drafts": N}`: how many MTP drafts a step of this request
chains, when the server runs with `--mtp`. N goes from 1 to the process's `--mtp-drafts` (or `QWEN4_MTP_DRAFTS`), and the
field can only lower that: the snapshot rows of a step are VRAM allocated when the model loads. Absent, null or equal to
the process value: the process value, as before. `1` is the one-draft path. A value above the process value, below 1, or
not an integer is a 400, `invalid_request_error`, in the error shape of the API the request belongs to:
- `spec.drafts 8: above the 4 this process drafts a step (--mtp-drafts at load); a request can only lower it`
- `spec.drafts 0: must be 1 or more`
- `spec.drafts 2: MTP is off for this request (the server was started without --mtp, or the request's "mtp" is false)`

Any other key of `spec` is ignored. No response changes: nothing of the field is echoed back, and the engine log's
request line gets `; spec.drafts N a step` when the field lowered the count. `POST /v1/completions` ignores the field.

## The reasoning of every earlier assistant turn is passed back, or the turn is refused
DeepSeek answers 400 when a request in thinking mode passes back an assistant turn without its reasoning: the omission
changes the prompt of every later turn, so a prefix cache breaks and context the model was trained to keep is lost (the
Qwen template keeps earlier reasoning, `preserve_thinking`). This server refuses every such omission — with tools and
without, tool-call turns and plain text turns — and nothing that does not change the prompt.

Two things tell the server that a turn was produced with thinking on:
1. **A marked tool call.** A tool call the server produced on a turn **with non-empty reasoning** gets the id `call_r` +
   24 hex (Messages: `toolu_r` + 24 hex); every other call keeps today's id (`call_` / `toolu_` + 24 hex). Ids are
   opaque to clients and come back unchanged with the tool results (issue #110).
2. **A remembered text turn.** A text turn has no id, so the server remembers it: after an answer made with thinking on
   that has **no tool call** and a non-empty reasoning it stores the turn's key, at most 4096 keys, oldest first
   (issue #115). The key is a 64-bit digest of the message right before the turn and of the turn's own text (trimmed),
   computed from the same normalised message list on both sides; reasoning fields are never part of it. A client that
   changed the earlier history, a restarted server, an evicted entry: all mean "not remembered", which passes.

A request whose thinking is on gets a 400, `invalid_request_error`, whenever one of those turns comes back without its
reasoning — `reasoning_content` or the `reasoning` alias (either is enough; an opening think block at the start of
`content` counts as before), or on Messages a `thinking` block with text or a `redacted_thinking` block (a client passing
back what it could not decode):
- chat completions: `messages.{i}: reasoning_content is missing. This assistant turn was produced with thinking on, so
  its reasoning must be passed back: send the message as the response gave it, reasoning_content included.`
- Messages: `messages.{i}.content: the thinking block is missing. This assistant turn was produced with thinking on, so
  pass back the assistant's complete content, the thinking block included.`
  `{i}` is the index in the request's own `messages`; the Messages conversion keeps it while it builds the shared list
  (one request turn can build several of its messages).

**A turn that reasoned nothing always passes.** The model sometimes answers without thinking ("the model may judge a
task simple enough to answer directly without thinking"), and OpenCode, measured on 6 Dec, leaves `reasoning_content`
out exactly then. Such a turn carries no marker and is never stored, so it is never refused; an empty reasoning changes
nothing in the prompt either (the template writes the same empty think block for it).

Not refused: calls with today's ids, any request whose thinking is off, and any turn the server does not remember. A
remembered turn that comes back with `reasoning_content: ""` is the omission itself and is refused; a turn that reasoned
nothing is never stored, so the empty reasoning a client leaves out for it is never asked for. `POST
/v1/messages/count_tokens` parses a body the same way and runs the same check.

Studio (before its own change) sends only `role` and `content` back, so its second message is refused until it passes the
reasoning too. Claude Code 2.1.326 and OpenCode 2.3.2 send it on plain text turns as well (measured on 6 Dec).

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
- DeepSeek's 400 fires in a request that carries `tools`; here it fires in every request whose thinking is on, and a
  text turn that reasoned is recognised by the server's own table of keys (issue #115) instead of a per-response id.
- The 400 for `tool_choice: required` or a named tool with thinking on, and the 422 for `type: "custom"`: accepted.
- Ignoring `temperature` in thinking mode: a temperature the request sends is used; only the default follows the
  model card.
- Server tools, deferred tool loading, `tool_addition` loading, files, web search and the Responses API: the server
  tools are not offered to the model and a `tool_reference` is dropped, because the model cannot call them here.
