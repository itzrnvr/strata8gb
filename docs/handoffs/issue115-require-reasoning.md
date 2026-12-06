# Issue #115 — the reasoning of every earlier assistant turn must come back

## Decisions
- One check, `check_reasoning`, on the unified list for both APIs and for `count_tokens` — replaces
  `check_chat_reasoning` / `check_messages_reasoning`; the old ones only saw marked tool-call turns in requests with tools.
- A text turn is recognised by a key the server remembers (`Remembered`, cap 4096, oldest leaves first): FNV-1a digest of
  role/text/tool-call id/name/arguments/`tool_call_id` of the message before it, plus its own text trimmed. Reasoning fields
  are never hashed, so a client that keeps or drops them hits the same key.
- The check takes a 4th argument `messages_api: bool` (not in the manager's signature): both 400 texts are the issue's, and
  the unified list does not say which API the request came from. One check, two wordings.
- The Messages conversion records `index_of` (a user turn with a tool_result and text builds two unified messages) and
  `reasoning_redacted` for a `redacted_thinking` block. The `system` field gets `NO_REQUEST_INDEX`.
- The server stores a key after an answer with thinking on, no tool call and a non-empty reasoning; `POST /v1/completions`
  stores nothing. The store condition lives in `qwen4_serve.rs` (decision 4), so it is not unit-tested.
- A turn that reasoned nothing is never marked and never stored: the OpenCode case (empty reasoning left out) still passes.

## Measured vs inferred
- Measured here: 76 unit tests (69 before), `cargo check --target x86_64-pc-windows-msvc --tests` clean, the 82 goldens
  still render byte for byte (no rendering code touched). Key equality between "the server stored it" and "the next request
  recomputes it" is a unit test, for every index of a list.
- Inferred: that Studio is the only client that drops text-turn reasoning (issue body says it sends role+content only);
  that Claude Code / OpenCode 2.3.2 still pass is from the 6 Dec capture, not re-run here.
- Not measured: no engine run, no HTTP round; nothing on the PC.

## Untested risks
- A client that reformats earlier turns (re-wrapped content parts, reordered arguments) changes the digest: the turn is then
  "not remembered" and passes — safe, but the rule silently stops applying for that client.
- `check_reasoning` hashes the whole history once per request in thinking mode (O(bytes)); on a 500K-token history this is
  milliseconds next to prefill, unmeasured.
- The Messages 400 index depends on `index_of` staying aligned with the unified list; it is filled from the list length, but
  a future conversion branch that builds messages outside `anthropic_parts`' loop would break it silently.
- Studio without the reasoning will now be refused on the second message of a thinking conversation (expected; its own
  change lands first).

## Next step
Run the live two-question check of acceptance criterion 2 on both APIs (drop the reasoning → 400; pass it → 200; an answer
that reasoned nothing → 200) and re-run Claude Code + OpenCode, then update issue #81's status with the numbers.
