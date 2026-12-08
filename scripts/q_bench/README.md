# q_bench: the decode speed of the Qwen4 server on every kind of work

`q_bench.py` sends fixed prompts to the Qwen4 server of strata8gb (`--qwen4 <model> --serve`) and collects what the
server reports of every request: decode speed, prefill speed, and the drafter's counters. Every request runs at
temperature 0.6 with sampling on. Several settings of the speculative drafter (the "arms") share one engine start.

| File | What it is |
| --- | --- |
| `q_bench.py` | the bench. Standard library only; run on Python 3.9, 3.13 and 3.14. `--selftest` holds a fake engine. |
| `prompts.json` | 21 fixed prompts, three in each of seven kinds. |
| `README.md` | this file. |
| `.gitignore` | keeps the result files (`bench_results.json*`) and `__pycache__/` out of the repository. |

The field names are the engine's own, read from `src/qwen4_api.rs` and `src/qwen4_serve.rs` of the repository.

## Run it on the PC

1. Start a test engine on a port of its own, not the owner's server (8080 and 8092). The flags are those of the live
   server plus the port and the draft limit:

       strata8gb.exe --qwen4 <model.gguf> --serve --host 127.0.0.1 --port 8093 --ctx 65536 --mtp --mtp-drafts 7 --kv q8_0

   `--mtp-drafts 7` (or the environment variable `QWEN4_MTP_DRAFTS=7`) is the most a request may ask for: a request
   can only lower it. An engine started without it drafts 1 a step, and the bench stops before measuring arm 2 or 7.
   The request field `spec` exists on the branch that carries it for issue 120 (`wt/q4-trace-req` when this was
   written); an engine of master ignores it. The bench finds out in two one-token requests whether the engine has
   the field, and stops with the reason when it has not.

2. Look at the plan first (nothing is sent):

       C:\Python313\python.exe q_bench.py --port 8093 --arms 1,2,7 --dry-run

3. Measure:

       C:\Python313\python.exe q_bench.py --port 8093 --arms 1,2,7 --out r1.json

   The result file is written after every request, so a run that is stopped (Ctrl+C, or the owner's guard) keeps
   what it measured. A second run needs another `--out`, or `--overwrite`.

4. Look at the table at the end of the output, or at the `table` and `summary` of the JSON file.

The bench has no guard of its own: it does not watch the charger, the temperatures or the time. It runs inside the
owner's window, under the owner's rules (one window, three minutes at most, the engine back inside it, the CPU under
72 C first). To stop it from another machine, end the Python process; the engine finishes the request it has.

Pointing it at the owner's server works, because the server's API is the same, and sends it every prompt of the plan
one after the other. Use a port of a test engine.

## How long a run is

One pass is 24 requests (the three tool_call prompts go out thinking off and thinking on). These are the most
completion tokens one arm can ask for, when every answer runs to its `max_tokens`:

| kinds | requests | tokens |
| --- | --- | --- |
| prose, thinking, code, agent_edit (4 x 3 at 512) | 12 | 6,144 |
| chat, json (2 x 3 at 256) | 6 | 1,536 |
| tool_call (6 at 256) | 6 | 1,536 |
| all seven | 24 | 9,216 |

`--arms 1,2,7` on everything is 27,648 tokens, about 9 minutes of decode at 50 tok/s, 23 minutes at 20 tok/s. The
chat, json and tool_call answers usually end before their limit, so they take less. To fit a window: `--kinds`,
`--limit` (so many prompts of each kind) and `--max-tokens-cap`. `--arms 1,2,7 --limit 1` is 9,216 tokens; `--arms
1,7 --kinds prose,code --limit 2` is 4,096. The plan line of the output gives the count before anything is sent,
with the decode estimate at 50 tok/s and at 20 tok/s, the slow case. A full pass of every kind in three arms does
not fit in three minutes even at 50 tok/s; at 20 tok/s (what an 8-position check measured on this PC) the one that
fits is `--kinds prose --arms 1,2,7 --limit 2`: 3,072 tokens, about 154 s.

## Arms

| `--arms` | What is sent | What the engine does |
| --- | --- | --- |
| `0` | no `spec` field | its own setting: `--mtp-drafts` at load, 1 by default |
| `1` to `7` | `"spec": {"drafts": N}` | N drafts a step, when the engine was started with at least N |
| `off` | `"mtp": false` | no drafter: the baseline every speedup is measured against |

The arms of one request go out back to back (`--order prompt`, the default), so the card's clock dropping under heat
bears on every arm alike. With `--repeat 2` the second pass runs the arms in reverse, so each arm gets a first and a
last place.

Two properties of one engine bear on the comparison:

- The expert store in VRAM is not reset between requests (`reset_state` clears the state of the sequence only). The
  second arm on a prompt finds experts that the first one brought in, so it starts faster: little for 512 tokens,
  a few per cent for a short chat answer. `--repeat 2` turns the order around, and `--warm-prompt 16` sends an
  uncounted request of 16 tokens before each request's arms, so that the first arm starts as warm as the others
  (384 tokens more on a pass).
- The snapshot rows of the longest draft are taken from the expert store when the engine loads (about 35 slots a
  row; 1,720 slots were left with 8 rows on 7 Dec, against 1,929 in the one-draft runs of 6 Dec). Every arm of an
  engine started with `--mtp-drafts 7` runs with that smaller store, the arm 1 included. Compare arms with each
  other on one engine, not with a number taken on an engine started with another limit. The `server:` line of the
  output names the slots.

Before the first measured request the bench asks the engine for `spec.drafts 0` (never valid) and `spec.drafts 8`
(above any limit). The refusals tell it that the field exists and what the engine's limit is. When an arm asks for
more than that, or the engine does not know the field, the bench stops and says what to do. `--force` runs anyway:
then a request that gets a 400 whose message names the spec field is sent again without it and recorded with
`spec_ok` false, counted under its arm and left out of the arm's means. A 400 about anything else — for example the
engine's refusal of a turn that drops its reasoning, or a message in which the letters of `spec` sit inside another
word, such as *inspect* — is a failed request like any other: nothing is sent again, the row keeps the engine's
message, and the run goes on. An engine that ignores the field answers 200 to everything; such a
run measures the server's own setting under every arm name, and the output says so twice.

## What every request carries

    {"model": "qwen4-35b-a3b", "messages": [...], "reasoning_effort": "off", "temperature": 0.6, "top_p": 0.95,
     "top_k": 20, "max_tokens": 256, "seed": 10895915, "stream": false, "spec": {"drafts": 2}}

plus `tools` for the tool_call prompts, `mtp: false` for the arm off, and nothing else. `--dump-body chat_2 --arms 2`
prints a body exactly as it is sent. `POST /v1/chat/completions`, one new connection per request.

`reasoning_effort` is the engine's own word: `off` for prose, chat, code and json; `high` for thinking and
agent_edit; both for tool_call. A request that named no effort would run with thinking on (`high` is the server's
default since issue 106), so the word is always sent.

The sampling values the request does not send are the model card's, by mode. One of them differs between the modes:
`presence_penalty` is 1.5 with thinking off and 0 with it on. `--presence 0` sends a value of your own when the kinds
should differ in nothing but the effort.

## The output

One line per request:

     #  request                  arm  eff    max   ctok  decode_ms    tok/s    kept  accept  acc/drafted  prefill_ms   ptok  pre tok/s  finish   note
     1  prose_1                    1  off    512    512     9980.1    51.30   1.742   0.583    295/506       410.2    388      945.9  length

| column | meaning |
| --- | --- |
| `arm`, `eff` | the arm and the reasoning effort of the request |
| `max`, `ctok` | `max_tokens` sent, and `usage.completion_tokens` of the answer |
| `decode_ms` | `timings.decode_ms`: the engine's own decode time |
| `tok/s` | completion tokens over decode seconds |
| `kept` | tokens kept a pass: completion tokens over (completion tokens minus accepted), when `drafted` is above 0 |
| `accept` | acceptance: accepted over drafted |
| `acc/drafted` | `timings.dflash2_accepted` / `timings.dflash2_drafted` |
| `prefill_ms`, `ptok`, `pre tok/s` | `timings.prefill_ms`, `usage.prompt_tokens`, prompt tokens over prefill seconds |
| `finish` | `finish_reason`: `stop`, `length` or `tool_calls` |
| `note` | how much of the answer was reasoning, how many tool calls it made; that it fell back; what went wrong |

A failed request keeps the engine's message in its note and has no numbers. After one that failed with no answer or
with a 5xx — the warm-up included — the bench asks `GET /v1/kv/status` until the engine says it is idle (up to
`--timeout` s, 15 s at least) before the next request goes in: the engine may still be generating for a client that
is gone. A number in an answer that is not finite (`NaN`, `Infinity`) reads as no number, so such a request is
reported as failed and the run and its table go on.

`dflash2_drafted` and `dflash2_accepted` are the counters of the MTP drafter under the engine's DFlash2 names. With
one draft a step, `drafted` is the number of passes. With a chain it is the positions the passes tested: each pass
tests its drafts up to the first one refused. A pass commits one certain token plus the drafts it accepted, so
completion tokens minus accepted is the number of passes, give or take the one at each end of the generation.

Then the table, by kind and arm, over the requests that ran as asked:

| column | meaning |
| --- | --- |
| `n`, `fell`, `err` | requests measured, requests that fell back (not averaged), requests that failed |
| `tok/s` | mean of the per-request `tok/s` |
| `kept/pass` | mean of the per-request tokens kept a pass |
| `accept` | the sum of accepted over the sum of drafted |
| `prefill tok/s` | mean of the per-request prefill speed |
| `req tok/s` | completion tokens over prefill plus decode seconds: the whole request, as the engine times it |

tool_call gets one line for the kind and one per effort. The last block has one line per arm: the mean of the kind
means, a kind with two efforts counted once, so that each kind weighs the same.

After the table comes the engine's own line (from `GET /v1/kv/status`) for the first request of each arm. It is the
proof of the arm: `spec.drafts 2 a step` is on it when the request lowered the count.

## The JSON file

`rows` holds one object per request with everything above and more: `rid` (the prompt, with its effort when it has
two), `kind`, `arm`, `drafts`, `sent_spec`, `spec_ok`, `first_status`, `first_error`, `status`, `error`, `wall_ms`
(the whole call, as the bench timed it), `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `prefill_ms`,
`decode_ms`, `drafted`, `accepted`, `tok_s`, `kept_per_pass`, `acceptance`, `prefill_tok_s`, `req_tok_s`,
`finish_reason`, `server_line`. `summary` holds the table's numbers (`by_kind`, `by_arm`), `table` its text, `spec`
what the probes found, `server` the status at the start, and `args` and `prompts_file` (with the file's sha256) what
was run.

Exit codes: 0 every request answered as asked; 1 some failed and the run went on; 2 nothing was measured (no engine,
an arm the engine cannot run, a bad argument); 3 stopped after `--max-failures` failed requests in a row; 130 Ctrl+C.

## Comparing two runs

The prompts are fixed. A prompt keeps its words, its `max_tokens`, its effort and its seed (`prompts.json` carries
them), so two runs with the same arms send the same bytes, and a difference in the numbers is a difference in the
engine, not in what it was asked. The JSON file names the prompts file's hash: two files with one hash asked the
same things. The output of the model is not held fixed across arms: a drafter changes how many random numbers a step
draws, so the texts differ between arms and the lengths differ where an answer ends by itself. Compare arms by
kind, and give each arm more than one request.

A new prompts file is a new bench: give it its own results, and do not mix its numbers with runs of another.

## Arguments

| argument | default | |
| --- | --- | --- |
| `--port`, `--host` | `8093`, `127.0.0.1` | the engine |
| `--arms` | `1,2,7` | `0`, `1` to `7`, `off`, separated by commas |
| `--temp` | `0.6` | the temperature of every request |
| `--kinds` | `all` | `prose,thinking,chat,code,json,tool_call,agent_edit`, or some of them |
| `--repeat` | `1` | passes over the whole plan; every second pass runs the arms in reverse |
| `--max-tokens-cap` | none | lowers every `max_tokens` to at most this |
| `--out` | `bench_results.json` | the result file, in the working folder |
| `--timeout` | `600` | seconds a request may take |
| `--wait` | `0` | seconds to wait for an engine that is still loading |
| `--order` | `prompt` | `prompt`: each request's arms back to back; `arm`: one arm after the other |
| `--limit` | none | at most so many prompts of each kind |
| `--presence` | not sent | a `presence_penalty` of your own |
| `--warmup` | `32` | tokens of one uncounted request before the first measured one; `0` for none |
| `--warm-prompt` | `0` | tokens of one uncounted request before each request's arms (only with `--order prompt`) |
| `--pause` | `0` | seconds between two requests |
| `--max-failures` | `3` | stop after so many failed requests in a row |
| `--dry-run` | | print the plan, send nothing |
| `--dump-body REQUEST` | | print a request body (for example `chat_2`, `tool_call_1/high`), send nothing |
| `--overwrite` | | replace an existing result file |
| `--force` | | run although the engine cannot do what the arms ask |
| `--selftest` | | run the whole bench against a fake engine in a thread and check every number |
| `--prompts` | `prompts.json` next to the script | another prompts file |

## The selftest

    C:\Python313\python.exe q_bench.py --selftest

It starts fake engines (an `http.server` in a thread) that answer in the engine's format, with numbers made up from
each request, and runs the whole bench against them: every kind, three arms, `max_tokens` capped at 32. It then
checks the request bodies, every number of every row against the answer the engine gave, the means of the table
against a second computation, the table text, the probes and the 400 fallback, a 400 that is not about the spec
field, counts of `NaN` and `Infinity`, a warm-up answered with a 500 (the bench waits for an idle engine), failed
requests, timeouts, the arguments, the plan, and `prompts.json` itself. Exit code 0 when everything holds. It needs
no engine and no GPU.
