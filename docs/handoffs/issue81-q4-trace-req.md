# Issues #81 and #120: the routing trace (`QWEN4_TRACE`) and the drafts of a step as a request field

Branch `wt/q4-trace-req`, base `wt/issue120-mtp-drafts` `934dcfb`. Worker-measured numbers: none on a GPU (no hardware in
this worktree). What ran on the Mac is under "Measured vs inferred".

The line: `d 12 19 0 812 7 4501 33 900 12 77 5 1 0 1 1 0 1 1 1` is row 0 of layer 19 of the decode step at position 12;
`p 512 19 7 812 7 4501 33 900 12 77 5 1 0 1 1 0 1 1 1` is row 7 of the prompt chunk that starts at 512: kind, position,
layer, row, the 8 expert ids in rank order, a hit flag for each (1: in the VRAM store when the layer looked it up).

## Decisions
- **The kind comes from the position.** `begin(prompt_len)` runs before the prompt on both paths: a pass that starts
  before the end of the prompt is `p`, a later one `d`. The hooks pass only the pass's `State.pos`.
- **Hook 1's flag is the table the kernels read** (`snap[e] != 0`), once for all the pairs. **Hook 2's is what the
  store answered each pair** (`peek` before `QWEN4_FAKE_HIT`, or a slot taken now): an expert an earlier row of the
  pass brought in is a hit for a later one.
- **A prompt chunk is as wide as `--chunk`**: `r_moe` keeps its flags in a buffer of the pass's size, allocated only
  for a traced pass. The MTP block is not traced (draft rows, several calls that restart at row 0).
- **64 KB buffered** (a stopped engine is a hard kill). A failed write or an unopenable file ends the trace with one
  log line; the engine goes on.
- **A server's requests append to one file and their positions start over.** No marker line: each `flush` logs what
  it wrote, and `scripts/route_trace.py` groups passes by order. It is part of the proof: the prompt rows a chunk,
  the decode rows by row of the window, an `all` row for the engine's own count.
- **`spec.drafts` is parsed in `qwen4_api.rs` (`spec_drafts`) and checked in `handle_job`**; the parsers' signatures
  stay. `count_tokens` and `POST /v1/completions` do not read it.
- **The ceiling is 0 when MTP cannot run** (no `--mtp`, or the request's `"mtp": false`): a 400, never a silent run.
  **The engine clamps too**: `mtp_chain_generate` takes `dmax.min(mtp_drafts_n())`.
- **The request log line names a lowered count** (`; spec.drafts N a step`) only when the field lowered it.

## Measured vs inferred
- Measured on this Mac (7 Dec): `cargo check --target x86_64-pc-windows-msvc --tests` 0 errors, the base's 16 warnings;
  3 unit tests of `src/qwen4_trace.rs` through a scratch crate that includes it by path; `apitest` 80 passed (76 of the
  base, 4 new); `scripts/route_trace.py` equals a brute-force count on a 6,108-line file (three requests whose
  positions start over, uneven chunks, windows of 1, 2 and 5 rows) and reads a 10 MB one in 0.4 s.
- Read from the code: `prefill_lm2` never calls `r_moe` or `step_fast2`. Inferred: the lines a real run writes.

## Untested risks
- **The hooks never ran.** Check against the engine's own count: on the 4K prompt with no MTP or one draft (no `p`
  rows), the reader's `all` row is 100 minus the run's `expert cache: ... hit`.
- **The layer-major prefill has no hook**: a prompt of 2048 tokens or more (256 on the server) leaves no `p` row.
  `QWEN4_NO_LM=1` sends it through the chunks, at 40 lines a token (4K: 164,000 lines, about 10 MB).
- **Three or more rows take `r_moe`**, where a miss is a copy into VRAM, not a CPU expert: a 0 means "copied" there.
- **A client sending a top-level `spec` that is not an object now gets a 400** (none recorded does).
- **`drafts: 1` on a process loaded with `--mtp-drafts 4`** runs the one-draft path with that load's expert slots.
- **A request that fails mid-generation leaves its lines unflushed** until the next request ends.

## Next step
One trace run per shape on the 4K prompt (`--no-mtp`, `--mtp`, `--mtp-drafts 2`, `--mtp-drafts 4`; 256 tokens,
temperature 0.6) and the reader on each: row 1's `new/step` against the about 40 misses that 3 ms allows.
