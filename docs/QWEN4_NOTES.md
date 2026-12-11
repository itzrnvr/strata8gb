# Qwen4-35B-A3B on the RTX 3070 Ti Laptop: state, serving, and what was tried (issue #81)

Hardware: RTX 3070 Ti Laptop (8 GB, 95 W cap, PCIe 4.0 x8), Ryzen 7 6800H (8 cores), 31 GB DDR5-4800.
Model: `Qwen4-35B-A3B-abliterated-Mix-33G.gguf`. It is a mix of formats:

- routed experts: IQ4_XS, Q4_K and Q5_K (the MTP layer is Q5_K);
- dense weights: Q8_0;
- output head: Q6_K;
- token and PLE embeddings: IQ4_NL.

CUDA graphs are off.

## Current numbers (6 Dec 2026, master after PR #90 and this change)

| What | Result |
|---|---|
| Fresh prefill, 9,098 tokens, no MTP | 4.45 s (2,044 tok/s) |
| Fresh prefill, 9,098 tokens, `--mtp` | 4.87 s (1,870 tok/s); before PR #87: 44.8 s |
| Decode, 9K prompt, `--mtp` | 56-61 tok/s (average about 59) |
| Decode, short prompt, `--mtp` | 55-58 tok/s |
| Prompt-cache restore, 9K / 116.5K | 0.15 s / 1.6 s |
| Long context | needles exact at 9K, 27.7K, 58K and 116.5K |

Targets still open: 4-5K tok/s fresh prefill, 60+ tok/s decode on every run.

## Serving (OpenAI-compatible API and the Strata Studio web UI)

```
strata8gb --qwen4 <model.gguf> --serve [--host 127.0.0.1] [--port 8092] [--api-key KEY] --ctx 500000 --mtp --kv q8_0
```

- `--mtp` turns the block on and drafts one token a step (the default, unchanged). `--mtp-drafts N` (1 to 7, default 1;
  `QWEN4_MTP_DRAFTS` overrides the flag, `QWEN4_MTP_PMIN` stops the chain at a low draft probability) chains the block's
  own output for up to N drafts and verifies them in one window of N + 1 rows (issue #120). A draft beyond the first takes
  one snapshot row (65.9 MB of recurrent state and 0.3 MB of PLE history) out of the MTP share of the VRAM budget; with 2
  or more the `MTP:` line also prints the drafts a step, the acceptance of each draft position and the rollback time.
  `QWEN4_MTP_MARGIN` applies to the one-draft path only. On the server a chat or Messages request lowers the count for
  itself with `"spec": {"drafts": N}` (1 to the process value; more is a 400), so one binary can be swept
  (`docs/qwen4-api-format.md`).
- `QWEN4_COMMIT=1` (off by default; issue #81): a verify window keeps the state before its first row only, and a rejected
  draft is undone by running the kept rows again, so every draft count takes one snapshot row in all and about 1.5 MB a
  window row for the replay's inputs (11.9 MB at 8 rows). The `MTP:` line then ends with `commit replayed N steps (M rows)`,
  and its rollback time holds the replay. `QWEN4_GEN_IDS` makes a command-line run print the ids it generated with a hash.
- `QWEN4_COMMIT_CHECK=1` is the commit with its check on the card: the window keeps the snapshots as well (slot 0 the state
  before the window, one slot a row above it), and every commit compares the state it replayed with the snapshot of the row it
  kept. A command-line run ends with `[qwen4] QWEN4_COMMIT_CHECK: N commits compared ..., D of them differ`. A test setting: it
  takes a snapshot row more than before issue #81 and gives none back.
- `QWEN4_TRACE=<file>` (the command line and the server) appends the routing trace of the expert store: one line a
  row, a layer and a pass, `<kind> <pos> <layer> <row> <8 expert ids> <8 hit flags>` (a flag is 1 when the expert was
  in VRAM when the layer looked the pair up). `kind` is `p` for the row of a prompt chunk (`pos`: its first token) and
  `d` for the row of a decode step (`pos`: the window's; row 0 is the certain token). The 40 trunk layers only; the
  MTP block leaves no line. The chunked prefill is traced. The layer-major one (a prompt of 2048 tokens or more, 256
  on the server) never reaches the two hooks: `QWEN4_NO_LM=1` sends a long prompt through the chunks instead (40
  lines a token). At the end of a generation (of every server request) the log says `routing trace: ...`; a server's
  requests all append to the one file and their positions start over. `python scripts/route_trace.py <file>` prints
  the prompt rows a chunk and the decode rows by row of the window (issue #81).

- Endpoints:
  - `GET /health` and `GET /v1/kv/status`: status, busy flag, counters, last request timing;
  - `GET /v1/models`;
  - `POST /v1/chat/completions`: streams with `"stream": true` (SSE).
- Each request starts from a fresh state. There is no prefix reuse across requests yet, so every turn re-reads the whole conversation.
- Thinking is on by default at effort `high`, as the model card and DeepSeek's API have it (issue #106; before it was off). `"reasoning_effort": "off"`, `"thinking": {"type": "disabled"}` or `"enable_thinking": false` turns it off; `QWEN4_EFFORT_DEFAULT` in the engine's environment names the level of a request that says nothing. Reasoning comes back in `reasoning_content`, the answer in `content`.
- The prompt follows the model's own chat template (GGUF `tokenizer.chat_template`): tools, tool calls, tool results and reasoning are replayed as the template writes them (issues #103 and #106, `docs/qwen4-api-format.md`). No media: an image is a placeholder.
- `scripts/qwen4_serve.ps1` starts the server with a watchdog. It stops the engine at CPU 88 C, GPU 83 C, or when the charger has been gone for more than 3 s.
- `scripts/qwen4_studio.cmd` starts the Studio proxy on port 8080 in external-engine mode (`STRATA_EXTERNAL_ENGINE=1`). In that mode the proxy only forwards to the engine on 8092. It never starts, restarts or stops an engine.

### 500K context on this PC

| K/V format | Pinned host RAM | Decode on short chats |
|---|---|---|
| f16 (lossless) | 11.3 GB | 11-18 tok/s; free RAM fell to 0.15 GB |
| q8_0 | 6.0 GB | 22-48 tok/s |

The 18.3 GB of routed experts must stay in RAM for the CPU expert path. Pinned K/V pushes those pages out, so the CPU experts page from the SSD. A profile at 500K shows the GPU waiting 2.26 s for CPU experts, against 0.52 s at 16K. The GPU kernels cost the same at 16K and 500K. A context of about 256K with q8_0 K/V should keep full decode speed.

## Known issues

- **Per-layer K/V staging in the layer-major prefill breaks the second and later prefills in one process.** This happens with q8_0 K/V and host K/V: the reply is `!!!!`. The first prefill in a process is correct. With `QWEN4_NO_KVSTAGE=1` every request is correct, and prefill speed at 32K is about the same (1,772-1,780 vs 1,775-1,810 tok/s). Zeroing the staging cells did not fix it, and neither did zeroing the whole prefill scratch region. The server script sets `QWEN4_NO_KVSTAGE=1`. Root cause: not found yet.
- Prompts under 256 tokens use the chunked path. It copies missed experts into VRAM synchronously, so a 35-token prompt takes about 1 s.
- With MTP, `--expert-cache-gb` defaults to about 3.6 GB. The MTP layer's experts have their own 96-slot cache, filled by a synchronous copy. Once in six runs this stalled a draft step at 12 ms.

## What was tried and did not work (measured on this PC)

| Idea | Result |
|---|---|
| Expert GEMM with the dense GEMM's tiling (`q4_moe_mma5`: 128 tokens x 128 outputs, 32x64 a warp) | bit-identical, slower: gate/up 1,512 vs 1,442 us, down 965 vs 732 us (8,192 rows) |
| Expert GEMM: tensor-core MMAs of both k-blocks first, then the scaling (`mma3p`) | bit-identical, slower: 1,910 us at 167 registers; 1,480 vs 1,422 us at 128 registers. The kernel is limited by instruction issue, not latency. |
| Earlier GEMM variants (`mma6`, `mma7`, `x5` per-256 activation scaling) | all slower than `mma3`. `x5`: 1,847 vs 1,425 us. Per-256 activation scaling still needs an integer multiply per output per 32-value block. |
| Router GEMM batched over a whole super-chunk | not bit-identical: the F32 GEMM split-K changes with the token count. Kept exact, the gain is about 35 ms of a 9K prompt. |
| Software prefetch of the next weight row in the CPU expert loops | no gain: 785-833 vs 785-790 us for 16-expert calls |
| Expert weights pre-loaded into the CPU's L3 | only 11-24% faster per call: the CPU experts are compute-bound, not DRAM-bound |
| IQ4_XS CPU dot with one 32-byte load per block pair, permuted activations and in-register scales | bit-identical, no faster: 98 vs 99 ns per 2,048-wide row |
| 10, 12 or 16 CPU expert threads | within noise; 16 threads halved decode |
| LFU expert-cache eviction | within noise |
| GPU-side sharing of expert reads across the two verify tokens (`QWEN4_VERIFY_SHARE_EXPERTS`) | within noise (25.2 vs 25.6 ms per verify step) |
| MTP-layer missed experts on the CPU (`QWEN4_MTP_CPU=1`) | faster with promotion off (draft 2.3 -> 1.9 ms), slower in normal runs (2.7-2.9 vs 2.1-2.2 ms). Opt-in only. |
| ... the same with a background fill of the MTP expert cache | parity with the default; the host copy is on the critical path. Not kept. |
| Router host export moved after its ticket | no change (33.6 us) |
| Integrated GPU (Radeon 680M, `gfx1035`, 6 CUs at 2.2 GHz) for expert GEMMs, via OpenCL | simple int8 kernel: 0.25 TOPS (RTX: 24 TOPS). A tuned kernel might reach 3-5 TOPS, which is at most a 10-15% prefill gain. |
| From the Codex round (PR #87): DMA overlap, direct activations, tensor-core GDN recurrence, MTP margin gate, matrix loads, fused block-cache lookup, compact workspace | kept behind flags; none beat the default |

## What did work (merged)

- PR #87:
  - MTP KV filled inside the layer-major prefill (44.8 s -> 4.87 s at 9K);
  - 32K-row draft head (draft 3.2 -> 2.2 ms);
  - CPU expert rows shared across verify tokens;
  - GDN fusion, persistent PLE reader, GPU embedding decode and promotion threshold 4 made defaults.
- PR #88: router weights read once for both verify tokens (35.0 -> 33.3 us a layer).
- PR #89: opt-in CPU experts for the MTP layer.
- PR #90: benchmark of the dense-style expert tile.
- This change: `--serve` mode, state reset between requests, external-engine mode for the Studio proxy.

## Why the remaining targets are hard on this PC

- **Prefill.** Expert and dense int8 GEMMs (2.5 s of 4.07 s of kernel time at 9K) are limited by instruction issue. The per-32 block scaling costs 3-4 FP32 instructions per output value per block: about as much issue time as the tensor-core MMA itself. Streaming all experts over PCIe 4.0 x8 (about 11.5 GB/s) takes about 2 s per super-chunk, a floor near 4,300 tok/s at 9K. Past about 20K tokens, prefill depends only on compute.
- **Decode.** Each verify step is about 15 ms of GPU work plus about 7 ms waiting for CPU-computed missed experts. The VRAM expert cache hit rate is about 42%.

## Next experiments (none needs other hardware)

1. Reduced-precision prefill GEMMs. Prompt results would change slightly, so this needs the owner's approval. It is the only route found to 4-5K tok/s on fresh prompts.
2. Root cause of the K/V staging bug. Then staging can go back on in server mode, where it matters past about 100K tokens.
3. Prefix reuse across server requests: keep the state when the new prompt extends the previous conversation.
4. K/V pinned in growing pieces instead of all at start-up, so a 500K server does not take RAM from the CPU experts until the context is used.
