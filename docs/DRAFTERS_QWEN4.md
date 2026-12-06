# Drafters for Qwen4-35B-A3B: DFlash2, DFly2, DMTP and the native MTP (6 Dec 2026, night)

The owner asked which drafter gives the most speed on every kind of work (prose, code, ...). This file holds what the
papers, the drafter files on Hugging Face and their cards say, next to what this PC measured before. **Nothing here was
measured on the PC with Qwen4 and DFlash2, DFly2 or DMTP.** The PC numbers are from earlier runs and say so. The choice
of a drafter is the owner's; it was still open when this file was written.

"Tokens kept a check" is the papers' accepted length: output tokens divided by check passes. A check pass is one run of
the big model over the certain token plus the drafts. Every drafter here is checked by the big model, so the output stays
the big model's own when the check is implemented as the papers say.

## 1. What each one is

| Drafter | Idea | File for this model | Runs today in |
| --- | --- | --- | --- |
| Native MTP | the model's own extra layer (`blk.40`) proposes one token; steps can be chained (issue 120) | inside the model file | this engine (one draft), llama.cpp, SGLang, vLLM |
| DFlash2 (arXiv 2602.06036) | a 5-layer block-diffusion net fills up to 7 tokens in one pass; it reads the big model's hidden states at 5 depths (layers 19, 23, 27, 31, 35) | official: `RadixArk/Qwen4-35B-A3B-Dflash2`, 395,158,784 parameters, BF16, 754 MB. Conversions: `linsonkurian/Qwen4-35B-A3B-Dflash2-GGUF` (BF16), `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF` (Q8_0, 431 MB) | SGLang (a build with the Qwen4 taps), basalt, NInfer. llama.cpp: one conversion's card gives the command (`--spec-type draft-dflash2 --spec-draft-n-max 7`), the other's says the Qwen4 support is not merged |
| DFly2 (Tencent Hunyuan, arXiv 2611.34776) | a block drafter with no memory of its own: it reads the big model's sparse-attention cache | community only: `shisuiki/Qwen4-35B-A3B-DFly2` (319M, 608 MB), `dymoo/Qwen4-35B-A3B-DFly2` (1.07B, archived) | custom vLLM forks |
| DMTP (arXiv 2611.37561) | the native MTP proposes the first token; its hidden state feeds a DFlash2-style net that drafts the rest | `Piggy12/Qwen4-35B-A3B-dmtp`, about 359M, BF16, 684 MB, safetensors | a fork of SGLang (`Sylvan820/sglang-dmtp`, PR 50270); its card says the public runtime's GPU validation is in progress |

The target (basalt's description of the file, the same as ours): 40 layers, 30 gated delta-net and 10 sparse attention,
hidden size 2,048, 4 hyper-connection streams, an n-gram table (PLE), 256 routed experts a layer (top-8) and one shared
expert, native context 1,048,576.

## 2. Tokens kept a check, on this model

### 2.1 DFlash2, the official file (card of `RadixArk/Qwen4-35B-A3B-Dflash2`)

Thinking on, temperature 1.0, top_p 0.95, top_k 20 (the server's sampling), 8 tokens a step, a 40,960-token serving
context, one GB300.

| Task | Calls | T=1.0 | greedy |
| --- | ---: | ---: | ---: |
| GSM8K | 1,319 | 5.535 | 5.800 |
| MATH-500 | 500 | 5.017 | 5.385 |
| AIME 2026 | 30 | 3.982 | 4.329 |
| HumanEval | 164 | 4.519 | 4.933 |
| MBPP | 257 | 4.521 | 4.817 |
| MT-Bench | 160 turns | 2.785 | 3.008 |
| all six pooled | 2,430 | 4.354 | 4.664 |
| SPEED-Bench coding prompts | 80 | 3.91 (3.88 to 3.94 over 5 runs) | |

The pooled row is more than half GSM8K (1,319 of the 2,430 calls). The card says these numbers do not hold at the full
context and that other harnesses give other numbers for the same file. The drafter was trained against an NVFP4 build of
the official model.

### 2.2 DFly2 against DFlash2 (card and eval files of `shisuiki/Qwen4-35B-A3B-DFly2`)

The tester ran its own DFly2 file on 32 calls a task (133,601 output tokens, 39,243 check passes; temperature 1.0,
top_p 0.95, top_k 20) and wrote RadixArk's published number for DFlash2 beside it. Same tasks and sampling, other tester
and other hardware.

| Task | DFlash2 (published) | DFly2 (this file) | difference |
| --- | ---: | ---: | ---: |
| GSM8K | 5.535 | 4.199 | -1.336 |
| MATH-500 | 5.017 | 4.402 | -0.615 |
| AIME 2026 | 3.982 | 3.409 | -0.573 |
| HumanEval | 4.519 | 3.913 | -0.606 |
| MBPP | 4.521 | 3.947 | -0.574 |
| MT-Bench | 2.785 | 2.286 | -0.499 |
| pooled (190 calls) | 4.354 | 3.404 | -0.950 |

Kept by draft position, DFly2 on MT-Bench: 55.6 %, 30.2 %, 17.5 %, 10.7 %, 6.8 %, 4.7 %, 3.1 %. On GSM8K: 81.0 %,
64.5 %, 52.0 %, 41.8 %, 33.4 %, 26.8 %, 21.4 %. Each further draft is kept less often; on chat the fourth and later
drafts are worth little.

Why DFly2 is weak on this model: a DFly2 drafter reads only the cache of the 10 attention layers, so it sees a quarter of
the model. The maker of the second file stopped it on 5 Dec 2026 for that reason ("blind to 75 % of Qwen4-35B-A3B") and
moved to DFlash-2 (card of `dymoo/Qwen4-35B-A3B-DFly2`). Its v2 file (a block of 6) kept 1.95 tokens a check at
temperature 1.0 over 8 prompts.

### 2.3 DMTP, the authors' file (card of `Piggy12/Qwen4-35B-A3B-dmtp`)

Public sets, per check: GSM8K 4.6154, MATH500 4.3418, HumanEval 3.8242, MBPP Sanitized 3.8757, AIME 2024 3.6266,
Alpaca 2.6194.

The authors' own suite (the chart in the card): Code 3.3362, Math 3.6357, MT-Bench 2.8351, General 2.7101, Reasoning
3.5343, Agent 4.1456, Long-horizon 3.7816, SWE 4.6537, Search 3.3430; the macro average is 3.5528. By input length:
4.0740 (0 to 32K), 4.0300 (32 to 64K), 4.1656 (64 to 128K), 4.2128 (128 to 256K).

The card does not state the sampling. On the four public sets that both cards report, this file is below the official
DFlash2 file: GSM8K 4.62 against 5.54, MATH-500 4.34 against 5.02, HumanEval 3.82 against 4.52, MBPP 3.88 against 4.52.
Other testers, so this is not one table, and no same-harness comparison of the two exists for this model.

In the paper, on other models, DMTP is above both: Qwen3.6-27B, non-thinking, Native MTP / DFlash2 / DMTP: GSM8K 4.373 /
4.595 / 5.371, MATH500 4.377 / 4.536 / 5.233, HumanEval 4.698 / 6.609 / 7.041, MT-Bench 3.599 / 3.535 / 4.052, Alpaca
3.529 / 2.990 / 3.643. On prose the native MTP is close to DMTP and ahead of DFlash2 there. With thinking on the same
model DMTP is 1 to 3 % above DFlash2.

The DMTP drafter is heavier than DFlash2's: one MTP call, then 5 layers with hyper-connections and M-RoPE (4 sliding
attention, 1 full attention).

### 2.4 Native MTP

- `shisuiki`'s card, same sampling, 3 steps (4 tokens a check): chat 2.442 at temperature 1.0 (2.47 greedy), raw text
  2.499 (2.889 greedy); by context length 2.23 to 2.70. The whole sample is 768 completion tokens: a hint, not a table.
- basalt, its own harness (2.5): 2.1 tokens a window on conversation, 3.5 on structured output, 1.6 on prose.
- This engine, 6 Dec, 4K prompt, one draft, temperature 0.7: 1.77 tokens a pass (measured; 64 % of the drafts accepted
  over 1,024 tokens).

### 2.5 Speed on one big GPU, MTP against DFlash2 (`jesdga95/basalt`, `docs/models/qwen4-35b-a3b.md`)

RTX 5090 at 400 W, `--kv int8`, a 262,144-token context, one request at a time, the second of two runs. Decode in tok/s.

| Test | MTP | no drafter | DFlash2 |
| --- | ---: | ---: | ---: |
| conversation | 474 | 310 | 500 |
| structured output | 666 | 319 | 1,028 |
| prose | 394 | 309 | 363 |
| prompt read, 16K tokens | 16,390 | 25,645 | not given |

Drafts kept: MTP 65 % on conversation (2.1 tokens a window), 74 % on structured output (3.5), 57 % on prose (1.6);
DFlash2 76 % (2.7), 97 % (7.4), 62 % (1.8).

Reading: where a check row is cheap, DFlash2 is far ahead on structured output and code, a little ahead on conversation,
and behind the MTP on prose. The MTP drafter also makes the prompt read 36 % slower.

### 2.6 The kind of file the server runs: abliterated, experts on the host (`SPK1337/Qwen4-35B-A3B-OrcaRouter-Abliterated-MTP-DFlash2-NInfer-v3`)

The server runs `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` (`docs/QWEN4_NOTES.md`): abliterated weights in a mix of formats.
The drafters were trained on the official model. One community test is close to that file: OrcaRouter's abliterated GGUF of
the same model in another container format, the official DFlash2 file at Q8_0, experts on the host with a 12,000 MiB
expert cache. RTX 4090, Ryzen 9 9950X3D, 64 GB RAM, one coding prompt of 36 tokens, up to 128 new tokens, one run each.

| Drafter | drafts | decode tok/s | prefill tok/s |
| --- | ---: | ---: | ---: |
| MTP | 3 | 148.6 | 294.6 |
| DFlash2 | 4 | 175.6 | 314.4 |
| DFlash2 | 6 (minimum p 0.6) | 184.2 | 303.3 |
| DFlash2 | 6, a 131,072-token context limit | 180.1 | 317.7 |

So the official drafter still gives a gain on an abliterated target with host experts: 18 to 24 % over the MTP on that
prompt. Acceptance is not reported. One prompt and one run each: a hint, not a table. Our file was not compared with
OrcaRouter's by hash.

## 3. What the numbers say

1. **DFlash2 with the official file is the strongest drafter that is published and ready for this model.** It is ahead
   of DFly2 on every task (2.2), ahead of the native MTP on code, math and structured output, and behind it on prose (2.5).
2. **DFly2 is not a candidate for this model**: weaker on every task, community files, and one maker moved to DFlash-2.
3. **DMTP is an idea to add later on top of DFlash2, not a better file today.** It is below DFlash2 on the four public
   sets both report (2.3), it is heavier, and its runtime is still being validated. Its paper's gain is on other models.
4. **Prose is the weak spot of every block drafter** (1.8 to 2.8 tokens a check); **structured output is the strong one**
   (4.5 to 7.4).

## 4. What decides the speed on this PC

### 4.1 Measured on the Qwen4 engine (6 Dec, 4K prompt)

A step costs 21.5 ms with one row and 30 ms with two, so a further row costs about 8.5 ms at today's expert-store hit
rates. With one draft the engine keeps 1.77 tokens a pass and runs at 58.0 tok/s (1,024 tokens). The profile: the CPU's
compute for missed experts is 4.6 ms a step with one row and 7 to 14 ms with two; attention is 7 to 8 %. The host waits
for the missed experts: the Qwen4 decode path has no background job for them (`QWEN4_PREFETCH` is for prefill).

From the logs of the same day (4K prompt, 256 tokens; `ROADMAP.md` has the table): one position a step is 21.5 ms = 6.4 ms
of CPU expert time (77 misses) + 5.5 ms waiting for the routing result + 1.8 ms of attention + 7.8 ms of everything else.
Two positions: 29.3 ms = 12.5 ms (173 misses) + 7.6 + 2.5 + 6.7. One miss costs 54 to 103 us, about 72 us in most. The
second position brought 96 misses. So 3 ms a position means at most about 40 new misses a position.

Two limits of these numbers. The profile's `gdn` line is never filled, so the GDN share of a step is not known (it sits in
"everything else"). And with 3 or more positions the engine takes another MoE path that copies each missing expert into
VRAM one by one and uses no CPU expert (`hybrid = t <= 2`, `src/qwen4.rs` on `wt/issue120-mtp-drafts` at 10394): an
8-row pass has never run on the hybrid path.

### 4.2 The arithmetic (illustrative: rows 3 to 8 were never measured)

Pass time = 21.5 ms + 8.5 ms x (rows - 1) + about 3 ms for the drafter (an assumption).

| | rows | tokens kept | pass | tok/s |
| --- | ---: | --- | ---: | ---: |
| today: MTP, one draft | 2 | 1.77 (measured) | 30 ms (measured) | 58 (measured) |
| DFlash2, chat | 8 | 2.79 | 84 ms | 33 |
| DFlash2, code | 8 | 4.52 | 84 ms | 54 |
| DFlash2, math | 8 | 5.02 to 5.54 | 84 ms | 60 to 66 |
| DFlash2, chat, at 3.5 ms a row | 8 | 2.79 | 49 ms | 57 |
| DFlash2, code, at 3.5 ms a row | 8 | 4.52 | 49 ms | 92 |
| DFlash2, math, at 3.5 ms a row | 8 | 5.3 | 49 ms | 108 |

At 8.5 ms a row DFlash2 loses on chat and is about level on code and math. It needs about 3.5 ms a row: under 3.4 to beat
58 tok/s on chat, under 3.6 to reach 90 tok/s on code.

### 4.3 What this PC showed with the other model (1 Dec, the Inkling path, `--no-graphs`)

`reference/polystrata-v3speed/session-analysis/V3_SPEED_LOG.md`, sections 9 to 11 (the same text is in
`session-analysis/V3_SPEED_LOG.md` of the control desk). Same card, Inkling-2-Mini v3.1, the DFlash2 pack, a 2K prompt,
512 cold tokens a run.

| Run | tok/s | experts in VRAM | wait for the CPU experts of the check rows |
| --- | ---: | ---: | ---: |
| no drafter (`p1_plain`) | 36.91 | 1,090 | 0 |
| DFlash2 as it was (`p1_base`) | 35.67 | 888 | 1.80 ms a token |
| + the drafter's memory out of the expert store's budget (`p1_full`) | 47.21 | 1,080 | 3.82 ms a token |
| + the CPU experts of several rows computed in the background (`bm_on`; 36.16 with it off) | 45.56 | 1,080 | 0.00 |

Three parts turned a loss into 23 to 28 % over plain:

1. The multi-row check path keeps the caches (section 9): a check with 2 to 8 rows had shrunk the expert cache, and a
   rollback had refilled the attention ring over PCIe.
2. The drafter's memory is not taken from the expert store (section 10: the selector codebooks in host RAM, a BF16 KV
   ring; 888 to 1,080 experts).
3. The CPU experts of the check rows run in the background job, not in a blocking wait (section 11).

Window 4 gave the same speed as window 8 in the cold 2K test (33.24 against 33.25 tok/s, section 9). In the 2,048-token
run of section 11 the first 512 tokens (the honest, non-repetitive window) ran at 50.21 tok/s.

Before those parts, at long context (28 Nov, graphs on): DFlash2 27.9 against 35.8 tok/s at 16K, 11.7 against 28.7 at
64K, 10.3 against 25.0 at 250K. After them it was not measured at long context; the log ends at section 11.

### 4.4 The draft width can be shorter than the training width

The DFlash paper (section 5.5.4) runs a drafter trained at 16 at 8: tokens kept fall from 6.33 to 5.09 on MATH-500, from
5.29 to 4.44 on HumanEval, from 3.50 to 3.18 on MT-Bench, one to two tenths. A short window keeps a little less and makes
the pass cheaper, so the width for this PC is a number to measure. This engine's DFlash2 drafter has `--max-draft N`
(1 to 7), `--draft-conf P` and the adaptive width.

## 5. What exists in this engine, and what the Qwen4 path lacks

Exists, written for the Inkling drafter (vocab 201,024, a 2,048 window): `src/main.rs` holds `Dflash2Drafter` (17206),
`draft_block` (17799), the speculative sampling (18018), the adaptive width (18139) and the options `--draft-model`,
`--draft-conf` and `--max-draft`. Reference code: `reference/polystrata/engine/src/core/dflash2.cpp`,
`kernels/cuda/dflash2.cu`, `tools/dflash2_pack.py` (safetensors to a DF2P pack), `include/strata/spec/window_rule.hpp`
(`--draft-conf`), `engine/src/poly/qwen35/q36_engine.cu` (`spec_step`, `commit`).

The Qwen4 drafter has another shape: vocab 248,320, window 2,048, hidden size 2,048, 16 query heads and 2 KV heads,
head dimension 128, FFN 6,144, five sliding layers, taps at the layers 19, 23, 27, 31, 35 (each one "as the next layer's
block input, the hyper-connection read's mixed rows", basalt).

What the Qwen4 path lacks:

1. The taps: the hidden states of those five layers for the accepted rows.
2. A pack of the RadixArk file (`tools/dflash2_pack.py`), or a loader for its safetensors or GGUF.
3. A rollback for 2 to 8 rows that costs no VRAM. Issue 120 keeps a snapshot a row: 65.9 MB recurrent and 0.30 MB PLE
   (`snap_row_bytes`; its load line reports the total for its rows, 131.73 MB for two), taken from the expert cache's
   budget, about 35 slots of 1.90 MB a row: 1,929 slots at one draft, 1,894 at two, about 1,720 at seven. PolyStrata's
   `commit(n_keep)` applies the recurrent update to the accepted rows only.
4. The drafter's memory outside the expert store's budget, and its ring holding its 2,048-token window at long context
   instead of one cell a context cell.
5. The three parts of 4.3 on the Qwen4 decode path.

## 6. Next experiment (one window, under 3 minutes)

The build of issue 120 (`strata8gb-mtp120.exe`) runs a pass with 3, 5 and 8 rows whatever its drafts are worth
(`--mtp-drafts 2`, `4`, `7`). Three runs of about 35 s give the cost of a row.

- At about 3.5 ms a row or less: port DFlash2 (section 5) at the width the runs say is best.
- At about 8.5 ms a row: first the three parts of 4.3 on the Qwen4 path, then DFlash2.

After that: DMTP's first token from the MTP block, on the same DFlash2 base, if there is room.

## 7. Risks

- **The drafter's size**: 754 MB at BF16, 431 MB at Q8_0. On the other model a 4-bit drafter kept less (acceptance 0.556
  at BF16, 0.495 at Q4_0, 0.232 at Q2_K; llama.cpp on this PC). The right precision for this file is not known.
- **Prefill**: a drafter needs its own pass over the prompt (basalt: the 16K prompt read at 16,390 against 25,645 tok/s
  with the MTP drafter; the Inkling path: -9 %).
- **Long context**: a block drafter on this PC lost at every length before the 1 Dec parts and was not measured after
  them.
- **Other hardware, other model file**: every number in section 2 comes from other hardware and, except 2.6, from the
  official model.

## Sources

- DFlash: arXiv 2602.06036. Card and `config.json` of `RadixArk/Qwen4-35B-A3B-Dflash2`; the two GGUF conversions' cards.
- DFly2: arXiv 2611.34776. Card and eval files of `shisuiki/Qwen4-35B-A3B-DFly2`; card of `dymoo/Qwen4-35B-A3B-DFly2`.
- DMTP: arXiv 2611.37561; card, `config.json` and chart of `Piggy12/Qwen4-35B-A3B-dmtp`; `github.com/Sylvan820/sglang-dmtp`.
- basalt: `github.com/jesdga95/basalt`, `docs/models/qwen4-35b-a3b.md`.
- The abliterated file with host experts: card and benchmarks of `SPK1337/Qwen4-35B-A3B-OrcaRouter-Abliterated-MTP-DFlash2-NInfer-v3`.
- This PC: `ROADMAP.md` (the 6 Dec measurement), `reference/polystrata-v3speed/session-analysis/V3_SPEED_LOG.md`
  (sections 8 to 11) and `DFLASH2_BENCH.md` of the same tree.
