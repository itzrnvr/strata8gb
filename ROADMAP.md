# Roadmap (machine-readable; the manager updates after every merge)
## The PCIe split of a verify pass's missed experts, measured (16 December 2026, night)

Branch `wt/issue81-df2-specsample`, final binary `AD37A638`. `QWEN4_PCIE_SPLIT=1`, **off by default: no measured gain.**
Same windows as below (7 GB, 24 GB RAM, 0.55, Q4 DFlash2 pack, width 1 then width 7).

**Probes first** (`strata8gb-q4/regprobe/regprobe*.py`, ctypes, in the queue): CUDA registers the read-only model
mapping (`cuMemHostRegister`, read-only and device-mapped) up to at least 14 GB (16 GB: out of memory); the copy engine
reads it at 12.0 to 13.1 GB/s; 8 CPU threads read the file at 40.8 to 42.8 GB/s alone; both together 46.8 to 48.2 GB/s.

**Three forms, in order:**
1. The bell thread copies chosen experts into staging slots and launches the expert kernels on a side stream, then
   waits: hung at ring 40 (the first ring big enough to split), and the engine failed itself after a second (the
   combine's bound).
2. The bell thread only copies (weights, table, then a flag); the wait and the kernels on the main stream: the same
   hang at ring 40. Common to both: CUDA calls from the bell thread while the main stream spins on the host. Do not
   make CUDA calls from the bell thread.
3. No CUDA call on the bell thread: it writes its choice into pinned memory (as it writes `ack`); on the main stream
   `q4_split_wait` reads it, `q4_split_copy` pulls the experts from RAM into staging slots (16-byte loads from 184
   blocks), and the layer's own `q4_moe_gu5` / `q4_moe_down5` run on them into `hout`. Works: 162 expert slices read
   back through their device addresses matched the host bytes at load; acceptance unchanged.
   - On this driver a registered page's device address is not its host address, and two registrations are not
     contiguous on the device: addresses are per expert slice, from the registration that holds the whole slice
     (6,912 of 10,240 experts at a 12 GB budget).
   - Reading the weights directly inside the expert kernels (no copy kernel) ran at about 2.4 GB/s and made width 1
     45% slower (40.2 to 58.2 ms a pass): too few, too small reads in flight.

**Measured with form 3** (code prompt, width 7, alternating arms; "idle" = split armed, nothing sent):

| arm | verify a pass | CPU part a ring |
| --- | ---: | ---: |
| idle, run 1 / run 2 | 87.2 / 84.0 ms | |
| split, run 1 / run 2 | 81.8 / 93.5 ms | 951 / 1,118 us (4.2 / 4.5 experts on the card, 11.1 / 11.7 on the CPU) |

Prose at width 7: 71.0 ms with the split, 59.7 ms without (earlier window). Width 1 moves 41 to 54 ms in every arm.
Registration and the idle launches cost nothing (idle width 1: 40.6 against 40.2 without). Why no gain: while the card
pulls experts across the bus the CPU's own experts slow from 75 to 80 us to 86 to 96 us each (same RAM), and the
card's share (about 4 x 165 us plus four launches) ends about when the CPU's does: a few ms a pass at best, inside a
10 ms spread between identical runs.

**Why prefetch did not help, measured** (`strata8gb --cpu-bench`, 40 experts = 72 MB, from RAM, 8 threads):
reading an expert's bytes in the engine's own work split 36.3 us; the expert maths with 1 token 46.8 us, 2 tokens
71.8 us, 8 tokens 154.8 us. With one token the path runs at 78% of the read rate; each further token on the same expert
adds about 15 us of arithmetic. The rows arrive in time already (the hardware streams them), so a software prefetch
has nothing to hide. 16 threads: 174.6 us with one token (SMT siblings fight over the same units).

**`QWEN4_PRED` never runs on the decode path.** Its code sits in `r_moe` after the early return into `r_moe_tab`
(taken whenever rows <= 8, the layer is a trunk layer and CPU experts are on, unless `QWEN4_TAB=0`). The live Studio
settings carry `QWEN4_PRED=8`, `QWEN4_HOST_TIER=1` and a 1 GB pinned host tier since 16 Dec: they change nothing but the
pinned RAM. Removing them is the owner's call.

**Next**: the multi-token CPU kernel keeps its unpacked weights in arrays that spill to the stack and reloads them for
each token; a j-outer, token-inner form with the 8 tokens' int32 sums in registers would cut the 15 us a token.

## DFlash2 at width 7: sampled selector, multi-token CPU experts, confidence trim (16 December 2026, evening)

Branch `wt/issue81-df2-specsample` (from `wt/issue81-gemini-prefill`), PC worktree `D:\strata8gb\win`, final binary
`BE690DF7` (tip `15601a6`). Every window: 7 GB VRAM, 24 GB RAM, lean profile, Bell default, the Q4 DFlash2 pack, two
requests a process (width 1, then width 7), top_p 0.95, top_k 20, seed 42, `strata8gb-q4/q_win_df2.ps1` inside the
shared queue. Unit tests on the PC: 6 of 6 (bit-identity of the new CPU dot on AVX2, a pair-by-pair reference of
`moe_engine`, and a 400,000-draw check that min(1, p/q) plus the residual gives exactly the target distribution);
Studio registry test 13 of 13.

**What changed**
- The selector samples (`df2_select_q4_sample_kernel`): each draft is drawn from q = softmax(score / T) over the 16
  candidates, cut to top_p, and the chain continues from the drawn token. The host gets q per position and
  `spec_accept_q` keeps a draft with probability min(1, p/q), else draws from max(p - q, 0). `QWEN4_DF2_SAMPLE=0`
  restores the argmax point mass; `QWEN4_DF2_QTEMP` scales q's temperature.
- `dot_multi` (Q4_K, Q5_K, IQ4_XS, AVX2): a weight row shared by several tokens is unpacked once a block for up to 8
  of them, bit-identical per token. The silu/quantize step between the two phases runs on the pool. The switches
  of `moe_engine` are read once. `QWEN4_CPU_MULTI=0` turns the kernel off. `QWEN4_CPU_PIN`, `QWEN4_CPU_PF`: measured,
  off by default.
- `QWEN4_DF2_PMIN` defaults to 0.5 (exactly 0: every position is verified).

**Measured, width 7 at temperature 0.55**

| arm | prompt | verify a pass | accepted a pass | position 1 | tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| argmax point mass (old rule) | prose 4,041 | 103.6 ms | 0.63 | 40% | 14.1 |
| sampled q | prose | 101.7 ms | 0.56 | 43% | 13.6 |
| sampled q, `QWEN4_DF2_QTEMP=0.6` | prose | 103.0 ms | 0.66 | 48% | 14.3 |
| sampled q, trim 0.5 (the default now) | prose | 55.4 to 59.5 ms | 0.58 to 0.63 | 44 to 46% | 22.7 to 23.4 |
| sampled q | code 624 | 102.9 ms | 3.27 | 87% | 36.1 |
| sampled q, `QWEN4_CPU_MULTI=0` | code | 107.0 ms | 2.56 | 76% | 29.6 |
| sampled q, trim 0.5 (the default now) | code | 78.5 to 82.1 ms | 2.69 to 3.00 | 83% | 40.5 to 42.2 |
| width 4, sampled q | code | 76.1 ms | 2.49 | 85% | 40.4 |
| width 1 (same processes) | code / prose | 35 to 47 ms | 0.83 to 0.90 / 0.40 to 0.46 | | 39 to 44 / 29 to 30 |

At temperature 1.0 on prose, width 7: sampled q 0.37 accepted a pass, verify 98.7 ms, 12.3 tok/s (old binary: 0.49
and 120.3 ms, 11.3 tok/s).

**What the numbers say**
- The verification rule is not what holds prose back: position 1 keeps about 40% at 0.55 under every rule, and the
  native MTP keeps more on the same prose. On code the same drafter keeps 80 to 93% at positions 1 to 4 (3.27
  accepted a pass, 4.27 tokens), so the drafter and its taps work; prose is the hard workload for it.
- CPU expert time follows the distinct missed experts, about 75 us each at 2 rows and at 8 rows (about 24 GB/s from
  RAM): 825 distinct experts and 61.9 ms of a 103 ms pass at 8 rows (68.5 ms with `QWEN4_CPU_MULTI=0`). Prefetch 2 or 4
  rows ahead: 61.3 and 63.2 ms. 12 pool threads: 29.8 tok/s and 16: 10.7, against 36.1 with 8. Pinning: no gain at 8
  rows, 52.8 against 35.2 ms a pass at 2 rows.
- The rest of an 8-row pass is about 41 ms (dense work, GPU experts, combines), against about 17 ms at 2 rows.

**Next, in order**
1. Split the misses of a verify pass between the CPU and the copy engine: the copy engine idles while the CPU reads
   825 experts. About 1/3 of them over PCIe (about 13 GB/s) in parallel with the CPU (24 GB/s) would bring the CPU part
   from about 62 to about 40 ms a pass at 8 rows.
2. A GPU timeline of the 8-row pass (`q_win_df2.ps1` GpuTime on) for the 41 ms outside the CPU experts.
3. MTP at one draft on the code prompt at 7 GB, the baseline the DFlash2 numbers above are to be compared against.

## At 7 GB VRAM (16 December 2026, 09:12; the owner: "lets run it at full 7gb vram use"; live binary `8C4383C3`)

The live settings now say `vram_limit_gb` 7 and `ram_limit_gb` 24 (were 4 and 12), set through the proxy's settings API;
the engine was not running before or after. The plan the engine chose at 7 GB: `pk_host=false` (the indexer keys in VRAM),
`tb=512` (dense passes of 512 tokens), `kvc=4096` (4,096 blocks a layer, 16,384 cells), `trunk_slots=1265` (2.40 GB; at
4 GB: 359), 0.90 GB VRAM for K/V and indexer, pieces of up to 20,480 tokens (cap; pieces of 17,127 seen). At load the RAM
budget of 24 GB locked 13.3 to 14.3 GB of routed experts.

| Measure, live engine at 7 GB | At 4 GB | At 7 GB |
| --- | ---: | ---: |
| 4,041-token prompt, warm, no drafter | 3.65 s (1,108 tok/s), 32.4 tok/s | 3.35 s (1,207 tok/s), 33.5 tok/s |
| the same with the model's drafter (one draft a step, temperature 1.0) | | prefill 2.54 s (1,594 tok/s); decode 36.2 and 36.9 tok/s (81/174, 94/162 accepted) |
| 68,506 tokens read from the start | 91 to 93 s (753 tok/s), 13 pieces | **51.2 and 52.5 s (1,339 and 1,305 tok/s)**, 4 pieces of 17,127 |
| 10,851 fresh tokens at a context of 259K | 31.5 s (345 tok/s) | **14.9 s (728 tok/s)** |
| writing at 259K context, 256 tokens | 11 to 16 tok/s | **36.0 to 40.3 tok/s** |

So at 7 GB the long-context wall of the 4 GB budget (indexer keys and context blocks over PCIe, small pieces) moves a
long way; at 4K the gains are smaller.

**Decode profile at 7 GB** (`QWEN4_PROF=1`, 4,041-token prompt, 256 tokens, no drafter, 09:41): 41.0 tok/s (24.4 ms a
step), prefill 2.31 s warm (1,748 tok/s). Step: `attn` 13.4 ms (78.8%), `moe` 3.5 ms, `ple` 0.2 ms; the bell thread's CPU
experts 8.5 ms a step (2,185 ms in all), overlapped. 24,001 CPU expert evaluations in 256 tokens (94 a step against 219 at
4 GB: about 71% of the lookups hit the store, against 31% at 4 GB), 3,003 promotions (11.7 a step, about 22 MB a step of
background copy). The model's own drafter at 7 GB is now slower than none: 36.2 and 36.9 tok/s (chain17), because a verify
step of two rows costs more than the tokens it adds.

Reading at 4K is the copy of all 18.3 GB of experts per piece (about 1.3 s of CPU gather plus 1.1 s of bus time);
writing at 4K is 13.4 ms a step of dense work in the attention layers plus the CPU experts that hide behind it.

## Long context, measured in 3-minute steps (16 December 2026, 02:05 to 02:45; binary `043C08C2` at `992a988`)

The owner set the goal: "sustained speed at long ctx upto a 1m", and every test run stays at 3 minutes at most. So the
curve is read in steps: each window's prompt is the window before's prompt, the engine's answer to it, and the next ~32K
tokens of prose; the engine's disk cache (`D:\kvtest\longctx`) restores what the steps before read. Each window restored
about 43K tokens less than the step before held (the last four pieces and the turn's final state did not match), so each
step read about 43K fresh tokens in 8 pieces of 5,385. Environment of the live settings file (K/V and indexer keys on
host, `QWEN4_NO_KVSTAGE=1`), one window buffer, batch 128, no drafter.

| Context | Fresh tokens | Time | Reading speed | Writing, 64 tokens |
| ---: | ---: | ---: | ---: | ---: |
| 96,981 | 43,137 | 70.1 s | 616 tok/s | 27.8 tok/s |
| 129,350 | 43,148 | 75.4 s | 572 tok/s | 25.7 tok/s |
| 161,719 | 43,153 | 85.5 s | 505 tok/s | 22.4 tok/s |
| 194,088 | 43,152 | 86.8 s | 497 tok/s | 22.6 tok/s |
| 226,457 | 43,157 | 92.4 s | 467 tok/s | 22.9 tok/s |
| 258,826 | 43,156 | 99.3 s | 434 tok/s | 21.6 tok/s |
| 291,195 | 43,155 | 111.2 s | 388 tok/s | 15.8 tok/s |
| 324K (step 8) | | over 150 s: no number | | |

Read from the start in one go: 32,310 tokens 39.1 s (827 tok/s); 68,506 tokens 91.0 s (753 tok/s); a piece of about
5,300 tokens costs 5.2 s near the start and 7.8 s near 63K.

**Where the time goes at 248K** (`QWEN4_PPT=2`, 10,851 fresh tokens in 2 pieces, 248,040 restored; wall with syncs 28.9 s):
`attn` **14,934 ms (51.7%)**, `moe` 9,649 ms (33.4%; the wait for the host gather of the experts 5,630 ms, their upload
2,756 ms), `gdn` 1,601 ms (5.5%), norms and hyper-connection mixes 1,409 ms, `ple` 597 ms. Against the 4,041-token prompt,
attention costs 11 times more a token: 1.38 ms against 0.12 ms. Reading at 248K can reach 726 tok/s on this path even if
everything else were free.

- An estimate, not a measurement: a new token selects 2,048 cells of the context; their K and V in nvfp4c are about 0.6 KB
  a cell a layer, so about 12 MB cross the PCIe bus for each new token if they are fetched one token at a time. At 14 GB/s
  that is 0.9 ms. The next step is to split `r_attn` (indexer score, K/V fetch, attention) to confirm it.
- The owner's own sessions (live log): each turn has a floor of about 3.4 s of reading even for 22 new tokens; a saved
  state is 9.1 KB a token (590.9 MB for 64,612 tokens), so a 1M-token state is about 9 GB.
**The read at long context is bound by the PCIe bus.** `nvidia-smi dmon -s t` sampled during the read of 10,851 fresh tokens
at 248K (31.5 s): the GPU received 16,000 to 18,500 MB/s for 24 s of it, about 318 GB in all, 29 MB for each new token. The
experts are 3.4 MB of that; attention is the rest, about 26 MB a token (2.6 MB a layer), where a token needs the K and V
of its 2,048 selected cells only: 1.3 MB a layer. Three arms on the same prompt (`QWEN4_PPT=2`; attention 14.9 s before):

| Arm | Attention | Whole piece with the timing on | Reading without the timing |
| --- | ---: | ---: | ---: |
| `QWEN4_PF_SUB=512` (passes of 512) | 14.3 s | 24.2 s | 29.7 s against 34.6 s |
| `QWEN4_NO_KVSTAGE` unset | 14.9 s | 29.7 s | 36.6 s; the staging did not engage (no room beside a piece) |
| `QWEN4_KVC=8192` (8,192 blocks a layer, 359 to 253 expert slots) | 14.3 s | 28.4 s | 34.1 s; too small for a 248K context (62K blocks) |

From the code (`r_attn`, a read-only study): the attention kernel takes 16 new tokens at a time, marks the blocks their
selections need, and loads each block from the VRAM block cache if it is there, else from host RAM; a block needed by
tokens of several tiles is fetched again for each. The cache holds 1,024 blocks a layer (4,096 cells); at 4K the whole
context fits it, which is why attention costs 0.12 ms a token there.

**The change this asks for: stream the context once a layer a piece.** A piece's selections and K/V are complete before
any attention is computed (the attention layers of Phase A in two halves: projections, K/V and indexer writes, scoring and
selection for every sub-chunk of the piece; then the attention of every sub-chunk, and the rest as today). Then, per
attention layer and piece, the context's K and V go from host RAM to VRAM in tiles (say 32K cells, 20 MB), and every
(token, selected cell) pair whose cell falls in the tile is accumulated into the token's running softmax state
(5,385 tokens x 16 heads x 256 x 4 B = 89 MB, carved). Traffic at 248K: 10 layers x 159 MB = 1.6 GB a piece against about
140 GB today. Estimate, not a measurement: attention 1.38 ms to about 0.05 ms a token; reading at 248K from 345 tok/s to
about 1,400; at 1M a piece would stream 6.4 GB (0.4 s) instead of about 140 GB (8 s). The order of additions changes
(running softmax across tiles), so the result is not bit-identical to today's path; the check is the two paths on one input.
**Step A of that change is built** (`QWEN4_PF_ATTN2`, `93aac12`, off by default; binary `5EA304E2` at `ae714ed`; engine
test suite 273 passed, 0 failed): for attention layers a piece runs in two halves, first every sub-chunk's projections, K/V
and indexer writes, scoring and selection, then every sub-chunk's attention and the rest. It keeps Q, the gate slice of the
packed projections, the selections and their counts for the whole piece: 61,460 B a token, so a piece shrinks (a 4,041-token
prompt: 11.67 s against 7.13 s, two pieces instead of one; at 248K: 36.8 s against 31.5 s). Parity at temperature 0.05, 128
tokens, 4,041-token prompt: two default runs agree for 179 characters; the two-half runs agree with each other for 132 and
with the defaults for 87; all three texts are plain prose on the passage. So the two-half path is not shown to be
bit-identical; the acceptance test of the streamed path is a direct comparison of its output with the existing path.

**Step B is built and passes that test, and is not faster yet** (`QWEN4_PF_STREAM=<tile cells>`, `b661579` and `e0dabeb`,
off by default; binary `4C39C4CF`; engine test suite 275 passed, 0 failed). With the switch on, half 1 copies each
sub-chunk's Q, gate, selections and counts into compact piece-wide carves (62,100 B a token: the gate is a value a head and
dimension, not a head), then per attention layer the context's K and V are copied from host RAM into two tile buffers
(`tile_cells` rows each) and one CTA a token adds its selected cells of the tile into a running softmax state; the output
reuses the Q carve. `QWEN4_PF_STREAM_CHECK=1` computes the first attention layer of the first piece both ways:

| Piece of 2,021 tokens, layer 3, 16 sub-chunks | Value |
| --- | --- |
| largest absolute difference | 4.8e-4 to 8.8e-4 |
| largest relative difference (against the largest output) | 3.1e-4 to 5.9e-4 |
| mean absolute difference | 7.5e-2 is the mean size of an output; 8.2e-6 to 1.2e-5 the mean difference |

That is rounding (the old path dequantizes to f16, the new to f32, and adds in another order). The first run of the 4K
prompt took 18.26 s (two pieces of 2,021 with the check on). At a context of 248K, 18,960 fresh tokens in 6 pieces of 3,160
read in 62.1 s (305 tok/s): slower a token than the old path (2.9 ms), because the pieces are smaller (one expert pass each)
and the kernel is written for correctness, with a barrier a cell. Measured, per-part timing on, two prompts of the same
shape at a context of 275K to 283K, per fresh token:

| Path | Pieces | Attention | Experts | Wall | Reading speed, timing off |
| --- | --- | ---: | ---: | ---: | ---: |
| the old path | 7 of 5,026 | 1.42 ms | 0.76 ms | 2.80 ms | 338 tok/s |
| the stream, first kernel | 9 of 3,008 | 1.72 ms | 1.27 ms | 3.50 ms | 268 tok/s |

So the first kernel is slower than the bus it replaces: one CTA a token takes every cell one after another. The old path's
1.42 ms a token is 26 MB over a bus measured at 17 to 18.5 GB/s. Next: a kernel with four heads a warp and no barriers,
and the compact block inside the scratch of the expert step, so that pieces stay large.

**The second kernel** (`d129a4f`, binary `DEAC4DED`; engine tests 276 passed, 0 failed): four warps a token, four heads a
warp, no barriers; the compact block (now 57,492 B a token) sits inside the scratch of the expert step, so a 4,041-token
prompt is one piece again with two window buffers. The check gives the same numbers as before. It is still slow: at a
context of 292K (43,271 fresh tokens in 9 pieces of 4,808) the span from the first tile copy to the end of the finish step
is about 490 ms a layer and piece (about 1.0 ms a token for the 10 layers), and with the per-part timing on `attn` is 2.07 ms
a token against 1.42 on the old path. The read did not finish inside the request's limit of 150 s with the timing on.
By reading, not by profiling: with about 100 to 130 registers a thread only 3 to 4 CTAs fit an SM, and every cell is a
long dependent chain (row loads, 4 x 5 shuffle steps, exponentials), so the kernel is bound by latency.
**The third kernel was wrong, by a design error of the manager's** (`23a5bbb`, binary `E9A5E9F1`; engine tests 276 passed,
0 failed): a warp a head, and the token's cells dealt round-robin to the 16 warps, so each head received one sixteenth of
its cells. The check caught it on the first run: largest absolute difference 2.07 with NaN, relative 0.8 to 1.2, mean
difference 0.03 to 0.06. Its speed numbers (68,506 tokens in 84.5 s; 121 to 174 ms a layer and piece of 4,894) belong to
a wrong kernel and are not used. The check did what it is for; nothing of it is on by default. Next: the same 16 warps a
token, every warp walking all the token's cells of the tile (the per-head arithmetic of the second mapping), and
`QWEN4_KERNEL_INFO=1` to print registers and spills of every kernel, which no reading of the source can give.

**The fourth kernel is correct and slower still** (`dad228c`, binary `30D98045`; engine tests 276 passed, 0 failed): a warp
a head, every warp walking all the token's cells. The check: largest absolute 4.5e-4 to 6.6e-4, mean difference 8e-6 to 1e-5.
Per attention layer and piece of 4,894 tokens the span takes 0.99 to 1.35 s (at contexts from 0 to 39K); the 68,506-token
prompt did not finish in the 150 s limit (8 of 14 pieces). The old path in the same session: 93.07 s.

What the compiler made of the kernels (`QWEN4_KERNEL_INFO=1`, first facts of this kind in the project):

| Kernel | Registers a thread | Local memory a thread | Shared memory a CTA | Max threads |
| --- | ---: | ---: | ---: | ---: |
| `q4_attn_tc` (the old attention) | 255 | 40 B | 42,288 B | 256 |
| `q4_attn_tc2` | 243 | 0 | 43,056 B | 256 |
| `q4_idx_score_tc` | 128 | 0 | 34,816 B | 256 |
| `q4_pf_stream_tile` (the fourth kernel) | 72 | 0 | 0 | 512 |
| `q4_pf_stream_finish` | 25 | 0 | 0 | 1,024 |

So the streamed kernels do not spill: they are slow because a scalar loop over 2,048 cells a head is bound by latency and
repeats the dequantization 16 times, while the old kernel computes on tensor cores. The old kernel is fast whenever its
blocks are in VRAM (0.12 ms a token at 4K). Fifth step in work: run the old tensor-core kernel on a staged tile (a
contiguous range of cells has the block cache's own layout), with a small merge of each tile's partials into the running
state, and keep the rest of the streamed path.

**The fifth kernel is the closest to the old path of all, and its own span is about ten times shorter** (`5c4dd5b`,
binary `46768475`; engine tests 277 passed, 0 failed). The new kernel `q4_pf_stream_attn_tc` is derived from `q4_attn_tc`'s
source at build time by four substitutions (name; three tile arguments; the window of blocks is the tile's; every cell is
read from the tile buffers as if slotted), a small kernel `q4_pf_stream_merge_tc` folds each tile's partial into the
running state, and a partials buffer of 16,512 B a token (80.8 MB at 4,894 tokens) is carved after the tiles.
Check on the 4,041-token prompt, layer 3: largest absolute difference 6.6e-5 to 1.5e-4, relative 4.7e-5 to 9.9e-5, mean
difference 1.0e-6 to 1.5e-6 (the scalar kernels: 6e-4 and 9e-6). Compiler facts: `q4_pf_stream_attn_tc` 255 registers,
24 B local, 42,288 B shared; the merge kernel 21 registers.
The span from the first tile copy to the end of the finish step, a layer and a piece: 39 to 93 ms (pieces of 4,282, first
run) and 45 to 130 ms (second run), against 490 to 1,350 ms for the kernels before. **The read as a whole is not
measured yet:** in both runs another program was using the PC, and the old path itself took 11 to 16 s a piece against
5.4 to 7.8 s, so both arms timed out at 150 s. The clean pair (the 68,506-token prompt, stream on and off, in one quiet
session) is the next measurement; the old path's number to beat is 91.0 to 93.1 s.

**Writing at 248K is 11 to 16 tok/s, and 96% of a step is attention.** Two windows of 256 tokens at a context of 258,891
(10,851 fresh, or the whole prompt restored): 15.6 tok/s and 11.2 tok/s, against 30 to 32 at 4K. Decode profile of the
second (`QWEN4_PROF=1`, 256 steps): `attn` 19,866 ms (95.7%: 77.6 ms a step, against about 2.5 ms at 4K), `moe` 807 ms,
`ple` 85 ms. The expert store hit 31% (55,806 misses: 219 a step), and a missed expert cost 250 to 450 us on the CPU
against 72 us at short context (the bell thread: 15,260 ms in all, overlapped with attention). `QWEN4_PK_HOST=0` (the
indexer keys in VRAM) does not start at 4 GB: the engine wants them for the whole 1,048,576-token context, 640 MB, and
says the minimum is 4.01 GB. So the keys need either a store that grows with the context actually read, or a cheaper
read: the indexer's score against keys in host RAM is the step (from the code: every step scores the query against all
pooled keys of each attention layer, 159 MB at 248K, read through host-mapped memory). The floor of a turn at 259K with
everything restored is 2.82 s (a 2.1 GB state read from the disk cache).

- Tools: `strata8gb-q4/lc_next.ps1` builds the next prompt of a step; the fixtures `lc-*.txt` are 4,041-token copies of
  the prose fixture with their lines shuffled; `q_win_df2.ps1 -CoolSec N` waits for a cool CPU inside the window's slot;
  every window runs in the foreground inside the shared queue (`moon-slot run inference --seconds 300 -- ssh winpc ...`)
  and takes the Windows GPU lock.

## Expert windows in the prefill at 4 GB (the Gemini round), 15 December 2026

**Live since 15 Dec 2026, 23:26 IST: master `7de5b05`** (PR 141 and PR 140), on the owner's "Yes, pages and all, from
master": engine `8C4383C3` at the live path, the pages, the proxy, restarted. The engine answered one 16-token request
through the proxy and was left stopped, as the owner had it. Backups beside the new files: the engine `43B7BB62`,
`dist.bak-20261215-232623`, `proxy.py.bak-20261215-232623`. The Studio settings carry the four switches as explicit `1`
(since 02:37), which the new engine does not need.

Branch `wt/issue81-gemini-prefill` (PC worktree `D:\strata8gb\win`), from `wt/issue81-dflash2-dec12` at `8525220`.
Measured on the owner's PC: 4 GB VRAM flag, 14 GB RAM, 12 threads, 1,048,576-token context, nvfp4c KV, the
live-tuned profile of `strata8gb-q4/q_win_df2.ps1`, no drafter, the 4,041-token prose prompt, temperature 1.0,
64 output tokens; "warm" is the second request of a window. Windows start detached through
`strata8gb-q4/q_launch_gem.ps1` (WMI: a process started from ssh dies with the session) and are read with
`q_gem_read.ps1`; the notes of the round are `strata8gb-q4/gemini/ROUND1-NOTES.md`.

| Prefill, warm request | Binary (commit) | Time | tok/s | Pieces |
| --- | --- | ---: | ---: | --- |
| live profile as it is (`QWEN4_MOE_IQ4XS` on) | df2 `506B6F2C` (f0cfa2c) | 13.70 to 14.37 s | 281 to 295 | 8 of 506 |
| live profile, `QWEN4_MOE_IQ4XS` removed | df2 | 10.75 s | 376 | 6 of 674 |
| same, `QWEN4_LM_WIN` off | win `EBBB301A` (5d7d974) | 10.50 s | 385 | 6 of 674 |
| `QWEN4_LM_WIN=64`, two buffers | win `285594F4` (11224e9) | 5.40 s | 748 | 2 of 2,021 |
| `QWEN4_LM_WIN=64`, one buffer | win `45AC4D3B` (bb80f19) | 5.30 s | 762 | 2 of 2,021 |
| **`QWEN4_LM_WIN=32`, one buffer** | win `45AC4D3B` (bb80f19) | **3.99 s** | **1,014** | **1 of 4,041** |
| `--chunk 512` on the old binary | df2 | 17.77 s | 227 | store 177 slots, chunked path |
| **32,652-token prompt, `QWEN4_LM_WIN=32`** (15 Dec, `45AC4D3B`) | win | **36.75 s** (warm), 39.15 s first request | **888** | 8 of 4,082 |
| 32,652-token prompt, switch off (two windows) | win | 74.25 s, 74.36 s | 440, 439 | 39 of 838 |
| `--chunk 256` on the old binary | df2 | 27.27 s | 148 | |

- **The live profile turns its own `QWEN4_PREFILL_DIRECT_X` off.** It sets `QWEN4_MOE_IQ4XS=1` too, and
  `lm_buffer_flags` requires that switch off for the direct rows. Removing it: 6 pieces instead of 8, +27%.
- **A piece is one pass over the 18 GB of experts**: 1.70 s for 506 tokens (upload wait 0.9 s, dense part 0.6 s,
  expert GEMMs 0.13 s). Per part of the 10.46 s prefill with direct rows (`QWEN4_PPT=2`): upload 2.60 s; norm and
  hyper-connection mix 2.27 s; GDN 1.49 s; router, copies and launches 1.60 s; attention 1.04 s; expert GEMMs
  0.99 s; PLE 0.27 s; embeddings 0.12 s.
- **Expert windows (`QWEN4_LM_WIN=<experts>`, a power of two below 256).** A GPU buffer holds a window of a layer;
  every layer's experts come up window by window and the routed GEMMs run once per window on the tile list of that
  window (`q4_tiles_window`, new; the GEMM kernels are unchanged). One buffer unless `QWEN4_LM_WINBUF=2`. The
  piece of the 4,041-token prompt: 3.93 s = dense 1.99 s + upload wait 1.29 s + expert GEMMs 0.51 s. Decode is
  unchanged (29.5 to 31.7 tok/s, 307 expert slots).
- **The pinned staging must stay two whole layers** (11224e9): the first switched-on run died in an access
  violation, because the decode warm start stages whole layers in the buffer that had been sized for two windows.
- **Planner facts** (`lm_required_cache_bytes_for`, tests in `lm_cache_tests`): a Q8_1 row is 36 bytes a block;
  at 4,041 tokens the 64-expert buffer is 0.42 MB short of the store and the 32-expert buffer holds it with 59 MB.
- **Sampled text is not reproducible run to run** (two windows of one configuration agree for 28 tokens at
  temperature 1.0), so text equality is no parity check. What the text can show at temperature 0.05 (96 tokens,
  binary `45AC4D3B`): two runs of the switch-off path agree for 87 characters and then split at a near-tie; two
  runs of the windowed path agree for 87; switch off against windows on agrees for 87 (both requests). The
  windowed path is inside the engine's own run-to-run noise at every token up to the engine's first near-tie.
  Every switched-on answer was coherent prose.
- **32K tokens (15 Dec): 2.0x.** With the windows 36.75 s (dense 21.1 s, upload wait 10.45 s, expert GEMMs 3.96 s);
  without 74.3 s. The dense part grows with position (1.98 s a piece for the first 4K tokens, 3.13 s for the last).
  A piece holds about 4K tokens, so every further piece pays the upload again. A cold file cache costs the windowed
  path 11 s on its first piece (50.2 s for that request) and the baseline 2.3 s. Decode at 32K context, 16 tokens:
  28.9 to 29.5 tok/s with the windows.
- **Decode with the windows (15 Dec, 256 tokens, temperature 1.0): 30.9 tok/s with no drafter, 29.9 with MTP (96 of
  160 drafts), 29.0 with `QWEN4_CPU_DOT=hidden`.** A step of one token is 30 ms: CPU experts 14.6 ms (201 of the
  320 experts a step, 72.6 us each), dense weights 9.4 ms (259 GB/s), GPU expert kernels 3.1 ms (about 74 GB/s),
  router 1.2 ms, gap 1.85 ms. The store's 307 slots hold 37% of a step's experts; the default plan's ~1,700 slots
  held 71 to 75% on 6 Dec and decoded at 46 to 48 tok/s.
- **Planner tests on the PC** (`strata8gb-q4/q_test_gem.ps1`, release profile, 61 s): `lm_cache_tests` 4 of 4.

### Switches measured on 15 Dec (one window each: two requests, 256 or 16 output tokens, temperature 1.0; `strata8gb-q4/q_sweep_gem.ps1`)

The live Studio settings (`studio-qwen4.json`, read on 15 Dec): 4 GB VRAM, 12 GB RAM, 10 threads, `mtp` on, and the
environment `QWEN4_NO_KVSTAGE=1`, `QWEN4_KVC_FUSE=1`, `QWEN4_KV_DISK_DIR`, `QWEN4_PLE_CACHE_ROWS=0`,
`QWEN4_NO_PREFAULT=1`. None of the "live-tuned" switches of the window harness are in it.

| Change, each on its own | Before | After | What it is |
| --- | ---: | ---: | --- |
| prefill, the live settings as they are (warm / cold) | 7.47 s / 13.35 s | | 359 expert slots (`kvc=1024`) |
| + `QWEN4_PREFILL_DIRECT_X=1`, `QWEN4_PREFILL_COMPACT=1`, `QWEN4_EARLY1=1`, Bell on | 7.47 s | 6.21 s | -17% |
| + `QWEN4_LM_WIN=32`, `QWEN4_NO_KVSTAGE` unset | | **3.79 s (1,066 tok/s)**; decode 32.1 tok/s | -49% against the live settings |
| decode, `QWEN4_BELL` off against on (307 slots) | 27.9 tok/s | 30.9 tok/s | +10%; on the live settings 29.4 against 31.0 (means of two requests) |
| `QWEN4_KVC=4096` (in the live-tuned profile) against the default 1024 | 359 slots | 307 slots | 98 MB of VRAM; decode about 2 to 3% slower at 4K context |
| `QWEN4_NO_KVSTAGE` unset (windows on) | 3.99 s | 3.85 s | -3% |
| `QWEN4_GDN6`, `QWEN4_GDN_CK`, `QWEN4_GDN_CK_TC` unset | 3.99 s | 3.77 s | -5%: the tuned linear-attention kernels are slower here |
| MTP drafter with `QWEN4_MTP_CPU=1` | 29.9 tok/s | 30.8 (307 slots), 32.4 (359 slots) | level with no drafter (32.1) |
| `QWEN4_PREFILL_LDMATRIX=3`, `QWEN4_FPTC=1` | 3.99 s | 4.00 s, 3.99 s | nothing |
| `QWEN4_CPU_DOT=hidden` | 30.9 tok/s | 29.0 tok/s | slower |
| the combined settings on the 32,652-token prompt | 36.75 s | 36.69 s (first request) | nothing at 32K |

Decode varies about 1.5 tok/s between two requests of one window: differences below that are noise.
Not measured: the prompt cache of the live settings (`kv_disk_dir`), `mtp` off in the settings (24 slots and the
snapshot rows for the drafter), and whether experts stay in RAM under memory pressure (8.3 of 18.25 GB locked).

### The switches are on by default (15 Dec 2026, commits `80a18d6`, `afc2184`, `5fd3487`; binary `0EA1C356`; not deployed)

The owner: "set them enabled by default why tf re they off", "also add yours one".

- **Engine.** `QWEN4_BELL`, `QWEN4_PREFILL_DIRECT_X`, `QWEN4_PREFILL_COMPACT` and `QWEN4_EARLY1` are on unless the variable is
  exactly `0`. `QWEN4_LM_WIN` unset is a window of 32 experts, `0` is a whole layer, a number always uses windows of that
  many experts. The load line says `bell on (...)` or `bell off (...)`, so a window can prove either.
- **With the default window the prompt decides** (`lm_plan_for`): whole layers while the prompt fits one piece with them,
  else the 32-expert window. Windows alone made a 449-token prompt slower (1.93 s against 1.78 s): eight small passes a
  layer cost more than they save when one pass with a whole layer already holds the prompt.
- **Studio.** A toggle that is on by default (`defaultOn`) reads as ON when unset and writes `0` when turned off; without
  that, turning it off would remove the key and the engine would stay on. `QWEN4_LM_WIN` and `QWEN4_LM_WINBUF` are in the
  registry. `QWEN4_DMTP_T1_FIXTURE` (added on 12 Dec without a row) is too: the registry's unit test had failed since.
- **Which switch does what, windows on, 4,041 tokens (sweep D, one warm request each):** windows only 5.60 s; plus direct
  rows 5.58 s; plus compact 3.95 s. The compact scratch is the one that matters there.

Measured on the new binary with nothing set, in the environment of the live settings file (`NO_KVSTAGE`, `KVC_FUSE`,
`PLE_CACHE_ROWS=0`, `NO_PREFAULT`), 12 GB RAM, 10 threads, temperature 1.0 (sweeps E0 and F; "before" is the same binary
before the change with the switch off, or the old one):

| Prompt | Before | Defaults | Decode, no drafter |
| --- | ---: | ---: | --- |
| 449 tokens | 1.78 s (whole layers), 1.93 s (windows) | **1.79 s** | 31.4 tok/s (was 26.9 to 29.4) |
| 1,319 tokens | 3.62 s (two pieces of whole layers) | **2.01 s** (was 2.38 s with windows alone) | 28.0 to 28.7 tok/s |
| 4,041 tokens | 7.47 s (the live settings), 5.60 s (windows alone) | **3.99 s (1,012 tok/s)** | 32.0 to 33.0 tok/s (was 28.6 to 30.1) |
| 4,041 tokens at 6 GB VRAM | 3.45 s | **3.39 s** | |
| 32,652 tokens | 36.75 s (windows asked for) | same path, not run again | |

- **A soak with the defaults** (one process, Bell and the model's drafter on; `q_win_df2.ps1 -Soak`): a 460-token prompt; the
  same conversation with its earlier turns, thinking off then on (the second turn read 503 of its 526 tokens from the
  prefix cache: 0.82 s); 1,329 tokens; the 4,041-token fixture again (4.26 s); a tool call (made); a 34-token prompt after
  the long one. Seven of seven answered with text or the tool call, the answers about the passage were to the point, and
  the engine log held no late ring and no panic in nine requests.
- **The same seven on the live engine binary (master `2f1731b`, `43B7BB62`) with the four switches set to `1`**: seven of
  seven, no late ring, no panic. That binary does not report `drafts_per_step_cap` or `speculation_method`, so a window on
  it needs `-NoDraftCapProof` and takes its measured request as failed.
- **The owner's live settings have the four switches since 15 Dec 02:37** (`strata8gb-q4/q_live_env_gem.ps1`, through
  `POST /api/config`: the proxy keeps the settings in memory and writes the file itself). The engine was unloaded before
  and after. Nothing is deployed: the live binary is the master line, so the windows (3.99 s) are not live.
- **Checks on the PC at `5fd3487`:** the engine's test suite in the release profile: 265 passed, 0 failed, 9 ignored
  (274 in all; the seven new ones are `default_switches_tests`); Studio's registry test passes (151 switches); the pure
  switch functions also run on their own (`strata8gb-q4/puretest`, cut verbatim out of `src/qwen4.rs`: 7 of 7); the release
  build took 2 min 02 s. This Mac was too loaded for its `cargo check` (load 80 from other work), so the checks ran there.
- **Older harnesses turn the bell off by removing the variable** (`q_win_n.ps1`, `q_win_verify5.ps1`): on this binary that
  leaves it on. Use `q_win_df2.ps1`, whose Bell argument is `on`, `off` (writes `0`) or `default`.

Not measured: a prompt between 1,300 and 4,000 tokens on the defaults (the rule switches to windows where whole layers no
longer hold the prompt in one piece); the Bell under a CPU that is busy for more than a second (a late ring ends the step,
and the proxy's guard starts the engine again).

### Gemini's Part 2 tried (15 Dec 2026, daytime; binary `0EA1C356`, sweeps H, I, J, K; `0a2bf2c` for the two-buffer default)

The owner raised the start gate of a window to 80 C CPU for the day (the PC idles at 71 to 80 C while he uses it). **The
same run is slower by day than by night**: the 32,652-token prompt 43.9 s by day against 36.7 s at night. Numbers from
one day are compared only inside the day, in pairs.

| Gemini's proposal (4,041 tokens, warm request) | Result |
| --- | --- |
| two 32-expert window buffers instead of one (`QWEN4_LM_WINBUF=2`) | **3.39 s**; 3.46 s and 3.66 s in two later runs against 3.99 s with one buffer. On the 32,652-token prompt two buffers are slower: 53.3 s against 43.9 s (the second buffer costs piece size). **Default since `0a2bf2c` when the prompt fits one piece with them**, one buffer for a prompt of several pieces. |
| `QWEN4_NO_Q8RI8=1` (fp16 matrix kernels for the dense rows) | 6.42 s: 61% slower |
| `QWEN4_GDN_CK=1 QWEN4_GDN_CK_TC=1 QWEN4_GDN_CK_TC1=1` | 5.39 s: 35% slower |
| `QWEN4_NO_KVSTAGE` unset (the K/V of a layer staged in VRAM; Gemini's item 3) | 3.81 s against 3.99 s, on the hot daytime PC; a soak of 7 requests answered 7 of 7 |
| `QWEN4_SUBMAX=64` (the dense sub-chunk halved) | 5.36 s against 3.99 s: 34% slower, which is 1.07 ms for each of the 1,280 extra sub-chunk-layer passes. The dense part is bound by its fixed cost a pass. |
| `--chunk 256` at 4 GB (the resident buffers enlarged for good: 359 to 316 slots) | 3.65 s with one buffer, one run; the paired runs of sweep K were stopped at 80 C. Open. |
| at 6 GB VRAM | The plan there is `tb=512, kvc=4096, pk_host=false`. Windows with one buffer 3.39 s; `--chunk 256` 2.49 s, because the plan then holds the prompt in one piece with whole layers and two buffers (826 slots); `--chunk 512` 3.36 s and `--chunk 1024` 3.37 s take the window again. |

Per-part timing of the defaults with `QWEN4_PPT=2` (it syncs every part, so the wall is 5.51 s instead of 3.99 s):
`norm_mix_attn` 241 ms, `gdn` 594 ms, `attn` 499 ms, `norm_mix_ffn` 266 ms, `ple` 151 ms, `moe` 3,536 ms of which the wait for
the host gather of the experts 1,601 ms and their upload 1,377 ms. Unsynced the dense part is about 2.0 s of the 3.99 s.

- A window now stops at 80 C CPU too while the owner uses the PC (`-CpuStop 80`; the stop is 88 C otherwise). With the PC at
  80 to 85 C from other work, 3 of 6 windows of sweep K were stopped and one was not run.
- Step 2.1 of Gemini (a wider dense sub-chunk with scratch borrowed during the prefill) is mapped: a read-only study counts
  about 70 buffer uses in 10 functions and three helpers that fetch the resident buffers themselves (`rmv`, `rl_gdn_conv`,
  `rl_gdn_rec`); the kernels already run at 512 rows where the plan says so. Both steps are on the branch since `8a13e5e`
  (`QWEN4_PF_SUB=N`, off by default): the functions take their work buffers as raw addresses (`ABufs`, `a3e009b`, reviewed
  as no behaviour change), and with the switch on Phase A runs passes of N tokens in one arena carved from the expert
  cache (`3b56a74`), with checks that panic instead of overrunning. Built on the PC at `14db53c` (`EBABB916`, 2 min 31 s);
  the engine's test suite and the measurement of the switch are still to run.
- **The arena is larger than estimated**: 107 MB for 256 rows, 214 MB for 512, 429 MB for 1,024 (4,041 tokens of scratch
  are about 460 MB). At 4 GB a 4,041-token piece has about 94 MB to spare with two window buffers and 155 MB with one. So
  `QWEN4_PF_SUB=256` there costs the second window buffer (one piece, one buffer), and 512 makes two pieces. The gain to
  expect at 4 GB is small or none against two buffers; the estimate of "about 1 s" given to the owner on 15 Dec was wrong.
  The clean measurement of the pass width is at 6 GB with the batch at 128, switch off against 512.
- Sweep M (19:31) sent no request: with the stop at 80 C and the PC at 79 to 81 C from other work, the watchdog stopped
  three windows before their first request and one was not judged.
- **Measured** (binary `EBABB916`; the engine's test suite at `14db53c`: 269 passed, 0 failed, 9 ignored):
  - At 6 GB with the batch at 128 (whole layers, two buffers, one piece, 869 slots), one session: switch off 2.92 s;
    `QWEN4_PF_SUB=512` **2.27 s** (1,782 tok/s), 22% faster. The pass width is worth that much when the scratch is there.
  - At 4 GB, interleaved: `QWEN4_PF_SUB=256` 3.63 s and 3.61 s (the arena leaves one window buffer; cap 4,352) against
    the defaults 3.43 s (two buffers). The wider pass and the second buffer take the same VRAM; one without the other is
    the slower combination. Both together need about 15 to 20 MB less arena at 256 rows.
  - The first run of the 256 arm (19:39) met a busy PC (decode 6.7 tok/s) and is not a number.
- Still to do on this switch: a load line that says the pass width and the arena (a window must be able to prove the arm),
  and the direct rows for `res`, `mq8` and `inj` (no copies in and out of the resident buffers: 8.8 MB less arena at 256 rows).

### Open, in order
1. A logit-level parity check inside the engine (the API returns no logprobs): the same prompt through the
   windowed and the whole-layer path in one process, logits compared.
2. The exposed upload of a piece (1.29 s): overlap the later windows with the dense part.
3. The dense part (2.0 s a 4K piece): find its cost a layer-group.
4. Before it goes live: the owner's quality check of the direct rows (`QWEN4_MOE_IQ4XS` off) and of the windows.
5. Longer prompts: a piece holds about 4K tokens (114 KB of scratch a token), so the upload passes return.
6. Decode at 4 GB: measure the GB/s of every dense and expert kernel of a one-token step (`QWEN4_BENCHMV`,
   `QWEN4_BENCHGEMM`: dense 259, expert hits about 74, the card 448 on paper); then the kernels far from the bus.
   At the store size of 4 GB that is the last lever inside the cap; 50 tok/s needs about 1,700 slots.


## DFlash2/DMTP branch at 4 GB VRAM / 14 GB RAM, 14 December 2026

The owner set the targets for this branch: 4 GB VRAM, 14 GB RAM, 1,048,576-token context with nvfp4c KV,
prefill 3,000+ tok/s, decode 50+ tok/s sustained on prose at temperature 1.0. Worktree on the PC:
`D:\strata8gb\df2` (branch `wt/issue81-dflash2-dec12`); the build of tip `a747bfd` is 3,924,480 bytes, sha256
`64541536A16E87934B4331F5A103F1108487880E764FE79707CAFF85B0ABB413`. Window harness: `strata8gb-q4/q_win_df2.ps1`
(from `q_win_verify5.ps1`: the moved guard path, an unloaded Studio engine passes the gate and stays unloaded,
`-ExtraEnv`, `-Repeat`). Fixtures `prompt-prose-4k.txt` (4,041 tokens, asks for a 1,200-word essay) and
`prompt-prose-1k.txt`.

### Measured (4 GB flag, 14 GB RAM, 12 threads, live-tuned profile, BELL on, temperature 1.0, top_p 0.95, top_k 20, seed 42)

| Drafter | Request | Prefill (4,041 tok) | Decode (128 tok) | Drafts accepted | Verify pass |
| --- | --- | ---: | ---: | ---: | ---: |
| DFlash2 width 1 | 1 (cold) | 46.52 s (87 tok/s) | 17.6 tok/s | 41/86 | 74.2 ms |
| DFlash2 width 1 | 2 (warm) | 22.67 s (178 tok/s) | 21.8 tok/s | 31/96 (32%) | 51.0 ms |
| native MTP width 1 | 1 (cold) | 38.67 s (105 tok/s) | 22.9 tok/s | 45/82 | 57.3 ms |
| native MTP width 1 | 2 (warm) | 14.23 s (284 tok/s) | 27.3 tok/s | 51/76 (67%) | 50.7 ms |

GPU timeline of one 2-row pass, warm request (ms a step): dense 11.07 (recurrent 6.83, attention 4.24),
router 1.69, expert kernels 3.73, wait 30.82 (the CPU's experts, then the combine and the next norm), gap 2.28.
The MTP draft adds 6.38 ms a step and about 4.7 ms is outside both; DFlash2's own draft takes 6.4 ms a step.

### What the numbers say

- At temperature 1.0 the model's own MTP keeps 1.68 tokens a step and DFlash2 1.33. The pass time is the same
  for both, so MTP is the faster drafter at this temperature today: 27.3 against 21.8 tok/s.
- The expert store holds 298 slots (DFlash2) or 307 slots (MTP) of 10,240. Two thirds of a pass is the CPU
  computing the experts the store lacks.
- The engine's own accounting at the 4 GB flag: dense 2.430 GB, expert cache 0.566 GB, KV 0.105, indexer 0.021,
  DFlash2 0.163, workspace 1.005 GB: 4.29 GB in total against a plan of 4.00 GB. The planner reserves 0.45 GB
  for a workspace that measures 1.0 GB.
- `--cpu-bench` (full sweep): the expert kernel takes 57.6 to 64.4 us an expert at one row and 8 threads
  (28 to 31 GB/s); the same bytes read alone take 43.9 us (41 GB/s; 45 GB/s at 10 threads). The `QWEN4_CPU_DOT`
  candidates are bit-identical and within -7% to +19% of the engine kernel at one row.
- The dense weights are Q8_0 in the model file (the output head is Q6_K): 2.43 GB in VRAM.
- Profile of the warm request (`QWEN4_PROF`, build `a747bfd`): 84 steps, 38,188 expert evaluations on the CPU
  (29% store hit), 29,814 distinct experts, 2.31 s of CPU expert time: 27.5 ms a step, 77.5 us a distinct expert.
  A step is 55.9 ms: 27.5 CPU experts, 11.1 dense, 1.5 router, 3.6 GPU expert kernels, 1.8 gap, 6.4 drafter, 4.9 other.
- CPU prefetch (`f0cfa2c`, reverted): `QWEN4_CPU_PF` at 4, 16 and 64 lines, interleaved over two rounds, gave
  57.9, 61.5/65.6 and 65.5/64.9 us an expert at E=13 R=1 T=8 against 53.7/54.7 with it off. No gain.
- DFlash2 acceptance moved between two runs of the same request: 31/96 and 43/84. Single runs do not settle the
  comparison with MTP (51/76 in one run).

### Next experiments, in order

1. A window with `QWEN4_PROF=1` on the new build: misses a pass, CPU time a pair, hit rate (`a747bfd`).
2. Store size without a quality change: `QWEN4_KVC=0` or 512, and the tight tier. One slot is 1.90 MB.
3. The CPU kernel: software prefetch is measured and gives nothing (see above). Left to try, each small: the
   hidden stage on the pool (`QWEN4_CPU_DOT=hidden`, -7% at one row in `--cpu-dot-check`), pinned pool threads,
   large pages for the locked experts.
4. Prefill: one `QWEN4_PPT=2` run to see which stage dominates, then the layer-buffer split for a small store.
5. Dropped: 4-bit dense weights. The owner keeps attention projections, routers, embeddings and output heads in
   higher precision. Outside that list are the shared expert, the hyper-connection matrices and the PLE
   key/value: 0.54 GB, a 4-bit saving of about 0.2 GB (about 115 slots).

## Qwen4 DFlash2 and memory-budget audit, December 12

The Windows tests used the Mix-33G target, the RTX 3070 Ti Laptop, 1,048,576-token context capacity, nvfp4c KV, 4 GB VRAM, temperature 0.55, top_p 0.95, top_k 20, seed 42, and no CUDA graphs. The fixture submitted 4,008 prompt tokens and requested 96 output tokens.

| MTP profile at 12 GB RAM, 12 threads, BELL on | Request order | Prefill | Decode |
| --- | --- | ---: | ---: |
| Lean | 1 draft, first request | 23.48 s | 28.99 tok/s |
| Live tuned | 1 draft, first request | 22.56 s | 28.65 tok/s |
| Lean | 2 drafts, second request | 11.06 s | 17.97 tok/s |
| Live tuned | 2 drafts, second request | 13.95 s | 27.66 tok/s |

The two-draft requests came second in both processes. Compare prefill by request order. The live-tuned profile tested an early-stop threshold of 0.50 and recurrent commit replay. Its two-draft request verified 127 positions in 2.78 s. The lean profile verified 144 positions in 4.53 s. The profiles also differed in prefill flags and memory allocation, so these measurements do not isolate a single toggle. The live-tuned profile requested Direct X while enabling IQ4_XS, which disables Direct X in the layer-major planner. The benchmark verified context capacity, with about 4K used by this request.

The Q4 DFlash2 projection read stale quantized activations after uploading only its floating-point rows. It always ran the full seven-proposal block and transferred hidden states and candidates across PCIe. The patched pipeline quantizes current hidden rows and uses the resident target head and GPU top-k, visiting only the requested causal prefix. In the 4 GB VRAM / 14 GB RAM lean arm with BELL off and width 1, the unchanged head accepted 0/95 drafts at 13.58 tok/s. The head-only fix accepted 31/64 at 16.5 tok/s in the engine log. That request finished just after the benchmark client timed out, so its log is the source for that result.

The tap capture now averages the completed residual streams, matching PolyStrata's verifier and prefill path. The previous implementation captured the next layer's gated attention mixture. The layer-major live prefill rate now credits completed CUDA events and releases the four request-local events through their owning scope.

The first run with both fixes under the live-tuned 4 GB / 12 GB profile started with 252 GPU expert slots. The engine measured 0.48 GB of usable expert storage against a 0.52 GB minimum for layer-major prefill and fell back to chunked prefill. The request exceeded its remaining test window after the cold driver JIT. The lean profile started with 312 slots and completed with 32/63 drafts accepted, 18.52 s prefill, and 20.55 tok/s decode. Its live prefill samples rose from 63.5 to 210.6 tok/s during the request. The final engine average was 216 tok/s.

The audit also found that selecting DFlash2 allocated the native MTP layer and an MTP expert pool even though the two draft engines were mutually exclusive. The corrected planner allocates target verification snapshots independently. The Windows release built successfully and the Windows-target check compiled the regression test. The follow-up GPU run stayed gated at 79 °C against the 72 °C start limit. Studio remained available on its existing release. The next Windows run checks effective MTP slots, expert slots, layer-major dispatch, and one- and two-draft decode with the same fixture. The next source experiment is batching the five target-tap reads to remove per-tap synchronization. DMTP follows DFlash2 validation.

### GPU-resident DFlash2 verification and prefix resume

The Q4 candidate writes the five target tap vectors into the drafter's existing eight-row staging allocation on the CUDA main stream. After target sampling and rollback, it feeds the retained prefix directly into the drafter. This removes the five host readbacks and their synchronizations from each verifier pass. Qwen4 records only committed rows in forward order, so its drafter also skips the per-feed host readback of a rewind log. Inkling continues to keep its rewind log. Target verification still checks BELL before sampling.

For append-only Studio turns the target state and drafter ring resume together in RAM. SSD checkpoints carry only the active drafter K/V window, in addition to the target state. Their cache identity includes the exact Q4 pack hash and the target's local file identity. Their manifests preserve separate partial tails within the same block and share the existing cache budget. A missing or mismatched checkpoint falls back to fresh prefill.

`QWEN4_DF2_PMIN` optionally trims the speculative suffix when a selector confidence falls below the threshold, with the first proposal always verified. The threshold is off by default pending calibration. Timing responses and the proxy trace record the effective threshold, trimmed positions, and committed GPU tap rows. The harness supports fixed workload files, one- and two-draft arms with non-greedy sampling, and a same-request SSD resume check with an isolated benchmark cache. The raw request, response, and per-arm configuration stay associated.

Windows-target Rust checks, 13 cache tests, 47 Studio tests, and the proxy tests passed. The Windows harness dry runs passed all raw gzip/SHA-256 checks.

The Windows release build passed. The first attempt reached 339 GPU expert slots, then exhausted its startup budget before any requests. The repeat used the cached PTX and completed both arms under the 180 s Studio window. Startup status confirmed 1,048,576-token capacity, nvfp4c KV, the 4 GB VRAM and 12 GB RAM limits, 339 GPU expert slots, and native MTP disabled. The 4,008-prompt-token fixture and 96-token outputs used temperature 0.55, top_p 0.95, top_k 20, seed 42, BELL on, and CUDA graphs off.

| Q4 DFlash2 arm | Decode | Drafts accepted | Target verification | Drafter time | Committed GPU tap rows | Prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier width 1 | 20.55 tok/s | 32/63 | 3,799 ms | 651 ms | — | 18.52 s |
| Candidate width 1, first request | 23.18 tok/s | 32/64 | 3,496 ms | 415 ms | 96 | 36.63 s |
| Candidate width 2, second request | 23.21 tok/s | 41/82 | 3,547 ms | 342 ms | 95 | 11.17 s |

Both candidate arms reported zero cached prefix tokens. The prefill measurements vary with request order and run conditions. The candidate width 1 gained 12.8% in decode against the earlier Q4 DFlash2 result, and the two widths tied in this single run. The existing matched one-draft MTP result is 28.99 tok/s. Target verification still takes about 3.5 s in both DFlash2 arms. The harness verified and saved the full raw requests, responses, effective configuration, and engine logs. Studio returned to wake-on-request on its existing release.

A separate SSD smoke test restored all 997 tokens in 76 ms. Its two requests had identical wire hashes, seed and sampling settings. The sampled messages diverged after 101 common characters. The SSD path is therefore experimental and requires `QWEN4_DF2_DISK_CACHE=1` in addition to the normal SSD cache configuration. The smoke harness now flags sampled-message divergence and retains both raw traces. Append-only live resume still needs a dedicated Studio test. The next Windows check compares target and drafter states and the first differing target logits on a fresh control and SSD restore. The next speed test profiles GPU and CPU expert work inside the verifier using the same 4 GB / 12 GB configuration.

### Q4 DMTP preflight and DFlash2 verifier timing

The instrumented 4 GB VRAM / 12 GB RAM DFlash2 run recorded 54.21 ms on the GPU timeline for a two-row verify pass and 66.35 ms for a three-row pass. The CPU expert wait plus GPU combine/next norm accounted for 36.21 and 44.49 ms respectively. With `QWEN4_CPU_DOT=rows` they measured 35.87 and 44.31 ms. This experiment did not establish a repeatable verifier improvement. The expert locks also differed between processes. The first rebalanced to 9.30 GB; the `rows` arm unlocked 4.42 GB and added no replacements, ending at 4.99 GB. Both runs used the same 4,008-token request, temperature 0.55, top-p 0.95, top-k 20, seed 42, BELL on, and no CUDA graphs. The profiled timings include instrumentation overhead. Full wire traces and configurations were captured.

The official [Piggy12 Qwen4 DMTP checkpoint](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) at revision `dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe` was downloaded on the Windows PC and matched the publisher's SHA-256. The Q4 converter produced a 202,487,808-byte pack at `D:\strata8gb-ab-dec12\dmtp-piggy12\Piggy12-Qwen4-35B-A3B-DMTP-Q4.pack`, SHA-256 `BE5354E1B680B5408A2BE3AD5C336B44154FF5055609E483A3F3BAEB4CBE644F`. The independent pack check validated all 121 entries, sampled quantized rows, and exact f32 vectors. The existing Windows DFlash2 loader rejected the separate DMTP architecture ID. No DMTP request or throughput measurement ran.

The next Windows experiment is to compare native MTP T1 and the predictive hidden row against the [reference DMTP runtime](https://github.com/Sylvan820/sglang-dmtp) before connecting the draft continuation. The checkpoint requires its own post-HC taps, T1 residual conditioner, hyper-connections, attention output gate, M-RoPE, and one full-attention cache. For text at 1,048,576 tokens, that layer alone would consume 2 GiB as BF16 device K/V. Its state needs host-backed storage inside the existing context budget. The reference launcher uses different target packaging, CUDA graphs, and four-way tensor parallelism. Studio returned to wake-on-request on its existing release.

### MTP comparison with the Antigravity session

The Antigravity engine logs show 35.7 tok/s for 192 output tokens (82/110 drafts accepted), 33.6 tok/s for 328 (146/182), and 31.0 tok/s for 1,398 (606/792). These were Studio requests with 21K–42K total input tokens and prefix reuse. The 39.9 tok/s verification run generated 16 tokens after a 25-token input and accepted 8/8 drafts. The 30.47 tok/s verification run used a 3,063-token prompt, 32 output tokens, and temperature 0.7. They establish the older engine's observed performance on those inputs.

The December 12 fixture explicitly disables thinking and uses a fixed 4,008-token input, no reused prefix, and a 96-token output budget. The retained production binary ran the identical request body at 21.51 tok/s and the first candidate ran it at 26.80 tok/s, both at 4 GB VRAM / 14 GB RAM, 10 threads, and BELL off. Actual startup expert locking was 6.6 GB versus 12.1 GB, so this pair does not isolate a binary change. A later candidate with BELL on reached 28.96 tok/s at 14 GB RAM (10 threads, second request) and 28.99 tok/s at 12 GB (12 threads, first request). Available measurements do not identify the RAM cap as the cause of the gap to the historical Studio turns. Next GPU comparison uses the archived baseline and candidate at the same profile, with the same sampled workload and cache state, and logs actual locked memory and verification timing.

On the 12 GB fixture, Q4 DFlash2 took 4.67 s versus MTP's 3.31 s for 96 tokens. Its verification cost was 3.80 s (63 passes) versus 2.70 s (56 passes), and draft computation took 0.65 s versus 0.34 s. Acceptance was 32/63 versus 40/56. Higher verification time accounts for about 1.10 s of the 1.36 s decode gap. The guard read 82–85 °C during this follow-up, above the 72 °C GPU start threshold.

## Windows GPU benchmark, December 12

Matched 4,008-token prompt and 96 output tokens. Temperature 0.55, top_p 0.95, top_k 20, seed 42. One-million-token capacity, nvfp4c KV, 4 GB VRAM, 14 GB RAM, 10 threads, CUDA graphs disabled.

- Live baseline copy, one MTP draft, BELL off. 21.51 tok/s with 37/58 drafts accepted. First candidate at the same cap gave 26.80 tok/s with 38/58 accepted. This is a single matched pair.
- Fixed candidate with cap 4, request widths 4 then 1. BELL off gave 14.33 and 24.08 tok/s. BELL on gave 18.24 and 28.96 tok/s. At width 4 BELL reduced mean verification from 125.9 to 97.2 ms per pass. Width 4 remained slower than width 1.
- Fixed Q4 DFlash2 at width 1 completed at 13.58 tok/s, accepting 0/95 drafts. Runtime parity is open. DMTP remains pending.
- The initial width-4 GPU crash came from using different rollback modes at allocation and dispatch. Both now use the mode stored by the resident engine. DFlash2 startup also exposed an incorrect equality check between drafter and target attention head dimensions. Both fixed paths were verified by Windows runs.
- Completed benchmark results now record launch options, executable and drafter hashes, configured and reported settings, and Qwen4 environment overrides. Raw requests, responses, and engine logs are retained. Studio returned to wake-on-request with the baseline release after each window.


## Local Qwen4 verification and recording, 11 December 2026

The sampled benchmark uses temperature 0.55, top_p 0.95 and top_k 20. The bounded PC comparison checks the reported drafter and BELL setting on each response and saves the exact request and response bodies, hashes, seed, timings and draft width. The local engine now distinguishes proposed, tested and accepted drafts and reports whether the BELL worker was initialized. BELL remains opt-in.

The Windows-target engine and tests pass cargo check. The trace proxy passed 104 tests, the benchmark harness passed 4,887 synthetic checks, and four host tests passed for the DFlash2 target-feature ring, including partial acceptance and a prompt longer than the ring. Local Q4 DFlash2 is wired to the server and command-line generation paths. Its current request path reads the prompt from scratch because existing prefix snapshots lack the features the drafter consumes.

Production has not been updated. The Studio guard reported CPU 79.9 °C against the 72 °C start threshold and SSH timed out. Pending in order: on the 3070 Ti, compare native MTP at widths 1 and 4 with BELL off/on, verify Q4 DFlash2 forward values and benchmark it under the same settings, then begin DMTP. No GPU speedup or acceptance result is claimed for the new build.


State lives in three places, this file is the durable truth:
- Layer B (this file) = what is done / blocked / ready
- Layer A (GitHub)    = execution: labels `status/*`, Milestones `Phase-*`
- Rule: the manager flips labels AND checkboxes in the SAME action.
- Dependency: `Blocked by: #N` in issue bodies; workers only get `status/ready`.

## STATE at 11 Dec 2026: Qwen4 Production Readiness (Mega Issue #137, `wt/issue134-resource-budget`)

- **Design & Decision Log:** [`docs/QWEN4_ARCHITECTURE_LOG.md`](docs/QWEN4_ARCHITECTURE_LOG.md) (ADR-001 through ADR-005).
- **Consolidated `master` (`7394856`, PR #136):** includes disk KV Phase 1, `[IMAGE/VIDEO/AUDIO_REMOVED]`, `QWEN4_COMMIT=1`, `QWEN4_MMA8=1`, and small-cache prefill fallback (`#135`).
- **In PR (`wt/issue134-resource-budget`, `#137`):** configurable hard VRAM/RAM budgets (`1M`-safe with `pk` in host `KvStore`), Level 1/2 idle sleep + flush-before-sleep + auto-wake, 3-tier agentic KV cache (Tier 0 live RAM, Tier 1 prompt-end snapshot, Tier 2 MTP-compatible `Q4PC1` SSD LRU cache), single-buffer `prefill_lm2`, global frequency-ranked hot-expert RAM locking, and visual Studio UI budget/sleep/SSD controls.
- **Pending:** PC verification window once CPU < 72 °C (4 GB / 14 GB 1M check, `#120` `D=2,3`, `#121` `QWEN4_PPT`), then merge PR into `master`.

## STATE at 6 Dec 2026: Qwen4-35B-A3B (issue 81), manager-qwen4

The owner uses the Qwen4 engine through Studio (port 8080 -> engine 127.0.0.1:8092: 500K context, `--mtp --kv q8_0`,
`QWEN4_NO_KVSTAGE=1`). Engine source: `src/qwen4.rs`, `src/qwen4_serve.rs`; the binary takes `--qwen4 <model>` as its
first argument.

**The owner talks to this server: it stays up while agents work.** Its watchdog (`q4serve.ps1`) stops the engine at
CPU 88 C, GPU 83 C, or after 3 s without the charger, as the owner's rules say; `q4keep.ps1` starts it again once no
engine has run for 15 s, the charger has been back for 10 s and CPU is under 84 C and GPU under 80 C (at most 3 starts
in 30 min). On 6 Dec the watchdog stopped the engine for a charger drop at 11:21 and nothing started it again: one hour
without a server. A manager who stops the server for a build or test window pauses the keeper first
(`q_server.ps1 stop` does; `q_server.ps1 start` lifts the pause). A UI deploy or an engine build is the only reason to
stop it, and it comes back in the same window.

### Merged on 6 Dec, each measured on the card before its merge

| Master | PR | What | Numbers |
| --- | --- | --- | --- |
| `3517172` | 93 | Issue 81: Studio reads the live engine (name, external-engine card, offline state), chat-first layout | Build clean; browser check at 1440 / 1024 / 390 px |
| `b600df6` | 94 | Issue 81: host K/V page-locked only as the context grows; routed-expert pages locked in RAM | 500K server, fresh start: first request 19.4 -> 61.0 tok/s; 3.6K-token prompt 20.2 -> 50.4 tok/s; SSD reads in that decode 1,000 to 2,700 -> 2 to 35 MB/s; the answer of the 4.8K-token recall prompt is unchanged |

### Studio on the Claude desktop design system (issue #109, PR #112) — in review
Branch `wt/issue109-claude-ui`. Chat surface, rails, Config and Bench restyled on the kit in
`itzrnvr/designs@6ea2207` (tokens vendored verbatim), with Dark (default) / Light / System modes. `npm run build` and
`oxlint` clean, 10/10 unit tests, screenshots at 390 / 768 / 1280 / 1440 px in both modes, no horizontal overflow.
PR #112 uses one chat header and keeps metrics docked down to 768 CSS pixels. Chat replays prior reasoning and reads the engine-reported final token rate. The Qwen4 MTP indicator reads the engine’s MTP flag. Browser checks used simulated streaming. Issue #111 follows the redesign. Studio keeps sampling and metrics in one scrollable right sidebar with independently collapsible sections. Separate model and effort menus apply a selection on click. The metrics rail reports Windows RAM, physical disk I/O, both fan speeds and engine KV allocation, with prefill and decode rates from completed requests.

Decode on 6 Dec: 61 tok/s on the first request after a start, 65 tok/s greedy and 50 tok/s sampled at a 3.6K-token
prompt. The owner's own requests that day (11.1K-token prompts, sampled, answers of 41 to 52 tokens) ran at 32 to 36
tok/s: 22 steps in 1.26 s, 57 ms a step against 27 ms at a 34-token prompt. Answered the same afternoon: the step time is flat with the context and the cost is the start of each answer (see
"Decode after a prefill" below). Not yet measured: 500K.

### Prefill kernel (issue 81), 6 Dec afternoon: branch `perf/qwen4-mma9`
A second schedule of the v8 expert GEMM (kernel text and generator under `tools/qwen4-kernel`, opt-in with
`QWEN4_MMA8`): the weights are read by ordinary loads into registers two stages ahead and unpacked from registers into
a double-buffered int8 tile; one barrier per stage; no `cp.async` for the weights. Bit-exact for IQ4_XS, Q4_K and Q5_K
in both shapes (0 differing values in the standalone bench). Interleaved A/B against mma3 under sustained load
(8 alternating rounds, medians of the last 4, 32 experts x 256 rows):

| shape | mma3 | new | new faster by |
| --- | --- | --- | --- |
| IQ4_XS gate\|up | 1,647 us | 1,231 us | 25 % |
| Q4_K gate\|up | 1,769 us | 1,427 us | 19 % |
| Q4_K down | 922 us | 798 us | 13 % |
| Q5_K down | 1,158 us | 793 us | 32 % |
| Q5_K gate\|up | 2,710 us | 1,421 us | 48 % |

Inside the engine (the owner's window, one run each, 16K prompt): prefill 2,026 tok/s with mma3 and 2,096 tok/s with
`QWEN4_MMA8`, the same output. The expert kernel is a small part of the whole prefill: 3.4 %. The first start of a
binary with a changed kernel text pays NVRTC's compile of the whole module once (113 s); the disk PTX cache makes
the next starts fast. Next: the engine's `QWEN4_PFT` breakdown of a prefill, to see where the other 97 % go.
What limits the new schedule (Nsight Compute, IQ4_XS gate|up): instruction issue. Per stage an SM issues about 4,450
floating-point instructions (the per-output scaling, pinned by bit-exactness) and about 2,000 integer instructions
(mostly the unpack); the schedulers issue 58 % of the cycles, and the compute phase and the unpack phase take turns.
Next experiment: interleave the unpack of stage st + 1 with the compute of stage st (up to about 1.7x), then the X
copy issue.

Two rules for kernel measurements on this card, from 6 Dec: its clock drops under the power cap (1,515 to about 1,100
MHz under sustained load), so a kernel measured first on a cool card is up to 22 % faster than the same kernel measured
later; compare kernels only interleaved (`KB_AB=1` in kbench). And kbench's filter is a plain substring of the entry
name.

### Decode after a prefill (issue 81), measured on the live 500K server, 6 Dec
The steady state is about 22 ms per step (about 75 tok/s with MTP), and it is flat with the context: 31.4 and 32.2 ms
per step over 256-token answers after a 4K and a 16K prompt. What costs speed on real answers is the start of each
answer after a prompt of 4K or more:
- the first three steps take 110 to 150 ms each (about 0.35 s per answer, the same at 4K and 16K);
- the step time then falls from about 35 ms to 22 ms over the first 100+ steps.

Cause, from the engine's code: every prefill clears the VRAM expert cache (the prefill uses that memory as work
space), and the warm start refills it in the background with the experts of the last 1,024 prompt tokens, one whole
layer at a time; an expert the answer needs and the warm list lacks is promoted only after 4 misses, and every miss is
a computation on the CPU.

Measured in the owner's window (command-line engine, 4K prompt, 128 tokens):

| run | hit rate | CPU expert evaluations | experts promoted | decode |
| --- | --- | --- | --- | --- |
| as it is (`QWEN4_PROMOTE_MIN` 4) | 63.4 % | 16,849 (1.12 s of the 2.59 s) | 1,652 | 49.5 tok/s |
| `QWEN4_PROMOTE_MIN` 2 | 71.3 % | 13,925 | 5,112 | 43.3 tok/s |

Promoting earlier raises the hit rate and still loses: every promotion stages 1.9 MB. So the lever is what sits in the
store, not how fast it is refilled: a warm list chosen from the experts decode used in earlier answers, and a cheaper
promotion. A second lead: with the K/V in VRAM (command-line runs, 16K cells) a step costs about 12.6 ms besides the
CPU-expert time; the owner's server (500K cells, K/V in host RAM) never goes below 22 ms a step, on a 34-token prompt
included. Not yet measured side by side; if it holds, the first 64K cells of a long-context server in VRAM would make
every conversation under 64K about 1.7 times faster to decode.

### Merged on 6 Dec, afternoon: the second wave (manager's round on the card before each merge)

| Master | PR | Issues | What | Numbers |
| --- | --- | --- | --- | --- |
| `198ff69` | 104 | 96, 103 | Qwen4 server: sampling controls per request; the API for agentic clients: tools in the prompt as the model's chat template says, tool calls back as `tool_calls` and `tool_use`, tool calls and results replayed, reasoning replay, `POST /v1/messages` plain and streamed, `count_tokens` | `cargo test` on the PC 66 passed; 82 golden prompts byte-identical to the template; 16 live checks pass on the owner's server |
| `4a58c68` | 100 | 97 | Studio proxy manages the Qwen4 engine: model list, per-family config, a guard with one gate for every automatic start, in-process sensors | 74 unit tests on the PC; the guard stopped the engine for a 9 s charger drop at 14:16:56 and started it again at 14:17:20; a proxy restart adopts the running engine; a settings change shows on the engine's command line |
| `7ebae6e` | 101 | 98 | Studio: Models tab with Load / Unload, model settings, sampling controls with presets, guard banner | 36 of 36 checks at three widths; live: 42 models listed, the loaded one marked |

The owner's server runs the merged engine (binary built from the integration branch of PR 104) in managed mode since
14:14 IST: the Studio proxy starts, guards and restarts it; a restart takes 9 to 11 s; the old watchdog and keeper are
retired. The model's chat template is `docs/qwen4-chat-template.jinja`; the sampler and the API have unit tests that run
on the PC (`cargo test --bin strata8gb`, 31 s).

Two facts learned the hard way on 6 Dec. The engine is not bit-reproducible: experts missing from the VRAM store are
computed on the CPU with other rounding, so two runs of the same greedy request differ after about 190 characters; tests
of sampler changes compare against the old sampler in unit tests, not live. And this card's clock drops under its power
cap, so kernels are compared interleaved only.

Not built yet, in the order the owner asked: a draft length above one (issue 120, in work: see the section of 6 Dec, night);
the decode work above (the expert store); the prefill profile (issue 121, in work); the expert kernel's unpack interleaved
with its compute (up to about 1.7x on that kernel); a default reasoning effort in the Studio settings (today
`QWEN4_EFFORT_DEFAULT` in the engine's environment, else `high` since issue 106).

### Dispatched on 6 Dec, night: chained MTP drafts (issue 120) and the prefill part timing (issue 121)

The owner asked for the status of the draft length, then stopped a design that was not grounded ("check the model card of
this model and the MTP head and the polystrata and llama cpp impl"). The roadmap's line "a lookup drafter or a trained draft
head would be a second source" was wrong and is withdrawn. What the four sources say:

- **Model card** (Qwen/Qwen4-35B-A3B): "MTP: 1 layer, trained with multi-steps" (2B parameters). The block is trained to
  draft token after token from its own output.
- **The file**: `qwen4exp.block_count = 41`, `nextn_predict_layers = 1`: 40 main layers and one MTP block, `blk.40`.
- **PolyStrata** (`reference/polystrata/engine/src/qwen35/q36_engine.cu`): `--mtp N` takes 0 to 7 drafts a step (5456).
  `spec_step` (3960) chains the one block; the window `[x, d1..dD]` goes through the main model once; the accepted rows are
  committed (`commit`, 3099); the next step's first MTP call re-runs the block over the accepted drafts with the main
  model's true hidden rows (`forward_mtp`, 3083).
- **llama.cpp** (`common/speculative.cpp`, `common_speculative_impl_draft_mtp`, master `845648f8a0a7`): with a single
  trained head each draft step feeds the head's own output hidden back, up to `--spec-draft-n-max` (default 3), and stops
  early under `--spec-draft-p-min`.
- **This engine**: one draft a step, hard-coded, in the server's loop and in the command-line loop.

Corrected measurement of 6 Dec (`q_win_d.ps1`; its first version ran MTP in both arms, because the base arguments already
held `--mtp`, and proved nothing: an arm is what its log line says it is):

| 4K prompt, 0.7 temperature | without MTP | with MTP, one draft |
| --- | --- | --- |
| 256 tokens | 5.49 s and 5.53 s (46.5 tok/s) | 4.83 s and 5.03 s (51.9 tok/s); 66 to 72 % of the drafts accepted |
| 1,024 tokens | 19.38 s (52.9 tok/s) | 17.66 s (58.0 tok/s); 64 % accepted |

One draft a step is 10 to 12 % faster. A step costs 21.5 ms with one row and 30 ms with two: a further row costs about 8.5 ms
at today's expert-store hit rates (71 to 81 %), so a second draft pays only if the block's second-position acceptance is
high enough.

In work (base `55c5e10`): issue 120 (`mtp-worker`, `wt/issue120-mtp-drafts`): D drafts a step ported from `spec_step`, one
snapshot a window row instead of a replay, `--mtp-drafts N` and `QWEN4_MTP_DRAFTS`, D = 1 untouched. Issue 121
(`ppt-worker`, `wt/issue121-prefill-parts`): `QWEN4_PPT`, a per-part timing of a prefill. The manager's round: a sweep of 1 to
4 drafts on the 4K prompt, and a 16K and a 4K prefill with the timing on.

### Drafter research of 6 Dec, night: DFlash2, DFly2, DMTP (the choice is the owner's)

The owner asked which drafter gives the most speed on every kind of work. `docs/DRAFTERS_QWEN4.md` holds the tables and
their sources. Nothing was measured on the PC with these drafters.

- **Tokens kept a check on this model at temperature 1.0**: the official DFlash2 file (`RadixArk/Qwen4-35B-A3B-Dflash2`)
  2.79 on chat, 4.52 on code, 5.02 to 5.54 on math; the community DFly2 files 0.5 to 1.3 lower on every one of six tasks;
  the DMTP file 4.62 on GSM8K and 3.82 on HumanEval (other testers); the native MTP with 3 steps 2.44 on chat (a
  768-token sample).
- **DFlash2 is the pick for this model and DFly2 is not** (it reads only the 10 attention layers; one maker moved to
  DFlash-2). **DMTP is a later addition**: below DFlash2 on the four public sets both report, and its runtime is still
  being validated.
- **A drafter pays on this engine only when a further check row is cheap.** A row costs about 8.5 ms today, so an 8-row
  pass would take about 84 ms and DFlash2 would lose on chat and be about level on code. It needs about 3.5 ms a row.
  Rows 3 to 8 were never measured.
- **The Inkling path of this repo already has a DFlash2 drafter** (`--draft-model`, `--max-draft` 1 to 7, `--draft-conf`,
  the adaptive width in `src/main.rs`). On this PC on 1 Dec it went from 35.7 against 36.9 tok/s to 45.6 and 47.2 with
  three parts (`session-analysis/V3_SPEED_LOG.md`, sections 9 to 11): the drafter's memory out of the expert store's
  budget, a multi-row check path that keeps the caches, and the CPU experts of several rows computed in the background.
- Next: the cost of 3, 5 and 8 rows on the Qwen4 path (one window, with the build of issue 120), then the three parts on
  the Qwen4 path, then DFlash2 on it (`docs/DRAFTERS_QWEN4.md`, sections 5 and 6).
- **The owner's direction (6 Dec, about 23:10 IST):** first the cost of one extra check position on the Qwen4 path down
  to 2 to 3 ms, then a block drafter with 8 positions a pass as the DFlash paper does, measured on every kind of work,
  prose included, and on more than decode; every measurement from now on at temperature 0.5 to 0.6 with sampling on
  (`AGENTS.md`). In work: four read-only analyses (the per-position cost of the Qwen4 check path, the doorbell and the
  commit of the references, the expert store's hit rate, the DFlash2 code against the RadixArk file), then the briefs for
  the engine workers. The window `q_win_r.ps1` (3, 2 and 8 positions a pass) waits for a CPU under 72 C: the PC idled
  at 73 to 76 C at 23:05.
- **What a check step costs, from the logs of 6 Dec** (`wind.*`, `winc.*`, `wine.*`, `winm.d1`; extracted without the GPU).
  One position: 21.5 ms = CPU experts from RAM 6.4 ms (77 misses) + the wait for the routing result 5.5 ms + attention
  1.8 ms + everything else 7.8 ms. Two positions: 29.3 ms = 12.5 ms (173 misses) + 7.6 ms + 2.5 ms + 6.7 ms. The second
  position brought 96 misses, 6.1 ms of CPU expert time, 2.1 ms of waiting and 0.6 ms of attention. One miss costs 54 to
  103 us (about 72 us in most). The hit rate moves about half a point for one per cent of the slots (1,761 slots 70 %,
  1,929 slots 74.5 %, one position).
- **Two things the logs cannot say.** The profile's `gdn` line is never filled (no `prof_add` for slot 1 in
  `src/qwen4.rs`): "gdn 0.0 ms" is not a measurement, and the GDN share of a step is unknown. And the hit rate against the
  slot count has two points only, both for one position: a routing trace and a simulator are the next measurement.
- **With 3 or more positions the engine takes another MoE path** (`hybrid = t <= 2`, `src/qwen4.rs` on
  `wt/issue120-mtp-drafts` at 10394): each missing expert is copied into VRAM one by one, with a sync a layer, and the
  CPU computes none. That is the first change of the check-cost work (`wt/q4-hybrid8`).
- **The rollback by replay** (PolyStrata's `commit(n_keep)`, `q36_engine.cu:3099`; llama.cpp PR 31669) is the second: it
  gives the snapshot rows back to the expert store (6 rows at 8 positions, about 210 slots, 11 %). For one sequence
  llama.cpp measured it flat in speed (-0.1 % and +0.5 %); its gain there is memory.

### 7 Dec 2026, 01:45: the first decode with 3 and 8 rows, on the hybrid path (`wt/q4-hybrid8`, binary `strata8gb-hyb8.exe`)

Window `strata8gb-q4/q_win_h.ps1`, parts A (152 s with the restart) and B (55 s), the engine back in 9 s each time. 4K
prompt, 256 tokens, temperature 0.6. Slots: 1,929 at 2 rows, 1,894 at 3, 1,720 at 8 (the snapshot rows take 209). The
first start of the binary spent 103.8 s in its load because it compiled its kernels (the PTX cache in `%TEMP%` had been
emptied); every later start loaded in 5.4 to 5.9 s.

| One check step | 2 rows | 3 rows | 8 rows |
| --- | ---: | ---: | ---: |
| verify ms a step | 29.4 | 36.4 | 73.0 |
| missing experts a step | 189 | 246 | 726 |
| CPU time for them | 12.8 | 16.1 | 39.8 |
| the wait for the routing result | 7.7 | 10.6 | 20.9 |
| attention | 2.5 | 3.1 | 6.8 |
| all the rest | 6.4 | 6.6 | 5.5 |
| draft and rollback a step | 2.0 | 3.6 | 10.3 |
| hit rate of the store | 70.2 % | 74.4 % | 71.4 % |
| tokens kept a step (the MTP chain) | 1.67 | 1.88 | 1.98 |
| tok/s | 52.4 | 46.2 | 23.6 |
| **the old path at 8 rows** (`QWEN4_HYB_ROWS=2`, 64 tokens) | | | **409.1 ms, 4.48 tok/s** |

- **The change makes an 8-row step 5.6 times shorter: 409.1 ms to 73.0 ms.** On the old path the log shows what it was:
  `0 hits, 43557 misses` and `0 expert evaluations on the CPU`. The 2-row control equals master (29.4 against 28.7 to
  31.2 on 6 Dec).
- **One extra row costs 7.0 ms from 2 rows to 3 and 7.3 ms from 3 to 8**: 96 more missing experts a row (4.75 ms of CPU
  time at 54.8 us a miss), 2.05 ms more waiting for the GPU's dense work, 0.75 ms more attention. The rest does not grow.
- **The CPU expert path runs at the RAM limit**: 726 misses are 1.38 GB a step, read in 39.8 ms, 34.7 GB/s (26 GB/s at 2
  rows, 29 at 3). A kernel cannot make the miss time of a step shorter: only fewer bytes can.
- **The owner's 2 to 3 ms a row needs about 130 to 190 misses a step at 8 rows instead of 726**: a hit rate of 93 to 95 %
  for the union of 8 rows against 71 % today. The routing trace and `strata8gb-q4/analysis/store_sim.py` are next.
- **The MTP chain is not the drafter for 8 rows**: by position 64 %, 43 %, 29 %, 0 % (82/129, 35/82, 10/34, 0/10): 1.98
  tokens a step at 8 rows against 1.67 at 2. DFlash2 is the drafter for that width (`docs/DRAFTERS_QWEN4.md`).
- With those costs an 8-row DFlash2 pass (about 73 ms of verify and 3 ms of drafter) would run at 31 tok/s on prose, 38 on
  chat, 60 on code and 69 on math (illustrative: published acceptance of 1.8 to 5.3 tokens a step).
- A second agent reviewed the change before it ran and found no defect (`docs/handoffs/issue81-hybrid8.md`); `cargo test`
  on the PC: 116 passed.

### Merged on 6 Dec, evening: the API for real clients as DeepSeek's (issue 106, PR 107, master `bafbc6c`)

The owner: "check deepseek v4.1 api docs for openai an anthropic client, and their req res system and format and just copy
that over". Found with the real clients before the change: Claude Code 2.1.326 was refused on its first request (`400
messages.1: unexpected role system`; it puts a `system` message inside `messages`), and it turns thinking on with
`thinking: {type: "adaptive"}` and `output_config: {effort: "high"}`, which the server ignored; a DeepSeek effort word
such as `none` was a 400; thinking was off by default where DeepSeek and the model card have it on.

What the server does now (`docs/qwen4-api-format.md`): DeepSeek's thinking controls and effort words on both endpoints;
thinking on at `high` when a request says nothing (`QWEN4_EFFORT_DEFAULT` still names the level); `max_tokens` 8192 or
65536 and optional on `/v1/messages`; temperature 1.0 with thinking on when the request sends none; a `system` message
between turns; tools with `defer_loading`; DeepSeek's usage objects and stream frames; the requested `model` echoed back.
On purpose not DeepSeek's: the 400 for a tool loop without reasoning (OpenCode and Crush send exactly that), dropping
earlier reasoning without tools, the 400 for a forced tool choice with thinking on.

The manager's round on the owner's server: `cargo test` 89 passed; the 18-check script 18 of 18; `openai` SDK 3.65.0
12 of 12; `anthropic` SDK 2.17.0 10 of 10; Claude Code completes a two-tool task in 3 turns (20 to 23 s) with its
reasoning passed back each round; OpenCode 2.3.2 on both endpoints and Crush work, with thinking in every round; Studio
checked in a browser. Two engine reloads through the proxy, 9.2 s and 9.3 s.

Three parser rules came out of that round (183b70b): a value the model wrote as a tag (`<parameter=Hangzhou>` on the
value's line, seen about once in a hundred calls) is the value; a missing `</parameter>` no longer makes the value
swallow the next parameter (told apart from a value that mentions the markup by the schema); prose after a finished call
no longer ends the generation, so a second call after a sentence is read (up to 400 bytes are held). Two engine log lines
to watch in real use: `a tool call inside the reasoning was not emitted` and `a tool call argument starts with markup`.

Real clients can be run against the owner's server from the control-desk Mac (recipes in the project's `AGENTS.md`): the
Studio proxy is reachable at `http://100.99.110.94:8080`; a small recording proxy on the Mac writes every request and
response; Claude Code, OpenCode and Crush run with their own config directories, so the owner's settings are untouched.

Open after this: the Studio preset Focused samples greedily with thinking on, where the model card asks for temperature
1.0 for thinking mode; with thinking on by default, clients that send no thinking setting are slower on this PC.


### Merged on 6 Dec, night: the reasoning rule and Qwen's sampling (issue 110, PR 113, master `4896ca2`)

The owner: "make it so it returns error on reasoning omission, it also breaks kv cache, and especially since qwen's template
keeps it", and "keep the qwen recommended sampling defaults for top_k, p and others".

- A tool loop that drops the reasoning of a marked turn gets the 400 of DeepSeek's thinking mode. The server is stateless
  and OpenCode leaves an empty reasoning out (Qwen often reasons nothing in later rounds, and an empty reasoning changes
  nothing in the prompt), so only a tool call made on a turn with non-empty reasoning carries a marked id (`call_r…`,
  `toolu_r…`). Turns without tool calls are not checked.
- Qwen4-35B-A3B model card sampling as the defaults of a chat or Messages request that leaves a value out: thinking on
  temperature 1.0, top_p 0.95, top_k 20, no penalties; thinking off temperature 0.7, top_p 0.80, top_k 20, presence 1.5.
  Before, thinking off was greedy.
- Manager's round on the owner's server: `cargo test` 95 passed; the rule 10 of 10 live checks; Claude Code, OpenCode on both
  endpoints and Crush complete a two-tool task with the rule live; `openai` SDK 12 of 12; `anthropic` SDK 10 of 10; the
  18-check script 18 of 18. Engine reload 16.6 s.
- Answered from the official model card: the template's `reasoning_effort` has exactly `xhigh`, `high` (default), `low`,
  `off`; the model may answer without thinking at any level except `off`; lower effort can cost more time in agent tasks.

### Merged on 6 Dec, night: the reasoning rule widened, and Studio sends the reasoning back (issues 115 and 116, PRs 118 and 117)

The owner: "No, always require reasoning, tool or not."
- With thinking on, the reasoning of every earlier assistant turn must come back, whether or not that turn made a tool
  call, and whether or not the request carries tools; otherwise 400. Tool-call turns show that they reasoned by their
  marked id (issue 110). A text-only turn has no id, so the server remembers it: a table of at most 4096 keys (a hash of
  the digest of the message before the turn and the turn's answer text); only answers made with thinking on and a
  non-empty reasoning are stored, so a turn that reasoned nothing is never refused. Fail-open after a restart.
- Studio sent only role and content back; it now sends `reasoning_content` on assistant turns that reasoned (PR 117; live
  on the PC since 20:04 IST, static files only).
- Manager's round on the owner's server (PR 118): `cargo test` 102 passed; tool-call turns 10 of 10 and text turns without
  tools 9 of 9 live checks; a three-question Studio chat with thinking on answers 408, 372 and 924; Claude Code and
  OpenCode on both endpoints complete a tool task and a second question in one conversation; Crush completes its tool task;
  `openai` SDK 12 of 12; `anthropic` SDK 10 of 10; the 18-check script 18 of 18. Engine reload 13 s.

### Speed window of 6 Dec, 19:15 IST (the owner's go; script `q_win_c.ps1`)
- The K/V in host RAM is not a decode cost (same 4K prompt, 256 tokens: VRAM 5.12 and 5.08 s, host RAM 4.91, 5.99 and
  5.05 s). The afternoon's lead is dropped.
- Decode is the expert store: after a prefill the store is empty; over 256 tokens after a 4K prompt 74.5 % hits, 25,580
  misses on the CPU, 2,974 uploads; `moe` 70 % and `moe_upload` 22 % of the time, of which copying missed experts'
  weights is 2.06 s of 5.05 s.
- Prefill 1,725 tok/s on the 16K prompt in that run; `QWEN4_PFT` prints chunk timestamps only, so the split is still
  not measured.
- Next: a 1,024-token run for the warm hit rate and step time; keep the store across a prefill and fill it from earlier
  answers; a per-part prefill timing in the engine.

Still waiting on the owner: issue 111 (Studio without presets; reasoning effort and temperature as the only sampling settings).
The owner of issue 109 (the Studio redesign, PR 112) declined to include it; the choice is between doing it now on master
or after PR 112 merges.

### Merged on 6 Dec, night: Studio on the Claude desktop design system, and without presets (issues 109 and 111, PRs 112 and 123)

- **PR 112 (issue 109)**, merged at the owner's word ("merge the studio pr"); master `a1a8af0`. One conflict was resolved
  in `ui/src/components/ChatPanel.tsx`: the redesign's `historyMessage` sends `reasoning_content` from both places that build
  a history, so it replaces the `toWire` helper of PR 117. Live since 21:24 IST with the new `proxy.py` (disk and memory
  numbers for the Metrics panel). Verified in a browser against the live server: a two-question chat answers with the
  reasoning sent back; light and dark modes; no overflow at 390 px; no sparkle icon.
- **PR 123 (issue 111)**: no presets. For Qwen4 the sampling settings are the reasoning effort (Off, Low, High, X-High) and
  the temperature (1.0 with thinking on, 0.7 with it off); everything else is the model card's value for the mode, fixed and
  sent on every request; a fresh seed a request by default. Live since 21:45 IST (static files only). The recorded request
  bodies carry the model card's values.
- **A restart of the proxy leaves the engine running but not owned by it** (`engine_proc.managed` false). `POST
  /api/engine/reload` makes it managed again: do it after every proxy restart, and read `managed` afterwards.
- **Windows on the owner's server** (owner, 6 Dec 2026, 21:40 IST): "you can stop the engine and test anytime" does not make
  a long test allowed. A chained run of about 8 minutes (five draft arms, then three prefill arms) was stopped by the owner
  after one arm. The rule is in `AGENTS.md`: one window at a time, a few minutes at most, the CPU cooled to 72 C before the
  next one, the owner's word for anything longer.

### Delivered, not measured (issues 120 and 121): they wait for the owner's go for a short window

- **Issue 120** (`wt/issue120-mtp-drafts` at `934dcfb`): D drafts a step, ported from PolyStrata's `spec_step`; one snapshot
  a window row; `--mtp-drafts N` and `QWEN4_MTP_DRAFTS`. `cargo test` 108 passed; built. With D = 1 the binary loads exactly
  like master and decodes 1,024 tokens after the 4K prompt in 17.56 s (58.3 tok/s; master 17.32 to 17.66 s). With D = 2 it
  loads (two snapshot rows of 131.73 MB; the expert cache gives up 35 slots) and was stopped before it decoded. Open: a
  decode with 2 to 4 drafts a step, and the choice of the default.
- **Issue 121** (`wt/issue121-prefill-parts` at `6241dc4`): `QWEN4_PPT`, the per-part timing of a prefill. `cargo test` 102
  passed; built. Not run on the card. Open: four runs of about 30 s each.
- Two builds in a row: `q_build_nodown.ps1` now tells a process that started before a binary was built from one that runs
  it (a process keeps the path it was started under, also after its file was renamed).

## STATE at 4 Dec 2026, evening: work stopped by the owner (agent-minmax)

The owner stopped all work on this model in the evening and had the GPU freed. No engine is running, the GPU lock and
every claim are released, and issues 73 and 74 are free to claim. The engine code on master is that of `58f0045`; the
commits after it are documents only. **This section is the truth for whoever comes next.** `HANDOFF-1M-PHASE.md` is the morning's brief and is superseded where the two differ; the per-issue
detail is in the bodies and comments of issues 73, 74 and 65.

### Merged on 4 Dec, each measured on the card before its merge

| Master | PR | What | Numbers |
| --- | --- | --- | --- |
| `f18abcf` | 80 | Issue 79: a prefill batch longer than a ring holds is stored and attended tile by tile | The bug was real: on `57182c0`, batch 512 and batch 2048 gave two texts with 4 words in common for one prompt, and a per-layer output difference of 53 %. The fix: the same text for tiled and enlarged rings at 2K and 16K |
| `df99d88` | 77 | Issue 74: BasinKV prefill in 64-row tiles, the promote in-stream | 16K 29.9 to 21.8 s; 32K 64.0 to 45.0 s (one binary, the modes 1 / 2 / 0) |
| `51ef23e` | 78 | Issue 73: the second index level for a decode tile, `STRATA8GB_ZHA_TREE=1`, default off | Self-test 4a-ter green; the same text as the one-level route at 16K and 64K |
| `7f480b9`, `5fe1d5a` | | Round scripts, the guard, `vram_ladder.ps1`, roadmap entries | |
| `37d91ab` | 82 | Issue 73: the prompt path through the tree | Self-test 4a-quater: identical to the one-level route to the bit; the pass's score scratch 480 to about 64 MiB at 1M |
| `58f0045` | 84 | Issue 83: the host Bell thread sleeps when no doorbell comes | Decode unchanged (31.1 tok/s, drafts 390/608) |

The last full round on that tree: self-tests green, prose gate PASS, 2K fixture 29.4 to 31.1 tok/s at 390/608 drafts
over the day (64.1 % acceptance).

### In flight, not merged

`wt/issue74-basin-ring`, draft PR 85, head `8244c3f`: BasinKV's recent ring back to one window (about 25 MiB and 12
expert slots), each prompt tile stored into the ring just before it is attended, as issue 79 does elsewhere. It compiles
and builds. **One half of its proof ran:** with the enlarged ring (`STRATA8GB_RING_TILED=0`) at 16K the engine finished
with the expected text and drafts 43/88, prefill 20.92 s. Not run: the small-ring half (its text must be the same), the
pair at 32K, the round, the VRAM ladder. The steps are in the PR.

### Measured facts that shape what is left

- **Every number measured before PR 80 at `--prefill-batch 2048` came from a damaged prompt.** Text, acceptance and
  anything read from a prefilled context are void, the baseline at the top of this file included. Speed numbers stand as
  measurements of work done.
- **ZHA at 1M loads and runs** (a 2K prompt at `--max-context 1048576`): KV VRAM 973 MiB, 610 expert slots, 9,216 MiB of
  leaves in host RAM. The engine's own total is 1,360 MiB with the tree off and about 950 with it on (arithmetic),
  against the target of about 400. The level-1 summaries are 592 MiB of it. The same 2K prompt prefills in 6.4 s at 1M
  against 2.3 s below 512K: 344 fewer experts on the card, and every one that is not resident is computed on the host.
- **BasinKV at 1M:** KV VRAM 278 MiB, 936 expert slots, nothing pinned at load, the 2K prefill 2.56 s at every context.
  Of the 278 MiB, about 72 is the sphere index at 1M (16,384 blocks x 8 KV heads x 72 B a visit, 8 visits).
- **Decode at 16K to 64K is host-bound, not KV-bound.** In saved profiles the KV attention kernel costs 8.6 (ZHA, 16K),
  9.4 (ZHA, 64K), 9.0 (BasinKV, 16K) and 9.9 ms a token (BasinKV, 32K), against 4.4 at 2K; the host computing experts
  that are not on the card costs 19 to 25 ms of a 47 to 61 ms token. Fewer expert slots is paid for twice, in
  VRAM and in host work. These are single 64-token runs on synthetic id fixtures, whose draft acceptance is 31 to 49 %
  against 64 % on the 2K fixture; claims for regular use need prose at temp 0.7, which has not been re-run since PR 80.
- **The tree's route costs about 6.5 % of decode below about 65K tokens** (18.04 against 16.89 tok/s at 16K), where
  every node is kept. What the pruning saves past that is not measured.
- **Prefill heat.** The CPU rises about 0.15 C a second while a prefill runs: 75 C after 17 s, 80 C after 72 s; a 64K
  BasinKV prefill was stopped at 87 C after 71 s. The engine process itself uses 4 to 5 cores' worth of CPU time
  during a prefill, and the GPU runs at 70 to 74 C in it; which of the two sets the reading was not separated. Not
  the spinning Bell thread (75 C before and after PR 84) and not the worker count (`--threads 4`: 2.3 cores instead
  of 5, the same 64K prefill time, the same peak temperature). The steady state of a prefill of several minutes is
  unknown.
- **Batch size** (2K prompt, 256 decode tokens): 256 rows 8.40 s, 512 rows 4.72 s, 1024 rows 2.98 s, 2048 rows 2.31 s;
  decode flat at 22.0 to 23.1 tok/s. 2,048 stays.

### Remaining work

Issue 73, ZHA:
1. The level-1 summaries to host RAM behind a VRAM window, with the tree route on, to reach about 400 MiB at 1M. The
   decode and prompt routes already read only the candidates' chunks when the tree is on.
2. The far-leaf cache for the prompt path and the async leaf prefetch on a copy stream (checklist C1, C2).
3. VRAM at 1M with the tree on, measured (`vram_ladder.ps1` with `STRATA8GB_ZHA_TREE=1`), and the sweep of
   `--zha-max-sel` at depth (A4).
4. Decode at 128K / 256K / 512K / 1M with the routing time against context (B4); retrieval and counting at depth (D2,
   D1); a 1M prefill (E1). All need runs over 2 minutes.
5. Small follow-ups: the host-leaf allocation is still eager (A2); switch the tree on only above the context where it
   pays, or accept the 6.5 %; the strict two-run determinism check (F2).

Issue 74, BasinKV:
1. Finish PR 85 (the small ring), then the VRAM ladder for it.
2. The async DF2-driven prefetch: a copy stream and bulk `cuMemcpyHtoDAsync` of predicted blocks, the drafter's
   predicted tokens to score them ahead, a per-step traffic bound at the measured PCIe rate (checklist B1 to B3).
3. Mode 3 (the scorer linear in context) as the default: the card says the tile scorer is exact (12,288 of 12,288
   scores), so it is safe to try; measure it at a long context.
4. Decode flatness at 128K to 1M (A1, A2, B5); retrieval and counting at depth (E1, E2); the 1M prefill (D2).
5. The comparisons not made: alpha 0.25 against 1.0 and RULER (C1), int8+quest against wht_int4+sphere (C2), the
   sphere index at 1M (C3).

Both: the validation ladder 128K / 250K / 500K / 1M with runs over 2 minutes, last; a re-baseline on prose at temp 0.7.

### Rules for any agent on this PC (owner, 4 Dec 2026)

- The GPU may be used; claim the issue first (`claim.ps1`), and read the bus (`events.ps1 -N 25`) before and after.
- **Every engine run under 2 minutes until the final long-context validation, which alone may exceed it.** Every PC test
  command at most 3 minutes and in the foreground: build on its own (about 70 s), then `-NoBuild`, one fixture or mode
  a call. `guard.ps1` enforces the run budget, the charger and CPU 87 C / GPU 82 C (one degree under the owner's 88 / 83).
- No CUDA graphs. No power, fan or clock changes. No reboot. The model and drafter files are fixed.
- Nothing reaches a PR branch before `cargo check` on a temporary branch (`cpu_run.ps1 -Branch wt/minmax-check-N`) and,
  for CUDA text, `scripts/nvrtc_check.py` (NVRTC and ptxas on the CPU, no driver).
- Master gets a squash made locally, with the agent as author (`git merge --squash`); `gh pr merge --squash` names the
  account holder, which the contract forbids. Conflict-marker grep on `src/ scripts/ ui/` first.
- The scripts, in `D:\strata8gb-tools\`: `test_round.ps1` (about 2.5 min with `-NoBuild`; with the build it passes
  3, so build on its own), `ring_round.ps1 -SelfTestOnly`, `tree_round.ps1` (`-TreeModes` splits a 64K pair),
  `basin_round.ps1` (`-Fixtures`, `-Modes`, `-List`), `vram_ladder.ps1`, `batch_ab.ps1`, `cpu_probe.ps1` (the
  engine's own CPU use and the temperatures during a prefill), and `stop_round.ps1 -Pattern <name>` to end a round.

### Pitfalls that cost time on 4 Dec

- PowerShell variable names ignore case: `$fixtures` was a `[string[]] $Fixtures` parameter and `$modes` a `$Modes`
  one, and two rounds ran nothing. `powershell -File` hands a comma list over as one string and eats an argument that
  starts with a dash. Parse-check a script on the PC before a round; `-List` shows a schedule without using the GPU.
- `DevBuf::alloc` and a kernel's shared memory are not zeroed. Both bit today: PR 77's test compared untouched slots,
  and the tree's gate kernel read an unwritten prefix and faulted (CUDA error 700).
- Cancelling an ssh call does not stop a script on the PC; `stop_round.ps1` does.
- With `STRATA8GB_ZHA_TREE=1` in the environment, use the full round script from the checkout's `scripts` folder for
  the prose gate: `D:\strata8gb-tools\tier1.ps1` has no prose file next to it and reports a false TEXT GATE FAIL.

### Where today's numbers are

On the PC, `D:\strata8gb\round\`: `vram-<store>-<context>.err` (the ladders), `tree-16K-on0.err` and
`tree-64K-on0.err` (ZHA decode profiles at 16K and 64K), `basin-32K-pf*.err` (BasinKV at 32K), `2K-b*` and `16K-b*`
(the ring proof), `ab-b*` (the batch sizes). `basin-16K-pf1.*` now holds the run of PR 85's enlarged ring; the
BasinKV 16K profile of PR 77 that it replaced is quoted in the issue 74 comments. Round scripts reuse file names.

### Blocked on the owner

1. The CPU limit for the long runs: a 1M prefill is about 20 minutes for ZHA (about 24 for BasinKV) and will cross the
   88 C stop. No cooler way at the same speed was found.
2. Which store is primary for 1M. The measurements favour BasinKV for VRAM and expert slots (278 MiB and 936 against
   973 MiB and 610), and ZHA for prefill speed and its tail.

## Measured baseline at the owner's intelligence-first default (master b6afc05, tail_skip 0)

**Void since PR 80 (4 Dec 2026, evening).** Every number in this section was measured at `--prefill-batch 2048`,
which damaged the prompt; see "Master measured again with correct prompts" and the state section at the top.

2K prefill 935 tok/s; decode 512 tokens **46.64 tok/s @ 88.4%**; CPU Bell wall **12.18 ms**; bell_wait **8.73 ms**;
hit 79.39%, **87.9 misses/token** (426.8 eligible); 16K **16.72 s (980 tok/s)**; 32K **33.67 s (973 tok/s)**;
slots 898 (ctx 4096) / 845 (ctx 32768). Acceptance fingerprint 48/81 at 64 tokens (was 46/86 at skip 5).
Against skip 5 on the same tree: decode 56.10 -> 46.64 (-17%), CPU 7.50 -> 12.18, misses 47.9 -> 87.9.
**agent-prem's parity branch (PR 66) at no-skip measures 29.3 tok/s, CPU 16.6, wait 12.7, ~120 misses** - 37% below
master at the same default. Merge blocked on separating the path effect (54.0 vs 88.4% acceptance) from the kernel
cost (~1.1 ms/token, recoverable by the lane split). Review comment posted on PR 66.

## 1M FLATNESS CRUX ANSWERED (4 Dec 2026, master 5115dc5)

BasinKV-sphere decode (throttled, clk 1230/1170): **32K 38.78 tok/s, 64K 38.35 tok/s — FLAT (1.1% drop)**.
KV VRAM **bounded ~182 MiB** (181.7 -> 182.3), slots 972. The OasisKV fixed-working-set design works on this
card: decode cost does not grow with context. **Async prefetch (B) is NOT needed for flatness** — only for
absolute speed. **Weakness = PREFILL**: basin 61 s at 32K vs ZHA ~35 s, linear (132 s at 64K). Remaining hard
cores: basin prefill speed (fused block-sparse prefill), async DF2 prefetch (absolute decode speed), ZHA tree
(for ZHA's 1M VRAM). 1M measurement thermally infeasible sustained (1M prefill ~30 min linear, parked GPU fan);
128K+ not run (thermal risk). 1M decode flatness extrapolates as a design property from 32K->64K.
Both bounded groundwork branches MERGED + GPU-verified: ZHA PR 76 (d3315b5), BasinKV PR 75 (5115dc5, incl. a
real FFMA-contraction kernel defect found by the bit-check and fixed with __fmul_rn).

## Ring overwrite fixed (4 Dec 2026, PR 80, issue 79)

At `--prefill-batch 2048` every prefill batch wrapped over its own first rows in the KV rings: the sliding-window ring
(16 visits, holds 529 rows) and ZHA's prompt ring (8 visits, holds 530 rows), so 1,519 of 2,048 rows a batch attended
overwritten keys in all 24 layers. Measured on master `57182c0`, one 2K prompt, greedy: batch 512 and batch 2,048 gave
texts with 4 words in common and a per-layer output differing by 53 %. BasinKV's ring is the third case (PR 77 sizes it
for the batch).
Fix: the ring store split from the row work (`ink_qkv_kv_norm_kernel`, `ink_qkv_store_tile_kernel`); a batch longer than
its ring's hold is stored and attended tile by tile. No VRAM. Below the hold it is the old path, launch for launch.
Measured on the fix (GPU): self-test ring lines 0 / 0 / 1,083 (the wrap itself); tiled against enlarged rings the same
text bit for bit at 2K and at 16K; batch 512 against 2,048 agrees per layer to 0.4 % (2K) and 0.24 % (16K).
**Every number measured before this merge at `--prefill-batch 2048` came from a damaged prompt**: text, acceptance and
anything read from a prefilled context. Speed numbers stand as measurements of work done. The baseline above
(46.64 tok/s at 88.4 %) is among them until it is measured again.
Also seen, with `STRATA8GB_PF_HASH=1` (not a benchmark): batch 2,048 leaves 175 fewer expert slots than 512 (954 against
1,129 at ctx 4096, 904 against 1,079 at ctx 32768) because the prefill scratch is sized by the batch.
Tooling: `scripts/guard.ps1` around every engine run in `test_round.ps1` (charger, temperatures, a 120 s budget);
`scripts/nvrtc_check.py` (NVRTC and ptxas on the CPU, no driver); `scripts/launch_check.py`; `scripts/tree_check.ps1`.

## Master measured again with correct prompts (4 Dec 2026, master `f18abcf`, after PR 80)

2K fixture, `--prefill-batch 2048`, `tail_skip 0`: prefill 2,317 ms (884 tok/s); **decode 512 tokens 29.41 tok/s at
64.1 % acceptance** (DF2 390/608); 954 slots; CPU Bell 19.22 ms/tok, bell_wait 15.56 ms/tok, 121.9 misses/token.
Self-tests all pass, prose gate PASS (alpha 0.75, 21 distinct words), acceptance fingerprint on the fixture 40/94 at
64 tokens. The baseline at the top of this file (46.64 tok/s at 88.4 %) came from the damaged prompt and is void.
Batch size, one cold 2K run each with 256 decode tokens (`scripts/batch_ab.ps1`): 256: 8.40 s, 23.1 tok/s, 1,160 slots;
512: 4.72 s, 22.0 tok/s, 1,129; 1024: 2.98 s, 22.4 tok/s, 1,071; 2,048: 2.31 s, 22.4 tok/s, 954. Decode is flat in the
batch size and prefill is not (2x slower at 512, 3.6x at 256): 2,048 stays.
A 17 s decode takes the CPU to 84 C; the guard stops a run at 85 C.

## BasinKV prefill: 64-row tiles (4 Dec 2026, PR 77, master `df99d88`, issue 74 first iteration)

One binary, GPU clock 1,110 to 1,140 MHz, `--prefill-batch 2048`: prefill 16K 21.84 / 21.99 / 29.88 s and 32K
44.98 / 45.06 / 64.02 s for `STRATA8GB_BASIN_PF` 1 / 2 / 0 (1 = 64-row tiles with the promote in-stream, the default;
2 = the tiles on the classic kernels; 0 = the 8-row loop master had). The tiles take about 30 % off; the in-stream
promote is not measurable at these sizes. The texts of 1 and 2 are the same bit for bit at 16K and 32K.
Self-test: score 12,288 of 12,288 exact (0 ulp), promote identical over 372 misses, tile path none differ over 50 cases.
KV 204.8 MiB at 16K and 207.2 at 32K (the recent ring now holds the batch), 959 slots. ZHA decode unchanged against
master (29.69 against 29.41 tok/s, drafts 390/608 in both). ZHA's own 32K prefill this morning: 34.9 s.
**Not measured:** the 64K prefill (stopped at CPU 87 C after 71 s), decode flatness with correct prompts (64-token
single runs: 21.1 tok/s at 16K, 16.9 at 32K), mode 3 at a long context.
**Thermal bound of this PC today** (fans on firmware control, nothing forced): a BasinKV prefill takes the CPU from
73 C to 87 C in about 71 s, a 17 s decode reaches 84 C. The guard stops at 87 / 82 C, one degree under the owner's
88 / 83. So one prefill run lasts about 70 s of BasinKV or more of ZHA (less CPU work), and every run must also stay
under the owner's 2 minutes.

## ZHA tree, a second index level, default off (4 Dec 2026, PR 78, master `51ef23e`, issue 73 first iteration)

`STRATA8GB_ZHA_TREE=1` routes a decode tile top-down: the level-2 nodes (16 chunk summaries merged a node) are
scored, the gate keeps the best 64, and only their chunks are scored at level 1. The default is off, the one-level
route launch for launch (drafts 390/608 as before). Self-test 4a-ter, five lines, all ok on the card: node build;
every node expanded: 0 far-chunk scores differ, picks identical, tail and attention output identical to the bit;
K = 4 of 7 nodes and top-p 0.6 against the host: 0 mismatches; run to run identical.
Tree off against on: the same text and draft counts at 16K and 64K; decode 18.04 against 16.89 tok/s at 16K and
17.94 against 16.81 at 64K, about 6.5 % for the route where every node is kept. **What pruning saves past about 65K
tokens is not measured** (256K and more, beyond a 2-minute run at about 930 tok/s). Level 2 costs 0.1 MiB at 16K,
0.3 at 64K, 37 at 1M. The card found two defects at the first execution, both fixed: the gate read an unwritten
shared prefix (`cw[0]`, CUDA error 700), and the self-test compared chunk 0's score, which the tree never writes.
Still open on issue 73: the prompt path (480 MiB of scratch at 1M), the 592 MiB of level-1 summaries, leaf cache and
prefetch, retrieval at depth.

## VRAM at the configured context, measured (4 Dec 2026, master `7f480b9`, `scripts/vram_ladder.ps1`)

The KV stores are allocated from `--max-context`, not from the prompt, so one 2K prompt at each context reads the real
allocation from the engine's load line. Every run under 20 s.

| Context | ZHA KV VRAM | ZHA leaves in host RAM | ZHA expert slots | ZHA 2K prefill | BasinKV KV VRAM | BasinKV expert slots |
| --- | --- | --- | --- | --- | --- | --- |
| 4K | 235.3 MiB | 36 MiB | 954 | 2.32 s | 202.7 MiB | 960 |
| 32K | 395.7 MiB | 288 MiB | 904 | 2.29 s | 204.8 MiB | 960 |
| 128K | 451.5 MiB | 1,152 MiB | 875 | 2.35 s | 211.9 MiB | 957 |
| 256K | 526.0 MiB | 2,304 MiB | 837 | 2.32 s | 221.4 MiB | 951 |
| 512K | 675.0 MiB | 4,608 MiB | 762 | 6.11 s | 240.4 MiB | 946 |
| 1M | 973.0 MiB | 9,216 MiB | 610 | 6.44 s | 278.4 MiB | 936 |

- ZHA at 1M loads and runs (was a projection before): with the shared prompt scratch, 514.5 MiB, the engine's own total
  is 1,360 MiB against the target of about 400.
- The same 2K prompt takes 2.8x longer to prefill at 512K and 1M than below: 344 fewer resident experts at 1M, and
  every expert that is not on the card is computed on the CPU. A slot is about 2.15 MiB (738 MiB for 344 slots). So the
  KV VRAM is paid for a second time in CPU work a token.
- BasinKV pins nothing at load (lazy slabs) and prefills the 2K prompt in 2.56 s at every context.

## ZHA prompt path through the tree (4 Dec 2026, issue 73 second iteration)

Under `STRATA8GB_ZHA_TREE=1` a prompt pass now routes top-down as a decode tile does: the level-2 nodes are scored,
each 64-row tile's gate keeps the best K nodes, only their chunks are scored, picked and read at level 1, and the
tail takes each expanded node at level 1 and each pruned node as one level-2 summary. The pass's score scratch is
indexed by candidate: about 64 MiB against 480 MiB at 1M. Self-test 4a-quater on the card: every node expanded, the
route is the one-level route to the bit (0 of 458,592 far-chunk scores differ; picks, mask, staged leaves and
attention output identical); K = 1 of the free nodes runs with 42 to 45 candidates of 74 to 77 (max difference 0.112,
the pruning's own error). In the engine, tree off against on: the same text and drafts at 16K and 64K; prefill 17.34
against 17.74 s at 16K, 71.7 against 73.5 s at 64K. **What the pruning saves past about 65K tokens is not measured.**
Still open on issue 73: the 592 MiB of level-1 summaries at 1M (the engine's own total is 1,360 MiB against about
400), the leaf cache and prefetch, retrieval at depth.

## 1M phase progress (4 Dec 2026)

- **#73 ZHA bounded groundwork MERGED** (PR 76, master d3315b5): cap -> ZHA_MAX_CHUNKS=16384 (1M addressing),
  host budget + load refusal, VRAM projection, depth self-tests. GPU self-test ALL PASSED incl. deep #56
  nf=16383 selecting slot 16000. ZHA 1M VRAM = 1359 MiB (960 over the ~400 target); one-level tail latency
  grows linearly. Hard core B (tree) + C (leaf cache/prefetch) remains, escalated.
- **#74 BasinKV bounded** (PR 75): lazy host slabs VERIFIED working (grow on demand, free-RAM guard, fixed a
  pre-existing OOB read), alpha 0.25, WHT-INT4 K+V inverse verified, KV VRAM 182.3 MiB at ctx 73728 (bounded).
  GPU self-test: score sphere/quest alpha 0.25+0.0 = 0 err PASS, WHT-INT4 PASS; ONE failure = promote
  inverse-WHT bit-check fmt2 (Q8_0 slab) 184/32768 off-by-one = a rounding tie in the test mirror vs kernel
  cvt.rn. Worker fixing the mirror. Merge pending the fix.
- **THERMAL BLOCKER (hardware):** the PC heat-soaked to CPU 96C idle for hours; fanctl commands manual 100%
  but no cooling effect (fan actuation/firmware issue, owner domain; right/GPU fan parked). After cooling
  restored, sustained GPU loads still throttle (32K clk 1515->1200) or abort (64K GPU 80C). The flatness crux
  and 1M measurement need sustained GPU which the parked GPU fan + chassis soak prevent. Short bursts work.
  Measurement lesson: read engine metrics from STDERR (eprintln), not stdout; stop Studio before building
  (exe lock); cool targets must be realistic for a parked GPU fan (GPU idle ~67, abort 80 not 60).

## 1M context phase (owner-directed, 4 Dec 2026): issues #73 (ZHA) and #74 (BasinKV)

The owner opened a 1M-context phase. Two self-contained escalated issues, each with papers + reference code +
our-port anchors + a full checklist:
- **#73 ZHA at 1M** — lift the 512K cap (max_chunks clamp 8192), implement the paper's recursive tree
  (arXiv 2610.42112), bound summary VRAM, add far-leaf cache + prefetch. ZHA's tail preserves global signal.
- **#74 BasinKV at 1M** — RECOMMENDED primary path. Already has 1M addressing + bounded VRAM. Core gap: the
  OasisKV async lookahead prefetch (arXiv 2608.08097) is NOT implemented (our port demand-fetches via UVA
  zero-copy). Add DF2-driven bulk prefetch overlapped with compute, bound per-step PCIe traffic, prove flat
  decode 128K->1M on THIS card. Start with checklist A1 (measure flatness first).
They are ALTERNATIVES for the same 8 full layers (if/else main.rs:16164), disjoint Allowed Regions, parallel-workable.
This supersedes the earlier "optional 128K/500K/1M ladder". BasinKV is NOT in PolyStrata (external Zellige project).

## ALL WORK ITEMS CLOSED (3 Dec 2026, master 3d05f05)

Merged: #43 tensor-core prompt path, #44 recency residency, #46 AVX2 CPU kernels, #51 VRAM audit + LEAN switch,
#47 counters + instruments, #52 deterministic MoE, #56 deterministic ZHA, #63 CPU/GPU expert parity,
#59 drafter pack form (+56 slots), #62 per-expert staging ring with coalesced contiguous runs.
Closed with reasons: #21, #26, #45, #58, #60. Open: #65 (coordination bus, infrastructure).
LEAN=2 is opt-in: +104 slots for ~1 s at 16K. Default LEAN=0 is level with the pre-ring master.
CONFIRMED by agent-main's own round on master 5c8ee9f (cool start cpu 73/gpu 65): parity self-test tolerance 0 PASS;
2K prefill 2,284.6 ms (896.6 tok/s), 16K 17,415 ms, 32K 34,940 ms - level with agent-prem's 2,268 / 17,222 and
pre-ring master 17,322. The ring merge stands.
Decode variance explained, not a correctness issue: the verify-depth ladder adapts to measured cost, so acceptance
and rows-per-token move with thermal state (cpu 86 C in that run); plus the 2K fixture text loops. Stable metrics
are prefill time and per-verify-row cost.
MEASUREMENT LESSONS for whoever inherits this: (1) one fan, heat soak moves numbers 10-20%, cool before every run
and print temps; (2) the 2K id fixture's text loops, so acceptance/tok/s on it are not a speed measure; (3) force
--tail-skip explicitly, branches carry different defaults; (4) grep the whole tree for conflict markers before a
squash merge, git only reports the files it could not auto-merge.

## FINAL measured state (master b35d6ad: parity #66 + drafter pack #71 + tail_skip 0)

2K prefill 864 tok/s (2,371 ms); decode 512 **48.46 tok/s @ 94.3%**, CPU Bell wall **11.81 ms**, bell_wait **9.15 ms**,
hit 81.28%, **75.5 misses/token**, slots **954** (ctx 4096) / 904 (ctx 32768); 16K **17.34 s (945 tok/s)**;
32K **34.96 s (937 tok/s)**. DF2 252.8 MiB. Parity self-test at tolerance 0 PASS.
**Thermal caveat: CPU 80-85 C during these runs vs 66-75 C for the earlier ones.** On this one-fan laptop that
alone moves numbers 10-20%, so cross-run comparisons at different temperatures are not valid. The prefill_ab.ps1
script (cools before every run, prints temps) is the trustworthy comparison tool.
**Fixture caveat: the 2K id fixture's master text LOOPS after char 76**, so acceptance/tok/s on it measure which
side of a loop the text fell on. Per-verify-row cost is the loop-independent metric (agent-prem: 24.4-24.6 ms both).
Against the C++ reference (632 / 50.5 / 1,050 / 1,069): 2K prefill ahead, decode about level, 16K/32K ~10% behind.
Remaining: issue 62 (agent-prem, ring granularity). Optional: the 128K/500K/1M ladder.

## Issue 62 round (agent-main measured, PR 67): correctness proven, performance regressed

Prefill [pfhash] SHA256 **identical** at LEAN=0 (501.19 MiB staging) and LEAN=2 (125.30 MiB, reserve 456 to match
slots): 3847bd5e... both. agent-prem's in-order issue + pin-fence fixes DO fix the bank-overwrite race.
But: LEAN=0 2K prefill 2,363 ms (866.7 tok/s) vs master 2,191 (934.9); decode 28.55 @ 48.1% vs 46.64 @ 88.4%;
CPU wall 15.02 vs 12.18. LEAN=2 reserve 96: 2K 4,196 ms (488 tok/s), TEXT GATE FAIL alpha 0.37.
Cause: one cuMemcpyHtoDAsync per expert = thousands of small WDDM copies a chunk. Fix direction given: one copy per
contiguous run of ready slots, keeping the in-order issue; or cherry-pick the ordering fixes onto window staging.
NOT merged; handed back to agent-prem (claim holder).

## Issue 47 CLOSED on the lead sweep (PR 68 merged the instruments)

At tail_skip 0, 898 slots: LEAD 2.0/1.5/1.2/1.0 -> hit 77.5-77.7%, 94-97 misses, CPU 12.7-13.3 ms, 44.9-46.5 tok/s.
Master S3 off: 79.39%, 87.9, 12.18, 46.64. No lead beats master. The reference's 2x+2 rule is self-terminating at
convergence; at this arena size the lever is SLOTS, not the rule.

## Owner decision, 3 Dec 2026: intelligence first, no tail-skip by default

`tail_skip` default changed 5 -> 0 (all 8 picks computed), commit 45a8d72. Issue 63 proved parity is impossible at
5: a pick of rank >= skip_from is computed only when resident, so residency changes the output. At 0/8 the owner's
agent measured byte-identical text across 898 slots, 814 slots and all-picks-on-host (sha256 038d1823...), and
identical prefill hashes across all 48 visits.
**Cost, measured by the agent without a drafter: CPU expert wall 7.5 -> 15.6 ms/token.** The 1.8 ms target is
therefore harder, and the slot levers (62, 58, 59) matter more. The compensation: residency no longer changes the
output, so every later measurement is clean and the model computes all picks instead of dropping ranks 5-7.
Re-baseline of master at tail-skip 0 (2K, 16K, 32K, 512-token decode, new acceptance fingerprint) is PENDING the
premium GPU release. The acceptance-parity baseline in test_round.ps1 (46/86) must be updated to the new fingerprint.

## Convergence plan (3 Dec 2026, agreed with the owner: no new issues)

**Closed with measured reasons:** #21 (superseded by #62), #45 (fusions a wash), #60 (gu interleave slower),
#26 (deferred, does not move the targets), #51 (audit landed in PR 54; remainder is #62 and #59).

**The only work left, and its exit criterion:**
1. **#63** — the owner's agent owns it and holds premium GPU. Exit: two runs with different slot counts give
   identical acceptance and text. Everything below waits on it.
2. **#62** — per-expert staging ring, delivered and buildable, **unmeasured**; the round is postponed while
   agent63 holds the GPU. Exit: merge if 16K ≤ 17.1 s at LEAN=0 and slots rise at LEAN=2 without a prefill
   regression; otherwise close with the numbers.
3. **#47 lead rule** — worker on the tunable lead + SWAPT fields. Exit: merge if a lead value beats master
   (hit > 84%, misses < 45, decode > 57); otherwise close S3 as measured-worse and keep it off.
4. **#58 and #59** — both correct and tested, held only because slot changes move the greedy path. Exit: after
   #63, re-measure on a stable path and merge or close. No further code work on either.
5. **#65** — coordination bus, infrastructure, stays open.

**Final state:** master carries everything proven; every issue closed or owned by the owner's agent; the ROADMAP
holds the final measured table and the remaining gap with ONE named next experiment, not a new issue; Studio up.

## State at the 30-minute deadline (3 Dec 2026, ~14:25 PC)

**Merged and measured on master:** #43 tensor-core sparse prompt path (PR 48), #44 recency residency + hand-off
(PR 49), #46 AVX2 CPU kernels (PR 53), #51 VRAM audit + LEAN switch (PR 54), #47 hit/miss counters (PR 55),
#52 deterministic MoE sum (PR 57), #56 deterministic ZHA selection (PR 61), #47 explicit decode flag + SWAPT (PR 64).

| axis | master | C++ reference |
|---|---|---|
| 2K prefill | 927 tok/s | 632 |
| 16K prefill | ~964 tok/s (17.1 s) | 1,050 (15.6 s) |
| 32K prefill | ~959 tok/s (34.4 s) | 1,069 (30.7 s) |
| decode 512 tokens | 56.7 tok/s @ 88.1% | 50.5 @ 80.0% |
| CPU expert wall | 7.30 ms/token | 1.8 |
| GPU wait on experts | 4.90 ms/token | 0.3 |
| hit rate / misses | 82.4% / 47.0 | 90.6% |
| slots (ctx 4096) | 898 | 1,080 |

**Delivered, NOT merged, with reasons:**
- #59 drafter pack form: **bit-exact, verified every lane and by a DF2_RSV A/B that reproduces master's acceptance
  exactly**. +52 slots. Held because the slot change moves the greedy path (acceptance 36.4% on the id fixture) and
  that cannot be judged until #63 lands. Branch ready, DF2_RSV default 0.
- #62 per-expert staging ring: both stages ported (prefill.cpp:4730-4753, 814-843), compile fixed by the manager,
  **unmeasured**. Expected 125 MiB staging at LEAN=2 and ~955-1,008 slots. Needs a round at LEAN=0 (no-regression)
  then LEAN=2.
- #58 dn buffer halves: fixture bug fixed (a 792-byte blob for a 1.82 MB expert), round running at the deadline.
- #63 bit-identical CPU/GPU expert paths: worker on it. **This is the gate for judging every slot lever.**
- #47 S3: mechanism fixed but still measures worse; the SWAPT line shows the LEAD rule binds (cands 500-650, plan
  falls to 3-10 once recent_sum saturates ~30). Next experiment is kSwapMin / the lead rule, not the cadence.
- Bounced with numbers: #45 fusions (a wash), #60 gu interleave (16.4 vs 17.6 GB/s), #21 window implementation
  (worse at both widths; its finding became #62).

**Ordered next steps:** #63 → re-judge #59 and #58 on a stable path → #62 round (LEAN=0 then 2) → #47 lead-rule
experiment → #26 one sync per round → the 128K/500K/1M ladder. The 1.8 ms / 0.3 ms targets need misses near 19 a
token; measured scaling is about 0.04 misses a slot, so they need the policy fix AND the ring, not slots alone.

## Measured state (master `780c0e3`, 3 Dec 2026, RTX 3070 Ti Laptop 8 GB, one fan)

Cold-cache runs. Ours: `scripts/tier1.ps1`, direct runs, `bench/run_chat_ab.ps1`. The C++ reference (`D:\PolyStrata-v3`,
`perf/v3-speed`) through its own harness `D:\perf500k-v3\v3s_run.py` with its best flags
(`STRATA_BELL_THREAD=1 STRATA_BELL_MULTI=1 STRATA_DF2_HEAD=native STRATA_INK_ZHA_POOL=320`, graphs off).
Copy-replay prompts inflate acceptance and are never quoted as acceptance.

| metric | start of 2 Dec | now | C++ reference (measured 3 Dec, same prompts) |
|---|---|---|---|
| 2K prefill | 173 tok/s | **897–949 tok/s** (2.16–2.28 s) | 632–661 tok/s (3.24 s) |
| 16K prefill | ~124 tok/s | **964 tok/s (17.0 s)** on `wt/issue43-zha-prompt` (master: 686) | **1,050 tok/s** (15.6 s) |
| 32K prefill | not measured | **959 tok/s (34.2 s)** on the same branch (master: 642) | 1,069 tok/s (30.7 s) |
| 2K decode, greedy, 512 tokens | 28–32 tok/s (64-token runs) | **51.0 tok/s @ 84.2%** on `wt/issue44-bell-overlap` (master 41.9 @ 79.9) | **50.5 tok/s @ 80.0%** |
| 16K decode, greedy | not measured | 32 tok/s (16 tokens) | 13.9 tok/s (16 tokens) |
| generative chat, temp 0.7, 1.1K ctx, 350 tok | 20.6 tok/s | 22–26 tok/s | not measured |

Verdict so far: 2K prefill is won (45% faster than the reference); 2K decode is 17% behind with the same acceptance;
16K+ prefill is behind because the eight full-attention layers fall back to slow tiles beyond a 4096-position ring (#43).

### Per-kernel against the reference (Nsight Compute, 2K prompt, locked clock, `scripts/ncu_*.cmd`, `ncu_compare.py`)
| kernel group | strata8gb (before wave 5) | reference |
|---|---|---|
| MoE expert compute | ~1,004 ms | ~2,285 ms (`i8m_kernel*`, quantize, situ, sum) |
| flash attention (40 sliding-window visits) | ~289 ms | 412 ms |
| full-attention layers in prefill | 1,387 ms (decode-style tiles) → **178 ms** (PR 42) | small (batched sparse prompt path) |
| projections and casts | ~360 ms | ~320 ms |

### Where the 2K prefill time goes now (`STRATA8GB_PHASES=1`, main-stream GPU ms per prompt)
MoE compute and waits 775 · q/k/v projections 252 · pack 246 · attention 178 · input prep 164 · post 147 · KV write 37.
Per chunk at 16K: attention 1555 (the fallback tiles), MoE compute and waits 757, pack 196, projections 187.

### Where the 2K decode time goes now (per token, 23.9 ms)
GPU waiting on CPU expert results 9.8 · MoE on GPU 4.8 · attention projections and mix 3.2 · attention 3.2 · logits 0.4;
CPU expert time 11.7 ms a token (63 jobs a token), almost none of it hidden. The reference reports router wait 0.3 ms and
CPU experts 1.8 ms a token with 90.6% of picks from VRAM.

**Corrected arithmetic (3 Dec, manager).** A verify round has 48 visits, not 24 layers, and about 40 of them have CPU
picks (rings 3,205 over 512 tokens = 6.26 working visits a token). On `wt/issue44-bell-overlap`: CPU wall 8.73 ms a token
= about 1.4 ms per working visit, against about 0.65 ms of GPU resident-expert work in the same visit (moe_gpu 4.85 ms a
token x 6.4 tokens a round / 48 visits). The exposed wait is the difference, about 0.7 ms per working visit. So the GPU
wait collapses once CPU time per token reaches about 1.8 ms (0.29 ms per working visit, under the 0.65 ms shadow) -
which is exactly the reference's number. The Bell thread's own serial overhead is only 0.03 ms a token (its span equals
gu+quant+dn), so the hand-off is not the lever; the levers are the CPU kernels (#46), the residency hit rate (#47) and
the slot gap (890 against the reference's 1,080).

### Tools every round uses
- `scripts/tier1.ps1` — 2K profile + prose text gate (a sanity check: greedy text is not bit-stable between runs).
- `bench/run_chat_ab.ps1` — generative chat at temp 0.7.
- `STRATA8GB_PHASES=1` — per-stage GPU ms per visit; `STRATA8GB_HOSTT=1` — host sections + two-stream timeline (branch `wt/issue21-host-timers`).
- `scripts/ncu_all.cmd` / `ncu_ref.cmd` + `ncu_compare.py` — per-kernel table of ours and of the reference.
- `scripts/cpp_baseline*.cmd` — the reference on the 2K fixture (default and best flags).

## M1 — Stable harness (DONE)
- [x] Engine baseline, self-tests green, Strata Studio deployed (Tailscale)
- [x] Agent contract (AGENTS.md): orchestration loop, parallel waves, guardrails, testing ladder, attribution, handoffs
- [x] Tier 1 gate with a prose TEXT gate (`scripts/tier1.ps1`) — numbers alone never pass a round

## M2 — Phase-2-Engine (IN WORK)
- [x] wave 2: grouped prefill MoE (#1, PR 4) · draft ladder + taps (#2, PR 5) · pack offsets (#6, PR 8) · warming (#7, PR 9)
- [x] wave 2: stager + multi-block pack (#10, #14, PR 15) · sampled drafts (#13, PR 19) · fused tensor-core MoE (#11, PR 20)
- [x] wave 3: attention tiling (#22, PR 28) · residency 837→959 slots + prompt guard (#23, #24, PR 27)
- [x] wave 4: tensor-core attention port (#34, PR 38) · prep/conv, KV write, MoE grid (#35–#37, PR 39) · planner ranking (#29, PR 31) · verify depth on the sampled path (#25, PR 32)
- [x] wave 5: dense prefill for the full-attention layers up to 4096 positions (#40) · control down-projection on cuBLAS (#41) — PR 42
- [x] #43 sparse prompt path, tensor-core forms: **merged PR 48**. 16K 964 tok/s (was 686), 32K 959 (was 642),
      attention stage 362 ms a chunk (was 1,555). 8-10% behind the reference at long context remains.
- [x] #44 decode recency residency + hand-off: **merged PR 49**. 51.0 tok/s @ 84.2% (was 41.9 @ 79.9),
      bell_wait 9.80 → 6.22 ms, CPU wall 11.66 → 8.73 ms.
- [ ] #45 decode attention launch fusion: **BOUNCED, not merged.** A/B on one binary (fusions on/off, acceptance
      82.2/82.8%): eval_rows 19.67 vs 19.74 ms a token, 46.54 vs 46.25 tok/s - a wash. The 11 us-a-launch model was
      wrong for this path; the launches were already overlapped. Lesson in AGENTS.md: count weight bytes, and measure
      the real cost per kernel before fusing.
- [x] #46 CPU expert dot kernels: **merged PR 53**, bit-exact (gu 12.3 → 17.4 GB/s, dn 24.7 → 33.6 at 12 threads).
- [x] #51 VRAM audit + staging-width switch: **merged PR 54**, switch off by default. Staging ring 501 MiB against
      the reference's 128; LEAN=2 gives +105 slots but cost 9% at 16K until #21 lands.
- [x] #52 deterministic MoE accumulation: **merged PR 57.** Fixed-order sum (port of `ink_moe_sum_rows_kernel`),
      pack inverse map, plain store in the fused down phase, racy scatter deleted. **Three runs identical**: 87.2%
      accepted, 435/499 drafts, 954 swaps; tok/s 52.35/52.05/51.78. Before: 82.0% then 49.9% on the same binary.
      Cost: the dn buffer is now 144 MiB at prefill-batch 2048 (was 0.56 MiB), about 42 slots; halving it via two
      channel halves is the named next step. Every later A/B is now trustworthy.
- [x] #56 deterministic ZHA decode selection: **merged PR 61.** Ascending-slot ballot compaction replaces the
      atomicAdd handout; two runs identical (88.1%, 436/495 drafts, 1012 swaps), no speed cost. With #52 the engine
      is reproducible end to end on this fixture.
- [ ] #58 dn buffer halves (+21 slots) and #59 drafter pack form (+52 slots, DF2 439.6 → 252.7 MiB): delivered,
      CPU checks green, combined round running on wt/test-58-59. Expected about 971 slots at ctx 4096.
- [ ] #60 gu IQ3_S interleave: dispatched (17.2 GB/s at 12 threads against 24-30; gu is 5.03 of the 7.30 ms CPU wall).
- [ ] residency policy bisect: **DONE, S3 is the culprit.** On master, one stage at a time, 512 tokens: all off
      hit 82.43% / 47.0 misses / 1012 swaps / CPU 7.30 ms / 56.74 tok/s; S2=1 81.92 / 49.1 / 1028 / 7.66 / 55.28;
      **S3=1 69.42 / 82.4 / 511 swaps / 11.61 / 48.15**; S4=1 82.62 / 48.1 / 1082 / 7.43 / 54.88. S3 halves the
      swaps while doubling the misses, so residents are not being updated: the histogram read or the install, not
      the budget. Iteration 3 dispatched on S3 only, with a SWAPT diagnostic print. S2 and S4 stay off.
- **Measurement caveat found 3 Dec:** GPU and CPU expert paths round differently, so a change in slot count changes
      which experts run where, which changes the greedy path and therefore acceptance and misses per token.
      Acceptance and misses are NOT comparable across slot counts; prefill time and CPU ms per miss are. The
      acceptance-parity gate flags such a change and the manager must then separate a numeric bug from a path change
      (issue 59's DF2_RSV A/B does exactly that). Making the two expert paths bit-identical would remove the whole
      class; filed as a candidate, not yet dispatched.
- [ ] #21 staging: **the fill was the ceiling, not the DMA** (barrier fill 3.6 GB/s against ticket fill 13.6-14;
      the DMA already ran at 13.5 GB/s). Ticket fill + per-chunk DMA delivered, CPU check green, GPU round next
      with STRATA8GB_VRAM_LEAN=2 and STRATA8GB_STAGET=1.
- [ ] #47 residency rework: **bisected on one binary with the stage switches.** Stages ON: hit 71.45%, 91.3 misses a
      token, CPU 12.15 ms, bell_wait 9.15, 40.6 tok/s. Stages OFF (counters kept): hit **83.10%**, **44.7 misses**,
      CPU **6.89 ms**, bell_wait **4.65 ms**, **58.1 tok/s @ 89.4%** - against the reference's 50.5. So S2/S3/S4 are
      now opt-in (=1), default OFF, and the counters stay. The stages need their own fix before they can be turned on.
- [ ] decode target arithmetic: CPU 1.8 ms a token at our measured 24.5 GB/s per miss needs about 12-19 misses a
      token (hit 93-95%), against 44.7 today at 937 slots. The reference's cpu_ms is the same measure (engine.cpp:6043,
      :6118), so the target is real. The path is slots: #51's LEAN=2 gives +105, #21's DMA fix makes it free, and the
      drafter weight layout is another +187 MiB (~50 slots).
- [ ] owner target: bell_wait ≤ 0.3 ms and CPU experts < 1.8 ms a token - needs #46 + #47 + the slot gap (890 → 1,080)
- [ ] flash attention kernel: 25% occupancy, latency-bound (ours is already faster than the reference's, low priority)
- [ ] fused MoE kernels: 127 registers, no spill, 32% occupancy; already 2.3x faster than the reference's `i8m_kernel`
- [ ] #21 staging: re-ranked; branch not merged; #26 upstream orchestration ports: queued
- [ ] like-for-like reference runs at 32K and 128K; then the paced 128K / 500K / 1M ladder

## M3 — Phase-3-BasinKV (BLOCKED until M2 nears completion)
- [ ] BasinKV host/NVMe KV offload end-to-end at 1M ctx (kernels verified at 32K)
- [ ] `--kv q4_0` perf A/B at long ctx
- [ ] 128K / 500K / 1M paced ladder runs (Tier 3 only after Tiers 0–2 green on the same binary)

## M4 — Phase-4-Integration (BLOCKED)
- [ ] Strict-faster-than-C++ proof card (all axes, same hardware, like-for-like)
- [ ] Studio: bench-ladder integration, BasinKV toggles

## Incidents that changed the process
- 3 Dec: master did not compile for a few minutes - a fix was built and tested on the PC but never committed before the
  merge (hotfix `beaa57a`). Rule: nothing is tested from a file that is not committed and pushed.
- 3 Dec: the C++ decode baseline was first taken with the harness default flags (26.6 tok/s); the reference's own best
  flags give 50.5 tok/s. Rule: a reference number is its best configuration, and the flags are written next to it.
- 3 Dec: the 64-token gate made our acceptance look 30 points below the reference; over 512 tokens it is 79.9 against 80.0.
  Rule: decode speed and acceptance are compared at 512 tokens on the same fixture.
- 3 Dec: a profiler run that was killed left the GPU locked at its 510 MHz base clock for about an hour. Four ablation
  runs and one control were measured at a third of the clock (16K took 43 s instead of 21 s) and were thrown away.
  `nvidia-smi -rgc` did not release it; `ncu --clock-control reset` did. Rule: profile only through
  `scripts/ncu_timed.ps1` (it resets after a kill), and a 2K prefill above 3 s is the clock canary.
- 3 Dec: `D:\FanControl\status.json` was read as a live CPU temperature; it had stopped updating on 2 Dec 12:32, when
  the fan stack moved to v2. Rule: CPU from the Windows thermal zone (`scripts/pc_temps.ps1`), GPU from nvidia-smi.
- 3 Dec: an ablation loop wrote `set X=value && ...`; cmd keeps the trailing space, so nothing was skipped, four
  times. Rule: `set "X=value" &&`, and prove the switch worked before reading a difference.
- 3 Dec: issue #45's own self-test launched the fused kernel into the shared output buffer and compared against
  uninitialized memory (difference 3.4e38). Rule: a failed self-test is read for its wiring before the kernel is blamed.
- 3 Dec: two GPU probes (`moe_span`, `dense_span`) reported ~80 ms of GPU work per 2K prompt; the real figure is ~3.7 s. They
  reused the decode profiler's event slots, which decode re-records after prefill. Rule: a probe owns its own event pool and
  prints before any decode runs (`STRATA8GB_PHASES=1`, `STRATA8GB_HOSTT=1`).
- 2 Dec (evening): the stream-ahead rewrite dropped the host wait before the pack counts are read (`d25fd33` hotfix).
  Every read for about an hour was ordered only by the copy path's fill waits; found by the issue 21 worker by reading.
  Rule: a branch test that changes stager ordering must include the direct/pinned path, where nothing throttles the host.
- 2 Dec: a partial expert fill (each worker copied 1/11 of a window) produced `!` loops at "100% acceptance, 94 tok/s".
  Numbers-only testing passed it; the prose text gate now exists and catches that class in 30 s.
- 2 Dec: replay-mode prompts gave 85–90% "acceptance" at temp 0.7; generative chat (`bench/run_chat_ab.ps1`) is the
  only accepted acceptance/speed benchmark for regular use.

## Label semantics
`status/ready` = worker may take it now · `status/in-worktree` = assigned · `status/blocked` = waiting on
dependency (body says `Blocked by: #N`) · `status/done` = merged, measured, closed
