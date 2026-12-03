# Issue #51 — where the ~500 MiB before the MoE planner went

## Decisions
- `STRATA8GB_VRAM_LEAN=1` halves and `=2` quarters the staging window (`stream_bank_exps` 32 -> 16 -> 8) in `load()`; the ring around it keeps 4 device banks and 8 pin banks, so no index, event, barrier or slot offset moves and no arithmetic changes. Default 0 = 32, i.e. off.
- `=2` is the reference-sized point (125.44 MiB of device banks vs the C++ 128 MiB mapped); `=1` is the conservative one (250.88 MiB) that keeps a whole visit of fill lookahead.
- Left alone on purpose: the planner and its reserve (issue #47), the KV rings, the ZHA prompt scratch, and the drafter — the second-largest difference is the drafter's weight *layout*, which is its arithmetic.
- Load line now carries `STG=<width>x<MiB> VRAM+8x<MiB> pin (STRATA8GB_VRAM_LEAN=<level>)`, so a round can read the level back (cmd `set` keeps a trailing space).

## Measured vs inferred
Both lists are everything allocated before the expert planner (`main.rs:14807`, reference `engine.cpp:2347`), at ctx 4096.
| item | ours | C++ reference | difference |
| --- | ---: | ---: | ---: |
| dense weights | same GGUF tensors | same | 0 |
| KV, 48 visits | 235.3 MiB (measured; 128.8 SWA + 68.0 ZHA recent + 36.0 pools + 2.5) | same three structures, per visit | none found |
| expert staging, VRAM (`d_stream_exp`, `main.rs:14762`) | **501.75 MiB** = 4 x 32 x 3.92 | **128 MiB** mapped (136 `stage_slack`, `engine.cpp:2365,4197`) | **+373.75** |
| expert staging, pinned host (`h_stream_pin`) | **1,003.5 MiB** = 8 x 32 x 3.92 | 0 by default on Windows (mapped files) | +1,003.5 RAM, 0 VRAM |
| DF2 drafter | 439.6 MiB; tiled weights 34 B per 32 w (`d_wq` 32 + `d_wd` 2) | q4_0 pack copied verbatim, 18 B per 32 w | **+187** |
| row-scaled scratch | 743.5 MiB @ batch 2048 (185.9 @ 512) + `d_w_f16` 13.5 | per-row, same shape | 0 |
- So +373.75 (staging) + 187 (drafter tiling) ~= 561 MiB, against a measured gap of ~520 MiB to 1,080 slots: the staging and the drafter hold the whole difference. The KV, the scratch and the dense weights are not it.
- Measured: KV / DF2 / free-VRAM lines as the engine prints them; scratch from its own byte table at `main.rs:14076`. Inferred: the DF2 split (439.6 - 40.3 rings - 1.5 norms = 398 MiB tiled, / 1.889 = 211 MiB as pack bytes).
- Switch effect, same byte counts: `=1` 250.88 MiB = **+69 slots** (69.7 at 3.60); `=2` 376.31 MiB = **+104 slots** (104.5) and 501.75 MiB less pinned RAM at `=1` / 752.6 at `=2`.

## Untested risks
- Nothing built or run here (worker: no hardware, no Rust toolchain). The change is two hunks and adds no types; Tier 0 build + `--self-test-cuda` is its first real check.
- `=1`: 6 windows a visit (was 3), so twice the launches; the 8 pin banks still hold a visit-ahead fill, so 2K/16K prefill should be flat — 2K over 2,202 ms or 16K over 17.1 s contradicts that.
- `=2`: 12 windows a visit exceed the 8 pin banks, so the fill trails the DMA by 8 windows (251 MiB ahead) instead of a whole visit (375 MiB). That is the one real prefill risk; it is the level to try only after `=1` measures clean.
- Decode never touches these banks, so misses a token must not move at either level. Neither level reaches the 150-slot gate alone — see below.

## Next step
- File the drafter-layout issue: `d_wq = out_pad*nb*32` + `d_wd = out_pad*nb*2` is 34 B per 32 weights against the pack's 18 B, so ~187 MiB (~52 slots) is padding. With `=2` that is ~1,090 slots, i.e. the reference's 1,080 and the 150-slot gate.
