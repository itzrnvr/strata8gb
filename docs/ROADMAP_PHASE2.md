# strata8gb roadmap — phase 2 (after base engine work is complete)

Owner directives (2 Dec 2026). Do these ONLY after the base engine is fast + correct
(decode/prefill/long-context beating PolyStrata, KV reuse working, server + studio UI live).

## Hard constraints throughout
- Keep main.rs LOC to a MINIMUM. Frontend stays separate (strata8gb-ui).
- Fused MEGAKERNELS for everything — minimize launch/host overhead (each GPU op ~10 us on this PC).
- NO CUDA graphs, strictly (owner ban; hard-crashes this PC).
- One file, zero crates, Win32 FFI + runtime CUDA/NVRTC/cuBLAS.
- Fixed model + hardware (RTX 3070 Ti Laptop 8GB sm_86, Ryzen 6800H, 31GB).

## A. BasinKV integration
- Sources: https://github.com/zellige-ai/basinkv , https://zellige.ai/research/basinkv-launch ,
  https://zellige.ai/research/basinkv
- Add support; test at 1,000,000 context with k8v4 or 4-bit KV.

### BasinKV research notes (fetched 2 Dec 2026)
- BasinKV = Zellige's open-source impl/extension of OasisKV lookahead-prefetch (arXiv:2608.08097).
  Drop-in sparse KV offload to pinned host RAM / NVMe. Repo CLI namespace still `oasiskv`.
- Core: fixed-size GPU working set of KV blocks per full-attn head (default 2048 tokens); full KV
  history offloaded to host (INT8 default, BF16 if RAM abundant, or rotated WHT-INT4 for max compression).
  Evicted blocks scored on GPU (Shrunk-Box Quest INT8 alpha=0.25 default, or 136-byte SphereIndex).
  Needed blocks prefetched async over PCIe UVA behind layer compute. Static GPU slab shape =>
  FlashAttention/CUDA graphs run unmodified (WE STILL MUST NOT USE CUDA GRAPHS on this PC).
- 5 technical pieces: (1) partial-RoPE radius weight alpha=0.25 (Quest scoring); (2) SphereIndex
  136 B/block (WHT-rotated INT4 centroid + 2 FP16 radii); (3) WHT-INT4 rotated host KV (1.97x smaller
  than INT8, 3.9x lower outlier L2 than naive INT4); (4) engine plumbing: static slabs, lazy host
  slabs, ring FP8 draft KV, direct-to-host streaming prefill, optional fused block-sparse prefill
  kernel, CRC32 prefix snapshots; (5) 1-hop successor (b+1) co-fetch for induction heads (fixes
  boundary-straddling cues).
- Relevance to strata8gb: this is a MORE GENERAL version of our ZHA sparse-KV idea (quest-style block
  scoring + async PCIe prefetch + host offload). For 1M ctx on 8GB VRAM + 31GB RAM, host KV offload
  with WHT-INT4 / k8v4 is the path. Our ZHA already does chunk scoring + resident pool; BasinKV adds
  host/NVMe offload + lookahead prefetch + better index (SphereIndex) + successor co-fetch.
- Integration approach (phase 2): port the MECHANISMS into our single-file engine (host KV slabs in
  pinned RAM, quest/sphere block index, async UVA prefetch behind compute, WHT-INT4 host quant),
  NOT the llama.cpp/SGLang/vLLM wiring (those are for other engines). Keep LOC minimal, fuse kernels.
- Tuning: pure-attention deep models use W=4096; hybrids W=2048. int8+Quest(alpha .25) cleanest
  default; wht_int4+sphere when RAM/VRAM/concurrency is the binding constraint (our 8GB case).

## B. Port PolyStrata MAIN upstream features missing from perf/v3-speed branch
- `--kv q4_0` attention cache, optimized for Ampere (sm_86).
- Faster expert-cache refill after a long prompt: 128 experts/token, 32-token half-life.
  At 500K the expert cache starts cold; this warms it quicker.
- Audit upstream main vs v3-speed for other missing features and port the speed-relevant ones.

## C. Verification targets
- Beat PolyStrata baseline by a GOOD MARGIN in prefill AND decode AND long context (not just match).
- 1M context decode test with BasinKV + k8v4/q4_0.
- Self-tests + parity must stay green; no CUDA graphs.

## Current base-work status (phase 1)
- Short decode 60.3 tok/s (beats C++ ~47). Committed e99a122 (4C).
- OPEN BUG: server /v1/completions -> cublasGemmEx error 13 on short prompt (CLI 2K works).
- OPEN GAP: 2K diverse decode 21.3 tok/s vs C++ ~39; prefill 60.8 tok/s (need much more for 500K/1M).
- KV reuse fix applied (4C) — needs server verification once cuBLAS bug fixed.
