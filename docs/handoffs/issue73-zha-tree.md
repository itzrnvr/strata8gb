# Issue #73 — ZHA multi-level summary tree (worker ztree-worker)

## Decisions
- Paper read (arXiv 2610.42112 §II-B, §III-A, §III-C, App. D-B2): tree of recursively compressed key summaries; each node = a reference-weighted merge of its children; routing = score level, keep the top-p prefix, expand only those children, repeat to the leaves; cost = sum over levels of (launch + routing + scan), sublinear when the selected count per level grows as a power law.
- Geometry here: level 1 = today's chunk summaries (64 keys, R=4); level 2 node = G=16 chunk summaries = 1,024 keys (owner's G; the paper uses one C at every level, so G=64 is its uniform form; the kernel takes G as a parameter). 16,384 chunks -> 1,024 nodes at the 1M cap.
- Merge = the paper's, not a flat mean: w = softmax over the 16 children of (q_r.khat_c/sqrt d + bhat_c), node key/value = sum w_c * child, node bias = LSE(s) - q_r.khat/sqrt d (= H(w) + sum w_c bhat_c). A flat mean would have no valid bias: the scorer reads q.khat + bhat as a log-mass tangent.
- No RoPE re-anchoring (paper §III-B): this reference file builds level 1 from unrotated reference queries (zha_build_kernel, poly/inkling2_zha.cu:174), so the paper's correction term is zero by construction.
- Node stored in the summaries' own 4-bit format at the chunk's index -> zha_score_dec_multi_kernel scores level 2 by taking a node's rows for a chunk's; bias from the stored (quantized) key, as level 1 does.
- Placement: level 2 in VRAM (4.6 MiB a visit, 37 MiB over 8 visits at 1M = 1/16 of level 1); level 1 in VRAM for now (592 MiB at 1M - host + a VRAM window is the step after routing); leaves pinned host as today.
- Built only when complete (built_chunks / G), by ZhaLayerCache::tree_build after each level-1 build (prompt pass, parked-session rebuild); reset/evict lower built_groups.

## Measured vs inferred
- Worker-verified in the tree (anchors count()==1): the two level-1 build sites, evict/reset, the summary layout [chunk*R+ref][n_kv] (64 B codes + 8 B scales, fp32 bias), zha_build_chunk's bias = LSE - q.dequant(khat).
- Worker-verified locally: the new kernel's text compiles as C++ under a CUDA stand-in (clang, scratch dir, not committed). NOT compiled by NVRTC, NOT run: no GPU by rule.
- Inferred (not measured): merge cost per node 16 children x R dots = negligible, amortized (paper: <= 1% of decode).
- Manager-measured start point: one-level 1M VRAM 1359 MiB; decode tail walks 16,384 chunks.

## Untested risks
- NVRTC-only errors (the stand-in is not CUDA): Tier 0 `--self-test-cuda` would fail at module load for every run of this branch, tree on or off.
- Level-2 summaries use reference queries trained for level 1 only (the paper trains the sum of KL over levels): routing recall at level 2 is unknown until a passkey run at >= 64K.
- Nothing reads level 2 yet (step 2 wires routing): STRATA8GB_ZHA_TREE=1 costs 37 MiB + a build launch per 16 new chunks, changes no output.

## Next step
- Step 2: decode top-down routing behind the flag - score the built nodes, keep the top K groups (K = STRATA8GB_ZHA_TREE_K, floor ceil(max_sel/G)), score and select only their chunks, pruned nodes contribute their level-2 summary to the tail.
