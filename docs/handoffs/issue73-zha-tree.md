# Issue #73 — ZHA multi-level summary tree (worker ztree-worker)

## Decisions
- Paper (arXiv 2610.42112 §III-A/III-C, App. D-B2): nodes are reference-weighted merges of their children; routing scores a level, keeps the top-p prefix, expands only those children; cost is the sum over levels of routing + scan.
- Geometry: level 1 = today's chunk summaries (64 keys, R=4); level 2 node = G=16 chunk summaries = 1,024 keys (owner's G; the paper uses one C at every level, so G=64 is its uniform form; G is a parameter). 16,384 chunks -> 1,024 nodes at the 1M cap, 37 MiB over 8 visits.
- Merge = the paper's, not a flat mean: w = softmax over the children of (q_r.khat_c/sqrt d + bhat_c), node key/value = sum w_c * child, node bias = LSE(s) - q_r.khat/sqrt d. A flat mean has no valid bias: the scorer reads q.khat + bhat as a log-mass tangent.
- No RoPE re-anchoring (§III-B): this reference file builds level 1 from unrotated reference queries (zha_build_kernel, poly/inkling2_zha.cu:174), so the paper's correction term is zero.
- Decode route under STRATA8GB_ZHA_TREE=1: [level-2 scores = zha_score_dec_multi over the node rows] -> gate -> level-1 scores of the listed chunks only -> selection among them. Pool fill, level-1 tail and exact read are the same launches; the tail reads the tree's tail mask. TREE=0: every hunk is a pure insertion, one-level byte for byte.
- Gate (a block a KV group): a node's pick value = the port's own level-1 rule one level up (best over the group's heads and tile rows of score less that head's best); keep the paper's top-p prefix of the descending pick values inside [kmin, kmax]; kmax is a hard cap, kmin = ceil((max_sel-1)/G) so the fine level can fill its budget. Default p = 1.0 = plain top-K, K = 64 (1,024 candidates at any context).
- Always expanded: node 0 (the sink chunk's), the nodes holding a row's recent window or own chunk (a pruned node's summary must not count keys the ring reads exactly), the node being built (the paper's parentless chunks). A node a row cannot see in full is not its candidate.
- Ties: lower node first; slots and lists ascending (issue #56's rule). Selection B is unchanged: computed from ALL far chunks, capped by the candidates, so pruning never shrinks the exact read.
- Tail kept: a pruned node contributes ONE key (its level-2 summary, best reference) - the reference's tail one level up, the paper's own VII proposal for pruned subtrees - merged into the level-1 part before the exact read.
- Built when complete (built_chunks / G) by ZhaLayerCache::tree_build after each level-1 build; reset/evict lower built_groups.
- (agent-minmax, 4 Dec) `zha_tree_select_dec` has the 64 KiB opt-in shared size, and `(K + 8) * G` candidates are refused past 16,384 at the option check: above 48 KiB the driver refused the launch with a bare error.

## Measured vs inferred
- Worker-measured on the Mac (clang CPU emulator of the kernel text, real threads; not the GPU): with every node expanded the tree route's picks, tail and attention output are BITWISE the one-level route's; with K=4 of 9 free nodes the gate's lists, tail mask and merged level-2 tail equal a CPU reference (candidates 22 vs 35 scores a group); top-p (p=0.6) likewise. Level-2 merge: node score at its reference query = children's LSE (4.6e-6), tangent below the children's LSE, run-to-run identical.
- The emulator found three kernel bugs before any GPU run, all fixed: a missing barrier in the gate's marking, a signed-order sort key (negative picks would outrank 0), a warp read/write race in the level-2 tail (real under sm_86's independent thread scheduling).
- Worker-measured: local `cargo check` (aarch64 Mac) reports nothing beyond the 17 baseline x86_64-dot errors (a deliberate type error inside the new code IS reported, so the check covers it); kernel text compiles under a CUDA stand-in; all 47 zha_* launches carry their kernel's argument count (script, pre-existing ones included).
- Step 3, `--self-test-cuda` 4a-ter (no flag, so Tier 0 compiles the new kernels on every run): (a) the node merge against engine::zha_tree_node_ref (codes <= 2% off, scales exact, bias 1e-3, node score at its reference query = children's LSE); (b) every node expanded: scores and picks BITWISE the one-level route, tail and output 1e-6; (c) K = 4 of 7 free nodes and (d) top-p 0.6: gate lists, picks, tail mask tolerance 0 against engine::zha_tree_gate_ref, merged tail 1e-4; (e) run to run identical. Its three host references were run on the emulator's dumped kernel outputs and reproduce them exactly (codes 0 of 4096 off, lists equal, tail 6.7e-8). Manager-measured start point: one-level 1M VRAM 1359 MiB.
- NOT measured: anything on the GPU; NVRTC compile of the new kernels; routing recall of level 2 (reference queries trained for level 1 only); gate latency.

## Untested risks
- NVRTC-only error: Tier 0 fails at module load for every run of this branch (tree on or off). The self-test's own launch code has never run (only its references were cross-checked): a wrong index there would fail as a test error, not a kernel one.
- On the GPU the route's latency is unknown: the gate is one 1,024-thread block a KV group with two block reductions per (head,row) and a bitonic sort of <= 1,024 keys; if it costs more than the 16x fewer level-1 scores save, STRATA8GB_PHASES shows it.
- Recall: a needle in a pruned node is only estimated. A passkey run at >= 64K with TREE=1 against TREE=0 shows it; STRATA8GB_ZHA_TREE_K=100000 or P=1,K large disables pruning for an A/B of latency alone.
- Gate cost a decode tile (per x rows block reductions + a bitonic sort of <= 1,024 keys, 1024 threads): unknown on the GPU; STRATA8GB_PHASES ablation vs TREE=0 isolates it.
- Prompt rows > 8 still take the one-level mma prompt path: prefill and d_zha_pf_score/rstar (480 MiB at 1M) are unchanged; level-1 summaries stay in VRAM (592 MiB).

## Next step
- Measure: Tier 0 (the new 4a-ter), then 32K and 128K decode with STRATA8GB_ZHA_TREE=1 vs 0 (speed, prose gate, passkey). Then the prompt path's top-down route (it still scores every chunk: d_zha_pf_score/rstar 480 MiB and the linear prefill tail) and level-1 summaries to host with a VRAM window.
