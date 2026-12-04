#!/usr/bin/env python3
"""Issue #73: generate the prompt-path tree kernels of strata8gb's src/main.rs as checked copies of existing kernels.

Each new kernel is the text of the kernel it copies, with named replacements that must match exactly once.  Run from
the worktree root:  python3 -I /path/gen_pf_tree_kernels.py
"""
import re
import sys

p = 'src/main.rs'
s = open(p, encoding='utf-8').read()


def kernel_text(name):
    m = re.search(r'extern "C" __global__ void __launch_bounds__\([^)]*\)\n' + re.escape(name) + r'\(', s)
    assert m, name
    a = m.start()
    b = s.index("\n}\n", m.end()) + 3
    return s[a:b]


def rep1(text, old, new, cnt=1):
    assert text.count(old) == cnt, (text.count(old), old[:90])
    return text.replace(old, new)


# ---------------------------------------------------------------- A: the prompt tile gate, from the decode gate
gate = kernel_text("zha_tree_gate_dec_kernel")
gate = rep1(gate, "zha_tree_gate_dec_kernel(", "zha_pf_gate_kernel(")
gate = rep1(gate, """    const float* __restrict__ s2, int n_built, int max_groups, int n_head, int n_kv, int rows, long long pos0,
    int C, int recent, int F, int n_far, int n_chunks, float p, int kmin, int kmax, int cap,
    uint8_t* __restrict__ gsel, int32_t* __restrict__ glist, int32_t* __restrict__ clist,
    int32_t* __restrict__ cnts) {""",
"""    const float* __restrict__ s2, int n_built, int max_groups, int n_head, int n_kv, int pass_rows, long long pos0,
    int C, int recent, int F, int n_chunks, float p, int kmin, int kmax, int cap, int tiles,
    uint8_t* __restrict__ gsel, int32_t* __restrict__ glist, int32_t* __restrict__ clist,
    int32_t* __restrict__ cnts) {""")
gate = rep1(gate, "    __shared__ float jv[1024], top[64], red[32];", "    __shared__ float jv[1024], top[192], red[32];")
gate = rep1(gate, """    const int g = (int)blockIdx.x, tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, nw = (int)blockDim.x >> 5;
    const int per = n_head / n_kv;
    if (g >= n_kv || max_groups > 1024 || per * rows > 64 || n_built > max_groups) return;""",
"""    const int g = (int)blockIdx.x, tile = (int)blockIdx.y, tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, nw = (int)blockDim.x >> 5;
    const int per = n_head / n_kv;
    const int t0 = tile * 64, rt = min(64, pass_rows - t0);   // the tile's row count of the pass
    if (g >= n_kv || rt <= 0 || max_groups > 1024 || per * 64 > 192 || n_built > max_groups) return;""")
gate = rep1(gate, """    uint8_t* gs = gsel + (size_t)g * max_groups;
    int32_t* gl = glist + (size_t)g * cap;
    int32_t* cl = clist + (size_t)g * cap * F;""",
"""    uint8_t* gs = gsel + ((size_t)g * tiles + tile) * max_groups;
    int32_t* gl = glist + ((size_t)g * tiles + tile) * cap;
    int32_t* cl = clist + ((size_t)g * tiles + tile) * cap * F;
    int32_t* cn = cnts + ((size_t)g * tiles + tile) * 2;
    long long frl;
    const int nf_last = zha_pf_far(pos0 + t0 + rt - 1, C, recent, &frl);   // the tile's last row: the most far chunks""")
gate = rep1(gate, "    for (int i = tid; i < per * rows; i += 1024) top[i] = -INFINITY;", "    for (int i = tid; i < per * rt; i += 1024) top[i] = -INFINITY;")
gate = rep1(gate, """    if (tid < rows) {
        const long long own = pos0 + tid;""", """    if (tid < rt) {
        const long long own = pos0 + t0 + tid;""")
gate = rep1(gate, """    for (int i = 0; i < per * rows; ++i) {
        const int h = g * per + (i % per), t = i / per;
        const int vb = min(n_built, (int)(((pos0 + t) / C + 1) / F));
        const float* row = s2 + ((size_t)h * rows + t) * max_groups;""",
"""    for (int i = 0; i < per * rt; ++i) {
        const int h = g * per + (i % per), t = t0 + i / per;
        const int vb = min(n_built, (int)(((pos0 + t) / C + 1) / F));
        const float* row = s2 + ((size_t)h * pass_rows + t) * max_groups;""")
gate = rep1(gate, """    for (int i = 0; i < per * rows; ++i) {
        const int t = i / per;
        const int vb = min(n_built, (int)(((pos0 + t) / C + 1) / F));
        const float* row = s2 + ((size_t)(g * per + (i % per)) * rows + t) * max_groups;""",
"""    for (int i = 0; i < per * rt; ++i) {
        const int t = t0 + i / per;
        const int vb = min(n_built, (int)(((pos0 + t) / C + 1) / F));
        const float* row = s2 + ((size_t)(g * per + (i % per)) * pass_rows + t) * max_groups;""")
gate = rep1(gate, "            cnts[g] = cnt;", "            cn[0] = cnt;")
gate = rep1(gate, "                far = (c >= 1) && (c < n_far) && (c < n_chunks);", "                far = (c >= 1) && (c <= nf_last) && (c < n_chunks);")
gate = rep1(gate, "        if (tid == 0) cnts[n_kv + g] = base;", "        if (tid == 0) cn[1] = base;")
for bad in ["per * rows", " rows)", "* rows ", "< rows", "n_far"]:
    assert bad not in gate, ("left in the gate:", bad)

# ------------------------------------------------- B: level-1 scores of the candidates, from the score kernel
sc = kernel_text("zha_pf_score_mma_kernel")
sc = rep1(sc, "zha_pf_score_mma_kernel(", "zha_pf_score_list_mma_kernel(")
sc = rep1(sc, """zha_pf_score_list_mma_kernel(const float* __restrict__ q, const uint8_t* __restrict__ khc,
                        const uint16_t* __restrict__ khs, const float* __restrict__ bhat,
                        float* __restrict__ score, uint8_t* __restrict__ rstar, float* __restrict__ top,
                        int n_head, int n_kv, int rows, int max_chunks, long long pos0, int recent, int C,
                        float q_scale) {""",
"""zha_pf_score_list_mma_kernel(const float* __restrict__ q, const uint8_t* __restrict__ khc,
                        const uint16_t* __restrict__ khs, const float* __restrict__ bhat,
                        const int32_t* __restrict__ glist, const int32_t* __restrict__ cnts,
                        float* __restrict__ score, uint8_t* __restrict__ rstar, float* __restrict__ top,
                        int n_head, int n_kv, int rows, int capc, long long pos0, int recent, int C,
                        int F, int n_chunks, int cap, int tiles, float q_scale) {""")
sc = rep1(sc, "    const size_t hs_p = (size_t)rows * (size_t)max_chunks;            // a head's scores in the pass's buffer",
             "    const size_t hs_p = (size_t)rows * (size_t)capc;                // a head's scores in the pass's buffer, by candidate")
sc = rep1(sc, """    for (int c0 = 0; c0 <= nf1; c0 += ZPF_CPT) {
        const int ce = min(ZPF_CPT, nf1 + 1 - c0), nr = ce * 4;   // chunks and summary rows this tile holds""",
"""    const int32_t* gl = glist + ((size_t)g * tiles + tile) * cap;
    const int ng = cnts[((size_t)g * tiles + tile) * 2];
    const long long lastc = (long long)n_chunks < (long long)nf1 + 1 ? (long long)n_chunks : (long long)nf1 + 1;
    int idx0 = 0;   // the candidates before the step: the gate lists a tile's far chunks ascending
    for (int k = 0; k < ng; ++k) {
      for (int c0 = gl[k] * F; c0 < gl[k] * F + F; c0 += ZPF_CPT) {   // the expanded nodes' chunks, a node's own 16
        const int ce = (int)min((long long)ZPF_CPT, min((long long)(gl[k] * F + F), lastc) - c0);
        const int first = c0 >= 1 ? c0 : 1;   // the step's first far chunk: chunk 0 is the sink's
        if (ce <= 0 || first >= c0 + ce) continue;
        const int nr = ce * 4;   // chunks and summary rows this tile holds""")
sc = rep1(sc, """            if (cc >= ce || tt >= tn) continue;
            const size_t at = (size_t)(g * per + pp) * hs_p + (size_t)(t0 + tt) * max_chunks + c0 + cc;""",
"""            if (cc >= ce || cc < first - c0 || tt >= tn) continue;
            const size_t at = (size_t)(g * per + pp) * hs_p + (size_t)(t0 + tt) * capc + idx0 + (cc - (first - c0));""")
sc = rep1(sc, """        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) {
        const float mv =""", """        __syncthreads();
        idx0 += ce - (first - c0);
      }
    }
    for (int i = 0; i < 2; ++i) {
        const float mv =""")
assert "max_chunks" not in sc, "max_chunks is left in the list score kernel"

# --------------------------------------------- C: the pick among the candidates, from the select kernel
se = kernel_text("zha_pf_select_kernel")
se = rep1(se, "zha_pf_select_kernel(", "zha_pf_select_list_kernel(")
se = rep1(se, """                     int n_kv, int C, int rows, int tiles, int max_chunks, long long pos0, int recent,
                     float budget, int min_chunks, int max_sel) {""",
"""                     int n_kv, int C, int rows, int tiles, int max_chunks, long long pos0, int recent,
                     float budget, int min_chunks, int max_sel,
                     const int32_t* __restrict__ clist, const int32_t* __restrict__ cnts, int cap, int capc, int F) {""")
se = rep1(se, "    for (int c = tid; c < max_chunks; c += 1024) comb[c] = -INFINITY;", "    for (int c = tid; c < capc; c += 1024) comb[c] = -INFINITY;")
se = rep1(se, """    const size_t hs_p = (size_t)rows * (size_t)max_chunks;
    for (int i = tid; i < nf1; i += 1024) {   // a thread a far chunk, every (head,row) of the tile in turn
        const int c = 1 + i;
        float v = -INFINITY;
        for (int t = 0; t < rt; ++t) {
            if (i >= nfs[t]) continue;
            float pk = -INFINITY;
            for (int p = 0; p < 3; ++p)
                pk = fmaxf(pk, score[(size_t)(g * 3 + p) * hs_p + (size_t)(t0 + t) * max_chunks + c] - tp[p][t]);
            v = fmaxf(v, pk);
        }
        comb[c] = v;
    }""",
"""    const size_t hs_p = (size_t)rows * (size_t)capc;
    const int nc = cnts[((size_t)g * tiles + tile) * 2 + 1];
    const int32_t* cl = clist + ((size_t)g * tiles + tile) * cap * F;
    for (int i = tid; i < nc; i += 1024) {   // a thread a candidate, every (head,row) of the tile in turn
        const int c = cl[i];
        float v = -INFINITY;
        for (int t = 0; t < rt; ++t) {
            if (c > nfs[t]) continue;   // the candidates ascend: the rest are not far for this row
            float pk = -INFINITY;
            for (int p = 0; p < 3; ++p)
                pk = fmaxf(pk, score[(size_t)(g * 3 + p) * hs_p + (size_t)(t0 + t) * capc + i] - tp[p][t]);
            v = fmaxf(v, pk);
        }
        comb[i] = v;
    }""")
se = rep1(se, """            for (int c = 1 + tid; c <= nf1; c += 1024) {
                const float v = comb[c];""", """            for (int c = tid; c < nc; c += 1024) {
                const float v = comb[c];""")
se = rep1(se, """                if (ix >= 1 && ix < max_chunks) comb[ix] = -INFINITY;
                sel_ids[sel_base + 1 + k] = ix;""", """                if (ix >= 0 && ix < nc) comb[ix] = -INFINITY;
                sel_ids[sel_base + 1 + k] = (ix < nc) ? cl[ix] : 0x7fffffff;""")

# --------------------------------------------- D: the attention, the tail on two levels, from the attend kernel
at = kernel_text("zha_pf_attend_mma_kernel")
at = rep1(at, "zha_pf_attend_mma_kernel(", "zha_pf_attend_tree_mma_kernel(")
at = rep1(at, """                         long long pos0, int recent, int extent, float q_scale) {""",
"""                         long long pos0, int recent, int extent, float q_scale,
                         const float* __restrict__ score2, const uint8_t* __restrict__ rstar2,
                         const uint8_t* __restrict__ vhc2, const uint16_t* __restrict__ vhs2,
                         const uint8_t* __restrict__ gsel, const int32_t* __restrict__ glist,
                         const int32_t* __restrict__ clist, const int32_t* __restrict__ cnts,
                         int n_built, int max_groups, int cap, int capc, int F, int n_chunks) {""")
a0 = at.index("    for (int c0 = 0; c0 <= nf_last; c0 += ZPF_CPT) {   // the unpicked far chunks, from their summaries")
a1 = at.index("    // the join:")
tail_new = """    const int32_t* gl = glist + ((size_t)g * tiles + tile) * cap;
    const uint8_t* gs = gsel + ((size_t)g * tiles + tile) * max_groups;
    const int ng = cnts[((size_t)g * tiles + tile) * 2];
    const size_t hs_c = (size_t)rows * (size_t)capc, hs_2 = (size_t)rows * (size_t)max_groups;
__BISECT_RING__
    const long long lastc = (long long)n_chunks < (long long)nf_last + 1 ? (long long)n_chunks : (long long)nf_last + 1;
    int idx0 = 0;   // the candidates before the step: the gate lists a tile's far chunks ascending
    for (int k = 0; k < ng; ++k) {   // the expanded nodes' unpicked far chunks, from their level-1 summaries
      for (int c0 = gl[k] * F; c0 < gl[k] * F + F; c0 += ZPF_CPT) {
        const int ce = (int)min((long long)ZPF_CPT, min((long long)(gl[k] * F + F), lastc) - c0);
        const int first = c0 >= 1 ? c0 : 1;
        if (ce <= 0) continue;
        for (int i = tid; i < 64 * 16; i += ZPF_WARPS * 32) {
            const int rr = i >> 4, d = 8 * (i & 15);
            const int cc = c0 + (rr >> 2), rf = rr & 3;
            uint4 x = make_uint4(0u, 0u, 0u, 0u);
            if (cc >= 1 && cc < c0 + ce) x = zpf_codes8(vhc, vhs, ((size_t)cc * 4 + rf) * n_kv + g, d);
            *(uint4*)&vs[rr][d] = x;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = 8 * n + 2 * tig, cc = c0 + (col >> 2), r0 = col & 3;
            const bool in_tile = cc >= first && cc < c0 + ce;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float v0 = -INFINITY, v1 = -INFINITY;
                if (in_tile && tok[i] < rows && cc <= nf[i] && !msk[cc]) {
                    const size_t at = (size_t)(g * 3 + p) * hs_c + (size_t)tok[i] * capc + idx0 + (cc - first);
                    const float sv = score[at];
                    const int rr = (int)rstar[at];
                    if (rr == r0) v0 = sv;
                    if (rr == r0 + 1) v1 = sv;
                }
                s[n][2 * i] = v0;
                s[n][2 * i + 1] = v1;
            }
        }
        zpf_tile_update(s, o, m, l, vs, lane);
        __syncthreads();
        idx0 += ce - (first - c0);
      }
    }
    const int nv = min(n_built, (int)((pos_hi / C + 1) / F));   // the complete nodes the tile's last row sees in full
__BISECT_L1__
    for (int j0 = 0; j0 < nv; j0 += ZPF_CPT) {   // the pruned nodes, each ONE key: its level-2 summary at its best reference
        const int je = min(ZPF_CPT, nv - j0);
        for (int i = tid; i < 64 * 16; i += ZPF_WARPS * 32) {
            const int rr = i >> 4, d = 8 * (i & 15);
            const int j = j0 + (rr >> 2), rf = rr & 3;
            uint4 x = make_uint4(0u, 0u, 0u, 0u);
            if (j >= 1 && j - j0 < je && !gs[j]) x = zpf_codes8(vhc2, vhs2, ((size_t)j * 4 + rf) * n_kv + g, d);
            *(uint4*)&vs[rr][d] = x;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = 8 * n + 2 * tig, j = j0 + (col >> 2), r0 = col & 3;
            const bool live = j >= 1 && j - j0 < je && !gs[j];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float v0 = -INFINITY, v1 = -INFINITY;
                if (live && tok[i] < rows) {   // a node that is not far for the row scores -INFINITY in the pass's buffer
                    const size_t at = (size_t)(g * 3 + p) * hs_2 + (size_t)tok[i] * max_groups + j;
                    const float sv = score2[at];
                    const int rr = (int)rstar2[at];
                    if (rr == r0) v0 = sv;
                    if (rr == r0 + 1) v1 = sv;
                }
                s[n][2 * i] = v0;
                s[n][2 * i + 1] = v1;
            }
        }
        zpf_tile_update(s, o, m, l, vs, lane);
        __syncthreads();
    }
"""
at = at[:a0] + tail_new + at[a1:]
# the bisect markers leave no trace unless the environment asks (a temporary build for the card, never committed)
import os
bis = os.environ.get('PF_TREE_BISECT', '')
at = at.replace('__BISECT_RING__', '    if (tid == 0 && ng >= 0) {}   \n    return;' if bis == 'ring' else '')
at = at.replace('__BISECT_L1__', '    return;' if bis == 'l1' else '')
assert '__BISECT_' not in at

header = """// ---- Issue #73: the prompt path through the tree ------------------------------------------------------
// Under STRATA8GB_ZHA_TREE=1 a prompt pass routes top-down the way a decode tile does.  Its level-2 nodes are scored by
// the one-level score kernel run on the node summaries with C * F in place of C (a node is a super-chunk of F chunks);
// each 64-row tile's gate (zha_pf_gate_kernel) keeps the best K nodes; and only their chunks are scored, picked and read
// at level 1 (zha_pf_score_list_mma_kernel, zha_pf_select_list_kernel, copies of the one-level kernels with the chunk
// taken from the gate's list).  The tail of zha_pf_attend_tree_mma_kernel takes each expanded node's unpicked chunks
// from their level-1 summaries, one 16-chunk step a node, and each pruned node as ONE key: its level-2 summary with its
// best reference.  With F = 16 and every node expanded the kernels take the one-level route's steps in its order, and a
// step whose 16 columns are all masked is an exact no-op in zpf_tile_update (its factor is expf(0), its weights
// expf(-INFINITY)), so the route IS the one-level route, bit for bit.
// The pass's level-1 score and rstar buffers are indexed by CANDIDATE, the gate's chunk list, with stride capc =
// cap * F: (K + forced) x F chunks a row instead of every chunk of the context.
// Grid (n_kv, tiles).  A prompt tile's gate: zha_tree_gate_dec_kernel's rule for the 64 rows of one tile of a pass.  A
// node's pick value is the one-level prompt selection's own rule one level up (zha_pf_select_kernel's comb,
// poly/inkling2_zha.cu:783): the best over the tile's (head,row) that see the node in full of its level-2 score less
// that row's best over the nodes it sees.  K is the paper's top-p over those pick values inside [kmin, kmax].  Kept
// unconditionally: node 0 (the sink chunk's), the nodes holding a row's recent window or own chunk (those chunks are read
// exactly from the ring, so a pruned node's summary must not count them), and the node still being built (it has no
// summary: its far chunks are candidates).  The candidates are the expanded nodes' far chunks 1..nf_last, where nf_last
// is the tile's last row's far count (it has the most).
// Out, per (KV group, tile): gsel [max_groups] 1 = expanded; glist [cap] the expanded nodes ascending plus the one being
// built; clist [cap * F] their far chunks ascending; cnts [2] the two counts.
"""
out = (header + gate
       + "\n\n// A prompt tile's level-1 scores for the gate's candidate chunks only: zha_pf_score_mma_kernel with the chunk taken\n"
         "// from the gate's list (a node's own F chunks at a time), and score and rstar written by candidate instead of by chunk.\n"
         "// `top` is each (head,row)'s best over the candidates, which is its best over its far chunks whenever nothing is\n"
         "// pruned, as the one-level selection's pick values need.\n" + sc
       + "\n\n// A prompt tile's top-B selection and staging among the gate's candidates: zha_pf_select_kernel with the candidates\n"
         "// taken from the list (the pick values by candidate index); B, the mask and the staged leaves as there.\n" + se
       + "\n\n// A prompt tile's attention under the tree: zha_pf_attend_mma_kernel for the picks and the recent keys, and the tail\n"
         "// on two levels as the header of this section says.\n" + at + "\n")
# placed right after the kernel the attention copies: zha_pf_far, the ZPF_* constants and zpf_codes8 are defined
# above it and nowhere earlier in the file (the first placement, before the decode tree, did not compile)
assert "zha_pf_gate_kernel(" not in s, "the kernels are already in the file"
m_at = re.search(r'extern "C" __global__ void __launch_bounds__\([^)]*\)\nzha_pf_attend_mma_kernel\(', s)
assert m_at
end_at = s.index("\n}\n", m_at.end()) + 3
s = s[:end_at] + "\n" + out + s[end_at:]
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("kernels inserted:", len(out.splitlines()), "lines")
