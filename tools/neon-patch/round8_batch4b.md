edit
more_vert
Batch 4B — Full 500K-Ready Multi-Row Cached ZHA (patch6 Port, max_chunks <= 8192, P = 320)
B4-3: Multi-Row Summary Scoring, Parallel 2-Level Histogram Top-B Selection with Cache Stickiness, Unselected-Tail Approximation, & Multi-Row Causal Exact Attention

Mechanism: Removes the 2,048-chunk (131K) cap so ZHA scales cleanly to 524K tokens (max_chunks = 8192, P = 320), reads summary keys once across all 1..8 decode/verify rows (or 8-row tiles during prefill), replaces the O(N·K) single-thread top-K scan with a 2-level 1024-bin parallel histogram in 64 KB dynamic shared memory, preserves unselected far-chunk mass via zha_tail_dec_multi_kernel, and keeps zha_score_select_dec / zha_attend_exact_dec intact so --self-test-cuda stays green.

Anchor (in CUDA_KERNEL_ZHA_DF2 — bump zha_pool_fill_kernel shared arrays to 384 and add the 4 multi-row 500K ZHA kernels right after zha_cache_evict_from_kernel):

code
Cuda
download
content_copy
expand_less
__shared__ int miss_c[256];
    __shared__ int miss_s[256];

Replacement:

code
Cuda
download
content_copy
expand_less
__shared__ int miss_c[384];
    __shared__ int miss_s[384];

Anchor (in CUDA_KERNEL_ZHA_DF2, right after zha_cache_evict_from_kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void zha_cache_evict_from_kernel(
    int32_t* __restrict__ owner, int32_t* __restrict__ cmap,
    int n_kv, int P, int max_chunks, int from_chunk) {
    int g = (int)blockIdx.y;
    int s = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_kv || s >= P) return;
    int32_t* own = owner + (size_t)g * P;
    int32_t c = own[s];
    if (c >= from_chunk) {
        own[s] = -1;
        if (c < max_chunks) cmap[(size_t)g * max_chunks + c] = -1;
    }
}

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void zha_cache_evict_from_kernel(
    int32_t* __restrict__ owner, int32_t* __restrict__ cmap,
    int n_kv, int P, int max_chunks, int from_chunk) {
    int g = (int)blockIdx.y;
    int s = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_kv || s >= P) return;
    int32_t* own = owner + (size_t)g * P;
    int32_t c = own[s];
    if (c >= from_chunk) {
        own[s] = -1;
        if (c < max_chunks) cmap[(size_t)g * max_chunks + c] = -1;
    }
}

// 500K multi-row ZHA (patch6 port): reads each (chunk, ref) Q4 summary ONCE across rows (1..8) and per=3 GQA heads.
extern "C" __global__ void __launch_bounds__(128)
zha_score_dec_multi_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ khc, const uint16_t* __restrict__ khs,
    const float* __restrict__ bhat,
    int n_chunks, int max_chunks, int n_head, int n_kv, int R, int rows, float q_scale,
    float* __restrict__ score, uint8_t* __restrict__ rstar) {
    __shared__ float qs[8][3][128];
    int g = (int)blockIdx.y;
    int per = n_head / n_kv;
    int total_q = rows * per * 128;
    for (int i = (int)threadIdx.x; i < total_q; i += 128) {
        int d = i & 127;
        int rem = i >> 7;
        int p = rem % per;
        int t = rem / per;
        qs[t][p][d] = q[((size_t)t * n_head + (size_t)g * per + p) * 128 + d] * q_scale;
    }
    __syncthreads();
    int c = (int)blockIdx.x * 32 + ((int)threadIdx.x >> 2);
    int r = (int)threadIdx.x & 3;
    bool live = (c < n_chunks) && (r < R);
    int c_safe = live ? c : 0;
    int r_safe = live ? r : 0;
    size_t row_id = ((size_t)c_safe * R + r_safe) * n_kv + g;
    const uint4* cr = (const uint4*)(khc + row_id * 64);
    uint4 x0 = cr[0], x1 = cr[1], x2 = cr[2], x3 = cr[3];
    const uint16_t* sc_p = khs + row_id * 4;
    float ds[4] = { f16_to_f32(sc_p[0]), f16_to_f32(sc_p[1]), f16_to_f32(sc_p[2]), f16_to_f32(sc_p[3]) };
    float bb = bhat[row_id];
    uint4 xs[4] = { x0, x1, x2, x3 };

    for (int t = 0; t < rows; ++t) {
        float acc[3] = { 0.f, 0.f, 0.f };
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t w4[4] = { xs[b].x, xs[b].y, xs[b].z, xs[b].w };
            float part[3] = { 0.f, 0.f, 0.f };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t wk = w4[k];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int d0 = 32 * b + 8 * k + n;
                    float a0 = (float)((int)((wk >> (4 * n)) & 15) - 8);
                    for (int p = 0; p < per; ++p) part[p] += a0 * qs[t][p][d0];
                }
            }
            for (int p = 0; p < per; ++p) acc[p] += part[p] * ds[b];
        }
        for (int p = 0; p < per; ++p) {
            float v = live ? (acc[p] + bb) : -INFINITY;
            int arg = r;
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, o);
                int oa = __shfl_xor_sync(0xffffffffu, arg, o);
                if (ov > v || (ov == v && oa < arg)) { v = ov; arg = oa; }
            }
            if (live && r == 0) {
                size_t at = ((size_t)(g * per + p) * rows + t) * max_chunks + c;
                score[at] = v;
                rstar[at] = (uint8_t)arg;
            }
        }
    }
}

// 2-level 1024-bin parallel histogram top-B joint group selection (up to 8192 chunks = 524K context, cache stickiness +1.0f).
extern "C" __global__ void __launch_bounds__(1024)
zha_pick_select_dec_multi_kernel(
    const float* __restrict__ score, const int32_t* __restrict__ cmap,
    int n_chunks, int max_chunks, int n_head, int n_kv, int rows,
    float budget, int min_chunks, int max_sel, float stick,
    uint8_t* __restrict__ sel_mask, int32_t* __restrict__ sel_ids, int32_t* __restrict__ sel_cnt) {
    extern __shared__ float pk[];
    __shared__ float red[32], top[8][3];
    __shared__ int hist[1024], sums[32];
    __shared__ int found, above_s, out_cnt;
    int g = (int)blockIdx.x, tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, nt = (int)blockDim.x;
    int per = n_head / n_kv;
    const int32_t* cm = cmap + (size_t)g * max_chunks;
    uint8_t* sm = sel_mask + (size_t)g * max_chunks;
    int32_t* sids = sel_ids + (size_t)g * max_sel;

    if (n_chunks <= 0) {
        if (tid == 0) sel_cnt[g] = 0;
        return;
    }
    int nf = (n_chunks > 1) ? (n_chunks - 1) : 0; // chunk 0 always kept as attention sink!
    for (int t = 0; t < rows; ++t) {
        for (int p = 0; p < per; ++p) {
            const float* sc_hp = score + ((size_t)(g * per + p) * rows + t) * max_chunks;
            float m = -INFINITY;
            for (int i = tid; i < nf; i += nt) m = fmaxf(m, sc_hp[1 + i]);
            float mv = block_max(m, red);
            if (tid == 0) top[t][p] = mv;
        }
    }
    __syncthreads();

    float mn = INFINITY, mx = -INFINITY;
    for (int i = tid; i < nf; i += nt) {
        float v = -INFINITY;
        for (int t = 0; t < rows; ++t) {
            for (int p = 0; p < per; ++p) {
                float sc_v = score[((size_t)(g * per + p) * rows + t) * max_chunks + (1 + i)];
                v = fmaxf(v, sc_v - top[t][p]);
            }
        }
        if (cm[1 + i] >= 0) v += stick;
        pk[i] = v;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    float lo = -block_max(-mn, red);
    float hi = block_max(mx, red);
    int b_cap = (max_sel > 1) ? (max_sel - 1) : 0;
    int B = (nf > 0 && b_cap > 0) ? min(nf, max(min(min_chunks, b_cap), min(b_cap, (int)lrintf(budget * (float)nf)))) : 0;
    float thr = -INFINITY;
    if (B < nf && hi > lo) {
        float a = lo, width = (hi - lo) / 1024.0f;
        bool top_bin = true;
        float b_end = INFINITY;
        int need = B;
        for (int level = 0; level < 2; ++level) {
            for (int k = tid; k < 1024; k += nt) hist[k] = 0;
            if (tid == 0) { found = 0; above_s = 0; }
            __syncthreads();
            for (int i = tid; i < nf; i += nt) {
                float v = pk[i];
                if (v < a || v >= b_end) continue;
                int bin = min(1023, max(0, (int)((v - a) / width)));
                atomicAdd(&hist[bin], 1);
            }
            __syncthreads();
            int v = hist[1023 - tid];
            for (int o = 1; o < 32; o <<= 1) {
                int t2 = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += t2;
            }
            if (lane == 31) sums[w] = v;
            __syncthreads();
            if (w == 0) {
                int s = sums[lane];
                for (int o = 1; o < 32; o <<= 1) {
                    int t2 = __shfl_up_sync(0xffffffffu, s, o);
                    if (lane >= o) s += t2;
                }
                sums[lane] = s;
            }
            __syncthreads();
            int S = v + (w ? sums[w - 1] : 0);
            int Sabove = S - hist[1023 - tid];
            if (S >= need && Sabove < need) { found = 1023 - tid; above_s = Sabove; }
            __syncthreads();
            int k = found;
            need -= above_s;
            a = a + (float)k * width;
            b_end = (top_bin && k == 1023) ? b_end : (a + width);
            top_bin = top_bin && (k == 1023);
            width /= 1024.0f;
            __syncthreads();
        }
        thr = a;
    }

    if (tid == 0) {
        sm[0] = 1;
        sids[0] = 0;
        out_cnt = 1;
    }
    for (int c = 1 + tid; c < n_chunks; c += nt) sm[c] = 0;
    __syncthreads();

    // First take strictly > thr, then ties == thr up to max_sel (guarantees exact cap <= max_sel <= P)
    for (int i = tid; i < nf; i += nt) {
        if (pk[i] > thr) {
            int pos_out = atomicAdd(&out_cnt, 1);
            if (pos_out < max_sel) {
                sm[1 + i] = 1;
                sids[pos_out] = 1 + i;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < nf; i += nt) {
        if (pk[i] == thr && sm[1 + i] == 0) {
            int pos_out = atomicAdd(&out_cnt, 1);
            if (pos_out < max_sel) {
                sm[1 + i] = 1;
                sids[pos_out] = 1 + i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) sel_cnt[g] = min(out_cnt, max_sel);
}

// Multi-row unselected far-chunk tail approximation using (score, rstar, vhat).
extern "C" __global__ void __launch_bounds__(128)
zha_tail_dec_multi_kernel(
    const float* __restrict__ score, const uint8_t* __restrict__ rstar, const uint8_t* __restrict__ sel_mask,
    const uint8_t* __restrict__ vhc, const uint16_t* __restrict__ vhs,
    int n_chunks, int max_chunks, int n_head, int n_kv, int R, int rows,
    float* __restrict__ tail_part) {
    int h = (int)blockIdx.x, t = (int)blockIdx.y;
    if (h >= n_head || t >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* sc_p = score + ((size_t)h * rows + t) * max_chunks;
    const uint8_t* rs_p = rstar + ((size_t)h * rows + t) * max_chunks;
    const uint8_t* sm = sel_mask + (size_t)g * max_chunks;

    float m_w = -INFINITY, l_w = 0.0f;
    float o_w[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int c = warp; c < n_chunks; c += 4) {
        if (sm[c] != 0) continue;
        float sc = sc_p[c];
        int r = (int)rs_p[c];
        size_t row_id = ((size_t)c * R + r) * n_kv + g;
        float dv = f16_to_f32(vhs[row_id * 4 + (lane >> 3)]);
        uint16_t vb2 = *(const uint16_t*)(vhc + row_id * 64 + lane * 2);
        float m_new = fmaxf(m_w, sc);
        float corr = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float pw = expf(sc - m_new);
        l_w = l_w * corr + pw;
        o_w[0] = o_w[0] * corr + pw * ((float)((vb2 & 15) - 8) * dv);
        o_w[1] = o_w[1] * corr + pw * ((float)(((vb2 >> 4) & 15) - 8) * dv);
        o_w[2] = o_w[2] * corr + pw * ((float)(((vb2 >> 8) & 15) - 8) * dv);
        o_w[3] = o_w[3] * corr + pw * ((float)((vb2 >> 12) - 8) * dv);
        m_w = m_new;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int k = 0; k < 4; ++k) wo[warp][lane * 4 + k] = o_w[k];
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = (wm[0] == -INFINITY) ? 0.f : expf(wm[0] - m_all);
        float c1 = (wm[1] == -INFINITY) ? 0.f : expf(wm[1] - m_all);
        float c2 = (wm[2] == -INFINITY) ? 0.f : expf(wm[2] - m_all);
        float c3 = (wm[3] == -INFINITY) ? 0.f : expf(wm[3] - m_all);
        float z_all = wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3;
        float* dst = tail_part + ((size_t)t * n_head + h) * 130;
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            dst[d] = wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3;
        }
        if (lane == 0) { dst[128] = m_all; dst[129] = z_all; }
    }
}

// Multi-row exact pool + recent Q8_0 ring attention merged with unselected tail_part + Inkling virtual sink 0.0.
extern "C" __global__ void __launch_bounds__(128)
zha_exact_dec_multi_kernel(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const float* __restrict__ rel_bias,
    const uint8_t* __restrict__ pkc, const uint16_t* __restrict__ pks,
    const uint8_t* __restrict__ pvc, const uint16_t* __restrict__ pvs,
    const void* __restrict__ recent_k, const void* __restrict__ recent_v, int ring_slots, int ring_kv_fmt,
    const int32_t* __restrict__ cmap, const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    const float* __restrict__ tail_part, float* __restrict__ out,
    int n_head, int n_kv, int hd, int n_rel, int extent, int C, int P, int n_chunks, int max_chunks, int max_sel,
    float q_scale, long long pos0, int rows) {
    int h = (int)blockIdx.x, t_row = (int)blockIdx.y;
    if (h >= n_head || t_row >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    long long pos = pos0 + t_row;

    float ql[4], rl = 0.0f;
    const float* qp = q + ((size_t)t_row * n_head + h) * hd;
    const float* rp = r + ((size_t)t_row * n_head + h) * n_rel;
    float sk = sink[(size_t)t_row * n_head + h];
    for (int k = 0; k < 4; ++k) ql[k] = qp[lane * 4 + k] * q_scale;
    if (lane < n_rel) rl = rp[lane];

    float m_w = 0.0f, l_w = (warp == 0) ? 1.0f : 0.0f; // virtual sink logit 0.0
    float o_w[4] = { 0.f, 0.f, 0.f, 0.f };

    int cnt = sel_cnt[g];
    for (int m = 0; m < cnt; ++m) {
        int cid = sel_ids[(size_t)g * max_sel + m];
        int slot = cmap[(size_t)g * max_chunks + cid];
        if (slot < 0) continue;
        for (int t = warp; t < C; t += 4) {
            long long kp = (long long)cid * C + t;
            if (kp > pos) continue;
            size_t base_c = ((((size_t)g * P + slot) * C + t) * (hd >> 1)) + lane * 2;
            size_t base_s = ((((size_t)g * P + slot) * C + t) * 4) + (lane >> 3);
            float dk = f16_to_f32(pks[base_s]), dv = f16_to_f32(pvs[base_s]);
            uint16_t kb2 = *(const uint16_t*)(pkc + base_c);
            uint16_t vb2 = *(const uint16_t*)(pvc + base_c);
            float kv[4], vv[4];
            kv[0] = (float)((kb2 & 15) - 8) * dk; kv[1] = (float)(((kb2 >> 4) & 15) - 8) * dk;
            kv[2] = (float)(((kb2 >> 8) & 15) - 8) * dk; kv[3] = (float)((kb2 >> 12) - 8) * dk;
            vv[0] = (float)((vb2 & 15) - 8) * dv; vv[1] = (float)(((vb2 >> 4) & 15) - 8) * dv;
            vv[2] = (float)(((vb2 >> 8) & 15) - 8) * dv; vv[3] = (float)((vb2 >> 12) - 8) * dv;
            long long dist = pos - kp;
            float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
            float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
            float m_new = fmaxf(m_w, sc), corr = expf(m_w - m_new), p_w = expf(sc - m_new);
            l_w = l_w * corr + p_w;
            for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + p_w * vv[k];
            m_w = m_new;
        }
    }

    long long tail_lo = (long long)n_chunks * C;
    int n_tail = (pos >= tail_lo) ? (int)(pos - tail_lo + 1) : 0;
    for (int t = warp; t < n_tail; t += 4) {
        long long kp = tail_lo + t;
        long long rcell = kp % ring_slots;
        float kv[4], vv[4];
        load_kv_elem(recent_k, ring_kv_fmt, rcell, n_kv, hd, g, lane, 0, kv);
        load_kv_elem(recent_v, ring_kv_fmt, rcell, n_kv, hd, g, lane, 1, vv);
        long long dist = pos - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
        float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
        float m_new = fmaxf(m_w, sc), corr = expf(m_w - m_new), p_w = expf(sc - m_new);
        l_w = l_w * corr + p_w;
        for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + p_w * vv[k];
        m_w = m_new;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int k = 0; k < 4; ++k) wo[warp][lane * 4 + k] = o_w[k];
    __syncthreads();
    if (warp == 0) {
        float m_ex = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = expf(wm[0] - m_ex), c1 = expf(wm[1] - m_ex), c2 = expf(wm[2] - m_ex), c3 = expf(wm[3] - m_ex);
        float l_ex = wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3;
        const float* tp = tail_part ? (tail_part + ((size_t)t_row * n_head + h) * 130) : nullptr;
        float z_tl = tp ? tp[129] : 0.0f;
        float m_tl = (z_tl > 0.0f) ? (tp[128] - sk) : -INFINITY;
        float m_fin = (z_tl > 0.0f) ? fmaxf(m_ex, m_tl) : m_ex;
        float cex = expf(m_ex - m_fin);
        float ctl = (z_tl > 0.0f) ? expf(m_tl - m_fin) : 0.0f;
        float inv_l = 1.0f / (l_ex * cex + z_tl * ctl);
        float* op = out + ((size_t)t_row * n_head + h) * hd;
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            float o_ex = wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3;
            float o_tl = (z_tl > 0.0f) ? tp[d] : 0.0f;
            op[d] = (o_ex * cex + o_tl * ctl) * inv_l;
        }
    }
}

Anchor (in CudaKernels struct & compile — register the 4 multi-row ZHA kernels and set 64 KB dynamic shared mem for zha_pick_select_dec_multi):

code
Rust
download
content_copy
expand_less
pub zha_pool_fill: CuFunction,
        pub zha_attend_exact_dec: CuFunction,
        pub zha_cache_evict_from: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub zha_pool_fill: CuFunction,
        pub zha_attend_exact_dec: CuFunction,
        pub zha_cache_evict_from: CuFunction,
        pub zha_score_dec_multi: CuFunction,
        pub zha_pick_select_dec_multi: CuFunction,
        pub zha_tail_dec_multi: CuFunction,
        pub zha_exact_dec_multi: CuFunction,

Anchor (in CudaKernels::compile):

code
Rust
download
content_copy
expand_less
zha_pool_fill: get_fn("zha_pool_fill_kernel")?,
                zha_attend_exact_dec: get_fn("zha_attend_exact_dec_kernel")?,
                zha_cache_evict_from: get_fn("zha_cache_evict_from_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
zha_pool_fill: get_fn("zha_pool_fill_kernel")?,
                zha_attend_exact_dec: get_fn("zha_attend_exact_dec_kernel")?,
                zha_cache_evict_from: get_fn("zha_cache_evict_from_kernel")?,
                zha_score_dec_multi: get_fn("zha_score_dec_multi_kernel")?,
                zha_pick_select_dec_multi: {
                    let f = get_fn("zha_pick_select_dec_multi_kernel")?;
                    unsafe {
                        let _ = (cu.api.cu_func_set_attribute)(
                            f,
                            crate::cu::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            65536,
                        );
                    }
                    f
                },
                zha_tail_dec_multi: get_fn("zha_tail_dec_multi_kernel")?,
                zha_exact_dec_multi: get_fn("zha_exact_dec_multi_kernel")?,

Anchor (in EngineScratch struct — add shared ZHA multi-row scratch buffers):

code
Rust
download
content_copy
expand_less
pub d_taps_tmp: Option<[GpuAlloc; 3]>,
        pub d_taps_all: Option<GpuAlloc>,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub d_taps_tmp: Option<[GpuAlloc; 3]>,
        pub d_taps_all: Option<GpuAlloc>,
        pub d_zha_score: Option<GpuAlloc>,
        pub d_zha_rstar: Option<GpuAlloc>,
        pub d_zha_sel_mask: Option<GpuAlloc>,
        pub d_zha_tail_part: Option<GpuAlloc>,
    }

Anchor (in InklingEngine::new — lift ZHA max_chunks cap 2048 → 8192 for 500K, size recent_ring for 64-row prefill, and allocate shared ZHA scratch):

code
Rust
download
content_copy
expand_less
let max_chunks = ((opts.max_context + csz - 1) / csz).clamp(1, 2048);
                    let pool_chunks = opts.zha_pool.max(opts.zha_max_sel).min(max_chunks.max(opts.zha_max_sel));
                    let max_sel = opts.zha_max_sel.min(pool_chunks);
                    let recent_ring = 256 + csz + 16;

Replacement:

code
Rust
download
content_copy
expand_less
let max_chunks = ((opts.max_context + csz - 1) / csz).clamp(1, 8192);
                    let pool_chunks = opts.zha_pool.min(max_chunks.max(16)).max(16).min(384);
                    let max_sel = opts.zha_max_sel.min(pool_chunks).max(1);
                    let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 64) + 16;

Anchor (in InklingEngine::new — scratch construction):

code
Rust
download
content_copy
expand_less
d_taps_all: if opts.draft_model.is_some() {
                    Some(GpuAlloc::zero(&cu, max_rows * 4 * n_embd * 4)?)
                } else {
                    None
                },
            };

Replacement:

code
Rust
download
content_copy
expand_less
d_taps_all: if opts.draft_model.is_some() {
                    Some(GpuAlloc::zero(&cu, max_rows * 4 * n_embd * 4)?)
                } else {
                    None
                },
                d_zha_score: if zha_enabled {
                    let mc = ((opts.max_context + 63) / 64).clamp(1, 8192);
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * mc * 4)?)
                } else { None },
                d_zha_rstar: if zha_enabled {
                    let mc = ((opts.max_context + 63) / 64).clamp(1, 8192);
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * mc)?)
                } else { None },
                d_zha_sel_mask: if zha_enabled {
                    let mc = ((opts.max_context + 63) / 64).clamp(1, 8192);
                    Some(GpuAlloc::zero(&cu, spec.n_kv * mc)?)
                } else { None },
                d_zha_tail_part: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * (spec.head_dim + 2) * 4)?)
                } else { None },
            };

Anchor (in eval_rows — replace the old 1-row-at-a-time ZHA loop with the 500K multi-row patch6 ZHA pipeline, tiled in 8-row batches for prefill):

code
Rust
download
content_copy
expand_less
// Attend row-by-row over ZHA + recent Q8_0 ring
                    for t in 0..rows {
                        let pt = pos0 + t;
                        let n_ch_t = pt / z.csz;
                        let q_t = self.scratch.d_q.ptr + (t * n_head * dim * 4) as u64;
                        let r_t = self.scratch.d_rel.ptr + (t * n_head * n_rel * 4) as u64;
                        let sk_t = self.scratch.d_sink.ptr + (t * n_head * 4) as u64;
                        let o_t = self.scratch.d_attn_o.ptr + (t * n_head * dim * 4) as u64;
                        if n_ch_t == 0 {
                            let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                                (q_t, r_t, sk_t, lw.attn_rel_bias.gpu.ptr, z.d_recent_k.ptr, z.d_recent_v.ptr, o_t);
                            let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut ri, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, 0i32, z.recent_ring as i32, KvFmt::Q8_0 as i32, qscale, pt as i64, 1i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.ink_flash_exact,
                                (n_head as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                                    cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po),
                                    cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                                    cptr(&mut win_i), cptr(&mut ri), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i),
                                ],
                            )?;
                        } else {
                            let (mut pq, mut pkhc, mut pkhs, mut pbh, mut pcm, mut psi, mut psc) =
                                (q_t, z.d_khc.ptr, z.d_khs.ptr, z.d_bhat.ptr, z.d_cmap.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr);
                            let (mut nh_i, mut nkv_i, mut hd_i, mut r_i, mut nc_i, mut mc_i, mut p_i, mut ms_i, mut qs_f) =
                                (n_head as i32, n_kv as i32, dim as i32, z.rcnt as i32, n_ch_t as i32, z.max_chunks as i32, z.pool_chunks as i32, z.max_sel as i32, qscale);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_score_select_dec,
                                (n_kv as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq), cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pbh), cptr(&mut pcm), cptr(&mut psi), cptr(&mut psc),
                                    cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut r_i), cptr(&mut nc_i), cptr(&mut mc_i), cptr(&mut p_i), cptr(&mut ms_i), cptr(&mut qs_f),
                                ],
                            )?;
                            let (mut plkc, mut plks, mut plvc, mut plvs, mut pcm2, mut pow, mut phn, mut psi2, mut psc2, mut ppkc, mut ppks, mut ppvc, mut ppvs) =
                                (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_cmap.ptr, z.d_owner.ptr, z.d_hand.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr, z.d_pkc.ptr, z.d_pks.ptr, z.d_pvc.ptr, z.d_pvs.ptr);
                            let (mut nkv_2, mut hd_2, mut c_2, mut p_2, mut mc_2, mut ms_2) =
                                (n_kv as i32, dim as i32, z.csz as i32, z.pool_chunks as i32, z.max_chunks as i32, z.max_sel as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_pool_fill,
                                (n_kv as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                                    cptr(&mut pcm2), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi2), cptr(&mut psc2),
                                    cptr(&mut ppkc), cptr(&mut ppks), cptr(&mut ppvc), cptr(&mut ppvs),
                                    cptr(&mut nkv_2), cptr(&mut hd_2), cptr(&mut c_2), cptr(&mut p_2), cptr(&mut mc_2), cptr(&mut ms_2),
                                ],
                            )?;
                            let (mut pq3, mut pr3, mut psk3, mut prb3, mut ppkc3, mut ppks3, mut ppvc3, mut ppvs3) =
                                (q_t, r_t, sk_t, lw.attn_rel_bias.gpu.ptr, z.d_pkc.ptr, z.d_pks.ptr, z.d_pvc.ptr, z.d_pvs.ptr);
                            let (mut prk3, mut prv3, mut ring_3, mut fmt_3, mut pcm3, mut psi3, mut psc3, mut po3) =
                                (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring as i32, KvFmt::Q8_0 as i32, z.d_cmap.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr, o_t);
                            let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut c_3, mut p_3, mut nc_3, mut mc_3, mut ms_3, mut qs_3, mut pos_3) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, z.csz as i32, z.pool_chunks as i32, n_ch_t as i32, z.max_chunks as i32, z.max_sel as i32, qscale, pt as i64);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_attend_exact_dec,
                                (n_head as u32, 1, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3),
                                    cptr(&mut ppkc3), cptr(&mut ppks3), cptr(&mut ppvc3), cptr(&mut ppvs3),
                                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut fmt_3),
                                    cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut po3),
                                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3),
                                    cptr(&mut c_3), cptr(&mut p_3), cptr(&mut nc_3), cptr(&mut mc_3), cptr(&mut ms_3), cptr(&mut qs_3), cptr(&mut pos_3),
                                ],
                            )?;
                        }
                    }

Replacement:

code
Rust
download
content_copy
expand_less
// Multi-row 500K cached ZHA pipeline (1..8 rows in one pass; tiled by 8 during 64-row prefill)
                    let p_zsc = self.scratch.d_zha_score.as_ref().unwrap().ptr;
                    let p_zrs = self.scratch.d_zha_rstar.as_ref().unwrap().ptr;
                    let p_zsm = self.scratch.d_zha_sel_mask.as_ref().unwrap().ptr;
                    let p_ztp = self.scratch.d_zha_tail_part.as_ref().unwrap().ptr;
                    let mut t0 = 0usize;
                    while t0 < rows {
                        let chunk_r = (rows - t0).min(8);
                        let p_start = pos0 + t0;
                        let n_ch_far = p_start / z.csz;
                        let q_b = self.scratch.d_q.ptr + (t0 * n_head * dim * 4) as u64;
                        let r_b = self.scratch.d_rel.ptr + (t0 * n_head * n_rel * 4) as u64;
                        let sk_b = self.scratch.d_sink.ptr + (t0 * n_head * 4) as u64;
                        let o_b = self.scratch.d_attn_o.ptr + (t0 * n_head * dim * 4) as u64;
                        if n_ch_far == 0 {
                            let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, z.d_recent_k.ptr, z.d_recent_v.ptr, o_b);
                            let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut ri, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, 0i32, z.recent_ring as i32, KvFmt::Q8_0 as i32, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.ink_flash_exact,
                                (n_head as u32, chunk_r as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                                    cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po),
                                    cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                                    cptr(&mut win_i), cptr(&mut ri), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i),
                                ],
                            )?;
                        } else {
                            // 1) Multi-row summary scoring (reads khc/khs ONCE across chunk_r rows & GQA heads)
                            let (mut pq, mut pkhc, mut pkhs, mut pbh) = (q_b, z.d_khc.ptr, z.d_khs.ptr, z.d_bhat.ptr);
                            let (mut nc_i, mut mc_i, mut nh_i, mut nkv_i, mut r_i, mut nr_i, mut qs_f, mut psc_o, mut prs_o) =
                                (n_ch_far as i32, z.max_chunks as i32, n_head as i32, n_kv as i32, z.rcnt as i32, chunk_r as i32, qscale, p_zsc, p_zrs);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_score_dec_multi,
                                (((n_ch_far + 31) / 32) as u32, n_kv as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq), cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pbh),
                                    cptr(&mut nc_i), cptr(&mut mc_i), cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut r_i),
                                    cptr(&mut nr_i), cptr(&mut qs_f), cptr(&mut psc_o), cptr(&mut prs_o),
                                ],
                            )?;
                            // 2) Parallel 2-level histogram top-B selection with +1.0 cache stickiness
                            let (mut psc_i, mut pcm_i, mut nc_2, mut mc_2, mut nh_2, mut nkv_2, mut nr_2) =
                                (p_zsc, z.d_cmap.ptr, n_ch_far as i32, z.max_chunks as i32, n_head as i32, n_kv as i32, chunk_r as i32);
                            let (mut bdg_f, mut minc_i, mut ms_2, mut stk_f, mut psm_o, mut psi_o, mut pscnt_o) =
                                (0.04f32, 16i32, z.max_sel as i32, 1.0f32, p_zsm, z.d_sel_ids.ptr, z.d_sel_cnt.ptr);
                            let smem_bytes = (z.max_chunks * 4) as u32;
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_pick_select_dec_multi,
                                (n_kv as u32, 1, 1),
                                (1024, 1, 1),
                                smem_bytes,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut psc_i), cptr(&mut pcm_i), cptr(&mut nc_2), cptr(&mut mc_2), cptr(&mut nh_2),
                                    cptr(&mut nkv_2), cptr(&mut nr_2), cptr(&mut bdg_f), cptr(&mut minc_i), cptr(&mut ms_2),
                                    cptr(&mut stk_f), cptr(&mut psm_o), cptr(&mut psi_o), cptr(&mut pscnt_o),
                                ],
                            )?;
                            // 3) Pool fill for cache misses only (zero PCIe traffic on cache hits!)
                            let (mut plkc, mut plks, mut plvc, mut plvs, mut pcm2, mut pow, mut phn, mut psi2, mut psc2, mut ppkc, mut ppks, mut ppvc, mut ppvs) =
                                (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_cmap.ptr, z.d_owner.ptr, z.d_hand.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr, z.d_pkc.ptr, z.d_pks.ptr, z.d_pvc.ptr, z.d_pvs.ptr);
                            let (mut nkv_f, mut hd_f, mut c_f, mut p_f, mut mc_f, mut ms_f) =
                                (n_kv as i32, dim as i32, z.csz as i32, z.pool_chunks as i32, z.max_chunks as i32, z.max_sel as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_pool_fill,
                                (n_kv as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs),
                                    cptr(&mut pcm2), cptr(&mut pow), cptr(&mut phn), cptr(&mut psi2), cptr(&mut psc2),
                                    cptr(&mut ppkc), cptr(&mut ppks), cptr(&mut ppvc), cptr(&mut ppvs),
                                    cptr(&mut nkv_f), cptr(&mut hd_f), cptr(&mut c_f), cptr(&mut p_f), cptr(&mut mc_f), cptr(&mut ms_f),
                                ],
                            )?;
                            // 4) Unselected far-chunk tail summary approximation
                            let (mut psc_t, mut prs_t, mut psm_t, mut pvhc_t, mut pvhs_t) =
                                (p_zsc, p_zrs, p_zsm, z.d_vhc.ptr, z.d_vhs.ptr);
                            let (mut nc_t, mut mc_t, mut nh_t, mut nkv_t, mut r_t, mut nr_t, mut ptp_t) =
                                (n_ch_far as i32, z.max_chunks as i32, n_head as i32, n_kv as i32, z.rcnt as i32, chunk_r as i32, p_ztp);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_tail_dec_multi,
                                (n_head as u32, chunk_r as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut psc_t), cptr(&mut prs_t), cptr(&mut psm_t), cptr(&mut pvhc_t), cptr(&mut pvhs_t),
                                    cptr(&mut nc_t), cptr(&mut mc_t), cptr(&mut nh_t), cptr(&mut nkv_t), cptr(&mut r_t), cptr(&mut nr_t), cptr(&mut ptp_t),
                                ],
                            )?;
                            // 5) Multi-row exact pool + recent ring attention merged with tail + virtual sink
                            let (mut pq3, mut pr3, mut psk3, mut prb3, mut ppkc3, mut ppks3, mut ppvc3, mut ppvs3) =
                                (q_b, r_b, sk_b, lw.attn_rel_bias.gpu.ptr, z.d_pkc.ptr, z.d_pks.ptr, z.d_pvc.ptr, z.d_pvs.ptr);
                            let (mut prk3, mut prv3, mut ring_3, mut fmt_3, mut pcm3, mut psi3, mut psc3, mut ptp3, mut po3) =
                                (z.d_recent_k.ptr, z.d_recent_v.ptr, z.recent_ring as i32, KvFmt::Q8_0 as i32, z.d_cmap.ptr, z.d_sel_ids.ptr, z.d_sel_cnt.ptr, p_ztp, o_b);
                            let (mut nh_3, mut nkv_3, mut hd_3, mut nr_3, mut ext_3, mut c_3, mut p_3, mut nc_3, mut mc_3, mut ms_3, mut qs_3, mut pos_3, mut rows_3) =
                                (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, z.csz as i32, z.pool_chunks as i32, n_ch_far as i32, z.max_chunks as i32, z.max_sel as i32, qscale, p_start as i64, chunk_r as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_exact_dec_multi,
                                (n_head as u32, chunk_r as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut pq3), cptr(&mut pr3), cptr(&mut psk3), cptr(&mut prb3),
                                    cptr(&mut ppkc3), cptr(&mut ppks3), cptr(&mut ppvc3), cptr(&mut ppvs3),
                                    cptr(&mut prk3), cptr(&mut prv3), cptr(&mut ring_3), cptr(&mut fmt_3),
                                    cptr(&mut pcm3), cptr(&mut psi3), cptr(&mut psc3), cptr(&mut ptp3), cptr(&mut po3),
                                    cptr(&mut nh_3), cptr(&mut nkv_3), cptr(&mut hd_3), cptr(&mut nr_3), cptr(&mut ext_3),
                                    cptr(&mut c_3), cptr(&mut p_3), cptr(&mut nc_3), cptr(&mut mc_3), cptr(&mut ms_3),
                                    cptr(&mut qs_3), cptr(&mut pos_3), cptr(&mut rows_3),
                                ],
                            )?;
                        }
                        t0 += chunk_r;
                    }

CONTINUE (Next message: Batch 4C — 64-row cuBLAS FP16 dense GEMM + batched 64-row GPU/CPU MoE prefill so 128K/500K prompts run ~10× faster, plus the exact 2K / 32K / 128K / 500K benchmark ladder.)