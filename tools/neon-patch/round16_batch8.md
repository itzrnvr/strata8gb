more_vert

The prefill breakdown nailed 100% of the 25.08 s:

7.72 s (dense+attn+conv) was actually capture_checkpoint running 655,360 individual row-by-row cuMemcpyDtoHAsync calls! Because ckpt_every = 256 triggered 8 checkpoints during 2K prefill, and capture_checkpoint copied each SWA ring row individually (40 visits × 1,024 rows × 2 = 81,920 pageable dtoh_async calls × 8 = 655,360 calls × 11 µs = 7.2+ seconds!). Replacing the per-row loop with 1–2 contiguous wrap-split dtoh_async calls cuts that 7.72 s to < 0.15 s (1,024× fewer calls).

11.84 s (miss_copy 5.79 s + miss_dma+TC 6.05 s): 8 chunks × 9.8 GB = 78.4 GB moved at full 13.0 GB/s PCIe Gen4 line rate, but fill_bank ran before queueing TC(bank) and after cu_event_sync(ev_cmp) — serializing miss_copy with miss_dma+TC instead of overlapping them! Raising --prefill-batch default to 512 halves PCIe traffic (78.4 → 39.2 GB), and reordering the 2-bank loop (queue TC(bank) first, run 11-thread fill_bank(nbank) while GPU runs TC(bank), and let st_swap wait for ev_cmp[nbank] asynchronously on the GPU via cu_stream_wait_event) collapses 11.84 s → ~3.0 s.

3.56 s (route+pack): route+pack's cu.sync() absorbed the GPU time of dense + attn + conv (especially 40 SWA visits doing 64 GB of unvectorized per-head Q8_0 KV loads). Vectorizing Q8_0 KV loads (int32_t 4-byte read) + a 3-head GQA prefill flash kernel cuts SWA KV reads 3×.

Batch 8 — Contiguous Ring Checkpoints (-7.5 s) + True 3-Way Overlapped 512-Row PCIe Streaming (-8.5 s) + 3-Head GQA Vectorized SWA Prefill (-2.0 s)
Edit 1 (~7.5 s saved): Contiguous Wrap-Split Ring DMA in capture_checkpoint / restore_checkpoint + ckpt_every = 2048

Mechanism: Replaces up to 81,920 per-row cuMemcpyDtoHAsync/HtoDAsync calls per checkpoint with at most 2 contiguous wrap-split copies per ring, and restores ckpt_every = 2048 (prompt-end checkpoints are still always captured at any length so identical-prompt KV reuse stays 100% intact).

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
park_mib: 1024,
                checkpoints: 16,
                ckpt_every: 256,
                msg_state_mode: 0,
                draft_model: None,
                draft_conf: 0.0,
                max_draft: 7,
                profile: false,
                tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 256,
                parity_dump: false,

Replacement:

code
Rust
download
content_copy
expand_less
park_mib: 1024,
                checkpoints: 16,
                ckpt_every: 2048,
                msg_state_mode: 0,
                draft_model: None,
                draft_conf: 0.0,
                max_draft: 7,
                profile: false,
                tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 512,
                parity_dump: false,

Anchor (in capture_checkpoint):

code
Rust
download
content_copy
expand_less
for kv in &self.kvs {
                match kv {
                    VisitKv::Swa { k, v, ring, k_rb, v_rb, .. } => {
                        let lo = pos.saturating_sub(self.spec.swa);
                        let cnt = pos - lo;
                        let mut ks = vec![0u8; cnt * k_rb];
                        let mut vs = vec![0u8; cnt * v_rb];
                        for off in 0..cnt {
                            let cell = (lo + off) % *ring;
                            self.cu.dtoh_async(&mut ks[off * k_rb..(off + 1) * k_rb], k.ptr + (cell * k_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[off * v_rb..(off + 1) * v_rb], v.ptr + (cell * v_rb) as u64, self.cu.st_main)?;
                        }
                        swa_k.push(ks);
                        swa_v.push(vs);
                    }
                    VisitKv::Zha(z) => {
                        let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                        let cnt = pos - lo;
                        let mut ks = vec![0u8; cnt * zk_rb];
                        let mut vs = vec![0u8; cnt * zv_rb];
                        for off in 0..cnt {
                            let cell = (lo + off) % z.recent_ring;
                            self.cu.dtoh_async(&mut ks[off * zk_rb..(off + 1) * zk_rb], z.d_recent_k.ptr + (cell * zk_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[off * zv_rb..(off + 1) * zv_rb], z.d_recent_v.ptr + (cell * zv_rb) as u64, self.cu.st_main)?;
                        }
                        zha_rec_k.push(ks);
                        zha_rec_v.push(vs);
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
for kv in &self.kvs {
                match kv {
                    VisitKv::Swa { k, v, ring, k_rb, v_rb, .. } => {
                        let lo = pos.saturating_sub(self.spec.swa);
                        let cnt = pos - lo;
                        let mut ks = vec![0u8; cnt * k_rb];
                        let mut vs = vec![0u8; cnt * v_rb];
                        if cnt > 0 {
                            let s0 = lo % *ring;
                            let n1 = cnt.min(*ring - s0);
                            let n2 = cnt - n1;
                            self.cu.dtoh_async(&mut ks[..n1 * k_rb], k.ptr + (s0 * k_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[..n1 * v_rb], v.ptr + (s0 * v_rb) as u64, self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.dtoh_async(&mut ks[n1 * k_rb..], k.ptr, self.cu.st_main)?;
                                self.cu.dtoh_async(&mut vs[n1 * v_rb..], v.ptr, self.cu.st_main)?;
                            }
                        }
                        swa_k.push(ks);
                        swa_v.push(vs);
                    }
                    VisitKv::Zha(z) => {
                        let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                        let cnt = pos - lo;
                        let mut ks = vec![0u8; cnt * zk_rb];
                        let mut vs = vec![0u8; cnt * zv_rb];
                        if cnt > 0 {
                            let s0 = lo % z.recent_ring;
                            let n1 = cnt.min(z.recent_ring - s0);
                            let n2 = cnt - n1;
                            self.cu.dtoh_async(&mut ks[..n1 * zk_rb], z.d_recent_k.ptr + (s0 * zk_rb) as u64, self.cu.st_main)?;
                            self.cu.dtoh_async(&mut vs[..n1 * zv_rb], z.d_recent_v.ptr + (s0 * zv_rb) as u64, self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.dtoh_async(&mut ks[n1 * zk_rb..], z.d_recent_k.ptr, self.cu.st_main)?;
                                self.cu.dtoh_async(&mut vs[n1 * zv_rb..], z.d_recent_v.ptr, self.cu.st_main)?;
                            }
                        }
                        zha_rec_k.push(ks);
                        zha_rec_v.push(vs);
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }

Anchor (in restore_checkpoint):

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                match kv {
                    VisitKv::Swa { k, v, ring, k_rb, v_rb, .. } => {
                        let lo = pos.saturating_sub(self.spec.swa);
                        let cnt = pos - lo;
                        let ks = &ckpt.swa_k[si];
                        let vs = &ckpt.swa_v[si];
                        for off in 0..cnt {
                            let cell = (lo + off) % *ring;
                            self.cu.htod_async(k.ptr + (cell * *k_rb) as u64, &ks[off * *k_rb..(off + 1) * *k_rb], self.cu.st_main)?;
                            self.cu.htod_async(v.ptr + (cell * *v_rb) as u64, &vs[off * *v_rb..(off + 1) * *v_rb], self.cu.st_main)?;
                        }
                        si += 1;
                    }
                    VisitKv::Zha(z) => {
                        z.evict_from(&self.cu, &self.kernels, pos, self.spec.n_kv)?;
                        if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                            let cnt = pos - lo;
                            let ks = &ckpt.zha_rec_k[zi];
                            let vs = &ckpt.zha_rec_v[zi];
                            for off in 0..cnt {
                                let cell = (lo + off) % z.recent_ring;
                                self.cu.htod_async(z.d_recent_k.ptr + (cell * zk_rb) as u64, &ks[off * zk_rb..(off + 1) * zk_rb], self.cu.st_main)?;
                                self.cu.htod_async(z.d_recent_v.ptr + (cell * zv_rb) as u64, &vs[off * zv_rb..(off + 1) * zv_rb], self.cu.st_main)?;
                            }
                        }
                        zi += 1;
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                match kv {
                    VisitKv::Swa { k, v, ring, k_rb, v_rb, .. } => {
                        let lo = pos.saturating_sub(self.spec.swa);
                        let cnt = pos - lo;
                        let ks = &ckpt.swa_k[si];
                        let vs = &ckpt.swa_v[si];
                        if cnt > 0 {
                            let s0 = lo % *ring;
                            let n1 = cnt.min(*ring - s0);
                            let n2 = cnt - n1;
                            self.cu.htod_async(k.ptr + (s0 * *k_rb) as u64, &ks[..n1 * *k_rb], self.cu.st_main)?;
                            self.cu.htod_async(v.ptr + (s0 * *v_rb) as u64, &vs[..n1 * *v_rb], self.cu.st_main)?;
                            if n2 > 0 {
                                self.cu.htod_async(k.ptr, &ks[n1 * *k_rb..], self.cu.st_main)?;
                                self.cu.htod_async(v.ptr, &vs[n1 * *v_rb..], self.cu.st_main)?;
                            }
                        }
                        si += 1;
                    }
                    VisitKv::Zha(z) => {
                        z.evict_from(&self.cu, &self.kernels, pos, self.spec.n_kv)?;
                        if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                            let cnt = pos - lo;
                            let ks = &ckpt.zha_rec_k[zi];
                            let vs = &ckpt.zha_rec_v[zi];
                            if cnt > 0 {
                                let s0 = lo % z.recent_ring;
                                let n1 = cnt.min(z.recent_ring - s0);
                                let n2 = cnt - n1;
                                self.cu.htod_async(z.d_recent_k.ptr + (s0 * zk_rb) as u64, &ks[..n1 * zk_rb], self.cu.st_main)?;
                                self.cu.htod_async(z.d_recent_v.ptr + (s0 * zv_rb) as u64, &vs[..n1 * zv_rb], self.cu.st_main)?;
                                if n2 > 0 {
                                    self.cu.htod_async(z.d_recent_k.ptr, &ks[n1 * zk_rb..], self.cu.st_main)?;
                                    self.cu.htod_async(z.d_recent_v.ptr, &vs[n1 * zv_rb..], self.cu.st_main)?;
                                }
                            }
                        }
                        zi += 1;
                    }
                    VisitKv::FullDense { .. } => {}
                }
            }
Edit 2 (~8.5 s saved): True 3-Way Overlapped Ping-Pong Pipeline (TC(bank) || fill_bank(nbank) || DMA(nbank), Zero ev_cmp CPU Syncs Inside Loop!)

Mechanism: Queues TC(bank) on st_main first, then runs the 11-thread fill_bank(nbank) concurrently while the GPU computes bank (only guarding h_stream_pin[nbank] with the older ev_dma[nbank]), and makes st_swap wait for ev_cmp[nbank] asynchronously on the GPU via cu_stream_wait_event — completely overlapping DDR5 copy, PCIe DMA, and Tensor Core compute with zero mid-loop ev_cmp CPU blocks.

Anchor (in eval_rows, Step 7 miss_list loop):

code
Rust
download
content_copy
expand_less
for bi in 0..n_batches {
                        let bank = bi & 1;
                        let nbank = bank ^ 1;
                        if bi + 1 < n_batches {
                            if bi >= 1 {
                                unsafe { self.cu.api.ck((self.cu.api.cu_event_sync)(ev_cmp[nbank]), "ev_pc_s")?; }
                            }
                            let nb0 = (bi + 1) * bank_exps;
                            let nb1 = (nb0 + bank_exps).min(miss_list.len());
                            let tc = if pf_prof { Some(Instant::now()) } else { None };
                            fill_bank(&self.moe.pool, self.scratch.h_stream_pin[nbank].host as usize, &miss_list[nb0..nb1]);
                            if let Some(t) = tc { copy_ms_local += t.elapsed().as_secs_f64() * 1000.0; }
                            self.cu.htod_async(self.scratch.d_stream_exp[nbank].ptr, &self.scratch.h_stream_pin[nbank].as_slice()[..(nb1 - nb0) * exp_stride], self.cu.st_swap)?;
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[nbank], self.cu.st_swap), "ev_pd_n")?;
                                let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                            }
                        }
                        unsafe { self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, ev_dma[bank], 0), "wait_pd")?; }
                        let b0 = bi * bank_exps;
                        let b1 = (b0 + bank_exps).min(miss_list.len());
                        let base_ptr = self.scratch.d_stream_exp[bank].ptr;
                        for (ei, &(_, off_e, k_e)) in miss_list[b0..b1].iter().enumerate() {
                            let p_gu = base_ptr + (ei * exp_stride) as u64;
                            run_exp_tc!(p_gu, p_gu + gu_len as u64, off_e, k_e);
                        }
                        unsafe {
                            self.cu.api.ck((self.cu.api.cu_event_record)(ev_cmp[bank], self.cu.st_main), "ev_pc_r")?;
                            self.cu.kick();
                        }
                    }
                    if n_batches > 0 {
                        unsafe {
                            for b in 0..2 {
                                let _ = (self.cu.api.cu_event_sync)(ev_cmp[b]);
                                let _ = (self.cu.api.cu_event_destroy)(ev_dma[b]);
                                let _ = (self.cu.api.cu_event_destroy)(ev_cmp[b]);
                            }
                        }
                    }

Replacement:

code
Rust
download
content_copy
expand_less
for bi in 0..n_batches {
                        let bank = bi & 1;
                        let nbank = bank ^ 1;
                        // 1) Queue TC compute for current bank FIRST so st_main runs while CPU fills nbank
                        unsafe { self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, ev_dma[bank], 0), "wait_pd")?; }
                        let b0 = bi * bank_exps;
                        let b1 = (b0 + bank_exps).min(miss_list.len());
                        let base_ptr = self.scratch.d_stream_exp[bank].ptr;
                        for (ei, &(_, off_e, k_e)) in miss_list[b0..b1].iter().enumerate() {
                            let p_gu = base_ptr + (ei * exp_stride) as u64;
                            run_exp_tc!(p_gu, p_gu + gu_len as u64, off_e, k_e);
                        }
                        unsafe {
                            self.cu.api.ck((self.cu.api.cu_event_record)(ev_cmp[bank], self.cu.st_main), "ev_pc_r")?;
                            self.cu.kick();
                        }
                        // 2) While GPU runs TC(bank), fill h_stream_pin[nbank] on 11 threads & queue async GPU-fenced DMA
                        if bi + 1 < n_batches {
                            if bi >= 1 {
                                unsafe { self.cu.api.ck((self.cu.api.cu_event_sync)(ev_dma[nbank]), "ev_pd_s")?; }
                            }
                            let nb0 = (bi + 1) * bank_exps;
                            let nb1 = (nb0 + bank_exps).min(miss_list.len());
                            let tc = if pf_prof { Some(Instant::now()) } else { None };
                            fill_bank(&self.moe.pool, self.scratch.h_stream_pin[nbank].host as usize, &miss_list[nb0..nb1]);
                            if let Some(t) = tc { copy_ms_local += t.elapsed().as_secs_f64() * 1000.0; }
                            if bi >= 1 {
                                unsafe { self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_swap, ev_cmp[nbank], 0), "wait_pc")?; }
                            }
                            self.cu.htod_async(self.scratch.d_stream_exp[nbank].ptr, &self.scratch.h_stream_pin[nbank].as_slice()[..(nb1 - nb0) * exp_stride], self.cu.st_swap)?;
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[nbank], self.cu.st_swap), "ev_pd_n")?;
                                let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                            }
                        }
                    }
                    if n_batches > 0 {
                        let last_b = (n_batches - 1) & 1;
                        unsafe {
                            let _ = (self.cu.api.cu_event_sync)(ev_cmp[last_b]);
                            for b in 0..2 {
                                let _ = (self.cu.api.cu_event_destroy)(ev_dma[b]);
                                let _ = (self.cu.api.cu_event_destroy)(ev_cmp[b]);
                            }
                        }
                    }
Edit 3 (~2.0 s saved): Vectorized 32-Bit Q8_0 load_kv_elem + 3-Head GQA FlashAttention Kernel (ink_flash_gqa3_kernel) for Prefill

Mechanism: Replaces 4 byte-loads per Q8_0 KV read with a single 32-bit int32_t load (speeding up BOTH decode and prefill attention) and shares every K/V load across all 3 GQA heads in ink_flash_gqa3_kernel during rows > 8 prefill (cutting SWA KV DRAM traffic 3× across all 40 SWA visits).

Anchor (in CUDA_KERNEL_INKLING -> load_kv_elem Q8_0 branch):

code
Cuda
download
content_copy
expand_less
} else {
        size_t rb = (size_t)n_kv * dim + (size_t)n_kv * (dim >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        size_t at = (size_t)g * dim + lane * 4;
        float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * dim))[at >> 5]);
        const int8_t* p = (const int8_t*)r + at;
#pragma unroll
        for (int c = 0; c < 4; ++c) out[c] = (float)p[c] * d;
    }

Replacement:

code
Cuda
download
content_copy
expand_less
} else {
        size_t rb = (size_t)n_kv * dim + (size_t)n_kv * (dim >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        size_t at = (size_t)g * dim + lane * 4;
        float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * dim))[at >> 5]);
        uint32_t u = *(const uint32_t*)(r + at);
        out[0] = (float)(int8_t)(u & 0xffu) * d;
        out[1] = (float)(int8_t)((u >> 8) & 0xffu) * d;
        out[2] = (float)(int8_t)((u >> 16) & 0xffu) * d;
        out[3] = (float)(int8_t)(u >> 24) * d;
    }

Anchor (in CUDA_KERNEL_INKLING, right after ink_flash_exact_kernel — add 3-head GQA prefill flash kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void route_rows_ring_kernel(

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void __launch_bounds__(128)
ink_flash_gqa3_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                      const float* __restrict__ rel_bias,
                      const void* __restrict__ keys, const void* __restrict__ vals,
                      float* __restrict__ out,
                      int n_head, int n_kv, int dim, int n_rel, int extent, int window,
                      int ring, int kv_fmt, float q_scale, long long pos0, int rows) {
    int g = (int)blockIdx.x, t = (int)blockIdx.y;
    if (g >= n_kv || t >= rows) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    long long p = pos0 + t;
    long long lo = (window > 0 && p - window + 1 > 0) ? (p - window + 1) : 0;
    int nk = (int)(p - lo + 1);

    float ql[3][4], rl[3], sk[3], m_w[3], l_w[3], o_w[3][4];
#pragma unroll
    for (int hp = 0; hp < 3; ++hp) {
        int h = g * 3 + hp;
        const float* qp = q + ((size_t)t * n_head + h) * dim;
        const float* rp = r + ((size_t)t * n_head + h) * n_rel;
        sk[hp] = sink[(size_t)t * n_head + h];
#pragma unroll
        for (int c = 0; c < 4; ++c) { ql[hp][c] = qp[lane * 4 + c] * q_scale; o_w[hp][c] = 0.0f; }
        rl[hp] = (lane < n_rel) ? rp[lane] : 0.0f;
        m_w[hp] = 0.0f;
        l_w[hp] = (warp == 0) ? 1.0f : 0.0f;
    }

    for (int j = warp; j < nk; j += 4) {
        long long kp = lo + j;
        long long row = (ring > 0) ? (kp % ring) : kp;
        float kv[4], vv[4];
        load_kv_elem(keys, kv_fmt, row, n_kv, dim, g, lane, 0, kv);
        load_kv_elem(vals, kv_fmt, row, n_kv, dim, g, lane, 1, vv);
        long long dist = p - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
#pragma unroll
        for (int hp = 0; hp < 3; ++hp) {
            float dot = ql[hp][0] * kv[0] + ql[hp][1] * kv[1] + ql[hp][2] * kv[2] + ql[hp][3] * kv[3] + rb * rl[hp];
            float sc = warp_sum(dot) - sk[hp];
            float mn = fmaxf(m_w[hp], sc), corr = expf(m_w[hp] - mn), pw = expf(sc - mn);
            l_w[hp] = l_w[hp] * corr + pw;
#pragma unroll
            for (int c = 0; c < 4; ++c) o_w[hp][c] = o_w[hp][c] * corr + pw * vv[c];
            m_w[hp] = mn;
        }
    }

    __shared__ float wm[4][3], wl[4][3], wo[4][3][128];
    if (lane == 0) {
#pragma unroll
        for (int hp = 0; hp < 3; ++hp) { wm[warp][hp] = m_w[hp]; wl[warp][hp] = l_w[hp]; }
    }
#pragma unroll
    for (int hp = 0; hp < 3; ++hp)
#pragma unroll
        for (int c = 0; c < 4; ++c) wo[warp][hp][lane * 4 + c] = o_w[hp][c];
    __syncthreads();
    if (warp < 3) {
        int hp = warp;
        float m_all = fmaxf(fmaxf(wm[0][hp], wm[1][hp]), fmaxf(wm[2][hp], wm[3][hp]));
        float c0 = expf(wm[0][hp] - m_all), c1 = expf(wm[1][hp] - m_all), c2 = expf(wm[2][hp] - m_all), c3 = expf(wm[3][hp] - m_all);
        float inv_l = 1.0f / (wl[0][hp] * c0 + wl[1][hp] * c1 + wl[2][hp] * c2 + wl[3][hp] * c3);
        float* op = out + ((size_t)t * n_head + (g * 3 + hp)) * dim;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane * 4 + c;
            op[d] = (wo[0][hp][d] * c0 + wo[1][hp][d] * c1 + wo[2][hp][d] * c2 + wo[3][hp][d] * c3) * inv_l;
        }
    }
}

extern "C" __global__ void route_rows_ring_kernel(

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub ink_flash_exact: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub ink_flash_exact: CuFunction,
        pub ink_flash_gqa3: CuFunction,

Anchor:

code
Rust
download
content_copy
expand_less
ink_flash_exact: get_fn("ink_flash_exact_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
ink_flash_exact: get_fn("ink_flash_exact_kernel")?,
                ink_flash_gqa3: get_fn("ink_flash_gqa3_kernel")?,

Anchor (in eval_rows — dispatch ink_flash_gqa3 for rows > 8 && n_head == n_kv * 3):

code
Rust
download
content_copy
expand_less
self.kernels.launch(
                        &self.cu,
                        self.kernels.ink_flash_exact,
                        (n_head as u32, rows as u32, 1),
                        (128, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [

Replacement:

code
Rust
download
content_copy
expand_less
let (attn_fn, attn_gx) = if rows > 8 && n_head == n_kv * 3 {
                        (self.kernels.ink_flash_gqa3, n_kv as u32)
thumb_up
thumb_down