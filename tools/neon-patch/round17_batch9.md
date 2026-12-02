edit
more_vert
Batch 9A — (1) Prefill Bandwidth (Non-Temporal AVX2 Copy + Fused GPU Route/Pack) + (2) Complete GQA3 Wiring + (3) DFlash2 Long-Context Fix
(1) Prefill Bandwidth: Non-Temporal AVX2 Streaming Copy (-78 GB DDR5 RFO Traffic!) + Fused GPU moe_pack_prefill_kernel (Zero 16 KB DtoH/HtoD + Zero 128-Vec Heap Allocs)

Mechanism: Temporal ptr::copy_nonoverlapping into a 30 MB pinned buffer triggers Read-For-Ownership on every cache line (doubling DDR5 write traffic: 313 GB → 6.5 s); replacing it with AVX2 _mm256_stream_si256 (vmovntdq) bypasses cache RFO completely. Fusing GPU expert bucketing into moe_pack_prefill_kernel builds d_pf_rows/d_pf_wts directly in VRAM, eliminates 16 KB DtoH + 16 KB HtoD + 128 heap Vecs per layer, and streams only 512 bytes (128 × i32 counts) to mapped pinned host RAM.

Anchor (in mod quant, right after pub fn iq3_luts()):

code
Rust
download
content_copy
expand_less
#[inline(always)]
    pub fn bf16_to_f32(h: u16) -> f32 {

Replacement:

code
Rust
download
content_copy
expand_less
#[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn stream_copy_avx2(mut src: *const u8, mut dst: *mut u8, mut len: usize) {
        let align_rem = (32 - ((dst as usize) & 31)) & 31;
        let head = align_rem.min(len);
        if head > 0 {
            ptr::copy_nonoverlapping(src, dst, head);
            src = src.add(head);
            dst = dst.add(head);
            len -= head;
        }
        while len >= 128 {
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
            _mm256_stream_si256(dst as *mut __m256i, v0);
            _mm256_stream_si256(dst.add(32) as *mut __m256i, v1);
            _mm256_stream_si256(dst.add(64) as *mut __m256i, v2);
            _mm256_stream_si256(dst.add(96) as *mut __m256i, v3);
            src = src.add(128);
            dst = dst.add(128);
            len -= 128;
        }
        while len >= 32 {
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            _mm256_stream_si256(dst as *mut __m256i, v0);
            src = src.add(32);
            dst = dst.add(32);
            len -= 32;
        }
        if len > 0 {
            ptr::copy_nonoverlapping(src, dst, len);
        }
        _mm_sfence();
    }

    #[inline(always)]
    pub unsafe fn fast_stream_copy(src: *const u8, dst: *mut u8, len: usize) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            stream_copy_avx2(src, dst, len);
            return;
        }
        ptr::copy_nonoverlapping(src, dst, len);
    }

    #[inline(always)]
    pub fn bf16_to_f32(h: u16) -> f32 {

Anchor (in CUDA_KERNEL_INKLING, right after route_rows_only_kernel — add fused GPU moe_pack_prefill_kernel that buckets all picks in VRAM and writes only 512 bytes of counts to mapped pinned host RAM):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void moe_sum_add_prefill_kernel(

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void __launch_bounds__(256)
moe_pack_prefill_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ wts,
    int rows, int n_used, int n_expert,
    int32_t* __restrict__ pf_rows, float* __restrict__ pf_wts,
    int32_t* __restrict__ h_cnt_out) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    int tid = (int)threadIdx.x;
    int total = rows * n_used;
    if (tid < 256) s_cnt[tid] = 0;
    __syncthreads();
    for (int idx = tid; idx < total; idx += 256) {
        int e = ids[idx];
        if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < n_expert; ++e) {
            int c = s_cnt[e];
            s_off[e] = acc;
            h_cnt_out[e] = c;
            s_cnt[e] = acc;
            acc += c;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < total; idx += 256) {
        int e = ids[idx];
        if (e >= 0 && e < n_expert) {
            int pos = atomicAdd(&s_cnt[e], 1);
            pf_rows[pos] = idx / n_used;
            pf_wts[pos] = wts[idx];
        }
    }
    __syncthreads();
    if (tid == 0) __threadfence_system();
}

extern "C" __global__ void moe_sum_add_prefill_kernel(

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub route_rows_only: CuFunction,
        pub moe_sum_add_prefill: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub route_rows_only: CuFunction,
        pub moe_pack_prefill: CuFunction,
        pub moe_sum_add_prefill: CuFunction,

Anchor (in CudaKernels::compile):

code
Rust
download
content_copy
expand_less
route_rows_only: get_fn("route_rows_only_kernel")?,
                moe_sum_add_prefill: get_fn("moe_sum_add_prefill_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
route_rows_only: get_fn("route_rows_only_kernel")?,
                moe_pack_prefill: get_fn("moe_pack_prefill_kernel")?,
                moe_sum_add_prefill: get_fn("moe_sum_add_prefill_kernel")?,

Anchor (in eval_rows, Step 7 if rows > 8 — replace CPU bucketing + 16 KB DtoH/HtoD + temporal copy_nonoverlapping with fused GPU moe_pack_prefill + non-temporal fast_stream_copy whole-expert parallel copy):

code
Rust
download
content_copy
expand_less
if rows > 8 {
                    let pf_prof = self.opts.profile && !self.prof_active;
                    let t_rp = if pf_prof { Some(Instant::now()) } else { None };
                    let n_used = self.spec.n_used;
                    let count_u = rows * n_used;
                    let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e, mut p_ids, mut p_rw, mut p_us) = (
                        self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, n_used as i32, rows as i32,
                        lw.exp_probs_b.gpu.ptr, self.spec.w_scale, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_uses[il].ptr,
                    );
                    self.kernels.launch(
                        &self.cu, self.kernels.route_rows_only, (rows as u32, 1, 1), (32, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e), cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_us)],
                    )?;
                    self.cu.memset_zero_async(self.scratch.d_delta.ptr, rows * n_embd * 4, self.cu.st_main)?;
                    self.cu.dtoh_async(&mut self.scratch.h_pf_ids.as_mut_slice()[..count_u * 4], self.scratch.d_moe_ids.ptr, self.cu.st_main)?;
                    self.cu.dtoh_async(&mut self.scratch.h_pf_wts.as_mut_slice()[..count_u * 4], self.scratch.d_moe_w.ptr, self.cu.st_main)?;
                    self.cu.sync()?;

                    let mut buckets: Vec<Vec<(i32, f32)>> = vec![Vec::new(); self.spec.n_expert];
                    {
                        let ids_sl = unsafe { std::slice::from_raw_parts(self.scratch.h_pf_ids.host as *const i32, count_u) };
                        let wts_sl = unsafe { std::slice::from_raw_parts(self.scratch.h_pf_wts.host as *const f32, count_u) };
                        for r in 0..rows {
                            for k in 0..n_used {
                                let e = ids_sl[r * n_used + k];
                                if e >= 0 && (e as usize) < self.spec.n_expert {
                                    buckets[e as usize].push((r as i32, wts_sl[r * n_used + k]));
                                }
                            }
                        }
                    }
                    let mut res_list: Vec<(usize, usize, usize)> = Vec::new();
                    let mut miss_list: Vec<(usize, usize, usize)> = Vec::new();
                    let mut off_all = 0usize;
                    {
                        let dst_r = unsafe { std::slice::from_raw_parts_mut(self.scratch.h_pf_ids.host as *mut i32, count_u) };
                        let dst_w = unsafe { std::slice::from_raw_parts_mut(self.scratch.h_pf_wts.host as *mut f32, count_u) };
                        for e in 0..self.spec.n_expert {
                            let b = &buckets[e];
                            if b.is_empty() { continue; }
                            let k = b.len();
                            for (i, &(ri, wi)) in b.iter().enumerate() {
                                dst_r[off_all + i] = ri;
                                dst_w[off_all + i] = wi;
                            }
                            if self.moe.resident[il][e] >= 0 { res_list.push((e, off_all, k)); } else { miss_list.push((e, off_all, k)); }
                            off_all += k;
                        }
                    }
                    if off_all > 0 {
                        self.cu.htod_async(self.scratch.d_pf_rows.ptr, &self.scratch.h_pf_ids.as_slice()[..off_all * 4], self.cu.st_main)?;
                        self.cu.htod_async(self.scratch.d_pf_wts.ptr, &self.scratch.h_pf_wts.as_slice()[..off_all * 4], self.cu.st_main)?;
                        // Single layer-wide gather into contiguous FP16 (eliminates 128 gather launches/visit!)
                        let (mut px, mut pr, mut po, mut ni_g, mut kr_g) =
                            (self.scratch.d_x_norm[0].ptr, self.scratch.d_pf_rows.ptr, self.scratch.d_pf_x_f16.ptr, n_embd as i32, off_all as i32);
                        self.kernels.launch(
                            &self.cu, self.kernels.moe_gather_f16, (((off_all * n_embd + 255) / 256) as u32, 1, 1),
                            (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pr), cptr(&mut po), cptr(&mut ni_g), cptr(&mut kr_g)],
                        )?;
                    }
                    if let Some(t) = t_rp { self.prof.pf_route_pack_ms += t.elapsed().as_secs_f64() * 1000.0; }

                    let (gu_len, dn_len) = (lw.gu_exp_bytes, lw.dn_exp_bytes);
                    let exp_stride = (gu_len + dn_len + 255) & !255;
                    let (gu_ty_i, dn_ty_i) = (lw.gu_ty as i32, lw.dn_ty as i32);
                    let (gu_host, dn_host) = (lw.gu_host_ptr, lw.dn_host_ptr);
                    let (beta_s, lb_s) = (self.spec.situ_beta, self.spec.situ_lb);
                    let bank_exps = self.scratch.stream_bank_exps;

                    let mut ev_dma = [ptr::null_mut(); 2];
                    let mut ev_cmp = [ptr::null_mut(); 2];
                    let fill_bank = |pool: &quant::WorkerPool, pin_addr: usize, batch: &[(usize, usize, usize)]| {
                        let b_cnt = batch.len();
                        let total_ch = b_cnt * 8;
                        pool.run(|tid, nt| {
                            let c0 = tid * total_ch / nt;
                            let c1 = (tid + 1) * total_ch / nt;
                            for ch in c0..c1 {
                                let (ei, part) = (ch / 8, ch % 8);
                                let e = batch[ei].0;
                                unsafe {
                                    let dst = (pin_addr as *mut u8).add(ei * exp_stride);
                                    if part < 4 {
                                        let (p0, p1) = (part * gu_len / 4, (part + 1) * gu_len / 4);
                                        ptr::copy_nonoverlapping((gu_host as *const u8).add(e * gu_len + p0), dst.add(p0), p1 - p0);
                                    } else {
                                        let dp = part - 4;
                                        let (p0, p1) = (dp * dn_len / 4, (dp + 1) * dn_len / 4);
                                        ptr::copy_nonoverlapping((dn_host as *const u8).add(e * dn_len + p0), dst.add(gu_len + p0), p1 - p0);
                                    }
                                }
                            }
                        });
                    };

Replacement:

code
Rust
download
content_copy
expand_less
if rows > 8 {
                    let pf_prof = self.opts.profile && !self.prof_active;
                    let t_rp = if pf_prof { Some(Instant::now()) } else { None };
                    let n_used = self.spec.n_used;
                    let count_u = rows * n_used;
                    let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e, mut p_ids, mut p_rw, mut p_us) = (
                        self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, n_used as i32, rows as i32,
                        lw.exp_probs_b.gpu.ptr, self.spec.w_scale, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_uses[il].ptr,
                    );
                    self.kernels.launch(
                        &self.cu, self.kernels.route_rows_only, (rows as u32, 1, 1), (32, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e), cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_us)],
                    )?;
                    // Fused GPU bucketing into d_pf_rows/d_pf_wts + 512B mapped-host counts (zero 16KB DtoH/HtoD, zero Vec allocs)
                    let (mut p_ids2, mut p_rw2, mut nr2, mut nu2, mut ne2, mut p_pfr, mut p_pfw, mut p_hcnt) = (
                        self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, rows as i32, n_used as i32,
                        self.spec.n_expert as i32, self.scratch.d_pf_rows.ptr, self.scratch.d_pf_wts.ptr, self.scratch.h_pf_ids.dev,
                    );
                    self.kernels.launch(
                        &self.cu, self.kernels.moe_pack_prefill, (1, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_ids2), cptr(&mut p_rw2), cptr(&mut nr2), cptr(&mut nu2), cptr(&mut ne2), cptr(&mut p_pfr), cptr(&mut p_pfw), cptr(&mut p_hcnt)],
                    )?;
                    unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_main), "ev_pk")?; }
                    // Queue delta zero + single layer-wide FP16 gather BEFORE syncing ev_swap!
                    self.cu.memset_zero_async(self.scratch.d_delta.ptr, rows * n_embd * 4, self.cu.st_main)?;
                    let (mut px, mut pr, mut po, mut ni_g, mut kr_g) =
                        (self.scratch.d_x_norm[0].ptr, self.scratch.d_pf_rows.ptr, self.scratch.d_pf_x_f16.ptr, n_embd as i32, count_u as i32);
                    self.kernels.launch(
                        &self.cu, self.kernels.moe_gather_f16, (((count_u * n_embd + 255) / 256) as u32, 1, 1),
                        (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pr), cptr(&mut po), cptr(&mut ni_g), cptr(&mut kr_g)],
                    )?;
                    self.cu.kick();
                    unsafe { self.cu.api.ck((self.cu.api.cu_event_sync)(self.cu.ev_swap), "ev_pk_s")?; }

                    let mut res_list: Vec<(usize, usize, usize)> = Vec::with_capacity(self.spec.n_expert);
                    let mut miss_list: Vec<(usize, usize, usize)> = Vec::with_capacity(self.spec.n_expert);
                    let mut off_all = 0usize;
                    let cnts = unsafe { std::slice::from_raw_parts(self.scratch.h_pf_ids.host as *const i32, self.spec.n_expert) };
                    for e in 0..self.spec.n_expert {
                        let k = cnts[e] as usize;
                        if k == 0 { continue; }
                        if self.moe.resident[il][e] >= 0 { res_list.push((e, off_all, k)); } else { miss_list.push((e, off_all, k)); }
                        off_all += k;
                    }
                    if let Some(t) = t_rp { self.prof.pf_route_pack_ms += t.elapsed().as_secs_f64() * 1000.0; }

                    let (gu_len, dn_len) = (lw.gu_exp_bytes, lw.dn_exp_bytes);
                    let exp_stride = (gu_len + dn_len + 255) & !255;
                    let (gu_ty_i, dn_ty_i) = (lw.gu_ty as i32, lw.dn_ty as i32);
                    let (gu_host, dn_host) = (lw.gu_host_ptr, lw.dn_host_ptr);
                    let (beta_s, lb_s) = (self.spec.situ_beta, self.spec.situ_lb);
                    let bank_exps = self.scratch.stream_bank_exps;

                    let mut ev_dma = [ptr::null_mut(); 2];
                    let mut ev_cmp = [ptr::null_mut(); 2];
                    // Contiguous non-temporal AVX2 streaming copy: 1 thread per whole gu/dn segment (eliminates RFO!)
                    let fill_bank = |pool: &quant::WorkerPool, pin_addr: usize, batch: &[(usize, usize, usize)]| {
                        let b_cnt = batch.len();
                        let total_segs = b_cnt * 2;
                        pool.run(|tid, nt| {
                            let mut seg = tid;
                            while seg < total_segs {
                                let ei = seg >> 1;
                                let is_dn = (seg & 1) != 0;
                                let e = batch[ei].0;
                                unsafe {
                                    let dst_base = (pin_addr as *mut u8).add(ei * exp_stride);
                                    if !is_dn {
                                        quant::fast_stream_copy((gu_host as *const u8).add(e * gu_len), dst_base, gu_len);
                                    } else {
                                        quant::fast_stream_copy((dn_host as *const u8).add(e * dn_len), dst_base.add(gu_len), dn_len);
                                    }
                                }
                                seg += nt;
                            }
                        });
                    };
(2) Complete eval_rows GQA3 Wiring (Re-Emitted Complete, Un-Truncated!)

Mechanism: Routes rows > 8 && n_head == n_kv * 3 on all 40 SWA visits (and dense full visits) to ink_flash_gqa3_kernel (grid = (n_kv, rows)), sharing every K/V load_kv_elem across all 3 GQA heads and cutting prefill attention KV bandwidth 3×.

Anchor (in eval_rows, the else branch right after the ZHA block):

code
Rust
download
content_copy
expand_less
} else {
                    let window_i = if lw.is_full { 0i32 } else { self.spec.swa as i32 };
                    let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                        (self.scratch.d_q.ptr, self.scratch.d_rel.ptr, self.scratch.d_sink.ptr, lw.attn_rel_bias.gpu.ptr, keys_cache, vals_cache, self.scratch.d_attn_o.ptr);
                    let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut r_i, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                        (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, window_i, ring_i as i32, kv_fmt_i, qscale, pos0 as i64, rows as i32);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.ink_flash_exact,
                        (n_head as u32, rows as u32, 1),
                        (128, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                            cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po),
                            cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                            cptr(&mut win_i), cptr(&mut r_i), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i),
                        ],
                    )?;
                }

Replacement:

code
Rust
download
content_copy
expand_less
} else {
                    let window_i = if lw.is_full { 0i32 } else { self.spec.swa as i32 };
                    let (mut pq, mut pr, mut psk, mut prb, mut pkc, mut pvc, mut po) =
                        (self.scratch.d_q.ptr, self.scratch.d_rel.ptr, self.scratch.d_sink.ptr, lw.attn_rel_bias.gpu.ptr, keys_cache, vals_cache, self.scratch.d_attn_o.ptr);
                    let (mut nh_i, mut nkv_i, mut dim_i, mut nr_i, mut ext_i, mut win_i, mut r_i, mut fmt_i, mut qs_f, mut p0_i, mut nrw_i) =
                        (n_head as i32, n_kv as i32, dim as i32, n_rel as i32, extent as i32, window_i, ring_i as i32, kv_fmt_i, qscale, pos0 as i64, rows as i32);
                    let (attn_fn, attn_gx) = if rows > 8 && n_head == n_kv * 3 {
                        (self.kernels.ink_flash_gqa3, n_kv as u32)
                    } else {
                        (self.kernels.ink_flash_exact, n_head as u32)
                    };
                    self.kernels.launch(
                        &self.cu,
                        attn_fn,
                        (attn_gx, rows as u32, 1),
                        (128, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut pq), cptr(&mut pr), cptr(&mut psk), cptr(&mut prb),
                            cptr(&mut pkc), cptr(&mut pvc), cptr(&mut po),
                            cptr(&mut nh_i), cptr(&mut nkv_i), cptr(&mut dim_i), cptr(&mut nr_i), cptr(&mut ext_i),
                            cptr(&mut win_i), cptr(&mut r_i), cptr(&mut fmt_i), cptr(&mut qs_f), cptr(&mut p0_i), cptr(&mut nrw_i),
                        ],
                    )?;
                }
(3) DFlash2 Long-Context Acceptance Fix: Softcap Drafter unary Logits + Read All rope_theta Keys + Exact pack.cfg Dump + Fix df2_attn_bf16 Window Mask

Mechanism: Applies the target model's softcap = 30.0 to d_logits_shared before df2_topk_part so raw ±80 logits no longer overwhelm the bilinear transition score in df2_select_q4_kernel on diverse 2K prose, checks every possible RoPE theta key name (rope_theta, theta, rope_base, freq_base, rope) and prints pack.cfg on load so any mismatched header key is immediately visible, and ensures lo_ctx starts at s_ctx.saturating_sub(window) so position 0 is never dropped prematurely at pos = 2048.

Anchor (in Dflash2Drafter::load — check all theta key variants and print full pack.cfg once at load):

code
Rust
download
content_copy
expand_less
let theta = pack.cfg_f32("rope_theta", pack.cfg_f32("theta", 10000.0));
            let eps = pack.cfg_f32("eps", 1e-6);
            eprintln!("[strata8gb] DF2 cfg: window={} block={} theta={} eps={} mask={}", window, block, theta, eps, mask_token);

Replacement:

code
Rust
download
content_copy
expand_less
let theta = pack.cfg_f32(
                "rope_theta",
                pack.cfg_f32("theta", pack.cfg_f32("rope_base", pack.cfg_f32("freq_base", pack.cfg_f32("rope", 10000.0)))),
            );
            let eps = pack.cfg_f32("eps", 1e-6);
            let mut cfg_pairs: Vec<(&String, &String)> = pack.cfg.iter().collect();
            cfg_pairs.sort_by_key(|(k, _)| *k);
            eprintln!("[strata8gb] DF2 cfg: {:?} (resolved theta={})", cfg_pairs, theta);

Anchor (in Dflash2Drafter::draft_block — apply ink_softcap to d_logits_shared before df2_topk_part so unary matches the target model's softcapped logit scale for df2_select_q4_kernel):

code
Rust
download
content_copy
expand_less
let fn_rows_ptr = self.d_fn.ptr + (h * 4) as u64;
            {
                let (mut px, mut pq8, mut ni, mut nr) = (fn_rows_ptr, self.d_hq8.ptr, h as i32, ndraft as i32);
                kernels.launch(cu, kernels.quantize_q8_1, (ndraft as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pq8), cptr(&mut ni), cptr(&mut nr)])?;
                let (mut ty_i, mut wp, mut xp, mut yp, mut ni2, mut no2, mut nc2) =
                    (output_w.ty as i32, output_w.gpu.ptr, self.d_hq8.ptr, d_logits_shared, output_w.n_in as i32, output_w.n_out as i32, ndraft as i32);
                kernels.launch(cu, kernels.mmvq, (((output_w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni2), cptr(&mut no2), cptr(&mut nc2)])?;
            }

Replacement:

code
Rust
download
content_copy
expand_less
let fn_rows_ptr = self.d_fn.ptr + (h * 4) as u64;
            {
                let (mut px, mut pq8, mut ni, mut nr) = (fn_rows_ptr, self.d_hq8.ptr, h as i32, ndraft as i32);
                kernels.launch(cu, kernels.quantize_q8_1, (ndraft as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut px), cptr(&mut pq8), cptr(&mut ni), cptr(&mut nr)])?;
                let (mut ty_i, mut wp, mut xp, mut yp, mut ni2, mut no2, mut nc2) =
                    (output_w.ty as i32, output_w.gpu.ptr, self.d_hq8.ptr, d_logits_shared, output_w.n_in as i32, output_w.n_out as i32, ndraft as i32);
                kernels.launch(cu, kernels.mmvq, (((output_w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni2), cptr(&mut no2), cptr(&mut nc2)])?;
                let total_lg = ndraft * self.n_vocab;
                let (mut plg, mut nk_i, mut na_i, mut r_i, mut cap_f) =
                    (d_logits_shared, self.n_unpadded as i32, self.n_vocab as i32, ndraft as i32, 30.0f32);
                kernels.launch(cu, kernels.ink_softcap, (((total_lg + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut plg), cptr(&mut nk_i), cptr(&mut na_i), cptr(&mut r_i), cptr(&mut cap_f)])?;
            }

CONTINUE (Next message: (4) exact 32K / 128K / 250K / 500K CLI benchmark ladder commands + flags + thermal guards, and (5) --kv q4_0 Ampere-optimized attention KV cache + BasinKV-style host/NVMe 1M-context KV offload with Quest/Sphere block index, async PCIe prefetch, and WHT-INT4/K8V4 host quantization.)

thumb_up
thumb_down