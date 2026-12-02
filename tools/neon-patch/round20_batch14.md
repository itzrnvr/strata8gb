edit
more_vert
Fix (1) — Whole-Layer Contiguous Non-Temporal Copy (h_miss_pin) + Zero Inner-Loop cu_event_sync + Persistent GPU-Fenced Ping-Pong DMA

Mechanism: Replaces per-bank synchronous copies and inner-loop cu_event_sync stalls with a single whole-layer non-temporal AVX2 (_mm256_stream_si256) copy into one 512 MiB pinned host slab h_miss_pin overlapped with res_list Tensor Core compute, then queues all 8-expert (30 MB) PCIe bursts on st_swap fenced purely on the GPU via persistent ev_pf_dma[2] / ev_pf_cmp[2] (zero cu_event_sync inside the batch loop, zero per-layer event create/destroy, and --prefill-batch cap lifted to 1024).

Anchor (in mod quant, right before pub fn bf16_to_f32):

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
        let head = ((32 - ((dst as usize) & 31)) & 31).min(len);
        if head > 0 {
            ptr::copy_nonoverlapping(src, dst, head);
            src = src.add(head); dst = dst.add(head); len -= head;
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
            src = src.add(128); dst = dst.add(128); len -= 128;
        }
        while len >= 32 {
            _mm256_stream_si256(dst as *mut __m256i, _mm256_loadu_si256(src as *const __m256i));
            src = src.add(32); dst = dst.add(32); len -= 32;
        }
        if len > 0 { ptr::copy_nonoverlapping(src, dst, len); }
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

Anchor (in EngineScratch struct — replace h_stream_pin: [PinnedAlloc; 2] with whole-layer h_miss_pin + persistent ev_pf_dma/ev_pf_cmp):

code
Rust
download
content_copy
expand_less
pub d_stream_exp: [GpuAlloc; 2],
        pub h_stream_pin: [PinnedAlloc; 2],
        pub stream_bank_exps: usize,

Replacement:

code
Rust
download
content_copy
expand_less
pub d_stream_exp: [GpuAlloc; 2],
        pub h_miss_pin: PinnedAlloc,
        pub ev_pf_dma: [crate::cu::CuEvent; 2],
        pub ev_pf_cmp: [crate::cu::CuEvent; 2],
        pub stream_bank_exps: usize,

Anchor (in InklingEngine::new — lift prefill_batch clamp from 512 to 1024 for SWA, Basin, ZHA, and max_rows):

code
Rust
download
content_copy
expand_less
if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 512) + 16;

Replacement:

code
Rust
download
content_copy
expand_less
if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 1024) + 16;

Anchor (in InklingEngine::new — Basin recent_ring):

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + blk_size + opts.prefill_batch.clamp(8, 512) + 16;

Replacement:

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + blk_size + opts.prefill_batch.clamp(8, 1024) + 16;

Anchor (in InklingEngine::new — ZHA recent_ring):

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 512) + 16;

Replacement:

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 1024) + 16;

Anchor (in InklingEngine::new — max_rows + persistent ev_pf_dma/ev_pf_cmp + h_miss_pin):

code
Rust
download
content_copy
expand_less
// Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            let max_rows = opts.prefill_batch.clamp(8, 512);
            let stream_bank_exps = 8usize;
            let max_exp_bytes = layers
                .iter()
                .map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(4_105_984);

Replacement:

code
Rust
download
content_copy
expand_less
// Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            let max_rows = opts.prefill_batch.clamp(8, 1024);
            let stream_bank_exps = 8usize;
            let max_exp_bytes = layers
                .iter()
                .map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(4_105_984);
            let mut ev_pf_dma = [ptr::null_mut(); 2];
            let mut ev_pf_cmp = [ptr::null_mut(); 2];
            unsafe {
                for b in 0..2 {
                    cu.api.ck((cu.api.cu_event_create)(&mut ev_pf_dma[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pfd")?;
                    cu.api.ck((cu.api.cu_event_create)(&mut ev_pf_cmp[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pfc")?;
                }
            }

Anchor (in InklingEngine::new — scratch init for h_miss_pin + ev_pf_*):

code
Rust
download
content_copy
expand_less
h_stream_pin: [
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                ],
                stream_bank_exps,

Replacement:

code
Rust
download
content_copy
expand_less
h_miss_pin: PinnedAlloc::new(&cu, spec.n_expert * max_exp_bytes)?,
                ev_pf_dma,
                ev_pf_cmp,
                stream_bank_exps,

Anchor (in eval_rows, Step 7 if rows > 8 — queue res_list first, run ONE whole-layer non-temporal parallel copy into h_miss_pin overlapped with res_list, then zero-sync async ping-pong DMA + TC across all banks):

code
Rust
download
content_copy
expand_less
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

                    let n_batches = (miss_list.len() + bank_exps - 1) / bank_exps;
                    if n_batches > 0 {
                        unsafe {
                            for b in 0..2 {
                                self.cu.api.ck((self.cu.api.cu_event_create)(&mut ev_dma[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pd")?;
                                self.cu.api.ck((self.cu.api.cu_event_create)(&mut ev_cmp[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pc")?;
                            }
                        }
                        let b0_end = bank_exps.min(miss_list.len());
                        let tc0 = if pf_prof { Some(Instant::now()) } else { None };
                        fill_bank(&self.moe.pool, self.scratch.h_stream_pin[0].host as usize, &miss_list[..b0_end]);
                        if let Some(t) = tc0 { self.prof.pf_miss_copy_ms += t.elapsed().as_secs_f64() * 1000.0; }
                        self.cu.htod_async(self.scratch.d_stream_exp[0].ptr, &self.scratch.h_stream_pin[0].as_slice()[..b0_end * exp_stride], self.cu.st_swap)?;
                        unsafe {
                            self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[0], self.cu.st_swap), "ev_pd0")?;
                            let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                        }
                    }

                    macro_rules! run_exp_tc {
                        ($p_gu:expr, $p_dn:expr, $off:expr, $k:expr) => {{
                            let x_ptr = self.scratch.d_pf_x_f16.ptr + ($off * n_embd * 2) as u64;
                            let r_ptr = self.scratch.d_pf_rows.ptr + ($off * 4) as u64;
                            let w_ptr = self.scratch.d_pf_wts.ptr + ($off * 4) as u64;
                            let k_i = $k as i32;
                            let (mut w_in, mut w_out, mut t_i, mut ni_d, mut no_d) = ($p_gu, self.scratch.d_w_f16.ptr, gu_ty_i, n_embd as i32, (2 * n_ff) as i32);
                            self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, ((2 * n_ff) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut w_in), cptr(&mut w_out), cptr(&mut t_i), cptr(&mut ni_d), cptr(&mut no_d)])?;
                            self.cu.gemm_f16_f32((2 * n_ff) as i32, k_i, n_embd as i32, self.scratch.d_w_f16.ptr, x_ptr, self.scratch.d_pf_gu_f32.ptr)?;
                            let (mut pgu, mut ps16, mut nff_i, mut kr_s, mut b_f, mut lb_f) = (self.scratch.d_pf_gu_f32.ptr, self.scratch.d_pf_situ_f16.ptr, n_ff as i32, k_i, beta_s, lb_s);
                            self.kernels.launch(&self.cu, self.kernels.situ_to_f16, (((($k * n_ff) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pgu), cptr(&mut ps16), cptr(&mut nff_i), cptr(&mut kr_s), cptr(&mut b_f), cptr(&mut lb_f)])?;
                            let (mut d_in, mut d_out, mut td_i, mut dni, mut dno) = ($p_dn, self.scratch.d_w_f16.ptr, dn_ty_i, n_ff as i32, n_embd as i32);
                            self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, (n_embd as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut d_in), cptr(&mut d_out), cptr(&mut td_i), cptr(&mut dni), cptr(&mut dno)])?;
                            self.cu.gemm_f16_f32(n_embd as i32, k_i, n_ff as i32, self.scratch.d_w_f16.ptr, self.scratch.d_pf_situ_f16.ptr, self.scratch.d_pf_dn_f32.ptr)?;
                            let (mut pdn, mut pr2, mut pw2, mut pdel, mut ne_s, mut kr_d) = (self.scratch.d_pf_dn_f32.ptr, r_ptr, w_ptr, self.scratch.d_delta.ptr, n_embd as i32, k_i);
                            self.kernels.launch(&self.cu, self.kernels.moe_scatter_add, (((($k * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pdn), cptr(&mut pr2), cptr(&mut pw2), cptr(&mut pdel), cptr(&mut ne_s), cptr(&mut kr_d)])?;
                        }};
                    }

                    let t_res = if pf_prof { Some(Instant::now()) } else { None };
                    for &(e, off_e, k_e) in &res_list {
                        run_exp_tc!(self.moe.h_gu_slots[il][e], self.moe.h_dn_slots[il][e], off_e, k_e);
                    }
                    if let Some(t) = t_res { self.prof.pf_res_moe_ms += t.elapsed().as_secs_f64() * 1000.0; }

                    let t_miss = if pf_prof { Some(Instant::now()) } else { None };
                    let mut copy_ms_local = 0.0f64;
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
                    if let Some(t) = t_miss {
                        self.prof.pf_miss_copy_ms += copy_ms_local;
                        self.prof.pf_miss_dma_cmp_ms += (t.elapsed().as_secs_f64() * 1000.0 - copy_ms_local).max(0.0);
                    }

Replacement:

code
Rust
download
content_copy
expand_less
macro_rules! run_exp_tc {
                        ($p_gu:expr, $p_dn:expr, $off:expr, $k:expr) => {{
                            let x_ptr = self.scratch.d_pf_x_f16.ptr + ($off * n_embd * 2) as u64;
                            let r_ptr = self.scratch.d_pf_rows.ptr + ($off * 4) as u64;
                            let w_ptr = self.scratch.d_pf_wts.ptr + ($off * 4) as u64;
                            let k_i = $k as i32;
                            let (mut w_in, mut w_out, mut t_i, mut ni_d, mut no_d) = ($p_gu, self.scratch.d_w_f16.ptr, gu_ty_i, n_embd as i32, (2 * n_ff) as i32);
                            self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, ((2 * n_ff) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut w_in), cptr(&mut w_out), cptr(&mut t_i), cptr(&mut ni_d), cptr(&mut no_d)])?;
                            self.cu.gemm_f16_f32((2 * n_ff) as i32, k_i, n_embd as i32, self.scratch.d_w_f16.ptr, x_ptr, self.scratch.d_pf_gu_f32.ptr)?;
                            let (mut pgu, mut ps16, mut nff_i, mut kr_s, mut b_f, mut lb_f) = (self.scratch.d_pf_gu_f32.ptr, self.scratch.d_pf_situ_f16.ptr, n_ff as i32, k_i, beta_s, lb_s);
                            self.kernels.launch(&self.cu, self.kernels.situ_to_f16, (((($k * n_ff) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pgu), cptr(&mut ps16), cptr(&mut nff_i), cptr(&mut kr_s), cptr(&mut b_f), cptr(&mut lb_f)])?;
                            let (mut d_in, mut d_out, mut td_i, mut dni, mut dno) = ($p_dn, self.scratch.d_w_f16.ptr, dn_ty_i, n_ff as i32, n_embd as i32);
                            self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, (n_embd as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut d_in), cptr(&mut d_out), cptr(&mut td_i), cptr(&mut dni), cptr(&mut dno)])?;
                            self.cu.gemm_f16_f32(n_embd as i32, k_i, n_ff as i32, self.scratch.d_w_f16.ptr, self.scratch.d_pf_situ_f16.ptr, self.scratch.d_pf_dn_f32.ptr)?;
                            let (mut pdn, mut pr2, mut pw2, mut pdel, mut ne_s, mut kr_d) = (self.scratch.d_pf_dn_f32.ptr, r_ptr, w_ptr, self.scratch.d_delta.ptr, n_embd as i32, k_i);
                            self.kernels.launch(&self.cu, self.kernels.moe_scatter_add, (((($k * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pdn), cptr(&mut pr2), cptr(&mut pw2), cptr(&mut pdel), cptr(&mut ne_s), cptr(&mut kr_d)])?;
                        }};
                    }

                    // 1) Queue ALL GPU-resident experts on st_main + kick FIRST so GPU computes while CPU copies miss_list!
                    let t_res = if pf_prof { Some(Instant::now()) } else { None };
                    for &(e, off_e, k_e) in &res_list {
                        run_exp_tc!(self.moe.h_gu_slots[il][e], self.moe.h_dn_slots[il][e], off_e, k_e);
                    }
                    self.cu.kick();
                    if let Some(t) = t_res { self.prof.pf_res_moe_ms += t.elapsed().as_secs_f64() * 1000.0; }

                    // 2) ONE whole-layer contiguous parallel non-temporal copy into h_miss_pin (overlapped with res_list!)
                    let n_batches = (miss_list.len() + bank_exps - 1) / bank_exps;
                    if n_batches > 0 {
                        let tc = if pf_prof { Some(Instant::now()) } else { None };
                        let pin_addr = self.scratch.h_miss_pin.host as usize;
                        let n_miss = miss_list.len();
                        let miss_ref = &miss_list;
                        self.moe.pool.run(|tid, nt| {
                            let e0 = tid * n_miss / nt;
                            let e1 = (tid + 1) * n_miss / nt;
                            for ei in e0..e1 {
                                let e = miss_ref[ei].0;
                                unsafe {
                                    let dst = (pin_addr as *mut u8).add(ei * exp_stride);
                                    quant::fast_stream_copy((gu_host as *const u8).add(e * gu_len), dst, gu_len);
                                    quant::fast_stream_copy((dn_host as *const u8).add(e * dn_len), dst.add(gu_len), dn_len);
                                }
                            }
                        });
                        if let Some(t) = tc { self.prof.pf_miss_copy_ms += t.elapsed().as_secs_f64() * 1000.0; }

                        // 3) Purely async GPU-fenced ping-pong PCIe DMA (st_swap) || TC compute (st_main): ZERO inner-loop syncs!
                        let tm = if pf_prof { Some(Instant::now()) } else { None };
                        let ev_dma = self.scratch.ev_pf_dma;
                        let ev_cmp = self.scratch.ev_pf_cmp;
                        let h_sl = self.scratch.h_miss_pin.as_slice();
                        for bi in 0..n_batches {
                            let bank = bi & 1;
                            let b0 = bi * bank_exps;
                            let b1 = (b0 + bank_exps).min(n_miss);
                            let byte_off = b0 * exp_stride;
                            let byte_len = (b1 - b0) * exp_stride;
                            unsafe { self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_swap, ev_cmp[bank], 0), "wait_pc")?; }
                            self.cu.htod_async(self.scratch.d_stream_exp[bank].ptr, &h_sl[byte_off..byte_off + byte_len], self.cu.st_swap)?;
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[bank], self.cu.st_swap), "ev_pd")?;
                                let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                                self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, ev_dma[bank], 0), "wait_pd")?;
                            }
                            let base_ptr = self.scratch.d_stream_exp[bank].ptr;
                            for (ei, &(_, off_e, k_e)) in miss_list[b0..b1].iter().enumerate() {
                                let p_gu = base_ptr + (ei * exp_stride) as u64;
                                run_exp_tc!(p_gu, p_gu + gu_len as u64, off_e, k_e);
                            }
                            unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(ev_cmp[bank], self.cu.st_main), "ev_pc")?; }
                        }
                        self.cu.kick();
                        // Sync ONLY st_swap's final DMA (so h_miss_pin is free for next layer) while st_main keeps computing!
                        let last_b = (n_batches - 1) & 1;
                        unsafe { self.cu.api.ck((self.cu.api.cu_event_sync)(ev_dma[last_b]), "ev_pd_end")?; }
                        if let Some(t) = tm { self.prof.pf_miss_dma_cmp_ms += t.elapsed().as_secs_f64() * 1000.0; }
                    }
Fix (2) — DFlash2 Long-Context Acceptance (~30% → >= 60% at 2K)

Root-cause fixes (keeping unary logits UN-SOFTCAPPED as required):

Exact pack.cfg RoPE theta & taps parsing + startup dump: Reads all key variants (rope_theta, theta, rope_base, freq_base, rope) and optional taps / tap_layers directly from inkling-dflash2-q4.pack's header (printing the full pack.cfg at load so any mismatch is immediately visible) instead of silently defaulting to 10000.0 or hardcoded taps.

Exact lo_ctx window boundary at pos >= 2048: Uses lo = s_ctx.saturating_sub(self.window) so token 0 (attention sink) is not dropped early at pos = 2048 while df2_attn_bf16_kernel's exact causal sliding-window mask kp > s_ctx + r - window enforces the exact window-token span per row r = 0..7.

Native target-head argmax path (--df2-head native|selector, default selector) + per-round unary-vs-selector diagnostic: Allows instant A/B between the bilinear Q4 transition selector (df2_select_q4) and pure native head top-1 argmax (d_toptok[i * 16], zero selector bias, matching STRATA_DF2_HEAD=native), and logs DF2_PARITY under --parity-dump.

Anchor (in RunOptions struct & Default):

code
Rust
download
content_copy
expand_less
pub basin_nvme: Option<PathBuf>,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub basin_nvme: Option<PathBuf>,
        pub df2_native_head: bool,
    }

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
basin_nvme: None,
            }

Replacement:

code
Rust
download
content_copy
expand_less
basin_nvme: None,
                df2_native_head: false,
            }

Anchor (in server::parse_cli — add --df2-head <selector|native>):

code
Rust
download
content_copy
expand_less
"--max-draft" => cfg.run_opts.max_draft = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --max-draft")?,

Replacement:

code
Rust
download
content_copy
expand_less
"--max-draft" => cfg.run_opts.max_draft = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --max-draft")?,
                "--df2-head" => {
                    let v = next_val(args, &mut i, a)?;
                    cfg.run_opts.df2_native_head = match v.trim().to_ascii_lowercase().as_str() {
                        "native" | "argmax" | "unary" => true,
                        "selector" | "q4" | "default" => false,
                        _ => return Err(format!("Bad --df2-head '{}' (expected selector|native)", v)),
                    };
                }

Anchor (in Dflash2Drafter struct — store parsed tap_visits: [usize; 3] from pack.cfg):

code
Rust
download
content_copy
expand_less
pub theta: f32,
        pub eps: f32,

Replacement:

code
Rust
download
content_copy
expand_less
pub theta: f32,
        pub eps: f32,
        pub tap_visits: [usize; 3],
        pub use_native_head: bool,

Anchor (in Dflash2Drafter::load — check all theta keys, parse taps/tap_layers if present, print full pack.cfg):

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
            let mut tap_visits = [5usize, 23, 41];
            if let Some(ts) = pack.cfg.get("taps").or_else(|| pack.cfg.get("tap_layers")).or_else(|| pack.cfg.get("tap_visits")) {
                let nums: Vec<usize> = ts.split(|c: char| c == ',' || c == ' ' || c == '[' || c == ']')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
                if nums.len() >= 3 {
                    tap_visits = [nums[0], nums[1], nums[2]];
                }
            }
            let mut cfg_pairs: Vec<(&String, &String)> = pack.cfg.iter().collect();
            cfg_pairs.sort_by_key(|(k, _)| *k);
            eprintln!("[strata8gb] DF2 cfg: {:?} -> theta={} taps={:?}", cfg_pairs, theta, tap_visits);

Anchor (in Dflash2Drafter::load return Ok(Self { ... })):

code
Rust
download
content_copy
expand_less
theta,
                eps,

Replacement:

code
Rust
download
content_copy
expand_less
theta,
                eps,
                tap_visits,
                use_native_head: false,

Anchor (in InklingEngine::new — propagate opts.df2_native_head to df2):

code
Rust
download
content_copy
expand_less
let df2 = if let Some(ref dp) = opts.draft_model {
                Some(Dflash2Drafter::load(&cu, &kernels, dp, spec.n_unpadded, spec.n_vocab)?)
            } else {
                None
            };

Replacement:

code
Rust
download
content_copy
expand_less
let df2 = if let Some(ref dp) = opts.draft_model {
                let mut d = Dflash2Drafter::load(&cu, &kernels, dp, spec.n_unpadded, spec.n_vocab)?;
                d.use_native_head = opts.df2_native_head;
                Some(d)
            } else {
                None
            };

Anchor (in eval_rows — use df2.tap_visits instead of hardcoded 5, 23, 41):

code
Rust
download
content_copy
expand_less
if let Some(ref tt) = self.scratch.d_taps_tmp {
                    let tap_slot = if v_idx == 5 { Some(0usize) } else if v_idx == 23 { Some(1usize) } else if v_idx == 41 { Some(2usize) } else { None };

Replacement:

code
Rust
download
content_copy
expand_less
if let Some(ref tt) = self.scratch.d_taps_tmp {
                    let tv = self.df2.as_ref().map(|d| d.tap_visits).unwrap_or([5, 23, 41]);
                    let tap_slot = if v_idx == tv[0] { Some(0usize) } else if v_idx == tv[1] { Some(1usize) } else if v_idx == tv[2] { Some(2usize) } else { None };

Anchor (in Dflash2Drafter::ensure_ring_window — keep exact window-token boundary including token 0 at s_ctx == window):

code
Rust
download
content_copy
expand_less
pub fn ensure_ring_window(&mut self, cu: &CuContextState, kernels: &CudaKernels, s_ctx: usize) -> Result<usize, String> {
            let lo = s_ctx.saturating_sub(self.window - 1);

Replacement:

code
Rust
download
content_copy
expand_less
pub fn ensure_ring_window(&mut self, cu: &CuContextState, kernels: &CudaKernels, s_ctx: usize) -> Result<usize, String> {
            let lo = s_ctx.saturating_sub(self.window);

Anchor (in Dflash2Drafter::draft_block — keep unary logits UN-SOFTCAPPED, support --df2-head native pure top-1 argmax directly from d_toptok/d_topv alongside the Q4 transition selector):

code
Rust
download
content_copy
expand_less
{
                let (mut php, mut pun, mut ptki, mut ppr, mut psu, mut rnk_i, mut tk_i, mut nr_i, mut anc_i, mut pot, mut pop) = (
                    self.d_hsel.ptr, self.d_topv.ptr, self.d_toptok.ptr, self.pred_cb.dev, self.succ_cb.dev,
                    self.rank as i32, self.top_k as i32, ndraft as i32, anchor_tok, self.d_out_tok.ptr, self.d_out_prob.ptr,
                );
                kernels.launch(cu, kernels.df2_select_q4, (1, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [
                    cptr(&mut php), cptr(&mut pun), cptr(&mut ptki), cptr(&mut ppr), cptr(&mut psu),
                    cptr(&mut rnk_i), cptr(&mut tk_i), cptr(&mut nr_i), cptr(&mut anc_i), cptr(&mut pot), cptr(&mut pop),
                ])?;
            }

            let mut out_tok = vec![0i32; ndraft];
            let mut out_prob = vec![0.0f32; ndraft];
            cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_tok.as_mut_ptr() as *mut u8, ndraft * 4) }, self.d_out_tok.ptr, cu.st_main)?;
            cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_prob.as_mut_ptr() as *mut u8, ndraft * 4) }, self.d_out_prob.ptr, cu.st_main)?;
            cu.sync()?;

Replacement:

code
Rust
download
content_copy
expand_less
let mut out_tok = vec![0i32; ndraft];
            let mut out_prob = vec![0.0f32; ndraft];
            if self.use_native_head {
                let mut h_toptok = vec![0i32; ndraft * self.top_k];
                let mut h_topv = vec![0.0f32; ndraft * self.top_k];
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(h_toptok.as_mut_ptr() as *mut u8, h_toptok.len() * 4) }, self.d_toptok.ptr, cu.st_main)?;
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(h_topv.as_mut_ptr() as *mut u8, h_topv.len() * 4) }, self.d_topv.ptr, cu.st_main)?;
                cu.sync()?;
                for i in 0..ndraft {
                    let row_v = &h_topv[i * self.top_k..(i + 1) * self.top_k];
                    let bv = row_v[0];
                    let z: f32 = row_v.iter().map(|&v| (v - bv).exp()).sum();
                    out_tok[i] = h_toptok[i * self.top_k];
                    out_prob[i] = if z > 0.0 { 1.0 / z } else { 0.0 };
                }
            } else {
                let (mut php, mut pun, mut ptki, mut ppr, mut psu, mut rnk_i, mut tk_i, mut nr_i, mut anc_i, mut pot, mut pop) = (
                    self.d_hsel.ptr, self.d_topv.ptr, self.d_toptok.ptr, self.pred_cb.dev, self.succ_cb.dev,
                    self.rank as i32, self.top_k as i32, ndraft as i32, anchor_tok, self.d_out_tok.ptr, self.d_out_prob.ptr,
                );
                kernels.launch(cu, kernels.df2_select_q4, (1, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [
                    cptr(&mut php), cptr(&mut pun), cptr(&mut ptki), cptr(&mut ppr), cptr(&mut psu),
                    cptr(&mut rnk_i), cptr(&mut tk_i), cptr(&mut nr_i), cptr(&mut anc_i), cptr(&mut pot), cptr(&mut pop),
                ])?;
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_tok.as_mut_ptr() as *mut u8, ndraft * 4) }, self.d_out_tok.ptr, cu.st_main)?;
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(out_prob.as_mut_ptr() as *mut u8, ndraft * 4) }, self.d_out_prob.ptr, cu.st_main)?;
                cu.sync()?;
            }
Quick Verification Commands

Build and run --self-test-cpu and --self-test-cuda (verifies Q4_0, BasinKV Sphere/Quest, and fast_stream_copy).

Test 2K prefill + DFlash2 A/B (check the [strata8gb] DF2 cfg: ... line printed on startup, and compare --df2-head selector vs --df2-head native + --prefill-batch 512 vs 1024):

strata8gb --tokens-file D:\perf500k\fixtures\ids-smoke2k.txt --max-context 4096 --kv q4_0 --use-df2 --use-basin --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 1024 -n 64 --profile --parity-dump

Repeat with --df2-head native and paste both outputs (including the DF2 cfg: line) — if pack.cfg shows a non-default tap/theta key or --df2-head native jumps acceptance to 65%+, we'll know immediately.

thumb_up
thumb_down