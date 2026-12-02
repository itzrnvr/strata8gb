more_vert

Continuing directly from for m in at the end of dot_q5_0_q8_0_1row_c:

code
Rust
download
content_copy
expand_less
for m in 0..COLS {
            out[m] = hsum256_ps(acc[m]);
        }
    }

    #[inline(always)]
    pub fn gemv_1row_cols_cpu(
        ty: GgmlType,
        n_in: usize,
        w_row: &[u8],
        ys: &[*const u8],
        qrb: usize,
        out: &mut [f32],
        use_avx2: bool,
    ) {
        let mut off = 0usize;
        while off < ys.len() {
            let take = (ys.len() - off).min(5);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && matches!(ty, GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0) {
                let mut yp = [ptr::null::<u8>(); 5];
                for m in 0..take { yp[m] = ys[off + m]; }
                let mut o5 = [0.0f32; 5];
                unsafe {
                    match (ty, take) {
                        (GgmlType::IQ3_S, 1) => dot_iq3_s_q8_K_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 2) => dot_iq3_s_q8_K_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 3) => dot_iq3_s_q8_K_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 4) => dot_iq3_s_q8_K_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, _) => dot_iq3_s_q8_K_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 1) => dot_iq4_nl_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 2) => dot_iq4_nl_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 3) => dot_iq4_nl_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 4) => dot_iq4_nl_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, _) => dot_iq4_nl_q8_0_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 1) => dot_q5_0_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 2) => dot_q5_0_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 3) => dot_q5_0_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 4) => dot_q5_0_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, _) => dot_q5_0_q8_0_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        _ => unreachable!(),
                    }
                }
                for m in 0..take { out[off + m] = o5[m]; }
                off += take;
                continue;
            }
            for m in 0..take {
                let ysl = unsafe { std::slice::from_raw_parts(ys[off + m], qrb) };
                out[off + m] = dot_scalar(ty, n_in, w_row, ysl);
            }
            off += take;
        }
    }

Anchor (in HybridMoECache::new -> bell_handle startup):

code
Rust
download
content_copy
expand_less
let bell_handle = Some(std::thread::spawn(move || {
                let _ = quant::f16_lut_ptr();

Replacement:

code
Rust
download
content_copy
expand_less
let bell_handle = Some(std::thread::spawn(move || {
                let _ = quant::f16_lut_ptr();
                let _ = quant::iq3_luts();

Anchor (in HybridMoECache::new -> bell_handle Barrier 1 & Barrier 2):

code
Rust
download
content_copy
expand_less
// Barrier 1: Grouped 4-row L1D-strip gate_up + SiTU + in-place parallel Q8_0 quant
                    let t_gu = if do_p { Some(Instant::now()) } else { None };
                    pool.run(|tid, nt| {
                        let b32 = n_ff / 32;
                        let r0 = (tid * b32 / nt) * 32;
                        let r1 = if tid + 1 == nt { n_ff } else { ((tid + 1) * b32 / nt) * 32 };
                        if r0 >= r1 {
                            return;
                        }
                        let ha = unsafe { std::slice::from_raw_parts_mut(h_all_addr as *mut f32, nj * n_ff) };
                        let aqa = unsafe { std::slice::from_raw_parts_mut(aq_all_addr as *mut u8, nj * qrb_dn) };
                        let mut g2 = [0.0f32; 2];
                        let mut u2 = [0.0f32; 2];
                        let mut g_col = [0.0f32; 8];
                        let mut u_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        for u in 0..n_uniq {
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                            if gl == 1 {
                                let j = grp_jobs[u][0];
                                let row = rows_arr[j] as usize;
                                let xq_r = &xq_ref[row * qrb_in..(row + 1) * qrb_in];
                                let mut rr = r0;
                                while rr < r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 2) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 2) * rb_gu_row];
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, gw, rb_gu_row, xq_r, &mut g2, use_avx2);
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, uw, rb_gu_row, xq_r, &mut u2, use_avx2);
                                    ha[j * n_ff + rr] = quant::situ(g2[0], u2[0], situ_beta, situ_lb);
                                    ha[j * n_ff + rr + 1] = quant::situ(g2[1], u2[1], situ_beta, situ_lb);
                                    rr += 2;
                                }
                            } else {
                                for m in 0..gl {
                                    let row = rows_arr[grp_jobs[u][m]] as usize;
                                    ys[m] = xq_ref[row * qrb_in..].as_ptr();
                                }
                                for rr in r0..r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 1) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 1) * rb_gu_row];
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, gw, &ys[..gl], qrb_in, &mut g_col[..gl], use_avx2);
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, uw, &ys[..gl], qrb_in, &mut u_col[..gl], use_avx2);
                                    for m in 0..gl {
                                        ha[grp_jobs[u][m] * n_ff + rr] = quant::situ(g_col[m], u_col[m], situ_beta, situ_lb);
                                    }
                                }
                            }
                            if dn_is_q8_0 {
                                let q0 = (r0 / 32) * 34;
                                let q1 = (r1 / 32) * 34;
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    quant::quantize_row_q8_0(
                                        &ha[j * n_ff + r0..j * n_ff + r1],
                                        &mut aqa[j * qrb_dn + q0..j * qrb_dn + q1],
                                    );
                                }
                            }
                        }
                    });
                    let gu_us = t_gu.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let t_q1 = if do_p { Some(Instant::now()) } else { None };
                    if !dn_is_q8_0 {
                        for j in 0..nj {
                            quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                        }
                    }
                    let q_dn_us = t_q1.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    // Barrier 2: Decode-once multi-col down projection (zero heap allocs, cache-line aligned)
                    let t_dn = if do_p { Some(Instant::now()) } else { None };
                    let rb_dn_row = dn_ty.row_bytes(n_ff);
                    pool.run(|tid, nt| {
                        let b16 = n_embd / 16;
                        let r0 = (tid * b16 / nt) * 16;
                        let r1 = if tid + 1 == nt { n_embd } else { ((tid + 1) * b16 / nt) * 16 };
                        if r0 >= r1 {
                            return;
                        }
                        let aqa = unsafe { std::slice::from_raw_parts(aq_all_addr as *const u8, nj * qrb_dn) };
                        let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr_mut as *mut f32, nr * n_embd) };
                        let mut d4 = [0.0f32; 4];
                        let mut d_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        for u in 0..n_uniq {
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                            if gl == 1 {
                                let j = grp_jobs[u][0];
                                let wgt = wgts[j];
                                let row = rows_arr[j] as usize;
                                let aq_sl = &aqa[j * qrb_dn..(j + 1) * qrb_dn];
                                let mut rr = r0;
                                while rr < r1 {
                                    let dw = &dn_sl[rr * rb_dn_row..(rr + 4) * rb_dn_row];
                                    quant::gemv_4rows_cpu(dn_ty, n_ff, dw, rb_dn_row, aq_sl, &mut d4, use_avx2);
                                    let dst = &mut hy_m[row * n_embd + rr..row * n_embd + rr + 4];
                                    dst[0] += wgt * d4[0];
                                    dst[1] += wgt * d4[1];
                                    dst[2] += wgt * d4[2];
                                    dst[3] += wgt * d4[3];
                                    rr += 4;
                                }
                            } else {
                                for m in 0..gl {
                                    ys[m] = aqa[grp_jobs[u][m] * qrb_dn..].as_ptr();
                                }
                                for rr in r0..r1 {
                                    let dw = &dn_sl[rr * rb_dn_row..(rr + 1) * rb_dn_row];
                                    quant::gemv_1row_cols_cpu(dn_ty, n_ff, dw, &ys[..gl], qrb_dn, &mut d_col[..gl], use_avx2);
                                    for m in 0..gl {
                                        let j = grp_jobs[u][m];
                                        hy_m[rows_arr[j] as usize * n_embd + rr] += wgts[j] * d_col[m];
                                    }
                                }
                            }
                        }
                    });

Replacement:

code
Rust
download
content_copy
expand_less
// Barrier 1: Dynamic atomic work-stealing over 32-row tiles (eliminates 36/11 & SMT stragglers)
                    let t_gu = if do_p { Some(Instant::now()) } else { None };
                    let tiles_gu = n_ff / 32;
                    let total_gu_tasks = n_uniq * tiles_gu;
                    let next_gu = AtomicUsize::new(0);
                    pool.run(|_tid, _nt| {
                        let ha = unsafe { std::slice::from_raw_parts_mut(h_all_addr as *mut f32, nj * n_ff) };
                        let aqa = unsafe { std::slice::from_raw_parts_mut(aq_all_addr as *mut u8, nj * qrb_dn) };
                        let mut g2 = [0.0f32; 2];
                        let mut u2 = [0.0f32; 2];
                        let mut g_col = [0.0f32; 8];
                        let mut u_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        loop {
                            let task = next_gu.fetch_add(1, AtomicOrd::Relaxed);
                            if task >= total_gu_tasks { break; }
                            let u = task / tiles_gu;
                            let t_blk = task % tiles_gu;
                            let r0 = t_blk * 32;
                            let r1 = r0 + 32;
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                            if gl == 1 {
                                let j = grp_jobs[u][0];
                                let row = rows_arr[j] as usize;
                                let xq_r = &xq_ref[row * qrb_in..(row + 1) * qrb_in];
                                let mut rr = r0;
                                while rr < r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 2) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 2) * rb_gu_row];
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, gw, rb_gu_row, xq_r, &mut g2, use_avx2);
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, uw, rb_gu_row, xq_r, &mut u2, use_avx2);
                                    ha[j * n_ff + rr] = quant::situ(g2[0], u2[0], situ_beta, situ_lb);
                                    ha[j * n_ff + rr + 1] = quant::situ(g2[1], u2[1], situ_beta, situ_lb);
                                    rr += 2;
                                }
                            } else {
                                for m in 0..gl {
                                    ys[m] = xq_ref[rows_arr[grp_jobs[u][m]] as usize * qrb_in..].as_ptr();
                                }
                                for rr in r0..r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 1) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 1) * rb_gu_row];
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, gw, &ys[..gl], qrb_in, &mut g_col[..gl], use_avx2);
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, uw, &ys[..gl], qrb_in, &mut u_col[..gl], use_avx2);
                                    for m in 0..gl {
                                        ha[grp_jobs[u][m] * n_ff + rr] = quant::situ(g_col[m], u_col[m], situ_beta, situ_lb);
                                    }
                                }
                            }
                            if dn_is_q8_0 {
                                let q0 = t_blk * 34;
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    quant::quantize_row_q8_0(&ha[j * n_ff + r0..j * n_ff + r1], &mut aqa[j * qrb_dn + q0..j * qrb_dn + q0 + 34]);
                                }
                            }
                        }
                    });
                    let gu_us = t_gu.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let t_q1 = if do_p { Some(Instant::now()) } else { None };
                    if !dn_is_q8_0 {
                        for j in 0..nj {
                            quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                        }
                    }
                    let q_dn_us = t_q1.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    // Barrier 2: Dynamic atomic work-stealing over 32-row (128B cache-line-aligned) output tiles
                    let t_dn = if do_p { Some(Instant::now()) } else { None };
                    let rb_dn_row = dn_ty.row_bytes(n_ff);
                    let tiles_dn = n_embd / 32;
                    let next_dn = AtomicUsize::new(0);
                    pool.run(|_tid, _nt| {
                        let aqa = unsafe { std::slice::from_raw_parts(aq_all_addr as *const u8, nj * qrb_dn) };
                        let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr_mut as *mut f32, nr * n_embd) };
                        let mut d4 = [0.0f32; 4];
                        let mut d_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        loop {
                            let tile = next_dn.fetch_add(1, AtomicOrd::Relaxed);
                            if tile >= tiles_dn { break; }
                            let r0 = tile * 32;
                            let r1 = r0 + 32;
                            for u in 0..n_uniq {
                                let eid = uniq_e[u];
                                let gl = grp_len[u];
                                let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                                if gl == 1 {
                                    let j = grp_jobs[u][0];
                                    let wgt = wgts[j];
                                    let row = rows_arr[j] as usize;
                                    let aq_sl = &aqa[j * qrb_dn..(j + 1) * qrb_dn];
                                    let mut rr = r0;
                                    while rr < r1 {
                                        let dw = &dn_sl[rr * rb_dn_row..(rr + 4) * rb_dn_row];
                                        quant::gemv_4rows_cpu(dn_ty, n_ff, dw, rb_dn_row, aq_sl, &mut d4, use_avx2);
                                        let dst = &mut hy_m[row * n_embd + rr..row * n_embd + rr + 4];
                                        dst[0] += wgt * d4[0];
                                        dst[1] += wgt * d4[1];
                                        dst[2] += wgt * d4[2];
                                        dst[3] += wgt * d4[3];
                                        rr += 4;
                                    }
                                } else {
                                    for m in 0..gl { ys[m] = aqa[grp_jobs[u][m] * qrb_dn..].as_ptr(); }
                                    for rr in r0..r1 {
                                        let dw = &dn_sl[rr * rb_dn_row..(rr + 1) * rb_dn_row];
                                        quant::gemv_1row_cols_cpu(dn_ty, n_ff, dw, &ys[..gl], qrb_dn, &mut d_col[..gl], use_avx2);
                                        for m in 0..gl {
                                            let j = grp_jobs[u][m];
                                            hy_m[rows_arr[j] as usize * n_embd + rr] += wgts[j] * d_col[m];
                                        }
                                    }
                                }
                            }
                        }
                    });
Edit 2 (~4.5–5.5 ms/tok expected gain): Tight IQ4_NL Core Slot Sizing (3.60 vs 3.92 MiB) + vram_reserve_mib: 192 + Conditional d_conv_snap

Mechanism: Stops padding all 1,130 core IQ3_S/IQ4_NL slots to L0..5's Q5_0 size (+~104 free GPU experts from 375 MiB reclaimed VRAM) and trims vram_reserve_mib to 192 MiB (+~53 more slots), raising core residency from ~73% to ~84% and cutting core CPU misses by ~38%.

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
vram_reserve_mib: 384,
                threads: 11,

Replacement:

code
Rust
download
content_copy
expand_less
vram_reserve_mib: 192,
                threads: 11,

Anchor (in HybridMoECache::new):

code
Rust
download
content_copy
expand_less
let max_gu = layers.iter().map(|l| l.gu_exp_bytes).max().unwrap_or(2_280_960);
            let max_dn = layers.iter().map(|l| l.dn_exp_bytes).max().unwrap_or(1_824_768);
            let slot_stride = (max_gu + max_dn + 255) & !255;

Replacement:

code
Rust
download
content_copy
expand_less
let core_stride = (spec.loop_start..spec.loop_end)
                .map(|il| (layers[il].gu_exp_bytes + layers[il].dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(3_774_208);
            let max_stride = layers
                .iter()
                .map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(core_stride);
            let slot_stride = core_stride;

Anchor (in HybridMoECache::new):

code
Rust
download
content_copy
expand_less
let mut layer_gpu_count = vec![0usize; spec.n_layer];
            let swap_pin = PinnedAlloc::new(cu, slot_stride)?;

Replacement:

code
Rust
download
content_copy
expand_less
let mut layer_gpu_count = vec![0usize; spec.n_layer];
            let swap_pin = PinnedAlloc::new(cu, max_stride)?;

Anchor (in HybridMoECache::new -> 'fill_outer_rr):

code
Rust
download
content_copy
expand_less
'fill_outer_rr: for e in 0..spec.n_expert {
                for &il in &layer_order[(spec.loop_end - spec.loop_start)..] {
                    if cur_slot >= n_slots {
                        break 'fill_outer_rr;
                    }
                    let lw = &layers[il];

Replacement:

code
Rust
download
content_copy
expand_less
'fill_outer_rr: for e in 0..spec.n_expert {
                for &il in &layer_order[(spec.loop_end - spec.loop_start)..] {
                    if cur_slot >= n_slots {
                        break 'fill_outer_rr;
                    }
                    let lw = &layers[il];
                    if lw.gu_exp_bytes + lw.dn_exp_bytes > slot_stride { continue; }

Anchor (in HybridMoECache::maybe_swap_hot):

code
Rust
download
content_copy
expand_less
for il in 0..spec.n_layer {
                    let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                    for e in 0..spec.n_expert {

Replacement:

code
Rust
download
content_copy
expand_less
for il in 0..spec.n_layer {
                    if layers[il].gu_exp_bytes + layers[il].dn_exp_bytes > self.slot_stride { continue; }
                    let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                    for e in 0..spec.n_expert {

Anchor (in InklingEngine::new — allocate d_conv_snap only when drafter is enabled):

code
Rust
download
content_copy
expand_less
let d_conv_states = GpuAlloc::zero(&cu, visits.len() * conv_visit_stride_bytes)?;
            let d_conv_snap = Some(GpuAlloc::zero(&cu, max_rows * visits.len() * conv_visit_stride_bytes)?);

Replacement:

code
Rust
download
content_copy
expand_less
let d_conv_states = GpuAlloc::zero(&cu, visits.len() * conv_visit_stride_bytes)?;
            let d_conv_snap = if opts.draft_model.is_some() {
                Some(GpuAlloc::zero(&cu, max_rows * visits.len() * conv_visit_stride_bytes)?)
            } else {
                None
            };
Edit 3 (~1.5–3.5 ms/tok on no-DF2, ~0.8–1.5 ms/tok on DF2): Fuse ink_control3_gate + rms_norm + quantize_q8_1 (96 Fewer Launches!) + Coalesced route_rows_ring PCIe Writes + self_test_cpu Multi-Col Parity Check

Mechanism: Fuses loop-controller gating, RMSNorm, and Q8_1 quantization into ink_control3_gate_rms_q8_kernel (eliminating 96 launches and 96 d_cur_buf VRAM roundtrips per forward pass) and stages bell->e/w/row in shared memory for parallel burst PCIe writes.

Anchor (in mod cuda_src -> CtrlKernelArgs):

code
Rust
download
content_copy
expand_less
pub count: i32,
        pub n_embd: i32,
        pub rank: i32,
        pub bf16: i32,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub count: i32,
        pub n_embd: i32,
        pub rank: i32,
        pub bf16: i32,
        pub norm_w: [u64; 3],
        pub norm_out: [u64; 3],
        pub q8_out: [u64; 3],
        pub eps: f32,
        pub pad: i32,
    }

Anchor (in CUDA_KERNEL_INKLING -> CtrlKernelArgs):

code
Cuda
download
content_copy
expand_less
int count;
    int n_embd;
    int rank;
    int bf16;
};

Replacement:

code
Cuda
download
content_copy
expand_less
int count;
    int n_embd;
    int rank;
    int bf16;
    uint64_t norm_w[3];
    uint64_t norm_out[3];
    uint64_t q8_out[3];
    float eps;
    int pad;
};

Anchor (in CUDA_KERNEL_INKLING, end of ink_control3_gate_kernel):

code
Cuda
download
content_copy
expand_less
(