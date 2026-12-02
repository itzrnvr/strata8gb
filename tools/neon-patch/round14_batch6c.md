edit
more_vert

Here is the single complete, self-contained Anchor/Replacement pair for Step 7 of eval_rows, covering the full if rows > 8 { ... } else { ... } block through its closing brace right before // 8) ffn_post_conv.

Mechanism: Routes rows > 8 (prefill) through ping-pong pinned PCIe DMA (st_swap → d_stream_exp[0/1]) + Ampere FP16 Tensor Core GEMMs (moe_gather_f16 → dequant_to_f16 → gemm_f16_f32 → situ_to_f16 → dequant_to_f16 → gemm_f16_f32 → moe_scatter_add) with zero tail-skip during prefill, while keeping the entire else (rows <= 8 decode/verify async doorbell + --profile events) intact.

Anchor (in InklingEngine::eval_rows, Step 7):

code
Rust
download
content_copy
expand_less
if rows > 8 {
                    let count_i = (rows * self.spec.n_used) as i32;
                    let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e, mut p_ids, mut p_rw, mut p_us) = (
                        self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, self.spec.n_used as i32, rows as i32,
                        lw.exp_probs_b.gpu.ptr, self.spec.w_scale, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_uses[il].ptr,
                    );
                    self.kernels.launch(
                        &self.cu, self.kernels.route_rows_only, (rows as u32, 1, 1), (32, 1, 1), 0, self.cu.st_main,
                        &mut [cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e), cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_us)],
                    )?;
                    unsafe {
                        self.cu.api.ck((self.cu.api.cu_event_record)(self.cu.ev_swap, self.cu.st_main), "ev_swap")?;
                        self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_swap, self.cu.ev_swap, 0), "wait_ev_swap")?;
                    }
                    let has_gpu_exps = self.moe.layer_gpu_count[il] > 0;
                    if has_gpu_exps {
                        let grid_g = (count_i as u32).min(256);
                        let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                            (self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.spec.n_used as i32, count_i, self.spec.n_expert as i32, self.scratch.d_moe_groups.ptr);
                        self.kernels.launch(&self.cu, self.kernels.moe_group_gpu, (1, 1, 1), (32, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)])?;
                        let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                            (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, n_embd as i32, (2 * n_ff) as i32, 0i32);
                        self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((2 * n_ff + 3) / 4) as u32, grid_g, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)])?;
                        let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                            (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                        self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, count_i as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)])?;
                        self.cu.memset_zero_async(self.scratch.d_moe_dn_y.ptr, (count_i as usize) * n_embd * 4, self.cu.st_main)?;
                        let (mut t_dn, mut p_ds, mut p_g2, mut p_sq8_2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                            (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, n_ff as i32, n_embd as i32, 1i32);
                        self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((n_embd + 3) / 4) as u32, grid_g, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)])?;
                    }
                    self.cu.kick();
                    let mut h_ids = vec![0i32; count_i as usize];
                    let mut h_wts = vec![0.0f32; count_i as usize];
                    let mut h_x = vec![0.0f32; rows * n_embd];
                    self.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(h_ids.as_mut_ptr() as *mut u8, h_ids.len() * 4) }, self.scratch.d_moe_ids.ptr, self.cu.st_swap)?;
                    self.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(h_wts.as_mut_ptr() as *mut u8, h_wts.len() * 4) }, self.scratch.d_moe_w.ptr, self.cu.st_swap)?;
                    self.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(h_x.as_mut_ptr() as *mut u8, h_x.len() * 4) }, self.scratch.d_x_norm[0].ptr, self.cu.st_swap)?;
                    self.cu.sync_swap()?;
                    let mut h_y = vec![0.0f32; rows * n_embd];
                    let has_cpu = self.moe.run_prefill_cpu_moe(&self.spec, lw, il, rows, &h_ids, &h_wts, &h_x, skip_from as usize, &mut h_y);
                    if has_cpu {
                        self.cu.htod_async(self.scratch.d_hy_prefill.ptr, unsafe { std::slice::from_raw_parts(h_y.as_ptr() as *const u8, h_y.len() * 4) }, self.cu.st_main)?;
                    }
                    let (mut p_mo, mut p_rw2, mut p_hy, mut p_acc, mut ne_a, mut nu_a, mut nr_a) = (
                        if has_gpu_exps { self.scratch.d_moe_dn_y.ptr } else { 0u64 },
                        self.scratch.d_moe_w.ptr,
                        if has_cpu { self.scratch.d_hy_prefill.ptr } else { 0u64 },
                        self.scratch.d_delta.ptr, n_embd as i32, self.spec.n_used as i32, rows as i32,
                    );
                    self.kernels.launch(&self.cu, self.kernels.moe_sum_add_prefill, ((((rows * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_mo), cptr(&mut p_rw2), cptr(&mut p_hy), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a), cptr(&mut nr_a)])?;
                } else {
                {
                    let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e) =
                        (self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, self.spec.n_used as i32, rows as i32, lw.exp_probs_b.gpu.ptr, self.spec.w_scale);
                    let (mut p_ids, mut p_rw, mut p_sl, mut sf_i, mut ly_i, mut p_xm2, mut p_hxp, mut ne_m) =
                        (self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_gu_slots[il].ptr, skip_from, il as i32, self.scratch.d_x_norm[0].ptr, self.moe.hx_pin.dev, n_embd as i32);
                    let (mut p_bl, mut p_sq, mut p_us) = (self.moe.bell_pin.dev, self.moe.d_seq.ptr, self.moe.d_uses[il].ptr);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.route_rows_ring,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e),
                            cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_sl), cptr(&mut sf_i), cptr(&mut ly_i),
                            cptr(&mut p_xm2), cptr(&mut p_hxp), cptr(&mut ne_m), cptr(&mut p_bl), cptr(&mut p_sq), cptr(&mut p_us),
                        ],
                    )?;
                }
                if v_idx == 0 || (v_idx & 3) == 3 {
                    self.cu.kick();
                }
                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 3];
                    self.cu.record_event(ev)?;
                }
                let count_i = (rows * self.spec.n_used) as i32;
                let has_gpu_exps = self.moe.layer_gpu_count[il] > 0;
                {
                    if has_gpu_exps {
                        if rows > 1 {
                            let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                                (self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.spec.n_used as i32, count_i, self.spec.n_expert as i32, self.scratch.d_moe_groups.ptr);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_group_gpu,
                                (1, 1, 1),
                                (32, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)],
                            )?;
                            let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, n_embd as i32, (2 * n_ff) as i32, 0i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_grouped_mmvq,
                                (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)],
                            )?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.situ_rows,
                                (1, count_i as u32, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
                            )?;
                            self.cu.memset_zero_async(self.scratch.d_moe_dn_y.ptr, (count_i as usize) * n_embd * 4, self.cu.st_main)?;
                            let (mut t_dn, mut p_ds, mut p_g2, mut p_sq8_2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, n_ff as i32, n_embd as i32, 1i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_grouped_mmvq,
                                (((n_embd + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)],
                            )?;
                        } else {
                            let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, self.spec.n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, self.spec.n_expert as i32, 0i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_ids_mmvq,
                                (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy),
                                    cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_0),
                                ],
                            )?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.situ_rows,
                                (1, count_i as u32, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
                            )?;
                            let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, self.spec.n_expert as i32, 1i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_ids_mmvq,
                                (((n_embd + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                                    cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_1),
                                ],
                            )?;
                        }
                    }
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 4];
                        self.cu.record_event(ev)?;
                    }
                    let (mut p_dy2, mut p_rw2, mut p_acc, mut ne_a, mut nu_a, mut nr_a, mut p_bl2, mut p_sq2, mut p_hy2) = (
                        if has_gpu_exps { self.scratch.d_moe_dn_y.ptr } else { 0u64 },
                        self.scratch.d_moe_w.ptr,
                        self.scratch.d_delta.ptr,
                        n_embd as i32,
                        self.spec.n_used as i32,
                        rows as i32,
                        self.moe.bell_pin.dev,
                        self.moe.d_seq.ptr,
                        self.moe.hy_pin.dev,
                    );
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.bell_sum_add,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut p_dy2), cptr(&mut p_rw2), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a),
                            cptr(&mut nr_a), cptr(&mut p_bl2), cptr(&mut p_sq2), cptr(&mut p_hy2),
                        ],
                    )?;
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 5];
                        self.cu.record_event(ev)?;
                    }
                }
                }

Replacement:

code
Rust
download
content_copy
expand_less
if rows > 8 {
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

                    // Group all picks by expert (NEVER apply tail_skip during prefill!)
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
                    }

                    let (gu_len, dn_len) = (lw.gu_exp_bytes, lw.dn_exp_bytes);
                    let (gu_ty_i, dn_ty_i) = (lw.gu_ty as i32, lw.dn_ty as i32);
                    let (gu_host, dn_host) = (lw.gu_host_ptr, lw.dn_host_ptr);
                    let (beta_s, lb_s) = (self.spec.situ_beta, self.spec.situ_lb);
                    let mut ev_dma = [ptr::null_mut(); 2];
                    let mut ev_cmp = [ptr::null_mut(); 2];
                    if !miss_list.is_empty() {
                        unsafe {
                            for b in 0..2 {
                                self.cu.api.ck((self.cu.api.cu_event_create)(&mut ev_dma[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pd")?;
                                self.cu.api.ck((self.cu.api.cu_event_create)(&mut ev_cmp[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pc")?;
                            }
                        }
                        let e0 = miss_list[0].0;
                        let gu_b = unsafe { std::slice::from_raw_parts((gu_host as *const u8).add(e0 * gu_len), gu_len) };
                        let dn_b = unsafe { std::slice::from_raw_parts((dn_host as *const u8).add(e0 * dn_len), dn_len) };
                        {
                            let st = self.moe.swap_pin.as_mut_slice();
                            st[..gu_len].copy_from_slice(gu_b);
                            st[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                        }
                        self.cu.htod_async(self.scratch.d_stream_exp[0].ptr, &self.moe.swap_pin.as_slice()[..gu_len + dn_len], self.cu.st_swap)?;
                        unsafe {
                            self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[0], self.cu.st_swap), "ev_pd0")?;
                            let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                        }
                    }

                    macro_rules! run_exp_tc {
                        ($p_gu:expr, $p_dn:expr, $off:expr, $k:expr) => {{
                            let r_ptr = self.scratch.d_pf_rows.ptr + ($off * 4) as u64;
                            let w_ptr = self.scratch.d_pf_wts.ptr + ($off * 4) as u64;
                            let k_i = $k as i32;
                            let (mut px, mut pr, mut po, mut ni_g, mut kr_g) = (self.scratch.d_x_norm[0].ptr, r_ptr, self.scratch.d_x_f16.ptr, n_embd as i32, k_i);
                            self.kernels.launch(&self.cu, self.kernels.moe_gather_f16, (((($k * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pr), cptr(&mut po), cptr(&mut ni_g), cptr(&mut kr_g)])?;
                            let (mut w_in, mut w_out, mut t_i, mut ni_d, mut no_d) = ($p_gu, self.scratch.d_w_f16.ptr, gu_ty_i, n_embd as i32, (2 * n_ff) as i32);
                            self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, ((2 * n_ff) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut w_in), cptr(&mut w_out), cptr(&mut t_i), cptr(&mut ni_d), cptr(&mut no_d)])?;
                            self.cu.gemm_f16_f32((2 * n_ff) as i32, k_i, n_embd as i32, self.scratch.d_w_f16.ptr, self.scratch.d_x_f16.ptr, self.scratch.d_pf_gu_f32.ptr)?;
                            let (mut pgu, mut ps16, mut nff_i, mut kr_s, mut b_f, mut lb_f) = (self.scratch.d_pf_gu_f32.ptr, self.scratch.d_pf_situ_f16.ptr, n_ff as i32, k_i, beta_s, lb_s);
                            self.kernels.launch(&self.cu, self.kernels.situ_to_f16, (((($k * n_ff) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pgu), cptr(&mut ps16), cptr(&mut nff_i), cptr(&mut kr_s), cptr(&mut b_f), cptr(&mut lb_f)])?;
                            let (mut d_in, mut d_out, mut td_i, mut dni, mut dno) = ($p_dn, self.scratch.d_w_f16.ptr, dn_ty_i, n_ff as i32, n_embd as i32);
                            self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, (n_embd as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut d_in), cptr(&mut d_out), cptr(&mut td_i), cptr(&mut dni), cptr(&mut dno)])?;
                            self.cu.gemm_f16_f32(n_embd as i32, k_i, n_ff as i32, self.scratch.d_w_f16.ptr, self.scratch.d_pf_situ_f16.ptr, self.scratch.d_pf_dn_f32.ptr)?;
                            let (mut pdn, mut pr2, mut pw2, mut pdel, mut ne_s, mut kr_d) = (self.scratch.d_pf_dn_f32.ptr, r_ptr, w_ptr, self.scratch.d_delta.ptr, n_embd as i32, k_i);
                            self.kernels.launch(&self.cu, self.kernels.moe_scatter_add, (((($k * n_embd) + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pdn), cptr(&mut pr2), cptr(&mut pw2), cptr(&mut pdel), cptr(&mut ne_s), cptr(&mut kr_d)])?;
                        }};
                    }

                    for &(e, off_e, k_e) in &res_list {
                        run_exp_tc!(self.moe.h_gu_slots[il][e], self.moe.h_dn_slots[il][e], off_e, k_e);
                    }
                    for idx in 0..miss_list.len() {
                        let bank = idx & 1;
                        let nbank = bank ^ 1;
                        if idx + 1 < miss_list.len() {
                            if idx >= 1 {
                                unsafe { self.cu.api.ck((self.cu.api.cu_event_sync)(ev_cmp[nbank]), "ev_pc_s")?; }
                            }
                            let en = miss_list[idx + 1].0;
                            let gu_b = unsafe { std::slice::from_raw_parts((gu_host as *const u8).add(en * gu_len), gu_len) };
                            let dn_b = unsafe { std::slice::from_raw_parts((dn_host as *const u8).add(en * dn_len), dn_len) };
                            let pin = if nbank == 0 { &mut self.moe.swap_pin } else { &mut self.moe.swap_pin2 };
                            {
                                let st = pin.as_mut_slice();
                                st[..gu_len].copy_from_slice(gu_b);
                                st[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                            }
                            self.cu.htod_async(self.scratch.d_stream_exp[nbank].ptr, &pin.as_slice()[..gu_len + dn_len], self.cu.st_swap)?;
                            unsafe {
                                self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[nbank], self.cu.st_swap), "ev_pd_n")?;
                                let _ = (self.cu.api.cu_stream_query)(self.cu.st_swap);
                            }
                        }
                        unsafe { self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, ev_dma[bank], 0), "wait_pd")?; }
                        let p_gu = self.scratch.d_stream_exp[bank].ptr;
                        let (_, off_e, k_e) = miss_list[idx];
                        run_exp_tc!(p_gu, p_gu + gu_len as u64, off_e, k_e);
                        unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(ev_cmp[bank], self.cu.st_main), "ev_pc_r")?; }
                    }
                    if !miss_list.is_empty() {
                        unsafe {
                            for b in 0..2 {
                                let _ = (self.cu.api.cu_event_sync)(ev_cmp[b]);
                                let _ = (self.cu.api.cu_event_destroy)(ev_dma[b]);
                                let _ = (self.cu.api.cu_event_destroy)(ev_cmp[b]);
                            }
                        }
                    }
                } else {
                    {
                        let (mut p_rl, mut ne_e, mut nu_e, mut nr_e, mut p_bi, mut ws_e) =
                            (self.scratch.d_r_logits.ptr, self.spec.n_expert as i32, self.spec.n_used as i32, rows as i32, lw.exp_probs_b.gpu.ptr, self.spec.w_scale);
                        let (mut p_ids, mut p_rw, mut p_sl, mut sf_i, mut ly_i, mut p_xm2, mut p_hxp, mut ne_m) =
                            (self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_gu_slots[il].ptr, skip_from, il as i32, self.scratch.d_x_norm[0].ptr, self.moe.hx_pin.dev, n_embd as i32);
                        let (mut p_bl, mut p_sq, mut p_us) = (self.moe.bell_pin.dev, self.moe.d_seq.ptr, self.moe.d_uses[il].ptr);
                        self.kernels.launch(
                            &self.cu, self.kernels.route_rows_ring, (1, 1, 1), (256, 1, 1), 0, self.cu.st_main,
                            &mut [
                                cptr(&mut p_rl), cptr(&mut ne_e), cptr(&mut nu_e), cptr(&mut nr_e), cptr(&mut p_bi), cptr(&mut ws_e),
                                cptr(&mut p_ids), cptr(&mut p_rw), cptr(&mut p_sl), cptr(&mut sf_i), cptr(&mut ly_i),
                                cptr(&mut p_xm2), cptr(&mut p_hxp), cptr(&mut ne_m), cptr(&mut p_bl), cptr(&mut p_sq), cptr(&mut p_us),
                            ],
                        )?;
                    }
                    if v_idx == 0 || (v_idx & 3) == 3 { self.cu.kick(); }
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 3];
                        self.cu.record_event(ev)?;
                    }
                    let count_i = (rows * self.spec.n_used) as i32;
                    let has_gpu_exps = self.moe.layer_gpu_count[il] > 0;
                    if has_gpu_exps {
                        if rows > 1 {
                            let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                                (self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.spec.n_used as i32, count_i, self.spec.n_expert as i32, self.scratch.d_moe_groups.ptr);
                            self.kernels.launch(&self.cu, self.kernels.moe_group_gpu, (1, 1, 1), (32, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)])?;
                            let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, n_embd as i32, (2 * n_ff) as i32, 0i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)])?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, count_i as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)])?;
                            self.cu.memset_zero_async(self.scratch.d_moe_dn_y.ptr, (count_i as usize) * n_embd * 4, self.cu.st_main)?;
                            let (mut t_dn, mut p_ds, mut p_g2, mut p_sq8_2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, n_ff as i32, n_embd as i32, 1i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_grouped_mmvq, (((n_embd + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)])?;
                        } else {
                            let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, self.spec.n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, self.spec.n_expert as i32, 0i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_ids_mmvq, (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_0)])?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(&self.cu, self.kernels.situ_rows, (1, count_i as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)])?;
                            let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, self.spec.n_expert as i32, 1i32);
                            self.kernels.launch(&self.cu, self.kernels.moe_ids_mmvq, (((n_embd + 3) / 4) as u32, count_i as u32, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_1)])?;
                        }
                    }
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 4];
                        self.cu.record_event(ev)?;
                    }
                    let (mut p_dy2, mut p_rw2, mut p_acc, mut ne_a, mut nu_a, mut nr_a, mut p_bl2, mut p_sq2, mut p_hy2) = (
                        if has_gpu_exps { self.scratch.d_moe_dn_y.ptr } else { 0u64 },
                        self.scratch.d_moe_w.ptr, self.scratch.d_delta.ptr, n_embd as i32, self.spec.n_used as i32, rows as i32,
                        self.moe.bell_pin.dev, self.moe.d_seq.ptr, self.moe.hy_pin.dev,
                    );
                    self.kernels.launch(&self.cu, self.kernels.bell_sum_add, (1, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut p_dy2), cptr(&mut p_rw2), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a), cptr(&mut nr_a), cptr(&mut p_bl2), cptr(&mut p_sq2), cptr(&mut p_hy2)])?;
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 5];
                        self.cu.record_event(ev)?;
                    }
                }

Build, run --self-test-cpu / --self-test-cuda, then run the 2K ids-smoke2k.txt check with --prefill-batch 256 --profile --parity-dump and paste the numbers back!

thumb_up
thumb_down