edit
more_vert
Why 128-Row Prefill Was Still ~52 tok/s (2.44 s / chunk)

Three compounding costs dominated the 1-expert-at-a-time streaming design:

Per-expert WDDM cross-stream syncs (~1.35 s/chunk): 2,712 non-resident experts × 1 cu_event_sync + cu_stream_wait_event per expert paid ~500 µs WDDM scheduling overhead per expert.

Single-threaded 9.8 GB memcpy (~0.65 s/chunk): Copying each 3.6 MB expert into swap_pin on 1 thread ran at ~12–15 GB/s instead of full 45 GB/s DDR5.

43,000 kernel launches/chunk (~0.43 s/chunk): 7 GPU ops × 6,144 experts (including 6,144 separate moe_gather_f16 launches) at ~10 µs/launch.

Batch 7 — 8-Expert-Bank Ping-Pong PCIe Streaming + 11-Thread Parallel Pinned Copy + 1-Launch Layer-Wide Gather + 256/512-Row Prefill + Prefill --profile Timer
Edit 1 — Add Prefill Phase Breakdown to --profile & Lift --prefill-batch Default to 256 (Cap 512)

Mechanism: Extends ProfileStats and print_profile() with per-phase prefill wall timers (dense+attn, route+pack, res_moe, miss_copy, miss_dma+tc, df2_feed, swaps, plus cublas_active), and raises default --prefill-batch to 256 (max 512) so 2K prefill makes only 4–8 sweeps over uncached experts instead of 16.

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 128,
                parity_dump: false,

Replacement:

code
Rust
download
content_copy
expand_less
tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 256,
                parity_dump: false,

Anchor (in ProfileStats):

code
Rust
download
content_copy
expand_less
pub sample_ms: f64,
        pub decode_wall_ms: f64,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub sample_ms: f64,
        pub decode_wall_ms: f64,
        pub pf_tokens: usize,
        pub pf_chunks: usize,
        pub pf_wall_ms: f64,
        pub pf_route_pack_ms: f64,
        pub pf_res_moe_ms: f64,
        pub pf_miss_copy_ms: f64,
        pub pf_miss_dma_cmp_ms: f64,
        pub pf_df2_feed_ms: f64,
        pub pf_swap_ms: f64,
    }

Anchor (in InklingEngine::print_profile):

code
Rust
download
content_copy
expand_less
eprintln!("\n=== strata8gb --profile ({} decode tokens, {} eval_rows calls) ===", p.decode_tokens, p.eval_calls);

Replacement:

code
Rust
download
content_copy
expand_less
if p.pf_tokens > 0 {
                let pf_other = (p.pf_wall_ms - p.pf_route_pack_ms - p.pf_res_moe_ms - p.pf_miss_copy_ms - p.pf_miss_dma_cmp_ms - p.pf_df2_feed_ms - p.pf_swap_ms).max(0.0);
                eprintln!("\n=== strata8gb --profile PREFILL ({} tok, {} chunks, batch={}, cublas={}) ===",
                    p.pf_tokens, p.pf_chunks, self.scratch.max_rows, !self.cu.cublas.is_null());
                eprintln!("  Prefill total     : {:7.1} ms ({:.1} tok/s)", p.pf_wall_ms, 1000.0 * p.pf_tokens as f64 / p.pf_wall_ms.max(1e-6));
                eprintln!("    dense+attn+conv : {:7.1} ms | route+pack: {:6.1} ms", pf_other, p.pf_route_pack_ms);
                eprintln!("    res_moe (GPU)   : {:7.1} ms | miss_copy (11T): {:6.1} ms | miss_dma+TC: {:6.1} ms",
                    p.pf_res_moe_ms, p.pf_miss_copy_ms, p.pf_miss_dma_cmp_ms);
                eprintln!("    df2_feed        : {:7.1} ms | post_swaps: {:6.1} ms", p.pf_df2_feed_ms, p.pf_swap_ms);
            }
            eprintln!("\n=== strata8gb --profile DECODE ({} decode tokens, {} eval_rows calls) ===", p.decode_tokens, p.eval_calls);

Anchor (in generate_tokens — preserve prefill profile stats when decode starts):

code
Rust
download
content_copy
expand_less
if self.opts.profile {
                self.prof = ProfileStats::default();
                self.prof_active = true;
                self.moe.prof.reset(true);
            }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.profile {
                let pf_keep = (
                    self.prof.pf_tokens, self.prof.pf_chunks, self.prof.pf_wall_ms,
                    self.prof.pf_route_pack_ms, self.prof.pf_res_moe_ms, self.prof.pf_miss_copy_ms,
                    self.prof.pf_miss_dma_cmp_ms, self.prof.pf_df2_feed_ms, self.prof.pf_swap_ms,
                );
                self.prof = ProfileStats::default();
                (
                    self.prof.pf_tokens, self.prof.pf_chunks, self.prof.pf_wall_ms,
                    self.prof.pf_route_pack_ms, self.prof.pf_res_moe_ms, self.prof.pf_miss_copy_ms,
                    self.prof.pf_miss_dma_cmp_ms, self.prof.pf_df2_feed_ms, self.prof.pf_swap_ms,
                ) = pf_keep;
                self.prof_active = true;
                self.moe.prof.reset(true);
            }

Anchor (in prefill_prompt — record prefill wall, df2_feed, and post-prefill swap time when --profile is on):

code
Rust
download
content_copy
expand_less
let reused = self.resume_prefix(all_tokens)?;
            let total = all_tokens.len();
            if reused == total {
                return Ok(reused);
            }
            let mut idx = reused;
            let mut next_ckpt = if self.sessions.ckpt_every > 0 {
                ((reused / self.sessions.ckpt_every) + 1) * self.sessions.ckpt_every
            } else {
                usize::MAX
            };
            while idx < total {
                let rem = total - idx;
                let step = rem.min(self.scratch.max_rows);
                let is_last = idx + step == total;
                self.eval_rows(&all_tokens[idx..idx + step], is_last, false)?;
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, step, idx)?;
                }
                self.sessions.active_tokens.extend_from_slice(&all_tokens[idx..idx + step]);
                idx += step;
                if !is_last && self.pos >= next_ckpt {
                    let ck = self.capture_checkpoint(self.pos)?;
                    self.sessions.push_ckpt(ck);
                    while next_ckpt <= self.pos {
                        next_ckpt += self.sessions.ckpt_every;
                    }
                }
            }
            let end_ck = self.capture_prompt_checkpoint(self.pos)?;
            self.sessions.push_ckpt(end_ck);
            if self.opts.expert_swaps && !self.opts.freeze_experts {
                let burst = ((total - reused) / 2).clamp(64, 900);
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, burst);
            }
            Ok(reused)

Replacement:

code
Rust
download
content_copy
expand_less
let reused = self.resume_prefix(all_tokens)?;
            let total = all_tokens.len();
            if reused == total {
                return Ok(reused);
            }
            let t_pf_all = Instant::now();
            if self.opts.profile {
                self.prof = ProfileStats::default();
            }
            let mut idx = reused;
            let mut next_ckpt = if self.sessions.ckpt_every > 0 {
                ((reused / self.sessions.ckpt_every) + 1) * self.sessions.ckpt_every
            } else {
                usize::MAX
            };
            while idx < total {
                let rem = total - idx;
                let step = rem.min(self.scratch.max_rows);
                let is_last = idx + step == total;
                self.eval_rows(&all_tokens[idx..idx + step], is_last, false)?;
                if self.opts.profile {
                    self.prof.pf_tokens += step;
                    self.prof.pf_chunks += 1;
                }
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    let tf = Instant::now();
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, step, idx)?;
                    if self.opts.profile { self.prof.pf_df2_feed_ms += tf.elapsed().as_secs_f64() * 1000.0; }
                }
                self.sessions.active_tokens.extend_from_slice(&all_tokens[idx..idx + step]);
                idx += step;
                if !is_last && self.pos >= next_ckpt {
                    let ck = self.capture_checkpoint(self.pos)?;
                    self.sessions.push_ckpt(ck);
                    while next_ckpt <= self.pos {
                        next_ckpt += self.sessions.ckpt_every;
                    }
                }
            }
            let end_ck = self.capture_prompt_checkpoint(self.pos)?;
            self.sessions.push_ckpt(end_ck);
            if self.opts.expert_swaps && !self.opts.freeze_experts {
                let ts = Instant::now();
                let burst = ((total - reused) / 2).clamp(64, 900);
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, burst);
                if self.opts.profile { self.prof.pf_swap_ms += ts.elapsed().as_secs_f64() * 1000.0; }
            }
            if self.opts.profile {
                self.prof.pf_wall_ms = t_pf_all.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(reused)
Edit 2 — 8-Expert-Bank Ping-Pong PCIe Buffers + 1-Launch Layer-Wide Gather + 512-Row Ring Sizing + Complete eval_rows Step 7

Mechanism: Packs 8 streamed experts (~30 MB) per DMA bank (d_stream_exp[2] / h_stream_pin[2]), fills each bank in parallel across all 11 CPU threads (~45 GB/s DDR5, overlapped with the other bank's 30 MB PCIe Gen4 burst), cuts WDDM cross-stream syncs 8× (2,712 → 339/chunk), and gathers all active expert inputs in 1 single moe_gather_f16 launch per visit (eliminating 6,144 gather launches/chunk).

Anchor (in EngineScratch struct):

code
Rust
download
content_copy
expand_less
pub d_stream_exp: [GpuAlloc; 2],
        pub d_pf_gu_f32: GpuAlloc,
        pub d_pf_situ_f16: GpuAlloc,
        pub d_pf_dn_f32: GpuAlloc,
        pub d_pf_rows: GpuAlloc,
        pub d_pf_wts: GpuAlloc,
        pub h_pf_ids: PinnedAlloc,
        pub h_pf_wts: PinnedAlloc,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub d_stream_exp: [GpuAlloc; 2],
        pub h_stream_pin: [PinnedAlloc; 2],
        pub stream_bank_exps: usize,
        pub d_pf_x_f16: GpuAlloc,
        pub d_pf_gu_f32: GpuAlloc,
        pub d_pf_situ_f16: GpuAlloc,
        pub d_pf_dn_f32: GpuAlloc,
        pub d_pf_rows: GpuAlloc,
        pub d_pf_wts: GpuAlloc,
        pub h_pf_ids: PinnedAlloc,
        pub h_pf_wts: PinnedAlloc,
    }

Anchor (in InklingEngine::new — lift SWA ring, ZHA recent_ring, and max_rows clamp from 256 to 512):

code
Rust
download
content_copy
expand_less
if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 256) + 16;

Replacement:

code
Rust
download
content_copy
expand_less
if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 512) + 16;

Anchor (in InklingEngine::new — ZHA recent_ring):

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 256) + 16;

Replacement:

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 512) + 16;

Anchor (in InklingEngine::new — max_rows + 8-expert bank sizing):

code
Rust
download
content_copy
expand_less
// Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            let max_rows = opts.prefill_batch.clamp(8, 256);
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
            let max_rows = opts.prefill_batch.clamp(8, 512);
            let stream_bank_exps = 8usize;
            let max_exp_bytes = layers
                .iter()
                .map(|l| (l.gu_exp_bytes + l.dn_exp_bytes + 255) & !255)
                .max()
                .unwrap_or(4_105_984);

Anchor (in InklingEngine::new — scratch streaming buffer init):

code
Rust
download
content_copy
expand_less
d_stream_exp: [GpuAlloc::zero(&cu, max_exp_bytes)?, GpuAlloc::zero(&cu, max_exp_bytes)?],
                d_pf_gu_f32: GpuAlloc::zero(&cu, max_rows * (2 * n_ff) * 4)?,
                d_pf_situ_f16: GpuAlloc::zero(&cu, max_rows * n_ff * 2)?,
                d_pf_dn_f32: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_pf_rows: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_pf_wts: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                h_pf_ids: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,
                h_pf_wts: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,

Replacement:

code
Rust
download
content_copy
expand_less
d_stream_exp: [
                    GpuAlloc::zero(&cu, stream_bank_exps * max_exp_bytes)?,
                    GpuAlloc::zero(&cu, stream_bank_exps * max_exp_bytes)?,
                ],
                h_stream_pin: [
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                    PinnedAlloc::new(&cu, stream_bank_exps * max_exp_bytes)?,
                ],
                stream_bank_exps,
                d_pf_x_f16: GpuAlloc::zero(&cu, max_rows * spec.n_used * n_embd * 2)?,
                d_pf_gu_f32: GpuAlloc::zero(&cu, max_rows * (2 * n_ff) * 4)?,
                d_pf_situ_f16: GpuAlloc::zero(&cu, max_rows * n_ff * 2)?,
                d_pf_dn_f32: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_pf_rows: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_pf_wts: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                h_pf_ids: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,
                h_pf_wts: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,

Anchor (in eval_rows, Step 7 — complete if rows > 8 { ... } else { ... } block, replacing the 1-expert-at-a-time streaming loop with 8-expert batched ping-pong DMA + 11-thread parallel copy + 1-launch layer-wide gather + prefill phase timers):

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
                    if let Some(t) = t_miss {
                        self.prof.pf_miss_copy_ms += copy_ms_local;
                        self.prof.pf_miss_dma_cmp_ms += (t.elapsed().as_secs_f64() * 1000.0 - copy_ms_local).max(0.0);
                    }
                } else {

Build, verify --self-test-cpu / --self-test-cuda, then run the 2K ids-smoke2k.txt benchmark with --prefill-batch 256 (and --prefill-batch 512) + --profile --parity-dump and paste back the full PREFILL + DECODE profile and PARITY_IDS!

thumb_up
thumb_down