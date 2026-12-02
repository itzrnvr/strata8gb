edit
more_vert
Batch 6B — Prefill Tail-Skip Accuracy Fix + --parity-dump Diagnostic + 128/256-Row PCIe-Streamed cuBLAS FP16 Prefill (Target: 300–500+ tok/s)
Diagnostic & Root Cause Check for 2K Acceptance (31.4%)

Before chasing ghosts, we found one concrete accuracy bug still active in 2K prefill AND added a zero-cost --parity-dump diagnostic to isolate main-model vs. drafter divergence in one command:

Prefill was running --tail-skip 5! In Batch 4C (run_prefill_cpu_moe), --tail-skip 5 dropped ranks 5–7 of every non-resident expert across all 2,048 prompt tokens while outer layers were ~80% uncached — throwing away up to 37.5% of the FFN residual on 12 layers during prefill and drifting the main model's KV cache + DF2 taps away from the base distribution DFlash2 was trained on. Fix: never apply tail_skip during prefill (rows > 8); keep tail_skip strictly on decode/verify.

--parity-dump (15 LOC): Prints PARITY_IDS: id0,id1,... and per-round DFlash2 acceptance (DF2_ROUNDS: [m0/w0, ...]) so you can run a 64-token 2K greedy diff against PolyStrata (--tail-skip 8 --freeze-experts --no-df2 vs --use-df2) to confirm immediately whether the main model's greedy IDs match PolyStrata 64/64 or where the first token diverges.

Edit 1 (Diagnostics + Prefill Batch Default 128): --parity-dump + max_rows up to 256 + Shrink Decode-Only MoE Scratch to 8 Rows

Mechanism: Adds --parity-dump for instant token-ID diffing against PolyStrata, lifts --prefill-batch cap to 256 (default 128), and shrinks decode-only d_moe_gu_y/d_moe_situ_q8/d_moe_dn_y back to 8 rows so 128/256-row streaming prefill adds almost zero VRAM overhead.

Anchor (in RunOptions struct & Default):

code
Rust
download
content_copy
expand_less
pub tail_skip: usize,
        pub freeze_experts: bool,
        pub prefill_batch: usize,
    }

    impl Default for RunOptions {

Replacement:

code
Rust
download
content_copy
expand_less
pub tail_skip: usize,
        pub freeze_experts: bool,
        pub prefill_batch: usize,
        pub parity_dump: bool,
    }

    impl Default for RunOptions {

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 64,
            }

Replacement:

code
Rust
download
content_copy
expand_less
tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 128,
                parity_dump: false,
            }

Anchor (in server::parse_cli):

code
Rust
download
content_copy
expand_less
"--profile" => cfg.run_opts.profile = true,

Replacement:

code
Rust
download
content_copy
expand_less
"--profile" => cfg.run_opts.profile = true,
                "--parity-dump" => cfg.run_opts.parity_dump = true,

Anchor (in main(), right after printing the run summary / print_profile):

code
Rust
download
content_copy
expand_less
if eng.opts.profile {
                eng.print_profile();
            }

Replacement:

code
Rust
download
content_copy
expand_less
if eng.opts.profile {
                eng.print_profile();
            }
            if eng.opts.parity_dump {
                let csv: Vec<String> = gen_ids.iter().map(|x| x.to_string()).collect();
                eprintln!("PARITY_IDS ({}): {}", gen_ids.len(), csv.join(","));
                if let Some(ref d) = eng.df2 {
                    eprintln!("DF2_PARITY: theta={} window={} drafts={} accepted={} rounds={}", d.theta, d.window, d.total_drafts, d.total_accepted, d.total_rounds);
                }
            }
Edit 2 (5–8× Faster Prefill: ~58 → 300–500+ tok/s): PCIe-Streamed cuBLAS FP16 Tensor Core Prefill MoE (moe_gather_f16 + situ_to_f16 + moe_scatter_add + Double-Buffered d_stream_exp[2])

Mechanism: Replaces CPU-bound prefill MoE (which spent ~900 ms/chunk running 3,000 IQ3_S experts on CPU) with ping-pong pinned PCIe DMA (st_swap) feeding Ampere FP16 Tensor Core GEMMs (dequant_to_f16 + cublasGemmEx) on st_main with zero tail-skip during prefill; at --prefill-batch 128 or 256, PCIe DMA runs at continuous line rate while GPU compute stays hidden behind the next expert's transfer.

Anchor (in CUDA_KERNEL_MMVQ, right after situ_rows_kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void f32_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, size_t n) {

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void moe_gather_f16_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ ridx,
    uint16_t* __restrict__ out_f16, int n_in, int k_rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * n_in) return;
    int r = (int)(idx / n_in);
    int c = (int)(idx - (size_t)r * n_in);
    out_f16[idx] = f32_to_f16(x[(size_t)ridx[r] * n_in + c]);
}

extern "C" __global__ void situ_to_f16_kernel(
    const float* __restrict__ gu, uint16_t* __restrict__ out_f16,
    int n_ff, int k_rows, float beta, float lb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * n_ff) return;
    int r = (int)(idx / n_ff);
    int c = (int)(idx - (size_t)r * n_ff);
    const float* row = gu + (size_t)r * (2 * n_ff);
    float g = row[c], u = row[n_ff + c];
    float ga = beta * tanhf(g / beta) / (1.0f + expf(-g));
    out_f16[idx] = f32_to_f16(ga * (lb * tanhf(u / lb)));
}

extern "C" __global__ void moe_scatter_add_kernel(
    const float* __restrict__ dn, const int32_t* __restrict__ ridx,
    const float* __restrict__ wts, float* __restrict__ delta, int n_embd, int k_rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)k_rows * n_embd) return;
    int r = (int)(idx / n_embd);
    int c = (int)(idx - (size_t)r * n_embd);
    delta[(size_t)ridx[r] * n_embd + c] += wts[r] * dn[idx];
}

extern "C" __global__ void f32_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, size_t n) {

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub situ_rows: CuFunction,
        pub f32_to_f16: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub situ_rows: CuFunction,
        pub moe_gather_f16: CuFunction,
        pub situ_to_f16: CuFunction,
        pub moe_scatter_add: CuFunction,
        pub f32_to_f16: CuFunction,

Anchor (in CudaKernels::compile):

code
Rust
download
content_copy
expand_less
situ_rows: get_fn("situ_rows_kernel")?,
                f32_to_f16: get_fn("f32_to_f16_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
situ_rows: get_fn("situ_rows_kernel")?,
                moe_gather_f16: get_fn("moe_gather_f16_kernel")?,
                situ_to_f16: get_fn("situ_to_f16_kernel")?,
                moe_scatter_add: get_fn("moe_scatter_add_kernel")?,
                f32_to_f16: get_fn("f32_to_f16_kernel")?,

Anchor (in EngineScratch struct — add lean streaming prefill buffers):

code
Rust
download
content_copy
expand_less
pub d_w_f16: GpuAlloc,
        pub d_x_f16: GpuAlloc,
        pub d_hy_prefill: GpuAlloc,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub d_w_f16: GpuAlloc,
        pub d_x_f16: GpuAlloc,
        pub d_hy_prefill: GpuAlloc,
        pub d_stream_exp: [GpuAlloc; 2],
        pub d_pf_gu_f32: GpuAlloc,
        pub d_pf_situ_f16: GpuAlloc,
        pub d_pf_dn_f32: GpuAlloc,
        pub d_pf_rows: GpuAlloc,
        pub d_pf_wts: GpuAlloc,
        pub h_pf_ids: PinnedAlloc,
        pub h_pf_wts: PinnedAlloc,
    }

Anchor (in InklingEngine::new — lift ZHA recent_ring and max_rows cap to 256, shrink decode-only MoE buffers back to 8 rows, allocate streaming prefill buffers):

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 64) + 16;

Replacement:

code
Rust
download
content_copy
expand_less
let recent_ring = 256 + csz + opts.prefill_batch.clamp(8, 256) + 16;

Anchor (in InklingEngine::new):

code
Rust
download
content_copy
expand_less
// Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            let max_rows = opts.prefill_batch.clamp(8, 64);

Replacement:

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

Anchor (in InklingEngine::new — shrink d_moe_gu_y/d_moe_situ_y/d_moe_situ_q8/d_moe_dn_y to 8 rows and init streaming prefill buffers):

code
Rust
download
content_copy
expand_less
d_moe_groups: GpuAlloc::zero(&cu, 24576)?,
                d_moe_gu_y: GpuAlloc::zero(&cu, max_rows * spec.n_used * (2 * n_ff) * 4)?,
                d_moe_situ_y: GpuAlloc::zero(&cu, max_rows * spec.n_used * n_ff * 4)?,
                d_moe_situ_q8: GpuAlloc::zero(&cu, max_rows * spec.n_used * (n_ff / 32) * 36)?,
                d_moe_dn_y: GpuAlloc::zero(&cu, max_rows * spec.n_used * n_embd * 4)?,

Replacement:

code
Rust
download
content_copy
expand_less
d_moe_groups: GpuAlloc::zero(&cu, 24576)?,
                d_moe_gu_y: GpuAlloc::zero(&cu, 8 * spec.n_used * (2 * n_ff) * 4)?,
                d_moe_situ_y: GpuAlloc::zero(&cu, 8 * spec.n_used * n_ff * 4)?,
                d_moe_situ_q8: GpuAlloc::zero(&cu, 8 * spec.n_used * (n_ff / 32) * 36)?,
                d_moe_dn_y: GpuAlloc::zero(&cu, 8 * spec.n_used * n_embd * 4)?,

Anchor (end of scratch init in InklingEngine::new):

code
Rust
download
content_copy
expand_less
d_w_f16: GpuAlloc::zero(&cu, 3072 * 2304 * 2)?,
                d_x_f16: GpuAlloc::zero(&cu, max_rows * 3072 * 2)?,
                d_hy_prefill: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
            };

Replacement:

code
Rust
download
content_copy
expand_less
d_w_f16: GpuAlloc::zero(&cu, 3072 * 2304 * 2)?,
                d_x_f16: GpuAlloc::zero(&cu, max_rows * 3072 * 2)?,
                d_hy_prefill: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_stream_exp: [GpuAlloc::zero(&cu, max_exp_bytes)?, GpuAlloc::zero(&cu, max_exp_bytes)?],
                d_pf_gu_f32: GpuAlloc::zero(&cu, max_rows * (2 * n_ff) * 4)?,
                d_pf_situ_f16: GpuAlloc::zero(&cu, max_rows * n_ff * 2)?,
                d_pf_dn_f32: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
                d_pf_rows: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_pf_wts: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                h_pf_ids: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,
                h_pf_wts: PinnedAlloc::new(&cu, max_rows * spec.n_used * 4)?,
            };

Anchor (in eval_rows — replace the if rows > 8 CPU-bound MoE block with the PCIe-streamed cuBLAS FP16 Tensor Core prefill MoE, with ZERO tail-skip during prefill):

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
                    // Pack all active rows/weights into one contiguous pinned upload (0 per-expert metadata HtoDs)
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
                            if self.moe.resident[il][e] >= 0 {
                                res_list.push((e, off_all, k));
                            } else {
                                miss_list.push((e, off_all, k));
                            }
                            off_all += k;
                        }
                    }
                    if off_all > 0 {
                        self.cu.htod_async(self.scratch.d_pf_rows.ptr, &self.scratch.h_pf_ids.as_slice()[..off_all * 4], self.cu.st_main)?;
                        self.cu.htod_async(self.scratch.d_pf_wts.ptr, &self.scratch.h_pf_wts.as_slice()[..off_all * 4], self.cu.st_main)?;
                    }

                    let gu_len = lw.gu_exp_bytes;
                    let dn_len = lw.dn_exp_bytes;
                    let gu_ty_i = lw.gu_ty as i32;
                    let dn_ty_i = lw.dn_ty as i32;
                    let gu_host = lw.gu_host_ptr;
                    let dn_host = lw.dn_host_ptr;
                    let beta_s = self.spec.situ_beta;
                    let lb_s = self.spec.situ_lb;
                    let mut ev_dma = [ptr::null_mut(); 2];
                    let mut ev_cmp = [ptr::null_mut(); 2];
                    if !miss_list.is_empty() {
                        unsafe {
                            for b in 0..2 {
                                self.cu.api.ck((self.cu.api.cu_event_create)(&mut ev_dma[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pd")?;
                                self.cu.api.ck((self.cu.api.cu_event_create)(&mut ev_cmp[b], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_pc")?;
                            }
                        }
                        // Prefetch miss_list[0] on st_swap while st_main computes all GPU-resident experts!
                        let e0 = miss_list[0].0;
                        let gu_b = unsafe { std::slice::from_raw_parts((gu_host as *const u8).add(e0 * gu_len), gu_len) };
                        let dn_b = unsafe { std::slice::from_raw_parts((dn_host as *const u8).add(e0 * dn_len), dn_len) };
                        {
                            let st = self.moe.swap_pin.as_mut_slice();
                            st[..gu_len].copy_from_slice(gu_b);
                            st[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                        }
                        let p0 = self.scratch.d_stream_exp[0].ptr;
                        self.cu.htod_async(p0, &self.moe.swap_pin.as_slice()[..gu_len + dn_len], self.cu.st_swap)?;
                        unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[0], self.cu.st_swap), "ev_pd0")?; }
                    }

                    // Helper macro to run one expert via cuBLAS FP16 Tensor Cores on st_main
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

                    // 1) All GPU-resident active experts on Tensor Cores
                    for &(e, off_e, k_e) in &res_list {
                        let p_gu = self.moe.h_gu_slots[il][e];
                        let p_dn = self.moe.h_dn_slots[il][e];
                        run_exp_tc!(p_gu, p_dn, off_e, k_e);
                    }
                    // 2) Double-buffered PCIe DMA -> Tensor Core streaming for all non-resident experts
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
                            let p_dst = self.scratch.d_stream_exp[nbank].ptr;
                            self.cu.htod_async(p_dst, &pin.as_slice()[..gu_len + dn_len], self.cu.st_swap)?;
                            unsafe { self.cu.api.ck((self.cu.api.cu_event_record)(ev_dma[nbank], self.cu.st_swap), "ev_pd_n")?; }
                        }
                        unsafe { self.cu.api.ck((self.cu.api.cu_stream_wait_event)(self.cu.st_main, ev_dma[bank], 0), "wait_pd")?; }
                        let p_gu = self.scratch.d_stream_exp[bank].ptr;
                        let p_dn = p_gu + gu_len as u64;
                        let (_, off_e, k_e) = miss_list[idx];
                        run_exp_tc!(p_gu, p_dn, off_e, k_e);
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
Next Step: Build, Verify, & Isolate the 2K Acceptance Gap

Build and run --self-test-cpu + --self-test-cuda.

Run TWO quick 64-token 2K checks on ids-smoke2k.txt and paste the output:

Check 1 (128-row & 256-row streamed prefill + ZHA + DF2 + parity dump):
strata8gb --tokens-file D:\perf500k\fixtures\ids-smoke2k.txt --max-context 4096 --use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 256 -n 64 --profile --parity-dump

Check 2 (Strict parity check: --tail-skip 8 --freeze-experts --prefill-batch 8 vs --prefill-batch 256):
Diff PARITY_IDS between --prefill-batch 8 and --prefill-batch 256 (and against PolyStrata's greedy IDs on ids-smoke2k.txt) — that will immediately tell us both the new prefill tok/s AND whether PARITY_IDS match PolyStrata bit-for-bit or if a specific DF2 tap/config value still differs!

thumb_up
thumb_down