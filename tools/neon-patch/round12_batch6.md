edit
more_vert
Root Causes Found for BUG A & BUG B

BUG A (2K DFlash2 acceptance collapse 96% → 27%, independent of ZHA):

BUG A1 (Critical SWA KV overwrite at pos >= 1024): In InklingEngine::new, every SWA layer's KV ring was sized to ring = spec.swa + 16 = 1040 (only 16 spare slots). With --prefill-batch 64, ink_qkv_win_kernel writes all 64 new tokens into the ring before ink_flash_exact_kernel attends — so on every 64-row prefill chunk at pos >= 1024, tokens 1040..1087 overwrote 48 live tokens (0..47) in all 40 SWA visits with future tokens! That corrupted the 2K prefill state and all DF2 taps (pos >= 1024) even with ZHA completely off, while never triggering on the 36-token Fibonacci prompt (36 < 1040).

BUG A2 (Swapped eps / rows in Dflash2Drafter::draft_block): Line 2158 passed (rn, re, rr) = (n, eps, rows) to rms_norm_kernel(..., int n, int rows, float eps)!

BUG A3 (Check rope_theta vs theta): Also check "theta" fallback in Dflash2Drafter::load and log DF2 config under --profile.

BUG B (Plain decode 19.2 tok/s & bell_wait = 16.2 ms/tok vs PolyStrata's ~37–41 tok/s / 4.6 ms bell_wait):

Note: strata8gb already has patch8's multi-row async ExpertBell (route_rows_ring + dedicated bell_handle thread + bell_sum_add for rows = 1..8, so route_wait is already ~0 ms). The reason bell_wait is 16.2 ms/tok instead of PolyStrata's 4.6 ms/tok is expert-cache hit rate (our 2× hysteresis lock + non-decaying d_uses + 400-swap cap + 36/layer outer seeding left L6..17 at only ~68 slots/layer instead of ~90/layer and blocked profitable swaps), PLUS register-pressure throttling in mmvq_kernel (all 9 quant types × 8 NCOLS inside one __global__ function caps occupancy on Q8_0 attention projections to ~118 GB/s instead of ~320 GB/s).

Batch 6A — Fixes for BUG A (2K Acceptance) & BUG B (Plain/2K Decode Speed)
Fix A1 — Size SWA KV Ring for prefill_batch (Stops Future-Token Ring Overwrite at pos >= 1024)

Mechanism: Adds opts.prefill_batch.clamp(8, 256) to spec.swa + 16 so writing a full 64/128/256-row prefill chunk into d_recent_k/v before ink_flash_exact never overwrites any live token inside the 1024-token sliding window (+5 MiB VRAM total).

Anchor (in InklingEngine::new, SWA KV allocation):

code
Rust
download
content_copy
expand_less
if !is_full {
                    let ring = (spec.swa + 16).min(opts.max_context.max(spec.swa + 16));

Replacement:

code
Rust
download
content_copy
expand_less
if !is_full {
                    let ring = spec.swa + opts.prefill_batch.clamp(8, 256) + 16;
Fix A2 & A3 — Fix Swapped (eps, rows) in Dflash2Drafter::draft_block + Check "theta" Key

Mechanism: Restores exact (n, rows, eps) argument order on rms_norm for DFlash2 token embeddings and checks "theta" if "rope_theta" is absent in the DF2P header.

Anchor (in Dflash2Drafter::load):

code
Rust
download
content_copy
expand_less
let theta = pack.cfg_f32("rope_theta", 10000.0);
            let eps = pack.cfg_f32("eps", 1e-6);

Replacement:

code
Rust
download
content_copy
expand_less
let theta = pack.cfg_f32("rope_theta", pack.cfg_f32("theta", 10000.0));
            let eps = pack.cfg_f32("eps", 1e-6);
            eprintln!("[strata8gb] DF2 cfg: window={} block={} theta={} eps={} mask={}", window, block, theta, eps, mask_token);

Anchor (in Dflash2Drafter::draft_block):

code
Rust
download
content_copy
expand_less
let (mut rx, mut rw, mut ro, mut rq, mut rn, mut re, mut rr) =
                    (self.d_emb_tmp.ptr, tok_embd_norm.gpu.ptr, self.d_h.ptr, 0u64, h as i32, self.eps, b as i32);
                kernels.launch(cu, kernels.rms_norm, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut rx), cptr(&mut rw), cptr(&mut ro), cptr(&mut rq), cptr(&mut rn), cptr(&mut re), cptr(&mut rr)])?;

Replacement:

code
Rust
download
content_copy
expand_less
let (mut rx, mut rw, mut ro, mut rq, mut rn, mut rr, mut re) =
                    (self.d_emb_tmp.ptr, tok_embd_norm.gpu.ptr, self.d_h.ptr, 0u64, h as i32, b as i32, self.eps);
                kernels.launch(cu, kernels.rms_norm, (b as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut rx), cptr(&mut rw), cptr(&mut ro), cptr(&mut rq), cptr(&mut rn), cptr(&mut rr), cptr(&mut re)])?;
Fix B1 — Core-Heavy Seeding (~90/Layer Core + ~20/Layer Outer) + Aggressive Swapping (best_u > cold_u) + Exponential Usage Decay (Half-Life ~32–64 Tokens)

Mechanism: Matches PolyStrata's optimal slot split (~97% core hit rate + hot Zipf outer experts), removes the overly strict 2× swap hysteresis that starved cache warming at 2K, warms up to 900 hot experts right after prefill via ping-pong DMA, and halves d_uses on the GPU periodically so the cache adapts rapidly to topic shifts across 2K–500K contexts.

Anchor (in CUDA_KERNEL_INKLING, right after moe_sum_add_prefill_kernel — 4-line GPU decay kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void ink_softcap_kernel(float* __restrict__ logits, int n_keep, int n_all, int rows, float cap) {

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void decay_uses_kernel(int32_t* __restrict__ uses, int n) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) uses[i] >>= 1;
}

extern "C" __global__ void ink_softcap_kernel(float* __restrict__ logits, int n_keep, int n_all, int rows, float cap) {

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
        pub moe_sum_add_prefill: CuFunction,
        pub decay_uses: CuFunction,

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
                moe_sum_add_prefill: get_fn("moe_sum_add_prefill_kernel")?,
                decay_uses: get_fn("decay_uses_kernel")?,

Anchor (in HybridMoECache::new — seed ~20/layer in L0..5 & L18..23, giving core L6..17 ~88–95 slots/layer):

code
Rust
download
content_copy
expand_less
// Reserve dedicated large (Q5_0) slots for hot experts in L0..5 (~36/layer), rest in tight IQ4_NL slots.
            let mut n_big = if !big_layers.is_empty() && max_stride > slot_stride {
                (big_layers.len() * 36).min(avail_for_exps / max_stride / 4).min(max_cap_total)
            } else {
                0
            };

Replacement:

code
Rust
download
content_copy
expand_less
// Reserve ~22 large (Q5_0) slots/layer for hot L0..5 experts; give maximum tight slots to 3x-visited core L6..17.
            let mut n_big = if !big_layers.is_empty() && max_stride > slot_stride {
                (big_layers.len() * 22).min(avail_for_exps / max_stride / 5).min(max_cap_total)
            } else {
                0
            };

Anchor (in HybridMoECache::new — seed ~22/layer in L18..23 instead of 36):

code
Rust
download
content_copy
expand_less
// 2) Seed ~36 slots/layer across L18..23 (IQ4_NL outer), then ALL remaining tight slots across L6..17 (core)
            let mut cur_small = n_big_alloc;
            let outer_target = (small_outer.len() * 36).min((n_slots - n_big_alloc) / 4);

Replacement:

code
Rust
download
content_copy
expand_less
// 2) Seed ~22 slots/layer across L18..23 (IQ4_NL outer), then ALL remaining tight slots across L6..17 (core)
            let mut cur_small = n_big_alloc;
            let outer_target = (small_outer.len() * 22).min((n_slots - n_big_alloc) / 5);

Anchor (in HybridMoECache::maybe_swap_hot — relax 2× hysteresis lock to cold_u + 1 during bulk warm-up / cold_u + 2 steady-state, and add decay_uses helper):

code
Rust
download
content_copy
expand_less
if best_u < (cold_u.saturating_mul(2)).max(cold_u + 2) {
                    if need <= self.slot_stride { break; }
                    continue;
                }

Replacement:

code
Rust
download
content_copy
expand_less
let margin = if max_swaps >= 64 { 1 } else { 2 };
                if best_u < cold_u + margin {
                    if need <= self.slot_stride { break; }
                    continue;
                }

Anchor (in prefill_prompt & generate_tokens — warm up to 900 slots after prefill + decay d_uses every ~32 decode tokens):

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts {
                let burst = ((total - reused) / 4).clamp(64, 400);
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, burst);
            }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts {
                let burst = ((total - reused) / 2).clamp(64, 900);
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, burst);
            }

Anchor (in generate_tokens — spec branch swap + 32-token half-life decay):

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1200 && (step_idx & 1) == 1) || (step_idx & 15) == 15) {
                            let tsw = Instant::now();
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 12);
                            if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                        }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1600 && (step_idx & 1) == 1) || (step_idx & 7) == 7) {
                            let tsw = Instant::now();
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 24);
                            if (step_idx & 7) == 7 {
                                let mut ne_i = self.spec.n_expert as i32;
                                for il in 0..self.spec.n_layer {
                                    let mut pu = self.moe.d_uses[il].ptr;
                                    let _ = self.kernels.launch(&self.cu, self.kernels.decay_uses, (1, 1, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pu), cptr(&mut ne_i)]);
                                }
                            }
                            if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                        }

Anchor (in generate_tokens — AR branch swap + 32-token half-life decay):

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1200 && (step_idx & 3) == 3) || (step_idx & 15) == 15) {
                    let tsw = Instant::now();
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 8);
                    if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1600 && (step_idx & 3) == 3) || (step_idx & 15) == 15) {
                    let tsw = Instant::now();
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 20);
                    if (step_idx & 31) == 31 {
                        let mut ne_i = self.spec.n_expert as i32;
                        for il in 0..self.spec.n_layer {
                            let mut pu = self.moe.d_uses[il].ptr;
                            let _ = self.kernels.launch(&self.cu, self.kernels.decay_uses, (1, 1, 1), (128, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut pu), cptr(&mut ne_i)]);
                        }
                    }
                    if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                }
Fix B2 — Dedicated Low-Register 100%-Occupancy Q8_0 MMVQ Kernels (mmvq_q8_0_c1 & mmvq_mixed_q8_c1)

Mechanism: Separates ncols == 1 Q8_0 attention projections out of the 72-instantiation megaswitch in mmvq_kernel / mmvq_mixed_kernel into dedicated ~28-register kernels using 2 lanes per Q8_0 block (cutting scale loads 2× and restoring full ~300+ GB/s VRAM bandwidth on attn_q/k/v/gate/output).

Anchor (in CUDA_KERNEL_MMVQ, right after mmvq_mixed_kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void __launch_bounds__(128)
moe_ids_mmvq_kernel(

Replacement:

code
Cuda
download
content_copy
expand_less
__device__ __forceinline__ float q8_0_row_dot_c1(const uint8_t* __restrict__ w_row, const Q81Block* __restrict__ x_q8, int n_in) {
    int lane = (int)threadIdx.x & 31;
    int nb = n_in >> 5;
    float acc = 0.0f;
    for (int t = lane; t < nb * 2; t += 32) {
        int kbx = t >> 1, half_b = (t & 1) * 4;
        const uint8_t* b = w_row + (size_t)kbx * 34;
        float dw = f16_to_f32(*(const uint16_t*)b);
        const Q81Block* yc = x_q8 + kbx;
        const int* q8 = (const int*)yc->qs + half_b;
        const uint16_t* u = (const uint16_t*)(b + 2) + half_b * 2;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int wv = (int)((uint32_t)u[2 * k] | ((uint32_t)u[2 * k + 1] << 16));
            sumi = __dp4a(wv, q8[k], sumi);
        }
        acc += dw * f16_to_f32(yc->d) * (float)sumi;
    }
    return warp_sum(acc);
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_q8_0_c1_kernel(const void* __restrict__ w, const Q81Block* __restrict__ x_q8,
                    float* __restrict__ y, int n_in, int n_out) {
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)w + (size_t)row * (size_t)(n_in >> 5) * 34;
    float s = q8_0_row_dot_c1(w_row, x_q8, n_in);
    if (((int)threadIdx.x & 31) == 0) y[row] = s;
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_mixed_c1_kernel(MixedMatDesc d, const Q81Block* __restrict__ x_q8, int n_in) {
    int gx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gx >= d.first[d.count]) return;
    int j = 0;
    while (j + 1 < d.count && gx >= d.first[j + 1]) ++j;
    int row = gx - d.first[j];
    int ty = d.ty[j];
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)d.w[j] + (size_t)row * type_row_bytes_dev(ty, n_in);
    float s;
    if (ty == 8) {
        s = q8_0_row_dot_c1(w_row, x_q8, n_in);
    } else {
        float acc[1];
        mmvq_compute_row_t<1>(ty, w_row, x_q8, n_in, acc, d_iq3s_grid);
        s = warp_sum(acc[0]);
    }
    if (((int)threadIdx.x & 31) == 0) ((float*)(uintptr_t)d.y[j])[row] = s;
}

extern "C" __global__ void __launch_bounds__(128)
moe_ids_mmvq_kernel(

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub mmvq: CuFunction,
        pub mmvq_mixed: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub mmvq: CuFunction,
        pub mmvq_q8_0_c1: CuFunction,
        pub mmvq_mixed: CuFunction,
        pub mmvq_mixed_c1: CuFunction,

Anchor (in CudaKernels::compile):

code
Rust
download
content_copy
expand_less
mmvq: get_fn("mmvq_kernel")?,
                mmvq_mixed: get_fn("mmvq_mixed_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
mmvq: get_fn("mmvq_kernel")?,
                mmvq_q8_0_c1: get_fn("mmvq_q8_0_c1_kernel")?,
                mmvq_mixed: get_fn("mmvq_mixed_kernel")?,
                mmvq_mixed_c1: get_fn("mmvq_mixed_c1_kernel")?,

Anchor (in InklingEngine::launch_mmvq & launch_mmvq_mixed — route rows == 1 to the lean c1 kernels):

code
Rust
download
content_copy
expand_less
fn launch_mmvq(&self, w: &DenseMat, x_act: CuDevPtr, y: CuDevPtr, rows: usize) -> Result<(), String> {
            let (mut ty_i, mut wp, mut xp, mut yp, mut ni, mut no, mut nc) =
                (w.ty as i32, w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq,
                (((w.n_out + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
            )
        }

        fn launch_mmvq_mixed(&self, mats: &[(&DenseMat, CuDevPtr)], x_q8: CuDevPtr, n_in: usize, rows: usize) -> Result<(), String> {
            let mut d = MixedMatDesc { w: [0; 8], y: [0; 8], first: [0; 9], ty: [0; 8], count: mats.len() as i32, pad: 0 };
            let mut tot = 0i32;
            for (i, (m, y_ptr)) in mats.iter().enumerate().take(8) {
                d.w[i] = m.gpu.ptr;
                d.y[i] = *y_ptr;
                d.first[i] = tot;
                d.ty[i] = m.ty as i32;
                tot += m.n_out as i32;
            }
            d.first[mats.len()] = tot;
            let (mut xp, mut ni, mut nc) = (x_q8, n_in as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq_mixed,
                (((tot + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni), cptr(&mut nc)],
            )
        }

Replacement:

code
Rust
download
content_copy
expand_less
fn launch_mmvq(&self, w: &DenseMat, x_act: CuDevPtr, y: CuDevPtr, rows: usize) -> Result<(), String> {
            if rows == 1 && w.ty == GgmlType::Q8_0 {
                let (mut wp, mut xp, mut yp, mut ni, mut no) = (w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32);
                return self.kernels.launch(
                    &self.cu, self.kernels.mmvq_q8_0_c1, (((w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, self.cu.st_main,
                    &mut [cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no)],
                );
            }
            let (mut ty_i, mut wp, mut xp, mut yp, mut ni, mut no, mut nc) =
                (w.ty as i32, w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq,
                (((w.n_out + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
            )
        }

        fn launch_mmvq_mixed(&self, mats: &[(&DenseMat, CuDevPtr)], x_q8: CuDevPtr, n_in: usize, rows: usize) -> Result<(), String> {
            let mut d = MixedMatDesc { w: [0; 8], y: [0; 8], first: [0; 9], ty: [0; 8], count: mats.len() as i32, pad: 0 };
            let mut tot = 0i32;
            for (i, (m, y_ptr)) in mats.iter().enumerate().take(8) {
                d.w[i] = m.gpu.ptr;
                d.y[i] = *y_ptr;
                d.first[i] = tot;
                d.ty[i] = m.ty as i32;
                tot += m.n_out as i32;
            }
            d.first[mats.len()] = tot;
            let (mut xp, mut ni, mut nc) = (x_q8, n_in as i32, rows as i32);
            if rows == 1 {
                return self.kernels.launch(
                    &self.cu, self.kernels.mmvq_mixed_c1, (((tot + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, self.cu.st_main,
                    &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni)],
                );
            }
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq_mixed,
                (((tot + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni), cptr(&mut nc)],
            )
        }

CONTINUE (Next message: Batch 6B — PCIe-streamed cuBLAS FP16 Tensor Core 128/256-row prefill (moe_gather_f16 + situ_to_f16 + moe_scatter_add + ping-pong d_stream_exp[2]), raising prefill from ~50 tok/s → 300–500+ tok/s with minimal LOC and lower scratch VRAM than the old 64-row MoE buffers.)

thumb_up
thumb_down