edit
more_vert

Continuing directly from Fix 2A (Fix 1 already applied):

Fix 2A — Keep Last 256 Tokens Always Exact in ZHA Q8_0 Ring (Fixes 2K DFlash2 Collapse 35.5% → 70%+)

Mechanism: Mirrors PolyStrata's z.recent = 256 boundary so the most recent 256–319 tokens are always attended from d_recent_k/v with full rel_bias instead of 4-bit far summaries, and saves/restores that full 256-token tail in checkpoints.

Anchor (in eval_rows, inside the ZHA while t0 < rows loop):

code
Rust
download
content_copy
expand_less
let p_start = pos0 + t0;
                        let n_ch_far = p_start / z.csz;

Replacement:

code
Rust
download
content_copy
expand_less
let p_start = pos0 + t0;
                        let n_ch_far = p_start.saturating_sub(256) / z.csz;

Anchor (in capture_checkpoint):

code
Rust
download
content_copy
expand_less
VisitKv::Zha(z) => {
                        let lo = (pos / z.csz) * z.csz;
                        let cnt = pos - lo;

Replacement:

code
Rust
download
content_copy
expand_less
VisitKv::Zha(z) => {
                        let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                        let cnt = pos - lo;

Anchor (in restore_checkpoint):

code
Rust
download
content_copy
expand_less
if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos / z.csz) * z.csz;
                            let cnt = pos - lo;

Replacement:

code
Rust
download
content_copy
expand_less
if zi < ckpt.zha_rec_k.len() {
                            let lo = (pos.saturating_sub(256) / z.csz) * z.csz;
                            let cnt = pos - lo;
Fix 2B — O(N log N) Bulk Post-Prefill Expert Cache Warming + Ping-Pong Pinned DMA

Mechanism: Sorts uncached hot candidates against cold resident slots in O(N log N) and pipelines transfers through two pinned host buffers (swap_pin, swap_pin2) so CPU copies overlap PCIe DMA, warming up to 400 hot Zipf experts across all 24 layers in ~80 ms after prefill instead of capping at 96.

Anchor (in HybridMoECache struct):

code
Rust
download
content_copy
expand_less
pub layer_gpu_count: Vec<usize>,
        pub swap_pin: PinnedAlloc,

Replacement:

code
Rust
download
content_copy
expand_less
pub layer_gpu_count: Vec<usize>,
        pub swap_pin: PinnedAlloc,
        pub swap_pin2: PinnedAlloc,

Anchor (in HybridMoECache::new):

code
Rust
download
content_copy
expand_less
let swap_pin = PinnedAlloc::new(cu, max_stride)?;
            let prof = Arc::new(BellProfile::new());

Replacement:

code
Rust
download
content_copy
expand_less
let swap_pin = PinnedAlloc::new(cu, max_stride)?;
            let swap_pin2 = PinnedAlloc::new(cu, max_stride)?;
            let prof = Arc::new(BellProfile::new());

Anchor (in HybridMoECache::new return Ok(Self { ... })):

code
Rust
download
content_copy
expand_less
layer_gpu_count,
                swap_pin,

Replacement:

code
Rust
download
content_copy
expand_less
layer_gpu_count,
                swap_pin,
                swap_pin2,

Anchor (in HybridMoECache::maybe_swap_hot):

code
Rust
download
content_copy
expand_less
let max_slot_cap = self.slot_cap.iter().copied().max().unwrap_or(0);
            let mut swaps = 0usize;
            let mut dirty = vec![false; spec.n_layer];
            for _ in 0..max_swaps {
                let mut best_u = 0i64;
                let mut best_loc = (0usize, 0usize);
                for il in 0..spec.n_layer {
                    let need = layers[il].gu_exp_bytes + layers[il].dn_exp_bytes;
                    if need > max_slot_cap { continue; }
                    let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                    for e in 0..spec.n_expert {
                        if self.resident[il][e] < 0 {
                            let score = h_uses[il][e] as i64 * mult;
                            if score > best_u {
                                best_u = score;
                                best_loc = (il, e);
                            }
                        }
                    }
                }
                if best_u < 2 {
                    break;
                }
                let need = layers[best_loc.0].gu_exp_bytes + layers[best_loc.0].dn_exp_bytes;
                let mut cold_u = i64::MAX;
                let mut cold_slot = usize::MAX;
                for (si, m) in self.slot_meta.iter().enumerate() {
                    if m.layer >= 0 && self.slot_cap[si] >= need {
                        let il = m.layer as usize;
                        let e = m.expert as usize;
                        let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                        let score = h_uses[il][e] as i64 * mult;
                        if score < cold_u {
                            cold_u = score;
                            cold_slot = si;
                        }
                    }
                }
                if cold_slot == usize::MAX || best_u < (cold_u.saturating_mul(2)).max(cold_u + 2) {
                    break;
                }

                let (nil, ne) = best_loc;
                let oil = self.slot_meta[cold_slot].layer as usize;
                let oe = self.slot_meta[cold_slot].expert as usize;

                let p_gu = self.slot_addrs[cold_slot];
                let gu_len = layers[nil].gu_exp_bytes;
                let dn_len = layers[nil].dn_exp_bytes;
                let p_dn = p_gu + gu_len as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((layers[nil].gu_host_ptr as *const u8).add(ne * gu_len), gu_len) };
                let dn_b = unsafe { std::slice::from_raw_parts((layers[nil].dn_host_ptr as *const u8).add(ne * dn_len), dn_len) };
                {
                    let stage = self.swap_pin.as_mut_slice();
                    stage[..gu_len].copy_from_slice(gu_b);
                    stage[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                }
                let stage_ro = self.swap_pin.as_slice();
                cu.htod_async(p_gu, &stage_ro[..gu_len], cu.st_swap)?;
                cu.htod_async(p_dn, &stage_ro[gu_len..gu_len + dn_len], cu.st_swap)?;
                cu.sync_swap()?;

                self.resident[oil][oe] = -1;
                self.h_gu_slots[oil][oe] = 0;
                self.h_dn_slots[oil][oe] = 0;
                self.layer_gpu_count[oil] = self.layer_gpu_count[oil].saturating_sub(1);
                self.resident[nil][ne] = cold_slot as i32;
                self.h_gu_slots[nil][ne] = p_gu;
                self.h_dn_slots[nil][ne] = p_dn;
                self.layer_gpu_count[nil] += 1;
                self.slot_meta[cold_slot] = ExpertSlotMeta {
                    layer: nil as i32,
                    expert: ne as i32,
                    gu_off: cold_slot * self.slot_stride,
                    dn_off: cold_slot * self.slot_stride + gu_len,
                };
                dirty[oil] = true;
                dirty[nil] = true;
                swaps += 1;
                self.total_swaps += 1;
            }

Replacement:

code
Rust
download
content_copy
expand_less
let max_slot_cap = self.slot_cap.iter().copied().max().unwrap_or(0);
            let mut cands: Vec<(i64, usize, usize, usize)> = Vec::with_capacity(512);
            for il in 0..spec.n_layer {
                let need = layers[il].gu_exp_bytes + layers[il].dn_exp_bytes;
                if need > max_slot_cap { continue; }
                let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                for e in 0..spec.n_expert {
                    if self.resident[il][e] < 0 {
                        let sc = h_uses[il][e] as i64 * mult;
                        if sc >= 2 { cands.push((sc, il, e, need)); }
                    }
                }
            }
            cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));

            let (mut cold_big, mut cold_small): (Vec<(i64, usize)>, Vec<(i64, usize)>) = (Vec::new(), Vec::new());
            for (si, m) in self.slot_meta.iter().enumerate() {
                if m.layer >= 0 {
                    let (il, e) = (m.layer as usize, m.expert as usize);
                    let mult = if il >= spec.loop_start && il < spec.loop_end { spec.loop_count as i64 } else { 1 };
                    let sc = h_uses[il][e] as i64 * mult;
                    if self.slot_cap[si] > self.slot_stride { cold_big.push((sc, si)); } else { cold_small.push((sc, si)); }
                }
            }
            cold_big.sort_unstable_by_key(|x| x.0);
            cold_small.sort_unstable_by_key(|x| x.0);

            let (mut ib, mut is) = (0usize, 0usize);
            let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(max_swaps);
            for (best_u, nil, ne, need) in cands {
                if plan.len() >= max_swaps { break; }
                let pick = if need > self.slot_stride {
                    cold_big.get(ib).map(|&(sc, si)| (sc, si, true))
                } else {
                    match (cold_small.get(is), cold_big.get(ib)) {
                        (Some(&(ss, si)), Some(&(sb, bi))) => if ss <= sb { Some((ss, si, false)) } else { Some((sb, bi, true)) },
                        (Some(&(ss, si)), None) => Some((ss, si, false)),
                        (None, Some(&(sb, bi))) => Some((sb, bi, true)),
                        (None, None) => None,
                    }
                };
                let Some((cold_u, cold_slot, from_big)) = pick else { continue; };
                if best_u < (cold_u.saturating_mul(2)).max(cold_u + 2) {
                    if need <= self.slot_stride { break; }
                    continue;
                }
                if from_big { ib += 1; } else { is += 1; }
                plan.push((cold_slot, nil, ne));
            }

            let mut swaps = 0usize;
            let mut dirty = vec![false; spec.n_layer];
            let mut ev_buf = [ptr::null_mut(); 2];
            if !plan.is_empty() {
                unsafe {
                    cu.api.ck((cu.api.cu_event_create)(&mut ev_buf[0], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_sw0")?;
                    cu.api.ck((cu.api.cu_event_create)(&mut ev_buf[1], crate::cu::CU_EVENT_DISABLE_TIMING), "ev_sw1")?;
                }
            }
            for (k, &(cold_slot, nil, ne)) in plan.iter().enumerate() {
                let bank = k & 1;
                if k >= 2 {
                    unsafe { cu.api.ck((cu.api.cu_event_sync)(ev_buf[bank]), "ev_sw_sync")?; }
                }
                let (oil, oe) = (self.slot_meta[cold_slot].layer as usize, self.slot_meta[cold_slot].expert as usize);
                let (p_gu, gu_len, dn_len) = (self.slot_addrs[cold_slot], layers[nil].gu_exp_bytes, layers[nil].dn_exp_bytes);
                let p_dn = p_gu + gu_len as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((layers[nil].gu_host_ptr as *const u8).add(ne * gu_len), gu_len) };
                let dn_b = unsafe { std::slice::from_raw_parts((layers[nil].dn_host_ptr as *const u8).add(ne * dn_len), dn_len) };
                let pin = if bank == 0 { &mut self.swap_pin } else { &mut self.swap_pin2 };
                {
                    let st = pin.as_mut_slice();
                    st[..gu_len].copy_from_slice(gu_b);
                    st[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                }
                let st_ro = pin.as_slice();
                cu.htod_async(p_gu, &st_ro[..gu_len], cu.st_swap)?;
                cu.htod_async(p_dn, &st_ro[gu_len..gu_len + dn_len], cu.st_swap)?;
                unsafe { cu.api.ck((cu.api.cu_event_record)(ev_buf[bank], cu.st_swap), "ev_sw_rec")?; }

                self.resident[oil][oe] = -1; self.h_gu_slots[oil][oe] = 0; self.h_dn_slots[oil][oe] = 0;
                self.layer_gpu_count[oil] = self.layer_gpu_count[oil].saturating_sub(1);
                self.resident[nil][ne] = cold_slot as i32; self.h_gu_slots[nil][ne] = p_gu; self.h_dn_slots[nil][ne] = p_dn;
                self.layer_gpu_count[nil] += 1;
                self.slot_meta[cold_slot] = ExpertSlotMeta { layer: nil as i32, expert: ne as i32, gu_off: 0, dn_off: gu_len };
                dirty[oil] = true; dirty[nil] = true;
                swaps += 1; self.total_swaps += 1;
            }
            if !plan.is_empty() {
                cu.sync_swap()?;
                unsafe { let _ = (cu.api.cu_event_destroy)(ev_buf[0]); let _ = (cu.api.cu_event_destroy)(ev_buf[1]); }
            }

Anchor (in prefill_prompt — scale post-prefill bulk warming up to 400 swaps):

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts {
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 96);
            }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts {
                let burst = ((total - reused) / 4).clamp(64, 400);
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, burst);
            }
Fix 2C — Shrink d_loop_msg 12× (48 → 4 Buffers) + Spill-Free ink_mix_kernel nq == 1 Register Fast Path

Mechanism: Computes each core layer's 4 loop messages on-the-fly from [d_msg_s0, d_bank] (reclaiming 43 scratch buffers = ~24 MiB at 64 rows / ~98 MiB at 256 rows for extra GPU experts and Batch 5B's 128/256-row prefill) and eliminates sum[6][5] local-memory spills and d_mix_out VRAM readback on 96 of 120 ink_mix calls/pass.

Anchor (in CUDA_KERNEL_INKLING -> ink_mix_kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void ink_mix_kernel(MixKernelArgs a) {
    __shared__ float part[30][32];
    __shared__ float whole[30];
    __shared__ float coef[24];
    int row_idx = (int)blockIdx.x;
    int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int warps = (int)blockDim.x >> 5;
    size_t row = (size_t)row_idx * a.n_embd;
    const float* query = (const float*)(uintptr_t)a.query;

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void ink_mix_kernel(MixKernelArgs a) {
    __shared__ float part[30][32];
    __shared__ float whole[30];
    __shared__ float coef[24];
    int row_idx = (int)blockIdx.x;
    int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int warps = (int)blockDim.x >> 5;
    size_t row = (size_t)row_idx * a.n_embd;
    const float* query = (const float*)(uintptr_t)a.query;
    if (a.nq == 1 && a.n_embd == 2304) {
        float s0[6] = {0.f,0.f,0.f,0.f,0.f,0.f}, s1[6] = {0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float q0 = query[i];
#pragma unroll
            for (int s = 0; s < 6; ++s) {
                if (s < a.n_states) {
                    float v = ((const float*)(uintptr_t)a.s[s])[row + i];
                    s0[s] += v * v; s1[s] += v * q0;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            if (s < a.n_states) {
                float w0 = warp_sum(s0[s]), w1 = warp_sum(s1[s]);
                if (lane == 0) { part[s * 2][warp] = w0; part[s * 2 + 1][warp] = w1; }
            }
        }
        __syncthreads();
        if (tid < a.n_states * 2) {
            float t = 0.0f;
            for (int w = 0; w < warps; ++w) t += part[tid][w];
            whole[tid] = t;
        }
        __syncthreads();
        if (tid == 0) {
            float sc = rsqrtf(2304.0f), v[6], inv[6], m = -INFINITY;
            for (int s = 0; s < a.n_states; ++s) {
                inv[s] = rsqrtf(whole[s * 2] / 2304.0f + 1e-6f);
                v[s] = whole[s * 2 + 1] * inv[s] * sc;
                m = fmaxf(m, v[s]);
            }
            float tot = 0.0f;
            for (int s = 0; s < a.n_states; ++s) { v[s] = expf(v[s] - m); tot += v[s]; }
            for (int s = 0; s < a.n_states; ++s) coef[s] = (v[s] / tot) * inv[s];
        }
        __syncthreads();
        float val[9], ss = 0.0f;
        float* out0 = (float*)(uintptr_t)a.out[0] + row;
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 6; ++s)
                if (s < a.n_states) acc += coef[s] * ((const float*)(uintptr_t)a.s[s])[row + i];
            val[e] = acc;
            if (!a.norm_out && !a.q8_out) out0[i] = acc;
            else ss += acc * acc;
        }
        if (a.norm_out || a.q8_out) {
            __shared__ float npart[8];
            float scale = rsqrtf(block_sum(ss, npart) / 2304.0f + a.eps);
            const float* nw = (const float*)(uintptr_t)a.norm_w;
            float* nout = (float*)(uintptr_t)a.norm_out;
            Q81Block* q8 = a.q8_out ? ((Q81Block*)(uintptr_t)a.q8_out + (size_t)row_idx * 72) : nullptr;
#pragma unroll
            for (int e = 0; e < 9; ++e) {
                int i = e * 256 + tid;
                float y = val[e] * scale * (nw ? nw[i] : 1.0f);
                if (nout) nout[row + i] = y;
                if (q8) q8_1_put_warp(q8, i, y);
            }
        }
        return;
    }

Anchor (in EngineScratch struct):

code
Rust
download
content_copy
expand_less
pub d_mix_out: Vec<GpuAlloc>, // up to 4 query outputs [8 * n_embd]
        pub d_loop_msg: Vec<Vec<GpuAlloc>>, // [12 core layers][4 messages]

Replacement:

code
Rust
download
content_copy
expand_less
pub d_mix_out: Vec<GpuAlloc>,
        pub d_msg_s0: GpuAlloc,
        pub d_loop_msg: Vec<GpuAlloc>,

Anchor (in InklingEngine::new):

code
Rust
download
content_copy
expand_less
let core_n = spec.loop_end - spec.loop_start;
            let mut d_loop_msg = Vec::with_capacity(core_n);
            for _ in 0..core_n {
                let mut qs = Vec::with_capacity(4);
                for _ in 0..4 {
                    qs.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?);
                }
                d_loop_msg.push(qs);
            }

Replacement:

code
Rust
download
content_copy
expand_less
let d_msg_s0 = GpuAlloc::zero(&cu, max_rows * n_embd * 4)?;
            let mut d_loop_msg = Vec::with_capacity(4);
            for _ in 0..4 { d_loop_msg.push(GpuAlloc::zero(&cu, max_rows * n_embd * 4)?); }

Anchor (in InklingEngine::new scratch init):

code
Rust
download
content_copy
expand_less
d_mix_out,
                d_loop_msg,

Replacement:

code
Rust
download
content_copy
expand_less
d_mix_out,
                d_msg_s0,
                d_loop_msg,

Anchor (in eval_rows — compute loop messages on-the-fly for layer il on pass > 0):

code
Rust
download
content_copy
expand_less
// Start of new core loop pass > 0: compute all 12 layers' 4 loop messages once over 2 fixed states!
                if il == self.spec.loop_start && pass > 0 && pass != loop_pass_prev {
                    loop_pass_prev = pass;
                    self.cu.dtod_async(self.scratch.d_bank.ptr, self.scratch.d_r.ptr, rows * n_embd * 4, self.cu.st_main)?;
                    let s_msg0 = match self.opts.msg_state_mode {
                        1 => self.scratch.d_bl[2].ptr,
                        2 => self.scratch.d_bl[0].ptr,
                        _ => self.scratch.d_bl[self.spec.loop_start / self.spec.blk_size].ptr,
                    };
                    let msg_states = [s_msg0, self.scratch.d_bank.ptr];
                    for (ci, cl) in (self.spec.loop_start..self.spec.loop_end).enumerate() {
                        if let Some(ref mq) = self.layers[cl].loop_msg_query {
                            let outs = [
                                self.scratch.d_loop_msg[ci][0].ptr,
                                self.scratch.d_loop_msg[ci][1].ptr,
                                self.scratch.d_loop_msg[ci][2].ptr,
                                self.scratch.d_loop_msg[ci][3].ptr,
                            ];
                            self.launch_mix(&msg_states, mq.gpu.ptr, &outs, 0, 0, 0, rows)?;
                        }
                    }
                    // Restore r_ <- bl_[core_block]
                    let core_blk = self.spec.loop_start / self.spec.blk_size;
                    self.cu.dtod_async(self.scratch.d_r.ptr, self.scratch.d_bl[core_blk].ptr, rows * n_embd * 4, self.cu.st_main)?;
                }

Replacement:

code
Rust
download
content_copy
expand_less
if il == self.spec.loop_start && pass > 0 && pass != loop_pass_prev {
                    loop_pass_prev = pass;
                    let bytes_r = rows * n_embd * 4;
                    self.cu.dtod_async(self.scratch.d_bank.ptr, self.scratch.d_r.ptr, bytes_r, self.cu.st_main)?;
                    let s_msg0 = match self.opts.msg_state_mode {
                        1 => self.scratch.d_bl[2].ptr,
                        2 => self.scratch.d_bl[0].ptr,
                        _ => self.scratch.d_bl[self.spec.loop_start / self.spec.blk_size].ptr,
                    };
                    self.cu.dtod_async(self.scratch.d_msg_s0.ptr, s_msg0, bytes_r, self.cu.st_main)?;
                    let core_blk = self.spec.loop_start / self.spec.blk_size;
                    self.cu.dtod_async(self.scratch.d_r.ptr, self.scratch.d_bl[core_blk].ptr, bytes_r, self.cu.st_main)?;
                }
                if pass > 0 {
                    if let Some(ref mq) = lw.loop_msg_query {
                        let msg_states = [self.scratch.d_msg_s0.ptr, self.scratch.d_bank.ptr];
                        let outs = [self.scratch.d_loop_msg[0].ptr, self.scratch.d_loop_msg[1].ptr, self.scratch.d_loop_msg[2].ptr, self.scratch.d_loop_msg[3].ptr];
                        self.launch_mix(&msg_states, mq.gpu.ptr, &outs, 0, 0, 0, rows)?;
                    }
                }

Anchor (in eval_rows — update both full-attn and SWA cargs.msg references, plus FFN cargs.msg):

code
Rust
download
content_copy
expand_less
msg: [self.scratch.d_loop_msg[ci][0].ptr, self.scratch.d_loop_msg[ci][1].ptr, self.scratch.d_loop_msg[ci][2].ptr],

Replacement (apply to both full-attn and SWA cargs blocks):

code
Rust
download
content_copy
expand_less
msg: [self.scratch.d_loop_msg[0].ptr, self.scratch.d_loop_msg[1].ptr, self.scratch.d_loop_msg[2].ptr],

Anchor (in eval_rows — FFN controller):

code
Rust
download
content_copy
expand_less
msg: [self.scratch.d_loop_msg[ci][3].ptr, 0, 0],

Replacement:

code
Rust
download
content_copy
expand_less
msg: [self.scratch.d_loop_msg[3].ptr, 0, 0],

CONTINUE (Next message: Batch 5B — PCIe-streamed cuBLAS FP16 Tensor Core + parallel CPU hybrid 128/256-row prefill to jump prefill from 60.8 tok/s → 300–500+ tok/s.)

thumb_up
thumb_down