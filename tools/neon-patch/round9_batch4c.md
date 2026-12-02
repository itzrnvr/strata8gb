edit
more_vert
Batch 4C — Part 1: Priority A KV-Reuse Fix (Zero-Recompute Exact Hits + Short-Prefix Checkpoints + Parked-Session Hits)
B4-4: Store End-of-Prefill Logits/Argmax in Prompt Checkpoint + Fix resume_prefix Exact/Partial Hits + Park Short Sessions

Mechanism: Stores last_logits (781 KB) and last_argmax inside the prompt-end checkpoint so an identical consecutive prompt restores pos == prompt.len() with 0 tokens recomputed (works for both greedy and sampled generation and reports cached_tokens = prompt.len()); lowers park_current's minimum length from 128 → 16, lowers default ckpt_every from 2048 → 256 (checkpoints = 16), and preserves the earliest prompt-prefix checkpoint during pruning.

Anchor (in mod engine -> RunOptions::default()):

code
Rust
download
content_copy
expand_less
park_mib: 1024,
                checkpoints: 8,
                ckpt_every: 2048,

Replacement:

code
Rust
download
content_copy
expand_less
park_mib: 1024,
                checkpoints: 16,
                ckpt_every: 256,

Anchor (in Checkpoint struct):

code
Rust
download
content_copy
expand_less
#[derive(Clone)]
    pub struct Checkpoint {
        pub pos: usize,
        pub conv_states: Vec<u8>,
        pub swa_k: Vec<Vec<u8>>, // per SWA visit active rows [lo..pos)
        pub swa_v: Vec<Vec<u8>>,
        pub zha_rec_k: Vec<Vec<u8>>, // per ZHA visit recent tail [(pos/csz)*csz .. pos)
        pub zha_rec_v: Vec<Vec<u8>>,
        pub df2_kv: Option<Vec<u8>>,
    }

Replacement:

code
Rust
download
content_copy
expand_less
#[derive(Clone)]
    pub struct Checkpoint {
        pub pos: usize,
        pub conv_states: Vec<u8>,
        pub swa_k: Vec<Vec<u8>>, // per SWA visit active rows [lo..pos)
        pub swa_v: Vec<Vec<u8>>,
        pub zha_rec_k: Vec<Vec<u8>>, // per ZHA visit recent tail [(pos/csz)*csz .. pos)
        pub zha_rec_v: Vec<Vec<u8>>,
        pub df2_kv: Option<Vec<u8>>,
        pub last_logits: Option<Vec<f32>>, // populated at prompt-end for zero-recompute exact-prefix hit
        pub last_argmax: Option<i32>,
    }

Anchor (in KvSessionStore — add smart checkpoint push that keeps base/earliest prefix intact):

code
Rust
download
content_copy
expand_less
pub fn clear(&mut self) {
            self.active_tokens.clear();
            self.active_ckpts.clear();
            self.parked.clear();
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn push_ckpt(&mut self, ck: Checkpoint) {
            if let Some(existing) = self.active_ckpts.iter_mut().find(|c| c.pos == ck.pos) {
                if ck.last_logits.is_some() || existing.last_logits.is_none() {
                    *existing = ck;
                }
                return;
            }
            self.active_ckpts.push(ck);
            self.active_ckpts.sort_by_key(|c| c.pos);
            while self.active_ckpts.len() > self.max_ckpts {
                // Keep index 0 (earliest shared prefix) and the latest checkpoint; drop tightest interior gap
                let mut drop_i = 1usize;
                let mut min_gap = usize::MAX;
                for i in 1..(self.active_ckpts.len() - 1) {
                    let gap = self.active_ckpts[i + 1].pos.saturating_sub(self.active_ckpts[i - 1].pos);
                    if gap < min_gap {
                        min_gap = gap;
                        drop_i = i;
                    }
                }
                self.active_ckpts.remove(drop_i);
            }
        }

        pub fn clear(&mut self) {
            self.active_tokens.clear();
            self.active_ckpts.clear();
            self.parked.clear();
        }
    }

Anchor (in InklingEngine::capture_checkpoint & restore_checkpoint):

code
Rust
download
content_copy
expand_less
let df2_kv = self.df2.as_ref().and_then(|d| d.pack_tail_log(pos));
            Ok(Checkpoint { pos, conv_states, swa_k, swa_v, zha_rec_k, zha_rec_v, df2_kv })
        }

        pub fn restore_checkpoint(&mut self, ckpt: &Checkpoint) -> Result<(), String> {

Replacement:

code
Rust
download
content_copy
expand_less
let df2_kv = self.df2.as_ref().and_then(|d| d.pack_tail_log(pos));
            Ok(Checkpoint {
                pos, conv_states, swa_k, swa_v, zha_rec_k, zha_rec_v, df2_kv,
                last_logits: None, last_argmax: None,
            })
        }

        pub fn capture_prompt_checkpoint(&self, pos: usize) -> Result<Checkpoint, String> {
            let mut ck = self.capture_checkpoint(pos)?;
            ck.last_logits = Some(self.download_last_logits(self.last_row_idx)?);
            ck.last_argmax = Some(self.last_argmax()?);
            Ok(ck)
        }

        pub fn restore_checkpoint(&mut self, ckpt: &Checkpoint) -> Result<(), String> {

Anchor (end of restore_checkpoint):

code
Rust
download
content_copy
expand_less
if let Some(ref mut d) = self.df2 {
                d.restore_tail_log(ckpt.df2_kv.as_deref(), pos);
            }
            self.pos = pos;
            Ok(())
        }

Replacement:

code
Rust
download
content_copy
expand_less
if let Some(ref mut d) = self.df2 {
                d.restore_tail_log(ckpt.df2_kv.as_deref(), pos);
            }
            if let Some(ref lg) = ckpt.last_logits {
                self.cu.htod(self.scratch.d_logits.ptr, unsafe {
                    std::slice::from_raw_parts(lg.as_ptr() as *const u8, lg.len() * 4)
                })?;
                let am = ckpt.last_argmax.unwrap_or(0);
                self.cu.htod(self.scratch.d_argmax.ptr, &am.to_le_bytes())?;
                self.last_row_idx = 0;
            }
            self.pos = pos;
            Ok(())
        }

Anchor (in park_current — lower min park length 128 → 16 so short sessions park and reuse):

code
Rust
download
content_copy
expand_less
pub fn park_current(&mut self, tokens: &[i32]) -> Result<(), String> {
            if tokens.len() < 128 || self.sessions.max_park_bytes == 0 {
                return Ok(());
            }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn park_current(&mut self, tokens: &[i32]) -> Result<(), String> {
            if tokens.len() < 16 || self.sessions.max_park_bytes == 0 {
                return Ok(());
            }

Anchor (in resume_prefix — handle full exact-prompt checkpoint hits with stored last_logits, plus partial-prefix checkpoint hits across active and parked sessions):

code
Rust
download
content_copy
expand_less
pub fn resume_prefix(&mut self, prompt: &[i32]) -> Result<usize, String> {
            if !self.opts.session_reuse || prompt.len() < 2 {
                self.reset()?;
                self.sessions.active_tokens.clear();
                self.sessions.active_ckpts.clear();
                return Ok(0);
            }
            // Limit common prefix to prompt.len() - 1 so last token ALWAYS gets evaluated for fresh logits!
            let max_match = prompt.len() - 1;
            let act_common = KvSessionStore::common_prefix(&self.sessions.active_tokens, prompt).min(max_match);
            if act_common > 0 && act_common == self.pos {
                self.sessions.prefix_hits += 1;
                self.sessions.prefix_tokens_saved += act_common;
                return Ok(act_common);
            }
            // Check checkpoints in active session
            if act_common > 0 {
                if let Some(best_ckpt) = self.sessions.active_ckpts.iter().rfind(|c| c.pos <= act_common).cloned() {
                    if best_ckpt.pos > 0 {
                        self.restore_checkpoint(&best_ckpt)?;
                        self.sessions.active_tokens.truncate(best_ckpt.pos);
                        self.sessions.prefix_hits += 1;
                        self.sessions.prefix_tokens_saved += best_ckpt.pos;
                        return Ok(best_ckpt.pos);
                    }
                }
            }
            // Check parked sessions for longest reusable checkpoint <= common prefix
            let mut best_park = None;
            let mut best_len = 0usize;
            for (i, ps) in self.sessions.parked.iter().enumerate() {
                let c = KvSessionStore::common_prefix(&ps.tokens, prompt).min(max_match);
                if let Some(ck) = ps.ckpts.iter().rfind(|ck| ck.pos <= c) {
                    if ck.pos > best_len {
                        best_len = ck.pos;
                        best_park = Some(i);
                    }
                }
            }
            if let Some(pi) = best_park {
                let old_toks = self.sessions.active_tokens.clone();
                self.park_current(&old_toks)?;
                let restored = self.unpark_session(pi, best_len)?;
                self.sessions.prefix_hits += 1;
                self.sessions.prefix_tokens_saved += restored;
                return Ok(restored);
            }
            // Otherwise park current if long enough and start fresh
            let old_toks = self.sessions.active_tokens.clone();
            self.park_current(&old_toks)?;
            self.reset()?;
            self.sessions.active_tokens.clear();
            self.sessions.active_ckpts.clear();
            Ok(0)
        }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn resume_prefix(&mut self, prompt: &[i32]) -> Result<usize, String> {
            if !self.opts.session_reuse || prompt.len() < 2 {
                self.reset()?;
                self.sessions.active_tokens.clear();
                self.sessions.active_ckpts.clear();
                return Ok(0);
            }
            let full_len = prompt.len();
            let max_match = full_len - 1;
            let act_full = KvSessionStore::common_prefix(&self.sessions.active_tokens, prompt);
            let act_common = act_full.min(max_match);

            // 1) Exact prompt match in active session: restore prompt-end checkpoint with saved logits (0 recompute!)
            if act_full == full_len {
                if let Some(exact_ck) = self.sessions.active_ckpts.iter().find(|c| c.pos == full_len && c.last_logits.is_some()).cloned() {
                    self.restore_checkpoint(&exact_ck)?;
                    self.sessions.active_tokens.truncate(full_len);
                    self.sessions.active_ckpts.retain(|c| c.pos <= full_len);
                    self.sessions.prefix_hits += 1;
                    self.sessions.prefix_tokens_saved += full_len;
                    return Ok(full_len);
                }
            }
            // 2) Active session extends strictly into the new prompt (multi-turn continuation)
            if act_common > 0 && act_common == self.pos {
                self.sessions.prefix_hits += 1;
                self.sessions.prefix_tokens_saved += act_common;
                return Ok(act_common);
            }
            // 3) Best active checkpoint <= act_common vs best parked checkpoint (including exact full_len with saved logits)
            let act_ck = if act_common > 0 {
                self.sessions.active_ckpts.iter().rfind(|c| c.pos <= act_common).cloned()
            } else {
                None
            };
            let act_ck_len = act_ck.as_ref().map(|c| c.pos).unwrap_or(0);

            let mut best_park: Option<(usize, usize)> = None;
            for (i, ps) in self.sessions.parked.iter().enumerate() {
                let c_full = KvSessionStore::common_prefix(&ps.tokens, prompt);
                if c_full == full_len {
                    if ps.ckpts.iter().any(|ck| ck.pos == full_len && ck.last_logits.is_some()) {
                        best_park = Some((i, full_len));
                        break;
                    }
                }
                let c = c_full.min(max_match);
                if let Some(ck) = ps.ckpts.iter().rfind(|ck| ck.pos <= c) {
                    if ck.pos > best_park.map(|(_, l)| l).unwrap_or(0) {
                        best_park = Some((i, ck.pos));
                    }
                }
            }

            if let Some((pi, plen)) = best_park {
                if plen > act_ck_len {
                    let old_toks = self.sessions.active_tokens.clone();
                    self.park_current(&old_toks)?;
                    let restored = self.unpark_session(pi, plen)?;
                    self.sessions.prefix_hits += 1;
                    self.sessions.prefix_tokens_saved += restored;
                    return Ok(restored);
                }
            }
            if let Some(best_ckpt) = act_ck {
                if best_ckpt.pos > 0 {
                    self.restore_checkpoint(&best_ckpt)?;
                    self.sessions.active_tokens.truncate(best_ckpt.pos);
                    self.sessions.active_ckpts.retain(|c| c.pos <= best_ckpt.pos);
                    self.sessions.prefix_hits += 1;
                    self.sessions.prefix_tokens_saved += best_ckpt.pos;
                    return Ok(best_ckpt.pos);
                }
            }
            let old_toks = self.sessions.active_tokens.clone();
            self.park_current(&old_toks)?;
            self.reset()?;
            self.sessions.active_tokens.clear();
            self.sessions.active_ckpts.clear();
            Ok(0)
        }

Anchor (in prefill_prompt — short-circuit on exact hit reused == total, use push_ckpt + capture_prompt_checkpoint, and advance by self.scratch.max_rows for 64-row prefill):

code
Rust
download
content_copy
expand_less
pub fn prefill_prompt(&mut self, all_tokens: &[i32]) -> Result<usize, String> {
            if all_tokens.is_empty() {
                return Err("Empty token prompt".to_string());
            }
            let reused = self.resume_prefix(all_tokens)?;
            let mut idx = reused;
            let total = all_tokens.len();
            while idx < total {
                let rem = total - idx;
                let step = rem.min(8);
                let is_last = idx + step == total;
                self.eval_rows(&all_tokens[idx..idx + step], is_last, false)?;
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, step, idx)?;
                }
                self.sessions.active_tokens.extend_from_slice(&all_tokens[idx..idx + step]);
                idx += step;
                if !is_last && self.sessions.ckpt_every > 0 && (self.pos % self.sessions.ckpt_every) < 8 && self.pos >= self.sessions.ckpt_every {
                    let ck = self.capture_checkpoint(self.pos)?;
                    self.sessions.active_ckpts.push(ck);
                    while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                        self.sessions.active_ckpts.remove(0);
                    }
                }
            }
            let end_ck = self.capture_checkpoint(self.pos)?;
            self.sessions.active_ckpts.push(end_ck);
            while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                self.sessions.active_ckpts.remove(0);
            }
            if self.opts.expert_swaps && !self.opts.freeze_experts {
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 96);
            }
            Ok(reused)
        }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn prefill_prompt(&mut self, all_tokens: &[i32]) -> Result<usize, String> {
            if all_tokens.is_empty() {
                return Err("Empty token prompt".to_string());
            }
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
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 96);
            }
            Ok(reused)
        }

Anchor (in generate_tokens — use push_ckpt at end of generation so prompt-end checkpoint stays pinned):

code
Rust
download
content_copy
expand_less
if let Ok(end_ck) = self.capture_checkpoint(self.pos) {
                self.sessions.active_ckpts.push(end_ck);
                while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                    self.sessions.active_ckpts.remove(0);
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
if let Ok(end_ck) = self.capture_checkpoint(self.pos) {
                self.sessions.push_ckpt(end_ck);
            }
Batch 4C — Part 2: 64-Row cuBLAS FP16 + Overlapped Batched GPU/CPU Prefill (--prefill-batch 64)
B4-5: CUDA Kernels for 64-Row Prefill (route_rows_only_kernel, 256-Group moe_group_gpu_kernel, moe_sum_add_prefill_kernel) + Shared WorkerPool Batched CPU MoE + cuBLAS FP16 Dense Projections

Mechanism: Scales eval_rows to rows <= 64 during prefill while keeping decode/verify (rows <= 8) on the exact zero-copy async doorbell path: dense projections use cuBLAS FP16 Tensor Core GEMMs (dequant_to_f16 + f32_to_f16 + gemm_f16_f32), GPU MoE chunks experts into <= 8-row groups via moe_grouped_mmvq, CPU MoE runs grouped multi-column AVX2 over all <= 512 misses in parallel with GPU MoE on st_swap, and output.weight only computes logits for the final row rows - 1.

Anchor (in CUDA_KERNEL_MMVQ — expand MoeGpuGroups to 256 groups and split any expert with > 8 rows into <= 8-row chunks so moe_grouped_mmvq_kernel works for up to rows = 64):

code
Cuda
download
content_copy
expand_less
struct MoeGpuGroups {
    int32_t n_groups;
    int32_t eid[64];
    int32_t cnt[64];
    int32_t slot[64][8];
    int32_t row[64][8];
};

extern "C" __global__ void moe_group_gpu_kernel(
    const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
    int x_every, int count, int n_expert, MoeGpuGroups* __restrict__ grp) {
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int s = 0; s < count; ++s) {
        int e = ids[s];
        if (e < 0 || e >= n_expert || slots[e] == 0) continue;
        int g = -1;
        for (int k = 0; k < ng; ++k) {
            if (grp->eid[k] == e) { g = k; break; }
        }
        if (g < 0 && ng < 64) {
            g = ng++;
            grp->eid[g] = e;
            grp->cnt[g] = 0;
        }
        if (g >= 0) {
            int c = grp->cnt[g];
            if (c < 8) {
                grp->slot[g][c] = s;
                grp->row[g][c] = s / x_every;
                grp->cnt[g] = c + 1;
            }
        }
    }
    grp->n_groups = ng;
}

Replacement:

code
Cuda
download
content_copy
expand_less
struct MoeGpuGroups {
    int32_t n_groups;
    int32_t eid[256];
    int32_t cnt[256];
    int32_t slot[256][8];
    int32_t row[256][8];
};

extern "C" __global__ void moe_group_gpu_kernel(
    const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
    int x_every, int count, int n_expert, MoeGpuGroups* __restrict__ grp) {
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int s = 0; s < count; ++s) {
        int e = ids[s];
        if (e < 0 || e >= n_expert || slots[e] == 0) continue;
        int g = -1;
        for (int k = ng - 1; k >= 0; --k) {
            if (grp->eid[k] == e && grp->cnt[k] < 8) { g = k; break; }
        }
        if (g < 0 && ng < 256) {
            g = ng++;
            grp->eid[g] = e;
            grp->cnt[g] = 0;
        }
        if (g >= 0) {
            int c = grp->cnt[g];
            grp->slot[g][c] = s;
            grp->row[g][c] = s / x_every;
            grp->cnt[g] = c + 1;
        }
    }
    grp->n_groups = ng;
}

Anchor (in CUDA_KERNEL_INKLING, right after bell_sum_add_kernel — add route_rows_only_kernel and moe_sum_add_prefill_kernel for rows > 8):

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
extern "C" __global__ void route_rows_only_kernel(
    const float* __restrict__ logits, int n_expert, int n_used, int rows,
    const float* __restrict__ bias, float w_scale,
    int32_t* __restrict__ ids, float* __restrict__ w, int32_t* __restrict__ uses) {
    int r = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (r >= rows) return;
    const float* lg = logits + (size_t)r * n_expert;
    float p[16], pick[16];
    for (int k = 0; k < 16; ++k) {
        int e = lane + k * 32;
        float s = (e < n_expert) ? (1.0f / (1.0f + expf(-lg[e]))) : -INFINITY;
        p[k] = s;
        pick[k] = (e < n_expert) ? (s + (bias ? bias[e] : 0.0f)) : -INFINITY;
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < n_used; ++j) {
        float best = -INFINITY;
        int at = n_expert;
        for (int k = 0; k < 16; ++k)
            if (pick[k] > best) { best = pick[k]; at = lane + k * 32; }
        for (int o = 16; o > 0; o >>= 1) {
            float b = __shfl_xor_sync(0xffffffffu, best, o);
            int a = __shfl_xor_sync(0xffffffffu, at, o);
            if (b > best || (b == best && a < at)) { best = b; at = a; }
        }
        int none = (at >= n_expert);
        if (none) at = 0;
        float pw = 0.0f;
        for (int k = 0; k < 16; ++k)
            if (lane + k * 32 == at) { pw = p[k]; pick[k] = -INFINITY; }
        pw = __shfl_sync(0xffffffffu, pw, at & 31);
        if (none) pw = 0.0f;
        sum += pw;
        if (lane == j) { mine = pw; my_id = at; }
    }
    if (lane < n_used) {
        ids[r * n_used + lane] = my_id;
        w[r * n_used + lane] = (mine / (sum + 1e-20f)) * w_scale;
        if (uses && my_id >= 0 && my_id < n_expert) atomicAdd(&uses[my_id], 1);
    }
}

extern "C" __global__ void moe_sum_add_prefill_kernel(
    const float* __restrict__ moe_out, const float* __restrict__ w,
    const float* __restrict__ hy, float* __restrict__ acc,
    int n, int n_used, int rows) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * n) return;
    int r = (int)(idx / n);
    int i = (int)(idx - (size_t)r * n);
    float t = 0.0f;
    if (moe_out) {
        const float* xr = moe_out + (size_t)r * n_used * n;
        const float* wr = w + (size_t)r * n_used;
        for (int k = 0; k < n_used; ++k) t += wr[k] * xr[(size_t)k * n + i];
    }
    acc[idx] = hy ? (t + hy[idx]) : t;
}

extern "C" __global__ void ink_softcap_kernel(float* __restrict__ logits, int n_keep, int n_all, int rows, float cap) {

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub route_rows_ring: CuFunction,
        pub bell_sum_add: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub route_rows_ring: CuFunction,
        pub bell_sum_add: CuFunction,
        pub route_rows_only: CuFunction,
        pub moe_sum_add_prefill: CuFunction,

Anchor:

code
Rust
download
content_copy
expand_less
route_rows_ring: get_fn("route_rows_ring_kernel")?,
                bell_sum_add: get_fn("bell_sum_add_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
route_rows_ring: get_fn("route_rows_ring_kernel")?,
                bell_sum_add: get_fn("bell_sum_add_kernel")?,
                route_rows_only: get_fn("route_rows_only_kernel")?,
                moe_sum_add_prefill: get_fn("moe_sum_add_prefill_kernel")?,

Anchor (in HybridMoECache struct — share pool: Arc<WorkerPool> so prefill reuses the exact 11-thread pool without spawning extra threads):

code
Rust
download
content_copy
expand_less
pub prof: Arc<BellProfile>,
        pub stop_flag: Arc<AtomicBool>,
        pub bell_handle: Option<std::thread::JoinHandle<()>>,
        pub total_swaps: usize,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub pool: Arc<WorkerPool>,
        pub prof: Arc<BellProfile>,
        pub stop_flag: Arc<AtomicBool>,
        pub bell_handle: Option<std::thread::JoinHandle<()>>,
        pub total_swaps: usize,
    }

Anchor (in HybridMoECache::new — construct pool once, clone into bell_handle, store in Self):

code
Rust
download
content_copy
expand_less
let bell_handle = Some(std::thread::spawn(move || {
                let _ = quant::f16_lut_ptr();
                let _ = quant::iq3_luts();
                #[cfg(target_arch = "x86_64")]
                let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2 = false;

                let pool = WorkerPool::new(n_threads);

Replacement:

code
Rust
download
content_copy
expand_less
let pool_arc = Arc::new(WorkerPool::new(n_threads));
            let pool = Arc::clone(&pool_arc);
            let bell_handle = Some(std::thread::spawn(move || {
                let _ = quant::f16_lut_ptr();
                let _ = quant::iq3_luts();
                #[cfg(target_arch = "x86_64")]
                let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2 = false;

Anchor (in HybridMoECache::new return Ok(Self { ... })):

code
Rust
download
content_copy
expand_less
d_seq,
                prof,
                stop_flag,

Replacement:

code
Rust
download
content_copy
expand_less
d_seq,
                pool: pool_arc,
                prof,
                stop_flag,

Anchor (right before pub fn maybe_swap_hot on HybridMoECache — add run_prefill_cpu_moe handling rows = 9..64 grouped across <= 128 unique experts on self.pool):

code
Rust
download
content_copy
expand_less
/// Promotes the hottest uncached core/dense expert into the coldest GPU slot between decode steps.
        pub fn maybe_swap_hot(

Replacement:

code
Rust
download
content_copy
expand_less
/// Grouped batched CPU MoE for 64-row prefill (handles up to 64*8=512 misses in one pass per layer).
        pub fn run_prefill_cpu_moe(
            &self,
            spec: &ModelSpec,
            lw: &LayerWeights,
            il: usize,
            rows: usize,
            ids: &[i32],
            wts: &[f32],
            hx: &[f32],
            skip_from: usize,
            hy_out: &mut [f32],
        ) -> bool {
            let n_embd = spec.n_embd;
            let n_ff = spec.n_ff;
            let n_used = spec.n_used;
            let mut grp_jobs: Vec<Vec<(usize, f32)>> = vec![Vec::new(); spec.n_expert];
            let mut active_eids: Vec<usize> = Vec::with_capacity(spec.n_expert);
            let mut total_jobs = 0usize;
            for r in 0..rows {
                for k in 0..n_used.min(skip_from) {
                    let e = ids[r * n_used + k];
                    if e >= 0 && (e as usize) < spec.n_expert && self.resident[il][e as usize] < 0 {
                        let eu = e as usize;
                        if grp_jobs[eu].is_empty() { active_eids.push(eu); }
                        grp_jobs[eu].push((r, wts[r * n_used + k]));
                        total_jobs += 1;
                    }
                }
            }
            if total_jobs == 0 {
                return false;
            }
            let _ = quant::f16_lut_ptr();
            let _ = quant::iq3_luts();
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;

            let qrb_in = lw.gu_ty.q8_act_type().row_bytes(n_embd);
            let qrb_dn = lw.dn_ty.q8_act_type().row_bytes(n_ff);
            let mut xq_buf = vec![0u8; rows * qrb_in];
            for r in 0..rows {
                quant::quantize_for_type(lw.gu_ty, &hx[r * n_embd..(r + 1) * n_embd], &mut xq_buf[r * qrb_in..(r + 1) * qrb_in]);
            }
            hy_out[..rows * n_embd].fill(0.0);

            // Flatten job table so each active expert owns a contiguous range [job_off[u]..job_off[u]+gl)
            let mut job_off = Vec::with_capacity(active_eids.len());
            let mut job_row = Vec::with_capacity(total_jobs);
            let mut job_wt = Vec::with_capacity(total_jobs);
            for &eu in &active_eids {
                job_off.push(job_row.len());
                for &(r, w) in &grp_jobs[eu] {
                    job_row.push(r);
                    job_wt.push(w);
                }
            }
            let mut h_all = vec![0.0f32; total_jobs * n_ff];
            let mut aq_all = vec![0u8; total_jobs * qrb_dn];
            let dn_is_q8_0 = lw.dn_ty.q8_act_type() == GgmlType::Q8_0 && (n_ff % 32 == 0);

            let gu_base = lw.gu_host_ptr;
            let gu_bytes = lw.gu_exp_bytes;
            let gu_ty = lw.gu_ty;
            let rb_gu = gu_ty.row_bytes(n_embd);
            let dn_base = lw.dn_host_ptr;
            let dn_bytes = lw.dn_exp_bytes;
            let dn_ty = lw.dn_ty;
            let rb_dn = dn_ty.row_bytes(n_ff);
            let beta = spec.situ_beta;
            let lb = spec.situ_lb;
            let h_addr = h_all.as_mut_ptr() as usize;
            let aq_addr = aq_all.as_mut_ptr() as usize;
            let hy_addr = hy_out.as_mut_ptr() as usize;

            let tiles_gu = n_ff / 32;
            let total_gu_tasks = active_eids.len() * tiles_gu;
            let next_gu = AtomicUsize::new(0);
            self.pool.run(|_, _| {
                let ha = unsafe { std::slice::from_raw_parts_mut(h_addr as *mut f32, total_jobs * n_ff) };
                let aqa = unsafe { std::slice::from_raw_parts_mut(aq_addr as *mut u8, total_jobs * qrb_dn) };
                let mut g_col = [0.0f32; 64];
                let mut u_col = [0.0f32; 64];
                let mut ys = [ptr::null::<u8>(); 64];
                loop {
                    let task = next_gu.fetch_add(1, AtomicOrd::Relaxed);
                    if task >= total_gu_tasks { break; }
                    let u = task / tiles_gu;
                    let t_blk = task % tiles_gu;
                    let r0 = t_blk * 32;
                    let r1 = r0 + 32;
                    let eid = active_eids[u];
                    let j0 = job_off[u];
                    let gl = grp_jobs[eid].len().min(64);
                    let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                    for m in 0..gl {
                        ys[m] = xq_buf[job_row[j0 + m] * qrb_in..].as_ptr();
                    }
                    for rr in r0..r1 {
                        let gw = &gu_sl[rr * rb_gu..(rr + 1) * rb_gu];
                        let uw = &gu_sl[(n_ff + rr) * rb_gu..(n_ff + rr + 1) * rb_gu];
                        quant::gemv_1row_cols_cpu(gu_ty, n_embd, gw, &ys[..gl], qrb_in, &mut g_col[..gl], use_avx2);
                        quant::gemv_1row_cols_cpu(gu_ty, n_embd, uw, &ys[..gl], qrb_in, &mut u_col[..gl], use_avx2);
                        for m in 0..gl {
                            ha[(j0 + m) * n_ff + rr] = quant::situ(g_col[m], u_col[m], beta, lb);
                        }
                    }
                    if dn_is_q8_0 {
                        let q0 = t_blk * 34;
                        for m in 0..gl {
                            let j = j0 + m;
                            quant::quantize_row_q8_0(&ha[j * n_ff + r0..j * n_ff + r1], &mut aqa[j * qrb_dn + q0..j * qrb_dn + q0 + 34]);
                        }
                    }
                }
            });
            if !dn_is_q8_0 {
                for j in 0..total_jobs {
                    quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                }
            }
            let tiles_dn = n_embd / 32;
            let next_dn = AtomicUsize::new(0);
            self.pool.run(|_, _| {
                let aqa = unsafe { std::slice::from_raw_parts(aq_addr as *const u8, total_jobs * qrb_dn) };
                let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr as *mut f32, rows * n_embd) };
                let mut d_col = [0.0f32; 64];
                let mut ys = [ptr::null::<u8>(); 64];
                loop {
                    let tile = next_dn.fetch_add(1, AtomicOrd::Relaxed);
                    if tile >= tiles_dn { break; }
                    let r0 = tile * 32;
                    let r1 = r0 + 32;
                    for (u, &eid) in active_eids.iter().enumerate() {
                        let j0 = job_off[u];
                        let gl = grp_jobs[eid].len().min(64);
                        let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                        for m in 0..gl {
                            ys[m] = aqa[(j0 + m) * qrb_dn..].as_ptr();
                        }
                        for rr in r0..r1 {
                            let dw = &dn_sl[rr * rb_dn..(rr + 1) * rb_dn];
                            quant::gemv_1row_cols_cpu(dn_ty, n_ff, dw, &ys[..gl], qrb_dn, &mut d_col[..gl], use_avx2);
                            for m in 0..gl {
                                hy_m[job_row[j0 + m] * n_embd + rr] += job_wt[j0 + m] * d_col[m];
                            }
                        }
                    }
                }
            });
            true
        }

        /// Promotes the hottest uncached core/dense expert into the coldest GPU slot between decode steps.
        pub fn maybe_swap_hot(

Anchor (in EngineScratch struct + InklingEngine::new — size scratch for max_rows = opts.prefill_batch.clamp(8, 64), keep d_logits & d_conv_snap at 8 rows, add cuBLAS FP16 workspace d_w_f16/d_x_f16 and d_hy_prefill):

code
Rust
download
content_copy
expand_less
pub d_zha_tail_part: Option<GpuAlloc>,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub d_zha_tail_part: Option<GpuAlloc>,
        pub d_w_f16: GpuAlloc,
        pub d_x_f16: GpuAlloc,
        pub d_hy_prefill: GpuAlloc,
    }

Anchor (in InklingEngine::new — max_rows & scratch sizing):

code
Rust
download
content_copy
expand_less
// Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            let max_rows = 8usize;

Replacement:

code
Rust
download
content_copy
expand_less
// Allocate runtime scratch BEFORE expert cache so cu.free_vram() reflects exact budget for experts
            let max_rows = opts.prefill_batch.clamp(8, 64);

Anchor (in InklingEngine::new — keep d_conv_snap sized for 8 rows, bump d_moe_groups to 24576, keep d_logits at 8 rows, add d_w_f16/d_x_f16/d_hy_prefill):

code
Rust
download
content_copy
expand_less
let d_conv_snap = if opts.draft_model.is_some() {
                Some(GpuAlloc::zero(&cu, max_rows * visits.len() * conv_visit_stride_bytes)?)
            } else {
                None
            };

Replacement:

code
Rust
download
content_copy
expand_less
let d_conv_snap = if opts.draft_model.is_some() {
                Some(GpuAlloc::zero(&cu, 8 * visits.len() * conv_visit_stride_bytes)?)
            } else {
                None
            };

Anchor (in InklingEngine::new — d_moe_groups, d_logits, d_argmax, and new prefill scratch):

code
Rust
download
content_copy
expand_less
d_moe_groups: GpuAlloc::zero(&cu, 8192)?,
                d_moe_gu_y: GpuAlloc::zero(&cu, max_rows * spec.n_used * (2 * n_ff) * 4)?,
                d_moe_situ_y: GpuAlloc::zero(&cu, max_rows * spec.n_used * n_ff * 4)?,
                d_moe_situ_q8: GpuAlloc::zero(&cu, max_rows * spec.n_used * (n_ff / 32) * 36)?,
                d_moe_dn_y: GpuAlloc::zero(&cu, max_rows * spec.n_used * n_embd * 4)?,
                d_logits: GpuAlloc::zero(&cu, max_rows * spec.n_vocab * 4)?,
                d_argmax: GpuAlloc::zero(&cu, max_rows * 4)?,

Replacement:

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
                d_logits: GpuAlloc::zero(&cu, 8 * spec.n_vocab * 4)?,
                d_argmax: GpuAlloc::zero(&cu, 8 * 4)?,

Anchor (end of scratch init in InklingEngine::new):

code
Rust
download
content_copy
expand_less
d_zha_tail_part: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * (spec.head_dim + 2) * 4)?)
                } else { None },
            };

Replacement:

code
Rust
download
content_copy
expand_less
d_zha_tail_part: if zha_enabled {
                    Some(GpuAlloc::zero(&cu, 8 * spec.n_head * (spec.head_dim + 2) * 4)?)
                } else { None },
                d_w_f16: GpuAlloc::zero(&cu, 3072 * 2304 * 2)?,
                d_x_f16: GpuAlloc::zero(&cu, max_rows * 3072 * 2)?,
                d_hy_prefill: GpuAlloc::zero(&cu, max_rows * n_embd * 4)?,
            };

Anchor (in rewind_speculative — d_conv_snap stride is fixed at 8 rows):

code
Rust
download
content_copy
expand_less
let max_r = self.scratch.max_rows;
            if row_idx >= max_r {

Replacement:

code
Rust
download
content_copy
expand_less
let max_r = 8usize;
            if row_idx >= max_r {

Anchor (in eval_rows — d_conv_snap stride fixed at 8 rows):

code
Rust
download
content_copy
expand_less
let (ksnp, vsnp, asnp, fsnp) = if snap_base != 0 {
                    let v_snap_base = snap_base + (v_idx * self.scratch.max_rows * self.scratch.conv_visit_stride_bytes) as u64;
                    (
                        v_snap_base + (self.scratch.max_rows * self.scratch.conv_k_off) as u64,
                        v_snap_base + (self.scratch.max_rows * self.scratch.conv_v_off) as u64,
                        v_snap_base + (self.scratch.max_rows * self.scratch.conv_a_off) as u64,
                        v_snap_base + (self.scratch.max_rows * self.scratch.conv_f_off) as u64,
                    )
                } else {

Replacement:

code
Rust
download
content_copy
expand_less
let (ksnp, vsnp, asnp, fsnp) = if snap_base != 0 && rows <= 8 {
                    let v_snap_base = snap_base + (v_idx * 8 * self.scratch.conv_visit_stride_bytes) as u64;
                    (
                        v_snap_base + (8 * self.scratch.conv_k_off) as u64,
                        v_snap_base + (8 * self.scratch.conv_v_off) as u64,
                        v_snap_base + (8 * self.scratch.conv_a_off) as u64,
                        v_snap_base + (8 * self.scratch.conv_f_off) as u64,
                    )
                } else {

Anchor (in InklingEngine — add cuBLAS FP16 prefill projection helpers right after launch_mmvq_mixed):

code
Rust
download
content_copy
expand_less
fn launch_rms_norm(&self, x: CuDevPtr, w: CuDevPtr, y: CuDevPtr, q8: CuDevPtr, n: usize, rows: usize) -> Result<(), String> {

Replacement:

code
Rust
download
content_copy
expand_less
fn launch_proj_one(
            &self,
            w: &DenseMat,
            x_f32: CuDevPtr,
            x_q8: CuDevPtr,
            y: CuDevPtr,
            rows: usize,
            x_f16_ready: bool,
        ) -> Result<(), String> {
            if rows <= 8 {
                let x_act = if matches!(w.ty, GgmlType::F32 | GgmlType::BF16) { x_f32 } else { x_q8 };
                return self.launch_mmvq(w, x_act, y, rows);
            }
            let cublas_ok = !self.cu.cublas.is_null()
                && w.n_out * w.n_in <= 3072 * 2304
                && matches!(
                    w.ty,
                    GgmlType::F32 | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Q4_0
                        | GgmlType::IQ4_NL | GgmlType::MXFP4 | GgmlType::IQ3_S | GgmlType::Q6_K
                );
            if cublas_ok {
                if !x_f16_ready {
                    let n_el = rows * w.n_in;
                    let (mut fx, mut fy, mut fn_) = (x_f32, self.scratch.d_x_f16.ptr, n_el);
                    self.kernels.launch(&self.cu, self.kernels.f32_to_f16, (((n_el + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut fx), cptr(&mut fy), cptr(&mut fn_)])?;
                }
                let (mut win, mut wout, mut ty_i, mut ni, mut no) =
                    (w.gpu.ptr, self.scratch.d_w_f16.ptr, w.ty as i32, w.n_in as i32, w.n_out as i32);
                self.kernels.launch(&self.cu, self.kernels.dequant_to_f16, (w.n_out as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut win), cptr(&mut wout), cptr(&mut ty_i), cptr(&mut ni), cptr(&mut no)])?;
                return self.cu.gemm_f16_f32(w.n_out as i32, rows as i32, w.n_in as i32, self.scratch.d_w_f16.ptr, self.scratch.d_x_f16.ptr, y);
            }
            let x_is_f32 = matches!(w.ty, GgmlType::F32 | GgmlType::BF16);
            let x_row_b = if x_is_f32 { w.n_in * 4 } else { (w.n_in / 32) * 36 };
            let mut off = 0usize;
            while off < rows {
                let chunk = (rows - off).min(8);
                let xp = (if x_is_f32 { x_f32 } else { x_q8 }) + (off * x_row_b) as u64;
                let yp = y + (off * w.n_out * 4) as u64;
                self.launch_mmvq(w, xp, yp, chunk)?;
                off += chunk;
            }
            Ok(())
        }

        fn launch_proj_batch(
            &self,
            mats: &[(&DenseMat, CuDevPtr)],
            x_f32: CuDevPtr,
            x_q8: CuDevPtr,
            n_in: usize,
            rows: usize,
        ) -> Result<(), String> {
            if rows <= 8 {
                return self.launch_mmvq_mixed(mats, x_q8, n_in, rows);
            }
            if !self.cu.cublas.is_null() {
                let n_el = rows * n_in;
                let (mut fx, mut fy, mut fn_) = (x_f32, self.scratch.d_x_f16.ptr, n_el);
                self.kernels.launch(&self.cu, self.kernels.f32_to_f16, (((n_el + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut fx), cptr(&mut fy), cptr(&mut fn_)])?;
                for &(m, yp) in mats {
                    self.launch_proj_one(m, x_f32, x_q8, yp, rows, true)?;
                }
                return Ok(());
            }
            let x_row_b = (n_in / 32) * 36;
            let mut off = 0usize;
            while off < rows {
                let chunk = (rows - off).min(8);
                let mut shifted: Vec<(&DenseMat, CuDevPtr)> = Vec::with_capacity(mats.len());
                for &(m, yp) in mats {
                    shifted.push((m, yp + (off * m.n_out * 4) as u64));
                }
                self.launch_mmvq_mixed(&shifted, x_q8 + (off * x_row_b) as u64, n_in, chunk)?;
                off += chunk;
            }
            Ok(())
        }

        fn launch_rms_norm(&self, x: CuDevPtr, w: CuDevPtr, y: CuDevPtr, q8: CuDevPtr, n: usize, rows: usize) -> Result<(), String> {

Anchor (in eval_rows — step 2 Q/K/V/gate/rel/sink projections using launch_proj_batch / launch_proj_one for cuBLAS 64-row prefill):

code
Rust
download
content_copy
expand_less
// 2) Q, Gate, Rel, Sink, K, V projections
                if lw.is_full {
                    self.launch_mmvq_mixed(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_q8[0].ptr,
                        n_embd,
                        rows,
                    )?;
                    let kcp = lw.attn_k_conv_proj.as_ref().unwrap();
                    let vcp = lw.attn_v_conv_proj.as_ref().unwrap();
                    self.launch_mmvq_mixed(&[(&lw.attn_k, self.scratch.d_kraw.ptr), (kcp, self.scratch.d_kdyn.ptr)], self.scratch.d_x_q8[1].ptr, n_embd, rows)?;
                    self.launch_mmvq_mixed(&[(&lw.attn_v, self.scratch.d_vraw.ptr), (vcp, self.scratch.d_vdyn.ptr)], self.scratch.d_x_q8[2].ptr, n_embd, rows)?;
                } else if pass == 0 {
                    self.launch_mmvq_mixed(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_k, self.scratch.d_kraw.ptr),
                            (&lw.attn_v, self.scratch.d_vraw.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_q8[0].ptr,
                        n_embd,
                        rows,
                    )?;
                } else {
                    self.launch_mmvq_mixed(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_q8[0].ptr,
                        n_embd,
                        rows,
                    )?;
                    self.launch_mmvq(&lw.attn_k, self.scratch.d_x_q8[1].ptr, self.scratch.d_kraw.ptr, rows)?;
                    self.launch_mmvq(&lw.attn_v, self.scratch.d_x_q8[2].ptr, self.scratch.d_vraw.ptr, rows)?;
                }

Replacement:

code
Rust
download
content_copy
expand_less
// 2) Q, Gate, Rel, Sink, K, V projections (MMVQ for rows<=8, cuBLAS FP16 TC for prefill rows>8)
                if lw.is_full {
                    self.launch_proj_batch(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows,
                    )?;
                    let kcp = lw.attn_k_conv_proj.as_ref().unwrap();
                    let vcp = lw.attn_v_conv_proj.as_ref().unwrap();
                    self.launch_proj_batch(&[(&lw.attn_k, self.scratch.d_kraw.ptr), (kcp, self.scratch.d_kdyn.ptr)], self.scratch.d_x_norm[1].ptr, self.scratch.d_x_q8[1].ptr, n_embd, rows)?;
                    self.launch_proj_batch(&[(&lw.attn_v, self.scratch.d_vraw.ptr), (vcp, self.scratch.d_vdyn.ptr)], self.scratch.d_x_norm[2].ptr, self.scratch.d_x_q8[2].ptr, n_embd, rows)?;
                } else if pass == 0 {
                    self.launch_proj_batch(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_k, self.scratch.d_kraw.ptr),
                            (&lw.attn_v, self.scratch.d_vraw.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows,
                    )?;
                } else {
                    self.launch_proj_batch(
                        &[
                            (&lw.attn_q, self.scratch.d_q.ptr),
                            (&lw.attn_gate, self.scratch.d_gate.ptr),
                            (&lw.attn_rel, self.scratch.d_rel.ptr),
                            (&lw.attn_sink_proj, self.scratch.d_sink.ptr),
                        ],
                        self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows,
                    )?;
                    self.launch_proj_one(&lw.attn_k, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_q8[1].ptr, self.scratch.d_kraw.ptr, rows, false)?;
                    self.launch_proj_one(&lw.attn_v, self.scratch.d_x_norm[2].ptr, self.scratch.d_x_q8[2].ptr, self.scratch.d_vraw.ptr, rows, false)?;
                }

Anchor (in eval_rows — step 5 attn_output using cuBLAS FP16 when rows > 8):

code
Rust
download
content_copy
expand_less
// 5) Fused Gate * Sigmoid -> Q8_1, attn_output projection, attn_post_conv
                {
                    let (mut px, mut pg, mut pq, mut ni, mut nr) =
                        (self.scratch.d_attn_o.ptr, self.scratch.d_gate.ptr, self.scratch.d_x_q8[0].ptr, (n_head * dim) as i32, rows as i32);
                    self.kernels.launch(&self.cu, self.kernels.ink_mul_sigmoid_q8_1, (rows as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pg), cptr(&mut pq), cptr(&mut ni), cptr(&mut nr)])?;
                    self.launch_mmvq(&lw.attn_output, self.scratch.d_x_q8[0].ptr, self.scratch.d_delta.ptr, rows)?;
                }

Replacement:

code
Rust
download
content_copy
expand_less
// 5) Fused Gate * Sigmoid -> Q8_1 (decode/verify) or cuBLAS FP16 (prefill rows > 8)
                if rows <= 8 {
                    let (mut px, mut pg, mut pq, mut ni, mut nr) =
                        (self.scratch.d_attn_o.ptr, self.scratch.d_gate.ptr, self.scratch.d_x_q8[0].ptr, (n_head * dim) as i32, rows as i32);
                    self.kernels.launch(&self.cu, self.kernels.ink_mul_sigmoid_q8_1, (rows as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pg), cptr(&mut pq), cptr(&mut ni), cptr(&mut nr)])?;
                    self.launch_mmvq(&lw.attn_output, self.scratch.d_x_q8[0].ptr, self.scratch.d_delta.ptr, rows)?;
                } else {
                    let n_tot = rows * n_head * dim;
                    let (mut px, mut pg, mut pn) = (self.scratch.d_attn_o.ptr, self.scratch.d_gate.ptr, n_tot);
                    self.kernels.launch(&self.cu, self.kernels.ink_mul_sigmoid, (((n_tot + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pg), cptr(&mut pn)])?;
                    self.launch_proj_one(&lw.attn_output, self.scratch.d_attn_o.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_delta.ptr, rows, false)?;
                }

Anchor (in eval_rows — step 7 MoE: keep async doorbell for rows <= 8, add overlapped 64-row GPU+CPU batched path for rows > 8, and single-last-row logits when rows > 8):

code
Rust
download
content_copy
expand_less
// 7) MoE router + Doorbell + GPU/CPU hybrid SiTU MoE
                self.launch_mmvq(&lw.ffn_gate_inp, self.scratch.d_x_norm[0].ptr, self.scratch.d_r_logits.ptr, rows)?;
                {
                    let skip_from = if self.opts.tail_skip == 0 || self.opts.tail_skip > self.spec.n_used {
                        self.spec.n_used as i32
                    } else {
                        self.opts.tail_skip as i32
                    };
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

Replacement:

code
Rust
download
content_copy
expand_less
// 7) MoE router + Doorbell (rows <= 8) OR Overlapped 64-Row Prefill GPU+CPU MoE (rows > 8)
                self.launch_proj_one(&lw.ffn_gate_inp, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_r_logits.ptr, rows, false)?;
                let skip_from = if self.opts.tail_skip == 0 || self.opts.tail_skip > self.spec.n_used {
                    self.spec.n_used as i32
                } else {
                    self.opts.tail_skip as i32
                };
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

Anchor (close the else { right before // 8) ffn_post_conv in eval_rows):

code
Rust
download
content_copy
expand_less
if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 5];
                        self.cu.record_event(ev)?;
                    }
                }

                // 8) ffn_post_conv -> r_ += conv(ffn_delta)

Replacement:

code
Rust
download
content_copy
expand_less
if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 5];
                        self.cu.record_event(ev)?;
                    }
                }
                }

                // 8) ffn_post_conv -> r_ += conv(ffn_delta)

Anchor (in eval_rows — compute output_w logits only on last row rows - 1 when rows > 8, setting self.last_row_idx = 0):

code
Rust
download
content_copy
expand_less
if want_logits {
                    self.launch_mmvq(&self.output_w, self.scratch.d_x_q8[0].ptr, self.scratch.d_logits.ptr, rows)?;
                    let total = rows * self.spec.n_vocab;
                    let (mut plg, mut nk_i, mut na_i, mut r_i, mut cap_f) =
                        (self.scratch.d_logits.ptr, self.spec.n_unpadded as i32, self.spec.n_vocab as i32, rows as i32, self.spec.softcap);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.ink_softcap,
                        (((total + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut plg), cptr(&mut nk_i), cptr(&mut na_i), cptr(&mut r_i), cptr(&mut cap_f)],
                    )?;
                    let (mut px, mut po, mut n_i, mut st_i, mut r_a) =
                        (self.scratch.d_logits.ptr, self.scratch.d_argmax.ptr, self.spec.n_unpadded as i32, self.spec.n_vocab as i32, rows as i32);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.argmax_f32,
                        (rows as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut px), cptr(&mut po), cptr(&mut n_i), cptr(&mut st_i), cptr(&mut r_a)],
                    )?;
                }
            }

            if do_prof {
                let ev = self.prof_events.as_ref().unwrap().evs[nv * 6 + 1];
                self.cu.record_event(ev)?;
            }
            self.cu.sync()?;
            self.pos += rows;
            self.last_row_idx = rows - 1;

Replacement:

code
Rust
download
content_copy
expand_less
if want_logits {
                    let (logit_rows, q8_src) = if rows > 8 {
                        (1usize, self.scratch.d_x_q8[0].ptr + ((rows - 1) * (n_embd / 32) * 36) as u64)
                    } else {
                        (rows, self.scratch.d_x_q8[0].ptr)
                    };
                    self.launch_mmvq(&self.output_w, q8_src, self.scratch.d_logits.ptr, logit_rows)?;
                    let total = logit_rows * self.spec.n_vocab;
                    let (mut plg, mut nk_i, mut na_i, mut r_i, mut cap_f) =
                        (self.scratch.d_logits.ptr, self.spec.n_unpadded as i32, self.spec.n_vocab as i32, logit_rows as i32, self.spec.softcap);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.ink_softcap,
                        (((total + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut plg), cptr(&mut nk_i), cptr(&mut na_i), cptr(&mut r_i), cptr(&mut cap_f)],
                    )?;
                    let (mut px, mut po, mut n_i, mut st_i, mut r_a) =
                        (self.scratch.d_logits.ptr, self.scratch.d_argmax.ptr, self.spec.n_unpadded as i32, self.spec.n_vocab as i32, logit_rows as i32);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.argmax_f32,
                        (logit_rows as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [cptr(&mut px), cptr(&mut po), cptr(&mut n_i), cptr(&mut st_i), cptr(&mut r_a)],
                    )?;
                }
            }

            if do_prof {
                let ev = self.prof_events.as_ref().unwrap().evs[nv * 6 + 1];
                self.cu.record_event(ev)?;
            }
            self.cu.sync()?;
            self.pos += rows;
            self.last_row_idx = if rows > 8 { 0 } else { rows - 1 };
Benchmark Ladder (2K → 32K → 128K → 500K + KV Reuse Verification)

Safety & Launch Rules:

Thermal / AC guards before & during every rung: CPU ≤ 88 °C (cool down to ≤ 72 °C between rungs), GPU ≤ 83 °C, AC charger abort-after-3s.

Always launch --serve detached via WMI (Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=...}) so SSH disconnects never kill the server.

First verify both self-tests pass after building:

strata8gb --self-test-cpu (includes new 1row_cols & 2row_c1 parity assertions)

strata8gb --self-test-cuda

Common Flags:
--use-df2 --use-zha --zha-pool 320 --vram-reserve-mib 96 --tail-skip 5 --prefill-batch 64 --profile

Rung	Fixture / Input	--max-context	-n (new tok)	What to Report
0. KV Reuse (Server)	Detached --serve --port 8091 + 2 identical POST /v1/completions (21-tok Fibonacci prompt, max_tokens=16, temp=0), then a 2-turn shared-prefix request	4096	16	Req 2 usage.cached_tokens (expect 21), prefill_ms (expect < 5 ms), /v1/kv/status prefix_hits & prefix_tokens_saved, outputs bit-identical
1. 2K Smoke + Warm	--tokens-file D:\perf500k\fixtures\ids-smoke2k.txt (run 256 tok; check W1 cold & warm steady)	4096	256	Prefill tok/s, decode tok/s, bell_wait, CPU Bell MoE (jobs/uniq/batch), moe_gpu, dflash2 accept %, swaps
2. 32K Mid-Context	First 32,768 tokens of D:\perf500k\fixtures\ids128k-diverse.txt	36864	128	Prefill tok/s, decode tok/s, ZHA attn_kernel ms/tok, zha_chunks_built (~512), free VRAM MiB, GPU slots
3. 128K Long-Context	--tokens-file D:\perf500k\fixtures\ids128k-diverse.txt	135168	128	Prefill tok/s, decode tok/s, ZHA attn_kernel ms/tok, zha_chunks_built (~2,000), RAM/VRAM usage, max CPU/GPU °C
4. 500K Target	--tokens-file D:\perf500k\fixtures\prompt500k-prose.txt (or ids250k-diverse.txt first as 250K stepping stone)	524288	128	Prefill total s & tok/s, decode tok/s (target ≥ 50 tok/s), bell_wait, attn_kernel ms/tok, zha_chunks_built (~7,812), swaps, prefix reuse on a 2nd query

Run Rung 0 + Rung 1 first and paste back the exact --profile + /v1/kv/status output so we can verify KV reuse, the new dual-pool hot-expert hit rate, and 64-row prefill speed before stepping up to 32K/128K/500K!

thumb_up
thumb_down