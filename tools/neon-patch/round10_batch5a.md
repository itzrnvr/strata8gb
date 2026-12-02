more_vert
Batch 5A — Priority 0 Server Fix + 2K Diverse Decode Fix (ZHA Recent-256 Bug + Bulk Cache Warming + Lean Megakernel Memory)
Root Causes Found

Priority 0 (cublasGemmEx error 13 on --serve only): serve_http spawns a fresh OS thread per request (std::thread::spawn) where no CUDA context is bound (cuCtxSetCurrent was only ever called on the main thread inside cuCtxCreate). cublasGemmEx requires the calling thread's current context to match the context that created self.cublas. Binding self.cu.bind() (cuCtxSetCurrent(self.ctx)) on entry fixes both cuBLAS and cuMemGetInfo on every spawned server thread.

2K diverse decode collapse (21.3 tok/s, DFlash2 22/62 = 35.5%):

ZHA recent = 0 accuracy bug: In Batch 4B we wrote n_ch_far = p_start / z.csz, which pushed the immediately preceding tokens (pos - 64 .. pos - 1) into 4-bit ZHA scoring without rel_bias instead of keeping the last 256 tokens always in exact Q8_0 ring attention (as patch6 does with z.recent = 256). That never triggered on the 21-token Fibonacci prompt (21/64 == 0), where decode already hit 60.3 tok/s (96.4% accept), but broke attention at pos >= 64 and crashed 2K acceptance from ~70%+ to 35.5%.

Cold expert cache (swaps = 156 vs PolyStrata's 1,393): Post-prefill swaps were capped at 96 (out of ~1,250 blindly seeded slots), leaving ~90% of VRAM holding cold seed experts on diverse 2K prompts.

Fix 1 (Priority 0 — Blocking Server Bug): Bind CUDA Context on Calling Thread (CuContextState::bind)

Mechanism: Calls cuCtxSetCurrent(self.ctx) on the calling thread at engine entry points and inside free_vram(), ensuring spawned HTTP worker threads always have the exact CUDA context that owns self.cublas bound before any cuBLAS or Driver API call.

Anchor (in mod cu -> CuContextState::free_vram):

code
Rust
download
content_copy
expand_less
pub fn free_vram(&self) -> usize {
            unsafe {
                let mut free = 0usize;
                let mut total = 0usize;
                if (self.api.cu_mem_get_info)(&mut free, &mut total) == 0 {
                    free
                } else {
                    0
                }
            }
        }

Replacement:

code
Rust
download
content_copy
expand_less
#[inline]
        pub fn bind(&self) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_ctx_set_current)(self.ctx), "cuCtxSetCurrent") }
        }

        pub fn free_vram(&self) -> usize {
            let _ = self.bind();
            unsafe {
                let mut free = 0usize;
                let mut total = 0usize;
                if (self.api.cu_mem_get_info)(&mut free, &mut total) == 0 {
                    free
                } else {
                    0
                }
            }
        }

Anchor (in InklingEngine::reset):

code
Rust
download
content_copy
expand_less
pub fn reset(&mut self) -> Result<(), String> {
            self.cu.memset_zero_async(self.scratch.d_conv_states.ptr, self.scratch.d_conv_states.bytes, self.cu.st_main)?;

Replacement:

code
Rust
download
content_copy
expand_less
pub fn reset(&mut self) -> Result<(), String> {
            self.cu.bind()?;
            self.cu.memset_zero_async(self.scratch.d_conv_states.ptr, self.scratch.d_conv_states.bytes, self.cu.st_main)?;

Anchor (in InklingEngine::eval_rows):

code
Rust
download
content_copy
expand_less
pub fn eval_rows(&mut self, ids: &[i32], want_logits: bool, snap_conv: bool) -> Result<(), String> {
            let rows = ids.len();

Replacement:

code
Rust
download
content_copy
expand_less
pub fn eval_rows(&mut self, ids: &[i32], want_logits: bool, snap_conv: bool) -> Result<(), String> {
            self.cu.bind()?;
            let rows = ids.len();

Anchor (in InklingEngine::trim_kv & generate_tokens):

code
Rust
download
content_copy
expand_less
pub fn trim_kv(&mut self, keep_pos: usize, clear_parked: bool) -> Result<usize, String> {
            if clear_parked {

Replacement:

code
Rust
download
content_copy
expand_less
pub fn trim_kv(&mut self, keep_pos: usize, clear_parked: bool) -> Result<usize, String> {
            self.cu.bind()?;
            if clear_parked {

Anchor (in InklingEngine::generate_tokens):

code
Rust
download
content_copy
expand_less
let t_pf = Instant::now();
            let reused = self.prefill_prompt(prompt_ids)?;

Replacement:

code
Rust
download
content_copy
expand_less
self.cu.bind()?;
            let t_pf = Instant::now();
            let reused = self.prefill_prompt(prompt_ids)?;
Fix 2A (Priority 1 — Fixes 2K Acceptance Collapse 35.5% → 70%+): Keep Last 256 Tokens Always Exact in ZHA Q8_0 Ring (Including Checkpoints)

Mechanism: Mirrors PolyStrata's z.recent = 256 bounda

thumb_up
thumb_down