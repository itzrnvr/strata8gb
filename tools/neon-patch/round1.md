edit
more_vert
1. Ranked Diagnosis of the ~30 ms/token Gap

With ~1130–1274 VRAM expert slots on RTX 3070 Ti (8 GB) and visits = 48 (6 prologue + 3×12 core + 6 coda), the theoretical DDR5 bandwidth floor for the remaining CPU experts is ~17–20 ms/token (matching strata-poly's 20.3 ms/token overlapped CPU work / 22 ms/token total). Here is where the extra ~30–50 ms/token in strata8gb-main.rs lives, ranked by expected impact:

Broken GPU mmvq_kernel / mmvq_mixed_kernel / moe_ids_mmvq_kernel (~10–20 ms/token)

72% idle threads per block: mmvq_kernel and moe_ids_mmvq_kernel launch 256 threads/block (8 warps) per single output row, even though IQ3_S (n_in=2304, nb*8=72) and IQ4_NL/Q5_0 (n_in=1152, nb*2=72) only have 72 work items — 184 of 256 threads do nothing while still paying __syncthreads() and shared-memory reduction.

Local-memory register spills + ncols× redundant weight decoding: ncols is a runtime int, so float tmp[8] indexed by c < ncols spills to local memory, and mmvq_compute_row calls dot_*_q8_1_call(w_row, ...) inside for (int c = 0; c < ncols; ++c) — re-running all c_iq3s_grid / table16_lookup / bit-unpack / f16_to_f32 decodes 7–8 times on the exact same weights! This hits output.weight (201,024 rows) twice per DFlash2 round (ncols=7 in draft_block and ncols=8 in eval_rows), plus all 48 visits' attention projections.

Empty GPU MoE launches on outer layers: Prologue/coda layers (0..6, 18..24) hold 0 GPU experts, yet eval_rows still launches moe_ids_mmvq (gate_up) + situ_rows + moe_ids_mmvq (down) across count (up to 3.5M empty blocks per 8-token verify step).

CPU Bell MoE Worker Bottlenecks & Lack of Row-Grouping (~6–12 ms/token)

No expert deduplication/grouping across rows = 1..8: During DFlash2 verify (rows=8, nj up to 64), multiple tokens select the same uncached expert eid, yet bell_handle loops for j in 0..nj, streaming each 4.1 MB expert from DDR5 2–4× redundantly instead of reading 4-row L1D strips once across all rows sharing eid.

576 heap allocations/forward pass inside workers: Barrier 2 allocates let mut dn_buf = vec![0.0f32; r1 - r0]; inside every worker thread on every visit, causing Windows HeapAlloc lock contention across threads.

Workers fall asleep mid-token: WorkerPool spins only 8000 PAUSE loops (~120 µs on Zen 3), so all worker threads sleep on the condvar during every layer's attention phase and pay Windows WakeAllConditionVariable latency 48× per pass.

12 threads on an 8-core CPU + single-threaded scalar quantization + software f16_to_f32: 12 threads oversubscribe 4 cores with SMT (worsening barrier tail latency); quantize_for_type runs single-threaded between Barrier 1 and Barrier 2; and dot_iq4_nl_q8_0_x4_avx2 / dot_q5_0_q8_0_x4_avx2 / dot_iq3_s_q8_K_x4_avx2 invoke branchy software f16_to_f32 in the inner block loop. (Also watch --profile to confirm whether any layer's dn_ty falls back to dot_scalar.)

Windows WDDM Doorbell Buffering, Uncoalesced Loop Controllers, & Synchronous Swaps (~3–6 ms/token)

WDDM batch delay before ringing the first bell: On Windows 11 WDDM without CUDA graphs, eval_rows queues ~800 kernels with no cuStreamQuery flush until the final cuStreamSynchronize, delaying when the GPU actually kicks off layer 0 and rings the CPU doorbell.

32× uncoalesced reads in ink_control3_gate_kernel: Adjacent threads i, i+1 read w_gain[i * 64 + k] with a 256-byte stride across all 24 core loop visits on passes 1–2.

Heavy maybe_swap_hot every 4 steps: Copies pageable mmap memory on st_swap, then runs up to 8 synchronous cu.htod (cuStreamSynchronize on st_main) calls every 4 steps.

Secondary candidates (to verify with --profile before Batch 2)

Dflash2Drafter::feed_context_dev does a pageable dtoh_async + cu.sync() every verify step just for the host checkpoint log.

ink_mix_kernel (1 block for rows=1, runtime-indexed sum[6][5] spills) and ink_conv_update_kernel (past[8] runtime-indexed).

moe_ids_mmvq_kernel expert-grouping on GPU for rows > 1 (likewise avoiding duplicate VRAM reads when multiple verify rows pick the same resident expert).

2. Profiling Patch (--profile Flag)

This patch adds cuStreamQuery + cuEventElapsedTime to CudaApi, adds zero-sync GPU CUDA-event phase timing in eval_rows, adds atomic CPU-side breakdown counters inside bell_handle (including unique vs. total CPU expert evals and layer quant types), and prints a clean per-token table at the end of a run when --profile is passed (zero overhead when off).

Patch P1 — Load cuStreamQuery & cuEventElapsedTime and add helpers in mod cu

Anchor:

code
Rust
download
content_copy
expand_less
pub cu_stream_destroy: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_sync: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_wait_event: extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult,
        pub cu_event_create: extern "system" fn(*mut CuEvent, c_uint) -> CuResult,
        pub cu_event_record: extern "system" fn(CuEvent, CuStream) -> CuResult,
        pub cu_event_sync: extern "system" fn(CuEvent) -> CuResult,
        pub cu_event_destroy: extern "system" fn(CuEvent) -> CuResult,

Replacement:

code
Rust
download
content_copy
expand_less
pub cu_stream_destroy: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_sync: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_query: extern "system" fn(CuStream) -> CuResult,
        pub cu_stream_wait_event: extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult,
        pub cu_event_create: extern "system" fn(*mut CuEvent, c_uint) -> CuResult,
        pub cu_event_record: extern "system" fn(CuEvent, CuStream) -> CuResult,
        pub cu_event_sync: extern "system" fn(CuEvent) -> CuResult,
        pub cu_event_elapsed_time: extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
        pub cu_event_destroy: extern "system" fn(CuEvent) -> CuResult,

Anchor:

code
Rust
download
content_copy
expand_less
cu_stream_destroy: std::mem::transmute(win::load_sym(nvcuda, "cuStreamDestroy_v2")?),
                    cu_stream_sync: std::mem::transmute(win::load_sym(nvcuda, "cuStreamSynchronize")?),
                    cu_stream_wait_event: std::mem::transmute(win::load_sym(nvcuda, "cuStreamWaitEvent")?),
                    cu_event_create: std::mem::transmute(win::load_sym(nvcuda, "cuEventCreate")?),
                    cu_event_record: std::mem::transmute(win::load_sym(nvcuda, "cuEventRecord")?),
                    cu_event_sync: std::mem::transmute(win::load_sym(nvcuda, "cuEventSynchronize")?),
                    cu_event_destroy: std::mem::transmute(win::load_sym(nvcuda, "cuEventDestroy_v2")?),

Replacement:

code
Rust
download
content_copy
expand_less
cu_stream_destroy: std::mem::transmute(win::load_sym(nvcuda, "cuStreamDestroy_v2")?),
                    cu_stream_sync: std::mem::transmute(win::load_sym(nvcuda, "cuStreamSynchronize")?),
                    cu_stream_query: std::mem::transmute(win::load_sym(nvcuda, "cuStreamQuery")?),
                    cu_stream_wait_event: std::mem::transmute(win::load_sym(nvcuda, "cuStreamWaitEvent")?),
                    cu_event_create: std::mem::transmute(win::load_sym(nvcuda, "cuEventCreate")?),
                    cu_event_record: std::mem::transmute(win::load_sym(nvcuda, "cuEventRecord")?),
                    cu_event_sync: std::mem::transmute(win::load_sym(nvcuda, "cuEventSynchronize")?),
                    cu_event_elapsed_time: std::mem::transmute(win::load_sym(nvcuda, "cuEventElapsedTime")?),
                    cu_event_destroy: std::mem::transmute(win::load_sym(nvcuda, "cuEventDestroy_v2")?),

Anchor:

code
Rust
download
content_copy
expand_less
pub fn sync_swap(&self) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_stream_sync)(self.st_swap), "cuStreamSynchronize(swap)") }
        }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn sync_swap(&self) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_stream_sync)(self.st_swap), "cuStreamSynchronize(swap)") }
        }

        #[inline]
        pub fn kick(&self) {
            unsafe {
                let _ = (self.api.cu_stream_query)(self.st_main);
            }
        }

        pub fn create_timing_event(&self) -> Result<CuEvent, String> {
            let mut ev = ptr::null_mut();
            unsafe { self.api.ck((self.api.cu_event_create)(&mut ev, 0), "cuEventCreate(timing)")? };
            Ok(ev)
        }

        #[inline]
        pub fn record_event(&self, ev: CuEvent) -> Result<(), String> {
            unsafe { self.api.ck((self.api.cu_event_record)(ev, self.st_main), "cuEventRecord") }
        }

        #[inline]
        pub fn elapsed_ms(&self, start: CuEvent, end: CuEvent) -> f32 {
            let mut ms = 0.0f32;
            unsafe {
                if (self.api.cu_event_elapsed_time)(&mut ms, start, end) == 0 { ms } else { 0.0 }
            }
        }
Patch P2 — Add profile: bool to RunOptions, TimingEvents, BellProfile, and ProfileStats

Anchor:

code
Rust
download
content_copy
expand_less
pub draft_model: Option<PathBuf>,
        pub draft_conf: f32,
        pub max_draft: usize,
    }

    impl Default for RunOptions {
        fn default() -> Self {
            Self {
                kv_fmt: KvFmt::Q8_0,
                max_context: 4096,
                attn_requant: None,
                loop_bf16: false,
                vram_reserve_mib: 384,
                threads: 12,
                zha_pool: 48,
                zha_max_sel: 16,
                gpu_experts_limit: None,
                expert_swaps: true,
                session_reuse: true,
                park_mib: 1024,
                checkpoints: 6,
                ckpt_every: 2048,
                msg_state_mode: 0,
                draft_model: None,
                draft_conf: 0.0,
                max_draft: 7,
            }
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub draft_model: Option<PathBuf>,
        pub draft_conf: f32,
        pub max_draft: usize,
        pub profile: bool,
    }

    impl Default for RunOptions {
        fn default() -> Self {
            Self {
                kv_fmt: KvFmt::Q8_0,
                max_context: 4096,
                attn_requant: None,
                loop_bf16: false,
                vram_reserve_mib: 384,
                threads: 8,
                zha_pool: 48,
                zha_max_sel: 16,
                gpu_experts_limit: None,
                expert_swaps: true,
                session_reuse: true,
                park_mib: 1024,
                checkpoints: 6,
                ckpt_every: 2048,
                msg_state_mode: 0,
                draft_model: None,
                draft_conf: 0.0,
                max_draft: 7,
                profile: false,
            }
        }
    }

    pub struct BellProfile {
        pub active: AtomicBool,
        pub total_us: AtomicU64,
        pub gu_us: AtomicU64,
        pub quant_us: AtomicU64,
        pub dn_us: AtomicU64,
        pub rings: AtomicU64,
        pub jobs: AtomicU64,
        pub unique_experts: AtomicU64,
    }

    impl BellProfile {
        pub fn new() -> Self {
            Self {
                active: AtomicBool::new(false),
                total_us: AtomicU64::new(0),
                gu_us: AtomicU64::new(0),
                quant_us: AtomicU64::new(0),
                dn_us: AtomicU64::new(0),
                rings: AtomicU64::new(0),
                jobs: AtomicU64::new(0),
                unique_experts: AtomicU64::new(0),
            }
        }
        pub fn reset(&self, active: bool) {
            self.active.store(active, AtomicOrd::Release);
            self.total_us.store(0, AtomicOrd::Relaxed);
            self.gu_us.store(0, AtomicOrd::Relaxed);
            self.quant_us.store(0, AtomicOrd::Relaxed);
            self.dn_us.store(0, AtomicOrd::Relaxed);
            self.rings.store(0, AtomicOrd::Relaxed);
            self.jobs.store(0, AtomicOrd::Relaxed);
            self.unique_experts.store(0, AtomicOrd::Relaxed);
        }
    }

    pub struct TimingEvents {
        api: Arc<CudaApi>,
        pub evs: Vec<crate::cu::CuEvent>,
    }
    impl TimingEvents {
        pub fn new(cu: &CuContextState, count: usize) -> Result<Self, String> {
            let mut evs = Vec::with_capacity(count);
            for _ in 0..count {
                evs.push(cu.create_timing_event()?);
            }
            Ok(Self { api: Arc::clone(&cu.api), evs })
        }
    }
    impl Drop for TimingEvents {
        fn drop(&mut self) {
            for &e in &self.evs {
                if !e.is_null() {
                    unsafe { let _ = (self.api.cu_event_destroy)(e); }
                }
            }
        }
    }

    #[derive(Default, Clone, Debug)]
    pub struct ProfileStats {
        pub decode_tokens: usize,
        pub eval_calls: usize,
        pub eval_wall_ms: f64,
        pub attn_proj_ms: f64,
        pub attn_kern_ms: f64,
        pub moe_gpu_ms: f64,
        pub bell_wait_ms: f64,
        pub post_conv_ms: f64,
        pub logits_ms: f64,
        pub draft_ms: f64,
        pub df2_feed_ms: f64,
        pub rewind_ms: f64,
        pub swap_ms: f64,
        pub sample_ms: f64,
        pub decode_wall_ms: f64,
    }
Patch P3 — Wire prof_events and prof into InklingEngine, eval_rows, generate_tokens, and CLI

Anchor:

code
Rust
download
content_copy
expand_less
pub zha_enabled: bool,
        pub last_eval_ms: f64,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub zha_enabled: bool,
        pub last_eval_ms: f64,
        pub prof_events: Option<TimingEvents>,
        pub prof_active: bool,
        pub prof: ProfileStats,
    }

Anchor:

code
Rust
download
content_copy
expand_less
Ok(Self {
                cu,
                kernels,
                gguf,
                spec,
                opts,
                visits,
                tok_embd,
                tok_embd_norm,
                output_res_query,
                output_norm,
                output_w,
                layers,
                kvs,
                moe,
                df2,
                scratch,
                sessions,
                pos: 0,
                last_row_idx: 0,
                zha_enabled,
                last_eval_ms: 0.0,
            })

Replacement:

code
Rust
download
content_copy
expand_less
let prof_events = if opts.profile {
                let mut qt = String::new();
                for (i, lw) in layers.iter().enumerate() {
                    if i > 0 { qt.push(' '); }
                    qt.push_str(&format!("L{}:{}/{}(g={})", i, lw.gu_ty.name(), lw.dn_ty.name(), moe.layer_gpu_count[i]));
                }
                eprintln!("[strata8gb] --profile layers: {}", qt);
                Some(TimingEvents::new(&cu, visits.len() * 6 + 2)?)
            } else {
                None
            };
            Ok(Self {
                cu,
                kernels,
                gguf,
                spec,
                opts,
                visits,
                tok_embd,
                tok_embd_norm,
                output_res_query,
                output_norm,
                output_w,
                layers,
                kvs,
                moe,
                df2,
                scratch,
                sessions,
                pos: 0,
                last_row_idx: 0,
                zha_enabled,
                last_eval_ms: 0.0,
                prof_events,
                prof_active: false,
                prof: ProfileStats::default(),
            })

Add print_profile right after kv_stats on InklingEngine:

Anchor:

code
Rust
download
content_copy
expand_less
pub fn kv_stats(&self) -> (usize, usize) {
            let vram: usize = self.kvs.iter().map(|kv| kv.vram_bytes()).sum();
            let host: usize = self.kvs.iter().map(|kv| kv.host_bytes()).sum();
            (vram, host)
        }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn kv_stats(&self) -> (usize, usize) {
            let vram: usize = self.kvs.iter().map(|kv| kv.vram_bytes()).sum();
            let host: usize = self.kvs.iter().map(|kv| kv.host_bytes()).sum();
            (vram, host)
        }

        pub fn print_profile(&self) {
            let n = self.prof.decode_tokens.max(1) as f64;
            let p = &self.prof;
            let bp = &self.moe.prof;
            let cpu_tot = bp.total_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let cpu_gu = bp.gu_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let cpu_q = bp.quant_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let cpu_dn = bp.dn_us.load(AtomicOrd::Relaxed) as f64 / 1000.0;
            let rings = bp.rings.load(AtomicOrd::Relaxed);
            let jobs = bp.jobs.load(AtomicOrd::Relaxed);
            let uniq = bp.unique_experts.load(AtomicOrd::Relaxed);
            let gpu_sum = p.attn_proj_ms + p.attn_kern_ms + p.moe_gpu_ms + p.bell_wait_ms + p.post_conv_ms + p.logits_ms;
            eprintln!("\n=== strata8gb --profile ({} decode tokens, {} eval_rows calls) ===", p.decode_tokens, p.eval_calls);
            eprintln!("  Total decode wall : {:7.2} ms/tok ({:.2} tok/s)", p.decode_wall_ms / n, 1000.0 * n / p.decode_wall_ms.max(1e-6));
            eprintln!("  eval_rows wall    : {:7.2} ms/tok (GPU event sum {:6.2} ms/tok)", p.eval_wall_ms / n, gpu_sum / n);
            eprintln!("    attn_proj+mix   : {:7.2} ms/tok", p.attn_proj_ms / n);
            eprintln!("    attn_kernel     : {:7.2} ms/tok", p.attn_kern_ms / n);
            eprintln!("    moe_gpu         : {:7.2} ms/tok", p.moe_gpu_ms / n);
            eprintln!("    bell_wait (GPU) : {:7.2} ms/tok  <-- unoverlapped CPU stall on GPU", p.bell_wait_ms / n);
            eprintln!("    post_conv+loop  : {:7.2} ms/tok", p.post_conv_ms / n);
            eprintln!("    logits+argmax   : {:7.2} ms/tok", p.logits_ms / n);
            eprintln!("  CPU Bell MoE wall : {:7.2} ms/tok (gu={:.2}, quant={:.2}, dn={:.2}) | rings={} jobs={} uniq={} (batch {:.2}x)",
                cpu_tot / n, cpu_gu / n, cpu_q / n, cpu_dn / n, rings, jobs, uniq,
                if uniq > 0 { jobs as f64 / uniq as f64 } else { 1.0 });
            eprintln!("  Drafter (DF2)     : {:7.2} ms/tok (draft={:.2}, feed={:.2}, rewind={:.2})",
                (p.draft_ms + p.df2_feed_ms + p.rewind_ms) / n, p.draft_ms / n, p.df2_feed_ms / n, p.rewind_ms / n);
            eprintln!("  Host sample/swap  : {:7.2} ms/tok (sample={:.2}, swaps={:.2})",
                (p.sample_ms + p.swap_ms) / n, p.sample_ms / n, p.swap_ms / n);
        }

Instrument eval_rows (6 events per visit + 2 logits events, only when self.prof_active && self.prof_events.is_some()):

Anchor:

code
Rust
download
content_copy
expand_less
let mut cur_states: Vec<CuDevPtr> = Vec::with_capacity(6);
            let mut loop_pass_prev = usize::MAX;

            for v_idx in 0..self.visits.len() {
                let (il, pass) = self.visits[v_idx];
                let lw = &self.layers[il];

Replacement:

code
Rust
download
content_copy
expand_less
let do_prof = self.prof_active && self.prof_events.is_some();
            let mut cur_states: Vec<CuDevPtr> = Vec::with_capacity(6);
            let mut loop_pass_prev = usize::MAX;

            for v_idx in 0..self.visits.len() {
                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6];
                    self.cu.record_event(ev)?;
                }
                let (il, pass) = self.visits[v_idx];
                let lw = &self.layers[il];

Anchor:

code
Rust
download
content_copy
expand_less
// 4) Attention (SWA / FullDense / ZHA)
                let mut zha_built_needed = false;

Replacement:

code
Rust
download
content_copy
expand_less
if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 1];
                    self.cu.record_event(ev)?;
                }
                // 4) Attention (SWA / FullDense / ZHA)
                let mut zha_built_needed = false;

Anchor:

code
Rust
download
content_copy
expand_less
// 5) Gate * Sigmoid, attn_output projection, attn_post_conv -> update r_ / push bl_[il/6]

Replacement:

code
Rust
download
content_copy
expand_less
if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 2];
                    self.cu.record_event(ev)?;
                }
                // 5) Gate * Sigmoid, attn_output projection, attn_post_conv -> update r_ / push bl_[il/6]

Anchor:

code
Rust
download
content_copy
expand_less
let has_taps = self.scratch.d_taps_all.is_some();
            if want_logits || has_taps {

Replacement:

code
Rust
download
content_copy
expand_less
let nv = self.visits.len();
            if do_prof {
                let ev = self.prof_events.as_ref().unwrap().evs[nv * 6];
                self.cu.record_event(ev)?;
            }
            let has_taps = self.scratch.d_taps_all.is_some();
            if want_logits || has_taps {

Anchor:

code
Rust
download
content_copy
expand_less
self.cu.sync()?;
            self.pos += rows;
            self.last_row_idx = rows - 1;
            self.last_eval_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(())

Replacement:

code
Rust
download
content_copy
expand_less
if do_prof {
                let ev = self.prof_events.as_ref().unwrap().evs[nv * 6 + 1];
                self.cu.record_event(ev)?;
            }
            self.cu.sync()?;
            self.pos += rows;
            self.last_row_idx = rows - 1;
            self.last_eval_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if do_prof {
                let evs = &self.prof_events.as_ref().unwrap().evs;
                self.prof.eval_calls += 1;
                self.prof.eval_wall_ms += self.last_eval_ms;
                for v_idx in 0..nv {
                    let b = v_idx * 6;
                    self.prof.attn_proj_ms += self.cu.elapsed_ms(evs[b], evs[b + 1]) as f64
                        + self.cu.elapsed_ms(evs[b + 2], evs[b + 3]) as f64;
                    self.prof.attn_kern_ms += self.cu.elapsed_ms(evs[b + 1], evs[b + 2]) as f64;
                    self.prof.moe_gpu_ms += self.cu.elapsed_ms(evs[b + 3], evs[b + 4]) as f64;
                    self.prof.bell_wait_ms += self.cu.elapsed_ms(evs[b + 4], evs[b + 5]) as f64;
                    let next_e = if v_idx + 1 < nv { evs[(v_idx + 1) * 6] } else { evs[nv * 6] };
                    self.prof.post_conv_ms += self.cu.elapsed_ms(evs[b + 5], next_e) as f64;
                }
                self.prof.logits_ms += self.cu.elapsed_ms(evs[nv * 6], evs[nv * 6 + 1]) as f64;
            }
            Ok(())

(Events b+3, b+4, b+5 around GPU MoE and bell_sum_add are included directly in Edit 3B below so you don't patch the same MoE block twice.)

Instrument generate_tokens + CLI flag --profile:

Anchor:

code
Rust
download
content_copy
expand_less
let mut out = Vec::new();
            let t_dec = Instant::now();
            let mut cur = self.sample_row(self.last_row_idx, temp, top_k, top_p, &mut rng)?;
            out.push(cur);
            if !on_token(cur) || is_stop(cur) || out.len() >= max_new {
                return Ok((out, reused, prefill_ms, t_dec.elapsed().as_secs_f64() * 1000.0, 0, 0));
            }

            let mut spec_ctrl = SpecController::new(self.opts.max_draft, self.opts.draft_conf);
            let mut spec_drafted = 0usize;
            let mut spec_accepted = 0usize;
            let mut step_idx = 0usize;

            while out.len() < max_new && self.pos + 1 < self.opts.max_context {
                if self.df2.is_some() && spec_ctrl.width > 0 && self.pos + 8 < self.opts.max_context {
                    let (draft_toks, draft_probs) = {
                        let df2 = self.df2.as_mut().unwrap();
                        df2.draft_block(
                            &self.cu,
                            &self.kernels,
                            &self.tok_embd,
                            &self.tok_embd_norm,
                            &self.output_w,
                            self.scratch.d_logits.ptr,
                            self.pos,
                            cur,
                        )?
                    };
                    let w = spec_ctrl.filter_drafts(&draft_toks, &draft_probs, self.spec.n_unpadded).min(max_new - out.len());
                    if w > 0 {
                        let mut verify_ids = Vec::with_capacity(1 + w);
                        verify_ids.push(cur);
                        verify_ids.extend_from_slice(&draft_toks[..w]);
                        let start_pos = self.pos;
                        self.eval_rows(&verify_ids, true, true)?;
                        let argmax_c = if temp <= 0.0 || top_k == 1 {
                            Some(self.argmax_rows(1 + w)?)
                        } else {
                            None
                        };
                        let mut m = 0usize;
                        let mut next_anchor = None;
                        let mut hit_stop = false;
                        for i in 0..w {
                            let (ok, tok) = self.verify_sample_row(
                                i,
                                argmax_c.as_deref(),
                                Some(draft_toks[i]),
                                temp,
                                top_k,
                                top_p,
                                &mut rng,
                            )?;
                            if ok {
                                m += 1;
                                out.push(tok);
                                let cont = on_token(tok);
                                if !cont || is_stop(tok) || out.len() >= max_new {
                                    hit_stop = true;
                                    break;
                                }
                            } else {
                                next_anchor = Some(tok);
                                break;
                            }
                        }
                        if !hit_stop && m == w && out.len() < max_new {
                            let (_, bonus) = self.verify_sample_row(
                                w,
                                argmax_c.as_deref(),
                                None,
                                temp,
                                top_k,
                                top_p,
                                &mut rng,
                            )?;
                            next_anchor = Some(bonus);
                        }
                        let accepted_rows = 1 + m;
                        if accepted_rows < verify_ids.len() {
                            self.rewind_speculative(accepted_rows, start_pos + accepted_rows)?;
                        }
                        if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                            df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, accepted_rows, start_pos)?;
                            df2.total_drafts += w;
                            df2.total_accepted += m;
                        }
                        self.sessions.active_tokens.extend_from_slice(&verify_ids[..accepted_rows]);
                        spec_ctrl.observe(w, m);
                        spec_drafted += w;
                        spec_accepted += m;

                        if self.opts.expert_swaps && (step_idx & 3) == 3 {
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 4);
                        }
                        step_idx += 1;
                        if hit_stop || out.len() >= max_new {
                            break;
                        }
                        if let Some(na) = next_anchor {
                            out.push(na);
                            let cont = on_token(na);
                            if !cont || is_stop(na) || out.len() >= max_new {
                                break;
                            }
                            cur = na;
                            continue;
                        }
                        break;
                    }
                }

                // Standard autoregressive single-token step
                let next_pos = self.pos;
                self.eval_rows(&[cur], true, false)?;
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, 1, next_pos)?;
                }
                self.sessions.active_tokens.push(cur);
                cur = self.sample_row(0, temp, top_k, top_p, &mut rng)?;
                out.push(cur);
                if self.opts.expert_swaps && (step_idx & 3) == 3 {
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 4);
                }
                step_idx += 1;
                if !on_token(cur) || is_stop(cur) || out.len() >= max_new {
                    break;
                }
            }
            if let Ok(end_ck) = self.capture_checkpoint(self.pos) {
                self.sessions.active_ckpts.push(end_ck);
                while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                    self.sessions.active_ckpts.remove(0);
                }
            }
            Ok((out, reused, prefill_ms, t_dec.elapsed().as_secs_f64() * 1000.0, spec_drafted, spec_accepted))

Replacement:

code
Rust
download
content_copy
expand_less
let mut out = Vec::new();
            let t_dec = Instant::now();
            if self.opts.profile {
                self.prof = ProfileStats::default();
                self.prof_active = true;
                self.moe.prof.reset(true);
            }
            let ts0 = Instant::now();
            let mut cur = self.sample_row(self.last_row_idx, temp, top_k, top_p, &mut rng)?;
            if self.prof_active { self.prof.sample_ms += ts0.elapsed().as_secs_f64() * 1000.0; }
            out.push(cur);
            if !on_token(cur) || is_stop(cur) || out.len() >= max_new {
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                if self.prof_active {
                    self.prof.decode_tokens = out.len();
                    self.prof.decode_wall_ms = dec_ms;
                    self.prof_active = false;
                    self.moe.prof.active.store(false, AtomicOrd::Release);
                }
                return Ok((out, reused, prefill_ms, dec_ms, 0, 0));
            }

            let mut spec_ctrl = SpecController::new(self.opts.max_draft, self.opts.draft_conf);
            let mut spec_drafted = 0usize;
            let mut spec_accepted = 0usize;
            let mut step_idx = 0usize;

            while out.len() < max_new && self.pos + 1 < self.opts.max_context {
                if self.df2.is_some() && spec_ctrl.width > 0 && self.pos + 8 < self.opts.max_context {
                    let td0 = Instant::now();
                    let (draft_toks, draft_probs) = {
                        let df2 = self.df2.as_mut().unwrap();
                        df2.draft_block(
                            &self.cu,
                            &self.kernels,
                            &self.tok_embd,
                            &self.tok_embd_norm,
                            &self.output_w,
                            self.scratch.d_logits.ptr,
                            self.pos,
                            cur,
                        )?
                    };
                    if self.prof_active { self.prof.draft_ms += td0.elapsed().as_secs_f64() * 1000.0; }
                    let w = spec_ctrl.filter_drafts(&draft_toks, &draft_probs, self.spec.n_unpadded).min(max_new - out.len());
                    if w > 0 {
                        let mut verify_ids = Vec::with_capacity(1 + w);
                        verify_ids.push(cur);
                        verify_ids.extend_from_slice(&draft_toks[..w]);
                        let start_pos = self.pos;
                        self.eval_rows(&verify_ids, true, true)?;
                        let ts1 = Instant::now();
                        let argmax_c = if temp <= 0.0 || top_k == 1 {
                            Some(self.argmax_rows(1 + w)?)
                        } else {
                            None
                        };
                        let mut m = 0usize;
                        let mut next_anchor = None;
                        let mut hit_stop = false;
                        for i in 0..w {
                            let (ok, tok) = self.verify_sample_row(
                                i,
                                argmax_c.as_deref(),
                                Some(draft_toks[i]),
                                temp,
                                top_k,
                                top_p,
                                &mut rng,
                            )?;
                            if ok {
                                m += 1;
                                out.push(tok);
                                let cont = on_token(tok);
                                if !cont || is_stop(tok) || out.len() >= max_new {
                                    hit_stop = true;
                                    break;
                                }
                            } else {
                                next_anchor = Some(tok);
                                break;
                            }
                        }
                        if !hit_stop && m == w && out.len() < max_new {
                            let (_, bonus) = self.verify_sample_row(
                                w,
                                argmax_c.as_deref(),
                                None,
                                temp,
                                top_k,
                                top_p,
                                &mut rng,
                            )?;
                            next_anchor = Some(bonus);
                        }
                        if self.prof_active { self.prof.sample_ms += ts1.elapsed().as_secs_f64() * 1000.0; }
                        let accepted_rows = 1 + m;
                        if accepted_rows < verify_ids.len() {
                            let trw = Instant::now();
                            self.rewind_speculative(accepted_rows, start_pos + accepted_rows)?;
                            if self.prof_active { self.prof.rewind_ms += trw.elapsed().as_secs_f64() * 1000.0; }
                        }
                        if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                            let tfd = Instant::now();
                            df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, accepted_rows, start_pos)?;
                            df2.total_drafts += w;
                            df2.total_accepted += m;
                            if self.prof_active { self.prof.df2_feed_ms += tfd.elapsed().as_secs_f64() * 1000.0; }
                        }
                        self.sessions.active_tokens.extend_from_slice(&verify_ids[..accepted_rows]);
                        spec_ctrl.observe(w, m);
                        spec_drafted += w;
                        spec_accepted += m;

                        if self.opts.expert_swaps && (step_idx & 15) == 15 {
                            let tsw = Instant::now();
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 4);
                            if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                        }
                        step_idx += 1;
                        if hit_stop || out.len() >= max_new {
                            break;
                        }
                        if let Some(na) = next_anchor {
                            out.push(na);
                            let cont = on_token(na);
                            if !cont || is_stop(na) || out.len() >= max_new {
                                break;
                            }
                            cur = na;
                            continue;
                        }
                        break;
                    }
                }

                // Standard autoregressive single-token step
                let next_pos = self.pos;
                self.eval_rows(&[cur], true, false)?;
                if let (Some(ref mut df2), Some(ref ta)) = (&mut self.df2, &self.scratch.d_taps_all) {
                    let tfd = Instant::now();
                    df2.feed_context_dev(&self.cu, &self.kernels, ta.ptr, 1, next_pos)?;
                    if self.prof_active { self.prof.df2_feed_ms += tfd.elapsed().as_secs_f64() * 1000.0; }
                }
                self.sessions.active_tokens.push(cur);
                let ts2 = Instant::now();
                cur = self.sample_row(0, temp, top_k, top_p, &mut rng)?;
                if self.prof_active { self.prof.sample_ms += ts2.elapsed().as_secs_f64() * 1000.0; }
                out.push(cur);
                if self.opts.expert_swaps && (step_idx & 15) == 15 {
                    let tsw = Instant::now();
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 4);
                    if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                }
                step_idx += 1;
                if !on_token(cur) || is_stop(cur) || out.len() >= max_new {
                    break;
                }
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if self.prof_active {
                self.prof.decode_tokens = out.len();
                self.prof.decode_wall_ms = dec_ms;
                self.prof_active = false;
                self.moe.prof.active.store(false, AtomicOrd::Release);
            }
            if let Ok(end_ck) = self.capture_checkpoint(self.pos) {
                self.sessions.active_ckpts.push(end_ck);
                while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                    self.sessions.active_ckpts.remove(0);
                }
            }
            Ok((out, reused, prefill_ms, dec_ms, spec_drafted, spec_accepted))

Add --profile to CLI parser, usage, and main() report:

Anchor:

code
Rust
download
content_copy
expand_less
\x20 --self-test-cpu             Run CPU GGUF/quant/tokenizer tests\n\
             \x20 --self-test-cuda            Run CUDA/ZHA/MoE/DFlash2 kernel tests"

Replacement:

code
Rust
download
content_copy
expand_less
\x20 --profile                   Print per-phase per-token timing breakdown\n\
             \x20 --self-test-cpu             Run CPU GGUF/quant/tokenizer tests\n\
             \x20 --self-test-cuda            Run CUDA/ZHA/MoE/DFlash2 kernel tests"

Anchor:

code
Rust
download
content_copy
expand_less
"--self-test-cpu" => cfg.self_test_cpu = true,
                "--self-test-cuda" => cfg.self_test_cuda = true,

Replacement:

code
Rust
download
content_copy
expand_less
"--profile" => cfg.run_opts.profile = true,
                "--self-test-cpu" => cfg.self_test_cpu = true,
                "--self-test-cuda" => cfg.self_test_cuda = true,

Anchor:

code
Rust
download
content_copy
expand_less
println!("Generated {} ids in {:.1} ms ({:.2} tok/s): {:?}", gen_ids.len(), dec_ms, tps, gen_ids);
                println!("Decoded: {:?}", tok.decode(&gen_ids));
            } else {
                eprintln!(
                    "\n[strata8gb] prompt={} (reused={}) prefill={:.1}ms | gen={} decode={:.1}ms ({:.2} tok/s) | swaps={}{}",
                    prompt_ids.len(),
                    reused,
                    pf_ms,
                    gen_ids.len(),
                    dec_ms,
                    tps,
                    eng.moe.total_swaps,
                    if sd > 0 {
                        format!(" | dflash2={}/{} ({:.1}%)", sa, sd, 100.0 * sa as f64 / sd as f64)
                    } else {
                        String::new()
                    }
                );
            }

Replacement:

code
Rust
download
content_copy
expand_less
println!("Generated {} ids in {:.1} ms ({:.2} tok/s): {:?}", gen_ids.len(), dec_ms, tps, gen_ids);
                println!("Decoded: {:?}", tok.decode(&gen_ids));
            } else {
                eprintln!(
                    "\n[strata8gb] prompt={} (reused={}) prefill={:.1}ms | gen={} decode={:.1}ms ({:.2} tok/s) | swaps={}{}",
                    prompt_ids.len(),
                    reused,
                    pf_ms,
                    gen_ids.len(),
                    dec_ms,
                    tps,
                    eng.moe.total_swaps,
                    if sd > 0 {
                        format!(" | dflash2={}/{} ({:.1}%)", sa, sd, 100.0 * sa as f64 / sd as f64)
                    } else {
                        String::new()
                    }
                );
            }
            if eng.opts.profile {
                eng.print_profile();
            }
3. Batch 1 Speed Edits (Ranked by Expected ms/token Gain)
Edit 1 (~10–20 ms/token expected gain): Warp-per-Row (4 Rows/Block), Compile-Time NCOLS, Decode-Weights-Once mmvq_kernel / mmvq_mixed_kernel / moe_ids_mmvq_kernel

Mechanism: Replaces 256-thread/1-row blocks (where 72% of threads sit idle on IQ3_S/IQ4_NL/Q5_0 and runtime-indexed tmp[8] spills to local memory) with 4-warp/4-row blocks (zero __syncthreads(), zero shared memory, register-resident acc[NCOLS]), and decodes each quantized weight block once across all NCOLS columns instead of re-decoding 7–8 times.

Anchor:

code
Cuda
download
content_copy
expand_less
__device__ __forceinline__ void mmvq_compute_row(int ty, const void* w_row, const Q81Block* x_q8,
                                                 int n_in, int ncols, int x_stride_b, float* out_tmp) {
    int tid = (int)threadIdx.x;
    int nth = (int)blockDim.x;
    for (int c = 0; c < ncols; ++c) out_tmp[c] = 0.0f;
    if (ty == 8) {
        int nb = n_in >> 5;
        for (int t = tid; t < nb * 4; t += nth) {
            int kbx = t >> 2, iqs = (t & 3) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_q8_0_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 6) {
        int nb = n_in >> 5;
        for (int t = tid; t < nb * 2; t += nth) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_q5_0_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 2) {
        int nb = n_in >> 5;
        for (int t = tid; t < nb * 2; t += nth) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_q4_0_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 20) {
        int nb = n_in >> 5;
        for (int t = tid; t < nb * 2; t += nth) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_iq4_nl_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 39) {
        int nb = n_in >> 5;
        for (int t = tid; t < nb * 2; t += nth) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_mxfp4_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 21) {
        int nb = n_in >> 8;
        for (int t = tid; t < nb * 8; t += nth) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_iq3_s_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 22) {
        int nb = n_in >> 8;
        for (int t = tid; t < nb * 8; t += nth) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_iq2_s_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 13) {
        int nb = n_in >> 8;
        for (int t = tid; t < nb * 16; t += nth) {
            int kbx = t >> 4, iqs = (t & 15) * 2;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_q5_k_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    } else if (ty == 14) {
        int nb = n_in >> 8;
        for (int t = tid; t < nb * 32; t += nth) {
            int kbx = t >> 5, iqs = t & 31;
            for (int c = 0; c < ncols; ++c) out_tmp[c] += dot_q6_k_q8_1_call(w_row, x_q8 + (size_t)c * x_stride_b, kbx, iqs);
        }
    }
}

__device__ __forceinline__ size_t type_row_bytes_dev(int ty, int n_in) {
    if (ty == 0) return (size_t)n_in * 4;
    if (ty == 1 || ty == 30) return (size_t)n_in * 2;
    if (ty == 8) return (size_t)(n_in >> 5) * 34;
    if (ty == 6) return (size_t)(n_in >> 5) * 22;
    if (ty == 2 || ty == 20) return (size_t)(n_in >> 5) * 18;
    if (ty == 39) return (size_t)(n_in >> 5) * 17;
    if (ty == 21) return (size_t)(n_in >> 8) * 110;
    if (ty == 22) return (size_t)(n_in >> 8) * 82;
    if (ty == 13) return (size_t)(n_in >> 8) * 176;
    if (ty == 14) return (size_t)(n_in >> 8) * 210;
    return 0;
}

extern "C" __global__ void __launch_bounds__(256)
mmvq_kernel(int ty, const void* __restrict__ w, const void* __restrict__ x_act,
            float* __restrict__ y, int n_in, int n_out, int ncols) {
    __shared__ float part[8][8];
    int row = (int)blockIdx.x;
    if (row >= n_out) return;
    int tid = (int)threadIdx.x;
    size_t rb = type_row_bytes_dev(ty, n_in);
    const uint8_t* w_row = (const uint8_t*)w + (size_t)row * rb;
    float tmp[8];
    if (ty == 0 || ty == 30) {
        const float* xf = (const float*)x_act;
        for (int c = 0; c < ncols; ++c) tmp[c] = 0.0f;
        for (int i = tid; i < n_in; i += (int)blockDim.x) {
            float wv = (ty == 0) ? ((const float*)w_row)[i] : bf16_to_f32(((const uint16_t*)w_row)[i]);
            for (int c = 0; c < ncols; ++c) tmp[c] += wv * xf[(size_t)c * n_in + i];
        }
    } else {
        mmvq_compute_row(ty, w_row, (const Q81Block*)x_act, n_in, ncols, n_in >> 5, tmp);
    }
    int warp = tid >> 5, lane = tid & 31, warps = (int)blockDim.x >> 5;
    for (int c = 0; c < ncols; ++c) {
        float ws = warp_sum(tmp[c]);
        if (lane == 0) part[c][warp] = ws;
    }
    __syncthreads();
    if (warp == 0 && lane < ncols) {
        float tot = 0.0f;
        for (int k = 0; k < warps; ++k) tot += part[lane][k];
        y[(size_t)lane * n_out + row] = tot;
    }
}

struct MixedMatDesc {
    uint64_t w[8];
    uint64_t y[8];
    int first[9];
    int ty[8];
    int count;
    int pad;
};

extern "C" __global__ void __launch_bounds__(256)
mmvq_mixed_kernel(MixedMatDesc d, const Q81Block* __restrict__ x_q8, int n_in, int ncols) {
    __shared__ float part[8][8];
    int bx = (int)blockIdx.x;
    int j = 0;
    while (j + 1 < d.count && bx >= d.first[j + 1]) ++j;
    int row = bx - d.first[j];
    int n_out = d.first[j + 1] - d.first[j];
    if (row >= n_out) return;
    int ty = d.ty[j];
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)d.w[j] + (size_t)row * type_row_bytes_dev(ty, n_in);
    float tmp[8];
    mmvq_compute_row(ty, w_row, x_q8, n_in, ncols, n_in >> 5, tmp);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, warps = (int)blockDim.x >> 5;
    for (int c = 0; c < ncols; ++c) {
        float ws = warp_sum(tmp[c]);
        if (lane == 0) part[c][warp] = ws;
    }
    __syncthreads();
    if (warp == 0 && lane < ncols) {
        float tot = 0.0f;
        for (int k = 0; k < warps; ++k) tot += part[lane][k];
        ((float*)(uintptr_t)d.y[j])[(size_t)lane * n_out + row] = tot;
    }
}

extern "C" __global__ void __launch_bounds__(256)
moe_ids_mmvq_kernel(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
                    const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                    int x_every, int count, int n_in, int n_out, int n_expert, int zero_miss) {
    __shared__ float part[8];
    int slot_idx = (int)blockIdx.y;
    int row = (int)blockIdx.x;
    if (slot_idx >= count || row >= n_out) return;
    int eid = ids[slot_idx];
    const void* wp = (eid >= 0 && eid < n_expert) ? (const void*)(uintptr_t)slots[eid] : nullptr;
    if (!wp) {
        if (zero_miss && threadIdx.x == 0) y[(size_t)slot_idx * n_out + row] = 0.0f;
        return;
    }
    const Q81Block* xr = x_q8 + (size_t)(slot_idx / x_every) * (n_in >> 5);
    const uint8_t* w_row = (const uint8_t*)wp + (size_t)row * type_row_bytes_dev(ty, n_in);
    float tmp[1] = {0.0f};
    mmvq_compute_row(ty, w_row, xr, n_in, 1, n_in >> 5, tmp);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, warps = (int)blockDim.x >> 5;
    float ws = warp_sum(tmp[0]);
    if (lane == 0) part[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < warps; ++k) tot += part[k];
        y[(size_t)slot_idx * n_out + row] = tot;
    }
}

Replacement:

code
Cuda
download
content_copy
expand_less
__device__ __forceinline__ size_t type_row_bytes_dev(int ty, int n_in) {
    if (ty == 0) return (size_t)n_in * 4;
    if (ty == 1 || ty == 30) return (size_t)n_in * 2;
    if (ty == 8) return (size_t)(n_in >> 5) * 34;
    if (ty == 6) return (size_t)(n_in >> 5) * 22;
    if (ty == 2 || ty == 20) return (size_t)(n_in >> 5) * 18;
    if (ty == 39) return (size_t)(n_in >> 5) * 17;
    if (ty == 21) return (size_t)(n_in >> 8) * 110;
    if (ty == 22) return (size_t)(n_in >> 8) * 82;
    if (ty == 13) return (size_t)(n_in >> 8) * 176;
    if (ty == 14) return (size_t)(n_in >> 8) * 210;
    return 0;
}

template <int NCOLS>
__device__ __forceinline__ void mmvq_compute_row_t(
    int ty, const void* __restrict__ w_row, const void* __restrict__ x_act,
    int n_in, float acc[NCOLS]) {
    const int lane = (int)threadIdx.x & 31;
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    if (ty == 0 || ty == 30) {
        const float* xf = (const float*)x_act;
        for (int i = lane; i < n_in; i += 32) {
            float wv = (ty == 0) ? ((const float*)w_row)[i] : bf16_to_f32(((const uint16_t*)w_row)[i]);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) acc[c] += wv * xf[(size_t)c * n_in + i];
        }
        return;
    }

    const Q81Block* x_q8 = (const Q81Block*)x_act;
    const int x_stride_b = n_in >> 5;

    if (ty == 8) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 4; t += 32) {
            int kbx = t >> 2, iqs = (t & 3) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 34;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int w0 = ld_i32_b2(b + 2, iqs);
            int w1 = ld_i32_b2(b + 2, iqs + 1);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(w1, q8[iqs + 1], __dp4a(w0, q8[iqs], 0));
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 6) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 22;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int qh_raw = ld_i32_b2(b + 2, 0);
            int vl0 = ld_i32_b2(b + 6, iqs);
            int vh0 = qh_raw >> (4 * iqs);
            int vi0_0 = __vsub4((vl0 & 0x0f0f0f0f) | ((vh0 << 4) & 0x10) | ((vh0 << 11) & 0x1000) | ((vh0 << 18) & 0x100000) | ((vh0 << 25) & 0x10000000), 0x10101010);
            int vi1_0 = __vsub4(((vl0 >> 4) & 0x0f0f0f0f) | ((vh0 >> 12) & 0x10) | ((vh0 >> 5) & 0x1000) | ((vh0 << 2) & 0x100000) | ((vh0 << 9) & 0x10000000), 0x10101010);
            int vl1 = ld_i32_b2(b + 6, iqs + 1);
            int vh1 = qh_raw >> (4 * (iqs + 1));
            int vi0_1 = __vsub4((vl1 & 0x0f0f0f0f) | ((vh1 << 4) & 0x10) | ((vh1 << 11) & 0x1000) | ((vh1 << 18) & 0x100000) | ((vh1 << 25) & 0x10000000), 0x10101010);
            int vi1_1 = __vsub4(((vl1 >> 4) & 0x0f0f0f0f) | ((vh1 >> 12) & 0x10) | ((vh1 >> 5) & 0x1000) | ((vh1 << 2) & 0x100000) | ((vh1 << 9) & 0x10000000), 0x10101010);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(vi0_0, q8[iqs], 0);
                sumi = __dp4a(vi1_0, q8[iqs + 4], sumi);
                sumi = __dp4a(vi0_1, q8[iqs + 1], sumi);
                sumi = __dp4a(vi1_1, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 2) {
        int nb = n_in >> 5;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 18;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int v0 = ld_i32_b2(b + 2, iqs);
            int v1 = ld_i32_b2(b + 2, iqs + 1);
            int c0_0 = __vsub4(v0 & 0x0f0f0f0f, 0x08080808);
            int c1_0 = __vsub4((v0 >> 4) & 0x0f0f0f0f, 0x08080808);
            int c0_1 = __vsub4(v1 & 0x0f0f0f0f, 0x08080808);
            int c1_1 = __vsub4((v1 >> 4) & 0x0f0f0f0f, 0x08080808);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(c0_0, q8[iqs], 0);
                sumi = __dp4a(c1_0, q8[iqs + 4], sumi);
                sumi = __dp4a(c0_1, q8[iqs + 1], sumi);
                sumi = __dp4a(c1_1, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 20 || ty == 39) {
        int nb = n_in >> 5;
        int bsz = (ty == 20) ? 18 : 17;
        for (int t = lane; t < nb * 2; t += 32) {
            int kbx = t >> 1, iqs = (t & 1) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * bsz;
            float dw = (ty == 20) ? f16_to_f32(*(const uint16_t*)b) : e8m0_to_f32_half(b[0]);
            int2 v0 = (ty == 20) ? table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs))
                                 : table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs));
            int2 v1 = (ty == 20) ? table16_lookup(c_kvalues_iq4nl, ld_i32_b2(b + 2, iqs + 1))
                                 : table16_lookup(c_kvalues_fp4, ld_i32_b1(b + 1, iqs + 1));
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(v0.x, q8[iqs], 0);
                sumi = __dp4a(v0.y, q8[iqs + 4], sumi);
                sumi = __dp4a(v1.x, q8[iqs + 1], sumi);
                sumi = __dp4a(v1.y, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 21) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 8; t += 32) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 110;
            int ib32 = iqs >> 1;
            int2 qs_packed = make_int2(ld_i32_b2(b + 2, iqs), ld_i32_b2(b + 2, iqs + 1));
            const uint8_t* qs = (const uint8_t*)&qs_packed;
            int qh = b[66 + ib32];
            int sg32 = ld_i32_b2(b + 74, ib32);
            const uint8_t* sg = (const uint8_t*)&sg32;
            int ls = (b[106 + (iqs >> 2)] >> ((iqs << 1) & 4)) & 0xF;
            float dw_ls = f16_to_f32(*(const uint16_t*)b) * (float)(1 + 2 * ls);
            int g_dec[8];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                uint32_t g0 = c_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t g1 = c_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                uint8_t sb = sg[l0 >> 1];
                int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
                int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
                g_dec[l0 + 0] = __vsub4((int)g0 ^ s0, s0);
                g_dec[l0 + 1] = __vsub4((int)g1 ^ s1, s1);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx * 8 + ib32;
                const int* q8 = (const int*)yc->qs;
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = __dp4a(g_dec[k], q8[k], sumi);
                acc[c] += dw_ls * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 22) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 8; t += 32) {
            int kbx = t >> 3, iqs = (t & 7) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 82;
            int ib32 = iqs >> 1;
            int qp = ld_i32_b2(b + 2, ib32);
            const uint8_t* qs = (const uint8_t*)&qp;
            int qh = b[66 + ib32];
            int sg32 = ld_i32_b2(b + 34, ib32);
            const uint8_t* sg = (const uint8_t*)&sg32;
            int ls0 = b[74 + ib32] & 0xF;
            int ls1 = b[74 + ib32] >> 4;
            float dw = f16_to_f32(*(const uint16_t*)b);
            int g_dec[8];
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const int* gp = (const int*)(&c_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);
                uint8_t sb = sg[l0 >> 1];
                int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
                int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
                g_dec[l0 + 0] = __vsub4(gp[0] ^ s0, s0);
                g_dec[l0 + 1] = __vsub4(gp[1] ^ s1, s1);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)c * x_stride_b + kbx * 8 + ib32;
                const int* q8 = (const int*)yc->qs;
                int sumi0 = __dp4a(g_dec[0], q8[0], __dp4a(g_dec[1], q8[1], __dp4a(g_dec[2], q8[2], __dp4a(g_dec[3], q8[3], 0))));
                int sumi1 = __dp4a(g_dec[4], q8[4], __dp4a(g_dec[5], q8[5], __dp4a(g_dec[6], q8[6], __dp4a(g_dec[7], q8[7], 0))));
                int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else if (ty == 13) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 16; t += 32) {
            int kbx = t >> 4, iqs = (t & 15) * 2;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 176;
            float dw = f16_to_f32(*(const uint16_t*)b);
            float dm = f16_to_f32(*(const uint16_t*)(b + 2));
            const int bq8_offset = 2 * ((iqs / 2) / 4);
            const int w = (iqs / 2) % 4;
            const int* ql = (const int*)(b + 48 + 16 * bq8_offset + 4 * w);
            const int* qh = (const int*)(b + 16 + 4 * w);
            int vl0 = ql[0], vl1 = ql[4];
            int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
            const uint16_t* sc16 = (const uint16_t*)(b + 4);
            int j = bq8_offset / 2, jm = j & 1;
            uint32_t s0 = sc16[jm], s2 = sc16[jm + 2], s4 = sc16[jm + 4];
            uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
            uint16_t aux[2];
            aux[0] = (uint16_t)(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
            aux[1] = (uint16_t)(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            int v0_0 = (vl0 & 0x0f0f0f0f) | ((vh0 << 4) & 0x10101010);
            int v1_0 = (vl1 & 0x0f0f0f0f) | ((vh1 << 4) & 0x10101010);
            int v0_1 = ((vl0 >> 4) & 0x0f0f0f0f) | (((vh0 >> 1) << 4) & 0x10101010);
            int v1_1 = ((vl1 >> 4) & 0x0f0f0f0f) | (((vh1 >> 1) << 4) & 0x10101010);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* ybase = x_q8 + (size_t)c * x_stride_b + kbx * 8 + bq8_offset;
                float d8_0 = f16_to_f32(ybase[0].d);
                const int* q8_0 = (const int*)ybase[0].qs + w;
                int u0_0 = q8_0[0], u1_0 = q8_0[4];
                int dot1_0 = __dp4a(v0_0, u0_0, __dp4a(v1_0, u1_0, 0));
                int dot2_0 = __dp4a(0x01010101, u0_0, __dp4a(0x01010101, u1_0, 0));
                float d8_1 = f16_to_f32(ybase[1].d);
                const int* q8_1 = (const int*)ybase[1].qs + w;
                int u0_1 = q8_1[0], u1_1 = q8_1[4];
                int dot1_1 = __dp4a(v0_1, u0_1, __dp4a(v1_1, u1_1, 0));
                int dot2_1 = __dp4a(0x01010101, u0_1, __dp4a(0x01010101, u1_1, 0));
                acc[c] += dw * (d8_0 * (float)(dot1_0 * sc[0]) + d8_1 * (float)(dot1_1 * sc[1]))
                        - dm * (d8_0 * (float)(dot2_0 * mn[0]) + d8_1 * (float)(dot2_1 * mn[1]));
            }
        }
    } else if (ty == 14) {
        int nb = n_in >> 8;
        for (int t = lane; t < nb * 32; t += 32) {
            int kbx = t >>
thumb_up
thumb_down