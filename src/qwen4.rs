//! Qwen4-35B-A3B (GGUF architecture `qwen4exp`) forward pass, issue 81.
//!
//! Stage 1: a complete, exact CPU decode path. It is the parity reference for the GPU
//! kernels that replace it piece by piece. Every op follows llama.cpp
//! src/models/qwen4exp.cpp at 74e7f44 (and ggml's gated_delta_net CPU kernel):
//!   per layer: [PLE on layer 1] -> HC mix -> GDN (3 of 4 layers) or gated full attention
//!   -> HC combine -> HC mix -> MoE (256 experts, top 8, softmax + renorm) + sigmoid-gated
//!   shared expert -> HC combine. The final HC mixer is the output norm.
//! Attention is dense: QSA keeps the top 2048/4 blocks plus the tail, which is every cell
//! while the context holds fewer than 2048 + 4 tokens, so dense is exact there. QSA
//! selection for longer contexts is the next step (src/qwen4_qsa.rs).
//! MTP (layer 40) is not used here: it only drafts tokens, it does not change the output.

use crate::gguf::GgufFile;
use crate::quant::{self, GgmlType};
use crate::tok::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::Instant;

const HC: usize = 4;
/// Device-side marker for the Q8R layout (see upload_q8r); never a host type here.
const Q8R: GgmlType = GgmlType::Q8_1;
/// Hybrid decode MoE (`r_moe_tab`, the hybrid branch of `r_moe`): the most rows a call may carry and the most
/// (row, expert) pairs. The mask of CPU-computed pairs is one bit a pair, 64 bits: 8 rows of 8 experts.
const HYB_ROWS: usize = 8;
const HYB_PAIRS: usize = 64;

/// HC weights in VRAM as Q8R (file values, half the bytes of F16) unless QWEN4_HC_F16 is set.
static FPTC_PRINTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Live prefill progress for the status endpoint: prompt tokens of the current serve request
/// already processed (a restored prefix counts from the start) and the full prompt length.
/// Written at serve entry and after every prefill chunk/super-chunk, so the Studio proxy can
/// report a true prefill percent and speed while prefill is still running.
pub static PREFILL_POS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static PREFILL_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static PREFILL_TOK_S_X10: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PREFILL_RESTORED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Live RAM/idle accounting updated across dynamic KV growth, rebalancing, and idle sleep.
pub static LIVE_LOCKED_EXPERT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LIVE_HOST_KV_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LIVE_HOST_PK_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LIVE_HOST_KV_CELLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LIVE_IDLE_SLEEPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static LIVE_PREFIX_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LIVE_PREFIX_TOKENS_SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! { static FPTC_REF: std::cell::RefCell<Option<(Vec<u8>, usize, usize)>> = std::cell::RefCell::new(None); }
const PF_PRE_MAX: usize = 32768;
// pinned host buffers of the layer-major prefill (tables; two halves of one layer's experts). Pinning ~0.8 GB takes
// ~0.2 s, so they are allocated at load (prefill_prealloc), not on the first prompt.
static PF_TABH: OnceLock<usize> = OnceLock::new();
static PF_STAGE: OnceLock<(usize, usize)> = OnceLock::new();
/// Bytes of the PF_STAGE allocation (2 * lay_bytes), recorded where it is allocated so the status
/// endpoint can report the pinned staging without re-deriving it (0 until the first allocation).
static PF_STAGE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn pf_stage(g: &Gpu, lay_bytes: usize) -> (usize, usize) {
    *PF_STAGE.get_or_init(|| {
        PF_STAGE_BYTES.store(2 * lay_bytes, std::sync::atomic::Ordering::Relaxed);
        let (h, d) = g.cu.alloc_pinned(2 * lay_bytes).unwrap();
        (h as usize, d as usize)
    })
}
/// 64 MB pinned bounce buffer for the prompt cache's file I/O
fn pc_bounce(g: &Gpu) -> (usize, usize) {
    static B: OnceLock<usize> = OnceLock::new();
    const N: usize = 64 << 20;
    (*B.get_or_init(|| g.cu.alloc_pinned(N).unwrap().0 as usize), N)
}
const ISEL_TN: usize = 8;          // decode calls (tokens a call) that use the two-step QSA selection
const ISEL_STRIDE: usize = 32768;  // candidate slots a token (nchunk * ntop at most)
static ISEL_PRINTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const PF_TOP: usize = 4096;   // look-ahead: the top 4096 cells (1024 blocks of 4) of each decode token go to the cache
// events of the block-cache look-ahead: [0] scores read, [1] main-stream join, [2 + layer % 64] per-layer done
static KVC_PF_EV: OnceLock<Vec<usize>> = OnceLock::new();
fn gl_idx_of(layers: &[GLayer], kv: &Kvc) -> usize {
    layers.iter().position(|gl| matches!(&gl.mix, GMix::Attn { kvc: Some(k), .. } if std::ptr::eq(k, kv))).unwrap_or(0)
}
static GDN_CK_PRINTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// HC up-projections uploaded stream-minor (see upload_q8r_hcperm); QWEN4_NO_HCPERM keeps the file order
fn hc_perm() -> bool { envv("QWEN4_NO_HCPERM").is_none() }
fn hc_q8r() -> bool {
    envv("QWEN4_HC_F16").is_none()
}

/// Environment switches, read once (env lookups are slow on Windows and some sit on per-launch paths).
fn envv(name: &str) -> Option<&'static str> {
    static ENV: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::vars().filter(|(k, _)| k.starts_with("QWEN4_")).collect()).get(name).map(|s| s.as_str())
}

/// Rows a call may carry on the hybrid paths: `HYB_ROWS`, less with `QWEN4_HYB_ROWS` (2 is the engine before the
/// window widened: 3 to 8 rows take the synchronous staging path again).
fn hyb_rows() -> usize { hyb_rows_of(envv("QWEN4_HYB_ROWS")) }
fn hyb_rows_of(v: Option<&str>) -> usize { v.and_then(|v| v.parse().ok()).unwrap_or(HYB_ROWS).clamp(1, HYB_ROWS) }
/// A call of `t` rows with `k` experts a row fits the hybrid paths: their pinned buffers and the 64-bit pair mask.
fn hybrid_ok(t: usize, k: usize) -> bool { t <= hyb_rows() && t * k <= HYB_PAIRS }
/// The fused combine reads the CPU-computed pairs from host memory itself (`QWEN4_UNFUSED`: imported, then `moe_combine2`).
fn hybrid_fused(t: usize, k: usize) -> bool { hybrid_ok(t, k) && envv("QWEN4_UNFUSED").is_none() }
/// Bit s is pair s (row s / k, expert s % k): the order of `ids`, `wts` and the rows of `hout`.
fn pair_mask(cpu_pairs: &[usize]) -> u64 {
    assert!(cpu_pairs.iter().all(|&s| s < HYB_PAIRS), "a CPU-computed pair past the 64-bit mask");
    cpu_pairs.iter().fold(0u64, |m, &s| m | (1u64 << s))
}

/// `QWEN4_BELL=1`: the card decides the misses of a layer and rings a bell in pinned memory; a host thread computes them while
/// the engine thread queues the rest of the layer. Off: the engine thread waits for the routing and computes them itself.
fn bell_on() -> bool { envv("QWEN4_BELL").as_deref() == Some("1") }

// coarse profile: [hc, gdn, attn, moe, moe_upload, ple, head, gdn_rec, attn_core, miss_memcpy, miss_dma]
// CPU_HIST is by CPU-computed pairs a call: one bin a count, up to HYB_PAIRS, since the calls of 1 to 8 rows mix in a run
static CPU_HIST: [std::sync::atomic::AtomicU64; HYB_PAIRS + 1] = [const { std::sync::atomic::AtomicU64::new(0) }; HYB_PAIRS + 1];
static CPU_HISTN: [std::sync::atomic::AtomicU64; HYB_PAIRS + 1] = [const { std::sync::atomic::AtomicU64::new(0) }; HYB_PAIRS + 1];
static PROF: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];
const PROF_NAMES: [&str; 11] = ["hc_mix", "gdn", "attn", "moe", "moe_upload", "ple", "head", "gdn_recur", "attn_core", "miss_memcpy", "miss_dma"];
static PLE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLE_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DOWN_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DOWN_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn prof_add(i: usize, t: Instant) {
    PROF[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}

// ---------------------------------------------------------------- GPU time of a decode step (QWEN4_GPUTIME=1)
// The profile above times the host; these are CUDA events on the main stream, so an interval is GPU timeline time
// from one record to the next: the kernels queued in between, and idle wherever the stream waits for the host.
// A layer has five events: at the start of its dense part, before r_moe, after the router launch, after the expert
// launches and after r_moe_post_norm. The first is before r_norm only where that runs (the first layer and the PLE
// layer): in the other 38 the previous layer's r_moe_post_norm already applied the attention-side norm, so that
// norm is part of the previous layer's "wait". A step adds one before the embedding and one after the head's last
// kernel, a draft call a pair. They are read once the step's own sync has passed: nothing here syncs. Off: no event, no line.

fn gputime_of(v: Option<&str>) -> bool { v.is_some_and(|v| v != "0") }
fn gputime_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| gputime_of(envv("QWEN4_GPUTIME")))
}

/// What the steps of one row count added up to, in microseconds: GPU timeline (dense, router, exp_k, exp_w, span,
/// head, draft), host wall (wall, draft_wall), and counts. dense is the layer's dense part up to r_moe: the HC
/// mixes and GDN or attention (d_gdn, d_attn: its recurrent and its attention layers), with the attention-side
/// norm only where r_norm runs (the first layer and the PLE layer; in the others it is in the previous layer's
/// exp_w); router to the exported routing (the router, and the dense kernels the
/// GPU still had in front of it); exp_k to the queued expert launches (the experts the GPU holds); exp_w to the end
/// of the MoE (the host's wait for the CPU's experts, the combine). A draft call goes to the counters of its own row count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GtSums {
    steps: u64, dense: u64, router: u64, exp_k: u64, exp_w: u64, span: u64, wall: u64, head: u64, draft: u64, draft_wall: u64,
    calls: u64,     // draft calls
    probe: u64,     // host time spent reading the events
    not_ready: u64, // layers of left-out steps whose events the driver had not completed; a step without its span counts as one
    d_gdn: u64, d_attn: u64, // dense, by the layer's kind
    n_gdn: u64, n_attn: u64, // the layers read of each kind, over the steps: what "us a layer" divides by
}
impl From<[u64; GT_N]> for GtSums {
    fn from(v: [u64; GT_N]) -> Self {
        Self { steps: v[0], dense: v[1], router: v[2], exp_k: v[3], exp_w: v[4], span: v[5], wall: v[6], head: v[7], draft: v[8], draft_wall: v[9], calls: v[10], probe: v[11], not_ready: v[12], d_gdn: v[13], d_attn: v[14], n_gdn: v[15], n_attn: v[16] }
    }
}
impl GtSums {
    fn plus(&mut self, o: &GtSums) {
        let s = self;
        s.steps += o.steps; s.dense += o.dense; s.router += o.router; s.exp_k += o.exp_k; s.exp_w += o.exp_w; s.span += o.span; s.wall += o.wall;
        s.head += o.head; s.draft += o.draft; s.draft_wall += o.draft_wall; s.calls += o.calls; s.probe += o.probe; s.not_ready += o.not_ready;
        s.d_gdn += o.d_gdn; s.d_attn += o.d_attn; s.n_gdn += o.n_gdn; s.n_attn += o.n_attn;
    }
}
/// The counters of one row count, a step at a time: the fields of `GtSums` in their order, as `prof_add` keeps its sums.
#[derive(Debug)]
struct GtAcc([std::sync::atomic::AtomicU64; GT_N]);
impl GtAcc {
    const fn new() -> Self { Self([const { std::sync::atomic::AtomicU64::new(0) }; GT_N]) }
    fn add(&self, f: usize, us: u64) { self.0[f].fetch_add(us, std::sync::atomic::Ordering::Relaxed); }
    /// The sums so far; the counters are zero again.
    fn take(&self) -> GtSums {
        GtSums::from(self.0.each_ref().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)))
    }
}
static GT_ACC: [GtAcc; HYB_ROWS + 1] = [const { GtAcc::new() }; HYB_ROWS + 1];
const GT_N: usize = 17;
const GT_STEPS: usize = 0;
const GT_DENSE: usize = 1;
const GT_ROUTER: usize = 2;
const GT_EXPK: usize = 3;
const GT_EXPW: usize = 4;
const GT_SPAN: usize = 5;
const GT_WALL: usize = 6;
const GT_HEAD: usize = 7;
const GT_DRAFT: usize = 8;
const GT_DWALL: usize = 9;
const GT_CALLS: usize = 10;
const GT_PROBE: usize = 11;
const GT_NREADY: usize = 12;
const GT_DGDN: usize = 13;
const GT_DATTN: usize = 14;
const GT_NGDN: usize = 15;
const GT_NATTN: usize = 16;

/// A mean in hundredths of a ms a step: `us` microseconds over `n` steps.
fn gt_hundredths(us: u64, n: u64) -> i64 { ((us as f64 / n.max(1) as f64 / 10.0).round()) as i64 }

/// Hundredths of a ms as text: 7.85.
fn gt_ms(h: i64) -> String {
    let a = h.abs();
    format!("{}{}.{:02}", if h < 0 { "-" } else { "" }, a / 100, a % 100)
}

/// The line of a generation, the means of a step in ms. The gap is taken from the printed values, so the line adds
/// up as it reads.
fn gt_line(s: &GtSums) -> String {
    let n = s.steps.max(1);
    let h = |us: u64| gt_hundredths(us, n);
    let (a, b, e, sp) = (h(s.dense), h(s.router), h(s.exp_k) + h(s.exp_w), h(s.span));
    format!("[qwen4] gputime: dense {} ms/step, router {}, experts {}, step span {}, host wall {}, gap {} - ({} + {} + {}) = {}, draft {}",
        gt_ms(a), gt_ms(b), gt_ms(e), gt_ms(sp), gt_ms(h(s.wall)), gt_ms(sp), gt_ms(a), gt_ms(b), gt_ms(e), gt_ms(sp - a - b - e), gt_ms(h(s.draft)))
}

/// The second line: how the experts and the dense time split, the draft calls, and what reading the events cost
/// the host.
fn gt_detail(s: &GtSums) -> String {
    let n = s.steps.max(1);
    let h = |us: u64| gt_hundredths(us, n);
    let between = h(s.span) - h(s.dense) - h(s.router) - h(s.exp_k) - h(s.exp_w) - h(s.head);
    let (ng, na) = (s.n_gdn / n, s.n_attn / n); // the layers read of each kind, a step
    let a_layer = |us: u64, k: u64| us / k.max(1); // over every layer read, every step
    format!("[qwen4] gputime detail: {} steps; experts = kernels {} + wait {} ms/step (the wait: the CPU's experts, then the combine, which also applies the next layer's attention norm); dense {} (HC mixes, GDN or attention; the attention norm sits in the wait before it, except in the first layer and the PLE layer): {} in the {} recurrent layers ({} us a layer), {} in the {} attention layers ({} us a layer); head {} (last layer to the logits), before and between the layers {}; draft {:.2} calls a step, {} ms of GPU timeline, {} ms of host; reading the events {} ms/step; left out: {} unread (layers of left-out steps; a step without its span or head counts as one)",
        s.steps, gt_ms(h(s.exp_k)), gt_ms(h(s.exp_w)), gt_ms(h(s.dense)), gt_ms(h(s.d_gdn)), ng, a_layer(s.d_gdn, s.n_gdn), gt_ms(h(s.d_attn)), na, a_layer(s.d_attn, s.n_attn),
        gt_ms(h(s.head)), gt_ms(between), s.calls as f64 / n as f64, gt_ms(h(s.draft)), gt_ms(h(s.draft_wall)), gt_ms(h(s.probe)), s.not_ready)
}

/// One row count: the same means for its own steps, and the draft calls of that many rows (a call alone where the
/// row count has no step: the chained drafts are 1-row calls).
fn gt_rows_line(rows: usize, s: &GtSums) -> String {
    let n = s.steps.max(1);
    let pl = if rows == 1 { "" } else { "s" };
    let call = gt_ms(gt_hundredths(s.draft, s.calls.max(1)));
    if s.steps == 0 {
        return format!("[qwen4] gputime, {} row{}: 0 steps, {} draft calls, {} ms a call", rows, pl, s.calls, call);
    }
    let h = |us: u64| gt_hundredths(us, n);
    let (a, b, e, sp) = (h(s.dense), h(s.router), h(s.exp_k) + h(s.exp_w), h(s.span));
    format!("[qwen4] gputime, {} row{}: {} steps, dense {} (recurrent {}, attention {}), router {}, experts {} (kernels {}, wait {}), step span {}, host wall {}, gap {}, draft {} ms/step ({:.2} calls a step, {} ms a call)",
        rows, pl, s.steps, gt_ms(a), gt_ms(h(s.d_gdn)), gt_ms(h(s.d_attn)), gt_ms(b), gt_ms(e), gt_ms(h(s.exp_k)), gt_ms(h(s.exp_w)), gt_ms(sp), gt_ms(h(s.wall)), gt_ms(sp - a - b - e),
        gt_ms(h(s.draft)), s.calls as f64 / n as f64, call)
}

/// The lines at the end of a generation: every step, then the steps of one row count. The counters are zero
/// afterwards, so the server prints a request at a time; the decode flag goes with them.
fn gt_report() {
    if !gputime_on() { return; }
    let b: Vec<GtSums> = GT_ACC.iter().map(|a| a.take()).collect();
    let mut all = GtSums::default();
    for s in &b { all.plus(s); }
    if all.steps == 0 {
        if GT_EV.get().is_some_and(|s| s.ok) { eprintln!("[qwen4] gputime: no decode step was recorded"); }
        gt_decode(false);
        return;
    }
    eprintln!("{}", gt_line(&all));
    eprintln!("{}", gt_detail(&all));
    for (rows, s) in b.iter().enumerate().skip(1) {
        if s.steps > 0 || s.calls > 0 { eprintln!("{}", gt_rows_line(rows, s)); }
    }
    gt_decode(false);
}

// events of a layer, in this order
const GT_EPL: usize = 5;
const GT_L0: usize = 0; // the layer's dense part starts (before r_norm where that runs)
const GT_L1: usize = 1; // before r_moe
const GT_L2: usize = 2; // after the router launch: the routing is exported
const GT_LX: usize = 3; // after the expert launches
const GT_L3: usize = 4; // after r_moe_post_norm
// the four after the layers
const GT_S0: usize = 0; // before the embedding
const GT_S1: usize = 1; // after the head's last kernel
const GT_D0: usize = 2; // before a draft call's first kernel
const GT_D1: usize = 3; // after the draft's head
struct GtEv { e: Vec<usize>, nl: usize, ok: bool }
impl GtEv {
    /// Event `k` of layer `il`. 0, so nothing is recorded, for the MTP block (`r_moe(n_layer)`) or anything past the
    /// layers: without the bound it would land on the step's and the drafts' events, which follow the layers'.
    fn layer(&self, il: usize, k: usize) -> usize {
        if il >= self.nl || k >= GT_EPL { return 0; }
        self.e.get(il * GT_EPL + k).copied().unwrap_or(0)
    }
    fn step(&self, k: usize) -> usize {
        if k >= 4 { return 0; }
        self.e.get(self.nl * GT_EPL + k).copied().unwrap_or(0)
    }
}
static GT_EV: OnceLock<GtEv> = OnceLock::new();
static GT_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false); // a step's layers are being recorded
static GT_END: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // what head_logits records: 1 the step's end, 2 a draft's
static GT_DEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false); // an event call failed: off from there
static GT_DECODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false); // the prefill is over: steps that open now are decode

/// Does a call of `t` rows count as a step? A decode window (the prefill is over) whose head follows. The rows alone
/// do not tell it from the prefill's last chunk, which wants logits too and may have 8 rows or fewer.
fn gt_counts(t: usize, head: bool, decode: bool) -> bool { decode && head && t <= HYB_ROWS }
/// The prefill of a generation is over (on), or a generation starts (off: a step the last one left open is closed).
fn gt_decode(on: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    GT_DECODE.store(on, Relaxed);
    if !on { gt_abandon(); }
}
/// A draft call of `rows` rows took `us` of GPU timeline and `wall` of host: its row count's counters take it.
fn gt_draft_add(acc: &[GtAcc; HYB_ROWS + 1], rows: usize, us: u64, wall: u64) {
    let a = &acc[rows.clamp(1, HYB_ROWS)];
    a.add(GT_CALLS, 1);
    a.add(GT_DRAFT, us);
    a.add(GT_DWALL, wall);
}

/// The step ends without a read: nothing counts, and no later call records into it.
fn gt_abandon() {
    use std::sync::atomic::Ordering::Relaxed;
    GT_OPEN.store(false, Relaxed);
    GT_END.store(0, Relaxed);
}
/// Closes the step when `step_fast2` returns before the step was read, an error most of all: left open, it would
/// take the events of every later call until the next step opened. The return that leaves it open on purpose (the
/// chained-draft window, whose head `mtp_step` runs) forgets the guard.
struct GtStep;
impl Drop for GtStep {
    fn drop(&mut self) { gt_abandon(); }
}
fn gt_die() {
    use std::sync::atomic::Ordering::Relaxed;
    gt_abandon();
    if !GT_DEAD.swap(true, Relaxed) { eprintln!("[qwen4] gputime: stopped, a CUDA event call failed"); }
}

/// What `cuEventElapsedTime` returned: the microseconds, rounded. None, and nothing more, when the driver has not
/// completed an event yet (600: the step is left out). Any other failure ends the measurement: those events are
/// wrong, not early.
fn gt_elapsed(rc: crate::cu::CuResult, ms: f32) -> Option<u64> {
    if rc == 600 { return None; }
    if rc != 0 { gt_die(); return None; }
    Some((ms as f64 * 1e3 + 0.5) as u64)
}

/// The events, made on the first step that needs them: flags 0, which time.
fn gt_events(cu: &CuContextState, hp: &Hp) -> bool {
    GT_EV.get_or_init(|| {
        let nl = hp.n_layer;
        let want = nl * GT_EPL + 4;
        let mut e = Vec::with_capacity(want);
        for _ in 0..want {
            let mut h: crate::cu::CuEvent = std::ptr::null_mut();
            if unsafe { (cu.api.cu_event_create)(&mut h, 0) } != 0 { break; }
            e.push(h as usize);
        }
        let ok = e.len() == want;
        eprintln!("[qwen4] gputime: {} timing events on the main stream{}", e.len(), if ok { String::new() } else { format!(" of {want}: cuEventCreate failed, no lines") });
        GtEv { e, nl, ok }
    }).ok
}

/// One event on the main stream. A failure ends the measurement; it never touches the generation.
fn gt_rec(cu: &CuContextState, ev: usize) {
    if ev != 0 && unsafe { (cu.api.cu_event_record)(ev as crate::cu::CuEvent, cu.st_main) } != 0 { gt_die(); }
}

/// A step of `t` rows opens, its first event with it, when it is a decode window (its head follows now or in
/// mtp_step). None while the switch is off, which leaves the engine as it was.
fn gt_begin(cu: &CuContextState, hp: &Hp, t: usize, head: bool) -> Option<Instant> {
    use std::sync::atomic::Ordering::Relaxed;
    if !gputime_on() || GT_DEAD.load(Relaxed) || !gt_counts(t, head, GT_DECODE.load(Relaxed)) || !gt_events(cu, hp) { return None; }
    GT_OPEN.store(true, Relaxed);
    GT_END.store(1, Relaxed);
    let t0 = Instant::now();
    gt_rec(cu, GT_EV.get().map(|s| s.step(GT_S0)).unwrap_or(0));
    Some(t0)
}

/// A draft call of the window opens its pair. None while the switch is off.
fn gt_draft_begin(cu: &CuContextState, hp: &Hp) -> Option<Instant> {
    use std::sync::atomic::Ordering::Relaxed;
    if !gputime_on() || GT_DEAD.load(Relaxed) || !gt_events(cu, hp) { return None; }
    GT_OPEN.store(false, Relaxed);
    GT_END.store(2, Relaxed);
    let t0 = Instant::now();
    gt_rec(cu, GT_EV.get().map(|s| s.step(GT_D0)).unwrap_or(0));
    Some(t0)
}
/// The draft call's sync has passed: its pair is read. The call goes to the counters of its own row count: the
/// one-draft path drafts 2 rows after an accepted draft and 1 after a rejection.
fn gt_draft_end(cu: &CuContextState, rows: usize, t0: Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    if GT_END.swap(0, Relaxed) != 2 { return; }
    let wall = t0.elapsed().as_micros() as u64;
    let Some(s) = GT_EV.get().filter(|_| !GT_DEAD.load(Relaxed)) else { return };
    let Some(us) = gt_us(cu, s.step(GT_D0), s.step(GT_D1)) else { return };
    gt_draft_add(&GT_ACC, rows, us, wall);
}

/// Microseconds between two events; `gt_elapsed` says what a failure means.
fn gt_us(cu: &CuContextState, a: usize, b: usize) -> Option<u64> {
    let mut ms = 0f32;
    if a == 0 || b == 0 { return None; }
    gt_elapsed(unsafe { (cu.api.cu_event_elapsed_time)(&mut ms, a as crate::cu::CuEvent, b as crate::cu::CuEvent) }, ms)
}

/// The step of `rows` rows is over and its last sync has passed: its events are read (about 160 driver calls, no
/// sync) and added to the counters of its row count. It counts whole or not at all: a layer left out would land in
/// the gap and thin "us a layer", so a step with one unread interval adds to the left-out count only.
fn gt_read(cu: &CuContextState, hp: &Hp, rows: usize, t0: Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    if !GT_OPEN.swap(false, Relaxed) { return; }
    GT_END.store(0, Relaxed);
    let wall = t0.elapsed().as_micros() as u64;
    let tp = Instant::now();
    let Some(ev) = GT_EV.get() else { return };
    let mut s = GtSums::default();
    for il in 0..hp.n_layer {
        let l = |k: usize| ev.layer(il, k);
        match (gt_us(cu, l(GT_L0), l(GT_L1)), gt_us(cu, l(GT_L1), l(GT_L2)), gt_us(cu, l(GT_L2), l(GT_LX)), gt_us(cu, l(GT_LX), l(GT_L3))) {
            (Some(a), Some(b), Some(k), Some(w)) => {
                s.dense += a; s.router += b; s.exp_k += k; s.exp_w += w;
                if hp.recr.get(il).copied().unwrap_or(true) { s.d_gdn += a; s.n_gdn += 1 } else { s.d_attn += a; s.n_attn += 1 }
            }
            _ => s.not_ready += 1,
        }
    }
    s.span = gt_us(cu, ev.step(GT_S0), ev.step(GT_S1)).unwrap_or(0);
    s.head = gt_us(cu, ev.layer(hp.n_layer - 1, GT_L3), ev.step(GT_S1)).unwrap_or(0);
    s.probe = tp.elapsed().as_micros() as u64;
    let a = &GT_ACC[rows.min(HYB_ROWS)];
    let unread = s.not_ready + u64::from(s.span == 0) + u64::from(s.head == 0);
    if unread != 0 || GT_DEAD.load(Relaxed) {
        a.add(GT_NREADY, unread.max(1));
        return;
    }
    s.steps = 1;
    s.wall = wall;
    a.add(GT_STEPS, s.steps); a.add(GT_DENSE, s.dense); a.add(GT_ROUTER, s.router); a.add(GT_EXPK, s.exp_k); a.add(GT_EXPW, s.exp_w); a.add(GT_SPAN, s.span);
    a.add(GT_WALL, s.wall); a.add(GT_HEAD, s.head); a.add(GT_PROBE, s.probe); a.add(GT_DGDN, s.d_gdn); a.add(GT_DATTN, s.d_attn);
    a.add(GT_NGDN, s.n_gdn); a.add(GT_NATTN, s.n_attn);
}

// ---- issue #121: a per-part timing of one prefill, behind QWEN4_PPT ----
// QWEN4_PPT unset or 0: no sync, no timer, no line; 1: the totals over the whole prompt; 2: the totals and the same
// numbers split by kind of layer (a recurrent layer against an attention layer). Counters of their own, a thread-local
// reset when a prefill starts and printed once when it ends: the decode profile above (`prof_add`, PROF_NAMES, the
// `[prof]` block) does not change. Every part is drained by a GPU sync on both sides, which ends the overlap between
// the CPU and the GPU, so a run with the switch is slower than the same run without it: the block prints the wall
// time of the prefill next to the parts, for that comparison.
// Two paths are timed: the layer-major prefill (prefill_lm2) and a chunk of the chunked one (step_fast, a call with
// 2 tokens or more). A call with fewer than 2 tokens is a decode step or the last chunk of a prompt: it is never
// timed, so a decode step prints no block and adds no sync.

/// The parts of the block, in the order it prints them (decision 3 of issue #121).
const PPT_EMBED: usize = 0;
const PPT_NORM_ATTN: usize = 1;
const PPT_GDN: usize = 2;
const PPT_ATTN: usize = 3;
const PPT_NORM_FFN: usize = 4;
const PPT_MOE: usize = 5;
const PPT_MOE_MISS: usize = 6;
const PPT_MOE_UP: usize = 7;
const PPT_PLE: usize = 8;
const PPT_MTP: usize = 9;
const PPT_LOGITS: usize = 10;
/// The loop's own work between the parts (computed, not timed: the loop minus the parts in it).
const PPT_OTHER: usize = 11;
const PPT_N: usize = 12;
const PPT_NAMES: [&str; PPT_N] = ["embed", "norm_mix_attn", "gdn", "attn", "norm_mix_ffn", "moe",
    "moe_miss_cpu", "moe_upload", "ple", "mtp_fill", "logits", "other"];
/// The parts that belong to one layer: QWEN4_PPT=2 splits these by kind of layer, the rest sums once.
const PPT_PER_LAYER: [bool; PPT_N] = [false, true, true, true, true, true, true, true, true, false, false, false];

/// The counters of one prefill, in ms, summed over every tile and every layer of the prompt.
#[derive(Clone, Copy)]
struct Ppt {
    level: u64,            // 0 = off
    ms: [f64; PPT_N],      // the totals
    rec: [f64; PPT_N],     // the same parts, recurrent layers only (level 2)
    attn: [f64; PPT_N],    // the same parts, attention layers only (level 2)
    on: [bool; PPT_N],     // a part this path does not time prints "-" instead of a number
    nested: [bool; PPT_N], // a part measured inside another one (the chunked path's miss counters are inside moe)
    names: [&'static str; PPT_N], // the name of each line; a path that fills a part with something else renames it
    path: &'static str,    // which prefill this is
    note: &'static str,    // one line about what this path can and cannot time ("" = none)
    tok: usize,
    layers: usize,
    rec_layers: usize,
    tiles: usize,          // super-chunks the prompt ran in (0 = not one figure per tile)
    tile_tok: usize,
    wall_ms: f64,
    warm_ms: f64,          // the decode warm start inside the wall; -1 = not measured
}

impl Ppt {
    fn off() -> Ppt {
        Ppt { level: 0, ms: [0.0; PPT_N], rec: [0.0; PPT_N], attn: [0.0; PPT_N], on: [true; PPT_N], nested: [false; PPT_N],
            names: PPT_NAMES, path: "", note: "", tok: 0, layers: 0, rec_layers: 0, tiles: 0, tile_tok: 0, wall_ms: 0.0, warm_ms: -1.0 }
    }

    /// One line: the name, the ms and the share of the wall time, in the style of the `[prof]` lines.
    fn line(&self, name: &str, ms: f64, wall: f64, on: bool) {
        if on {
            eprintln!("[ppt] {:16} {:8.1} ms ({:5.1}%)", name, ms, 100.0 * ms / wall);
        } else {
            eprintln!("[ppt] {:16} {:>8}     (not timed on this path)", name, "-");
        }
    }

    /// The whole block, once, at the end of the prefill. Every number is a share of the wall time.
    fn print(&self) {
        let wall = self.wall_ms.max(1e-6);
        let (sum, gap) = ppt_sum_gap(self.wall_ms, &self.ms, &self.nested);
        let what = if self.tiles > 1 {
            format!("{} tok in {} super-chunks of <= {}", self.tok, self.tiles, self.tile_tok)
        } else {
            format!("{} tok", self.tok)
        };
        eprintln!("[ppt] ---- per-part timing of the {}: {}, {} layers ({} recurrent), QWEN4_PPT={} ----",
            self.path, what, self.layers, self.rec_layers, self.level);
        self.line("wall", self.wall_ms, wall, true);
        self.line("sum of parts", sum, wall, true);
        self.line("gap", gap, wall, true);
        for i in 0..PPT_N {
            self.line(self.names[i], self.ms[i], wall, self.on[i]);
        }
        if self.kind_split() {
            for &is_rec in &[true, false] {
                let arr = if is_rec { &self.rec } else { &self.attn };
                let n = if is_rec { self.rec_layers } else { self.layers - self.rec_layers };
                let sub: f64 = (0..PPT_N).filter(|&i| PPT_PER_LAYER[i]).map(|i| arr[i]).sum();
                eprintln!("[ppt] ---- the {} layers only: {} of {} ----",
                    if is_rec { "recurrent" } else { "attention" }, n, self.layers);
                for i in (0..PPT_N).filter(|&i| PPT_PER_LAYER[i]) {
                    self.line(self.names[i], arr[i], wall, self.on[i]);
                }
                self.line("subtotal", sub, wall, true);
            }
        }
        let warm = if self.warm_ms >= 0.0 {
            format!("; {:.1} ms of the gap is the decode warm start", self.warm_ms)
        } else {
            String::new()
        };
        if self.on[PPT_OTHER] {
            eprintln!("[ppt] note: other = the loop's own work between the timed parts: the router matmul and the route launch, the device-to-device copies into the super-chunk storage, the host K/V cells staged into VRAM and written back, the slot tables, the requests to the expert-staging helper and its wait for a staging half to be free, and the kernel launches outside the parts; the sort runs inside moe, not here");
            eprintln!("[ppt] note: around it, the copies and waits are lines of their own: embed holds the embedding upload, moe_upload the upload of a layer's experts and the wait for it, moe_miss_cpu the wait for the host gather of the experts, logits the read-back of the logits");
            eprintln!("[ppt] note: gap = what is outside the timed loop: setup, the final GPU sync, the expert-cache reset and the decode warm start{}", warm);
            eprintln!("[ppt] note: QWEN4_PPT drains every part with a GPU sync on both sides, which ends the CPU/GPU overlap: this wall is at or above the same prefill without the switch");
        } else {
            eprintln!("[ppt] note: gap = everything this path does not time{}", warm);
            eprintln!("[ppt] note: QWEN4_PPT adds two GPU syncs around the call and nothing else on this path");
        }
        if !self.note.is_empty() {
            eprintln!("[ppt] note: {}", self.note);
        }
    }

    /// The two sections by kind of layer (level 2) are printed for the layer-major prefill only: it is the path that
    /// fills the per-layer counters and the one that sets `tiles`. The chunked path never fills them, so its two
    /// sections would hold nothing but zeros.
    fn kind_split(&self) -> bool {
        self.level >= 2 && self.tiles > 0 && (0..PPT_N).any(|i| PPT_PER_LAYER[i] && self.on[i])
    }
}

thread_local! {
    /// The prefill being timed on this thread (QWEN4_PPT): reset when it starts, printed once when it ends.
    static PPT: std::cell::RefCell<Ppt> = std::cell::RefCell::new(Ppt::off());
}

/// QWEN4_PPT: unset or 0 = off, 1 = the totals over the whole prompt, 2 = the totals and the split by kind of layer.
/// Anything else set (a typo) and "3" count as 2, so a wrong value still prints the numbers.
fn ppt_level() -> u64 {
    ppt_level_of(envv("QWEN4_PPT"))
}

/// The level for the text of QWEN4_PPT (`None`: the variable is not set). Text in, number out: nothing else is read,
/// so the tests of `ppt_tests` need no environment variable.
fn ppt_level_of(text: Option<&str>) -> u64 {
    match text {
        None => 0,
        Some(v) => v.trim().parse::<u64>().map(|n| n.min(2)).unwrap_or(2),
    }
}

/// The two computed lines of the block from its parts: the sum of the parts and the gap, the wall time minus that
/// sum. `other` is a part like the others; a part that was measured inside another one (`nested`) is left out, so
/// no time is counted twice.
fn ppt_sum_gap(wall_ms: f64, ms: &[f64; PPT_N], nested: &[bool; PPT_N]) -> (f64, f64) {
    let sum: f64 = (0..PPT_N).filter(|&i| !nested[i]).map(|i| ms[i]).sum();
    (sum, wall_ms - sum)
}

/// The line `other` for one loop: its span minus the parts that were timed inside it (every part before `other`).
fn ppt_other(ms: &[f64; PPT_N], loop_ms: f64) -> f64 {
    let parts: f64 = ms[..PPT_OTHER].iter().sum();
    loop_ms - parts
}

/// Start timing one prefill on this thread; returns the level, 0 meaning off: the caller then syncs nothing, starts
/// no timer and prints no line.
fn ppt_begin(path: &'static str, note: &'static str, tok: usize, layers: usize, rec_layers: usize) -> u64 {
    let level = ppt_level();
    if level == 0 {
        return 0;
    }
    PPT.with(|c| *c.borrow_mut() = Ppt { level, path, note, tok, layers, rec_layers, ..Ppt::off() });
    level
}

/// The super-chunks the prompt was split into (layer-major prefill only; the header line names them).
fn ppt_tiles(nch: usize, tile_tok: usize) {
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level > 0 {
            p.tiles = nch;
            p.tile_tok = tile_tok;
        }
    });
}

/// Add one part of one layer: the caller synced the GPU before it started the timer and synced again after it, so the
/// time is the part's own work. `rec` names the kind of layer the part belongs to (None: it belongs to no one layer),
/// which is the split QWEN4_PPT=2 prints.
fn ppt_add(i: usize, t: Instant, rec: Option<bool>) {
    let ms = t.elapsed().as_secs_f64() * 1e3;
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level == 0 {
            return;
        }
        p.ms[i] += ms;
        match rec {
            Some(true) => p.rec[i] += ms,
            Some(false) => p.attn[i] += ms,
            None => {}
        }
    });
}

/// The super-chunk loop ended: whatever it spent outside the parts is its own work, the line `other`.
fn ppt_loop(t: Instant) {
    let ms = t.elapsed().as_secs_f64() * 1e3;
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level == 0 {
            return;
        }
        let other = ppt_other(&p.ms, ms);
        p.ms[PPT_OTHER] += other;
    });
}

/// Add a part that was read from a counter rather than timed (the chunked path reads what step_fast2 and r_moe count).
fn ppt_add_ms(i: usize, ms: f64) {
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level > 0 {
            p.ms[i] += ms;
        }
    });
}

/// The parts this path can time; the rest print "-". `nested` names parts that were measured inside another part, so
/// they are printed but do not enter the sum of the parts.
fn ppt_only(parts: &[usize], nested: &[usize]) {
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level > 0 {
            p.on = [false; PPT_N];
            for &i in parts {
                p.on[i] = true;
            }
            for &i in nested {
                p.nested[i] = true;
            }
        }
    });
}

/// One line of the block prints under another name on this path. The chunked path fills `PPT_MOE_UP` with a counter
/// of the decode profile, not with an upload, and the `[prof]` block has a `moe_upload` of its own (counter 4).
fn ppt_rename(i: usize, name: &'static str) {
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level > 0 {
            p.names[i] = name;
        }
    });
}

/// The prefill ended: its wall time since the first line, the decode warm start inside it, and the block.
fn ppt_end(t: Instant, warm_ms: Option<f64>) {
    PPT.with(|c| {
        let mut p = c.borrow_mut();
        if p.level == 0 {
            return;
        }
        p.wall_ms = t.elapsed().as_secs_f64() * 1e3;
        if let Some(w) = warm_ms {
            p.warm_ms = w;
        }
        p.print();
        *p = Ppt::off();
    });
}

// ---------------------------------------------------------------- thread pool

type JobRef = &'static (dyn Fn(usize) + Sync);

struct Pool {
    n: usize,
    txs: Vec<mpsc::Sender<JobRef>>,
    done: mpsc::Receiver<()>,
}

static POOL: OnceLock<Mutex<Pool>> = OnceLock::new();
static N_THREADS: OnceLock<usize> = OnceLock::new();

fn pool() -> &'static Mutex<Pool> {
    POOL.get_or_init(|| {
        let n = *N_THREADS.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8));
        let (done_tx, done) = mpsc::channel::<()>();
        let mut txs = Vec::new();
        for tid in 1..n {
            let (tx, rx) = mpsc::channel::<JobRef>();
            let done_tx = done_tx.clone();
            std::thread::spawn(move || {
                while let Ok(job) = rx.recv() {
                    job(tid);
                    let _ = done_tx.send(());
                }
            });
            txs.push(tx);
        }
        Mutex::new(Pool { n, txs, done })
    })
}

/// Run f(tid) on every pool thread (tid 0 is the caller) and wait for all of them.
fn par(f: &(dyn Fn(usize) + Sync)) -> usize {
    let p = pool().lock().unwrap();
    // SAFETY: every worker finishes f before this function returns (we wait for n-1 acks),
    // so the borrowed closure outlives all uses.
    let job: JobRef = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), JobRef>(f) };
    for tx in &p.txs {
        tx.send(job).unwrap();
    }
    f(0);
    for _ in 0..p.txs.len() {
        p.done.recv().unwrap();
    }
    p.n
}

fn n_threads() -> usize {
    pool().lock().unwrap().n
}

#[derive(Clone, Copy)]
struct SPtr(*mut f32);
unsafe impl Send for SPtr {}
unsafe impl Sync for SPtr {}
impl SPtr {
    #[inline]
    fn get(&self) -> *mut f32 {
        self.0
    }
}

// ---------------------------------------------------------------- weights

#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub dev: u64, // device copy (0 = host only)
    pub dev_ty: GgmlType, // type of the device copy
    pub ty: GgmlType,
    pub data: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
    pub rb: usize,
}

impl<'a> Mat<'a> {
    fn get(g: &'a GgufFile, name: &str) -> Result<Self, String> {
        let (t, b) = g.tensor_bytes(name).ok_or_else(|| format!("missing tensor {}", name))?;
        let n_in = t.dims[0];
        let nel: usize = t.dims.iter().product();
        Ok(Self { dev: 0, dev_ty: t.ty, ty: t.ty, data: b, n_in, n_out: nel / n_in, rb: t.ty.row_bytes(n_in) })
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        quant::dequant_row(self.ty, &self.data[r * self.rb..(r + 1) * self.rb], out)
    }
    fn none() -> Mat<'static> {
        Mat { dev: 0, dev_ty: GgmlType::F32, ty: GgmlType::F32, data: &[], n_in: 0, n_out: 0, rb: 0 }
    }
    /// One expert of a [n_in, rows, n_expert] tensor.
    fn expert(&self, e: usize, rows: usize) -> Mat<'a> {
        let sz = rows * self.rb;
        Mat { dev: if self.dev != 0 { self.dev + (e * sz) as u64 } else { 0 }, dev_ty: self.dev_ty, ty: self.ty, data: &self.data[e * sz..(e + 1) * sz], n_in: self.n_in, n_out: rows, rb: self.rb }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0f32; 8];
    let m = n / 8 * 8;
    let mut i = 0;
    while i < m {
        for k in 0..8 {
            acc[k] += a[i + k] * b[i + k];
        }
        i += 8;
    }
    let mut s: f32 = acc.iter().sum();
    for j in m..n {
        s += a[j] * b[j];
    }
    s
}

struct Job<'a, 'b> {
    w: Mat<'a>,
    x: &'b [f32], // nc columns of n_in
    y: SPtr,      // nc columns of n_out
    nc: usize,
}

/// Jobs for y = W x over t columns, split into chunks of at most 8 (the mmvq column limit).
fn push_cols<'a, 'b>(jobs: &mut Vec<Job<'a, 'b>>, w: Mat<'a>, x: &'b [f32], y: *mut f32, t: usize) {
    let mut c = 0;
    while c < t {
        let n = (t - c).min(8);
        jobs.push(Job { w, x: &x[c * w.n_in..(c + n) * w.n_in], y: SPtr(unsafe { y.add(c * w.n_out) }), nc: n });
        c += n;
    }
}

/// y_j = W_j x_j for several matrices at once, rows spread over all threads.
fn cpu_matvec_multi(jobs: &[Job]) {
    let mut starts = Vec::with_capacity(jobs.len() + 1);
    let mut total = 0usize;
    for j in jobs {
        assert_eq!(j.x.len(), j.w.n_in * j.nc);
        starts.push(total);
        total += j.w.n_out;
    }
    starts.push(total);
    let work = (total as u64) * (jobs.iter().map(|j| j.w.n_in).max().unwrap_or(0) as u64);
    let run = |tid: usize, nt: usize| {
        let chunk = (total + nt - 1) / nt;
        let (r0, r1) = (tid * chunk, ((tid + 1) * chunk).min(total));
        if r0 >= r1 {
            return;
        }
        let mut buf: Vec<f32> = Vec::new();
        let mut ji = match starts.binary_search(&r0) { Ok(i) => i, Err(i) => i - 1 };
        let mut r = r0;
        while r < r1 {
            while starts[ji + 1] <= r {
                ji += 1;
            }
            let j = &jobs[ji];
            if buf.len() != j.w.n_in {
                buf.resize(j.w.n_in, 0.0);
            }
            let end = r1.min(starts[ji + 1]);
            for gr in r..end {
                let lr = gr - starts[ji];
                j.w.row(lr, &mut buf);
                for c in 0..j.nc {
                    unsafe { *j.y.0.add(c * j.w.n_out + lr) = dot(&buf, &j.x[c * j.w.n_in..(c + 1) * j.w.n_in]) };
                }
            }
            r = end;
        }
    };
    if work < 1 << 18 {
        run(0, 1);
    } else {
        let nt = n_threads();
        par(&|tid| run(tid, nt));
    }
}

// ---------------------------------------------------------------- GPU (dense matvecs)

use crate::cu::CuContextState;
use crate::cuda_src::CudaKernels;
use crate::engine::GpuAlloc;
use std::ffi::c_void;

fn cp<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

#[derive(Clone, Debug)]
struct ExpertMemSpan {
    layer: usize,
    expert: usize,
    is_mtp: bool,
    spans: [(usize, usize); 3],
    bytes: usize,
}

/// Pure global frequency-ranked expert selection for RAM locking.
/// Prioritizes MTP experts, then globally hottest experts across all layers
/// (falling back to round-robin `(expert, layer)` on initial boot when `hot` is empty).
fn rank_experts_for_budget(spans: &[ExpertMemSpan], hot: &[u32], n_expert: usize, budget: usize) -> Vec<usize> {
    if spans.is_empty() || budget == 0 {
        return Vec::new();
    }
    let has_hot = hot.iter().any(|&v| v > 0);
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (&spans[a], &spans[b]);
        sb.is_mtp.cmp(&sa.is_mtp).then_with(|| {
            if has_hot && !sa.is_mtp && !sb.is_mtp {
                let ha = hot.get(sa.layer * n_expert + sa.expert).copied().unwrap_or(0);
                let hb = hot.get(sb.layer * n_expert + sb.expert).copied().unwrap_or(0);
                hb.cmp(&ha)
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .then_with(|| sa.expert.cmp(&sb.expert))
        .then_with(|| sa.layer.cmp(&sb.layer))
    });
    let mut selected = Vec::new();
    let mut used = 0usize;
    for idx in order {
        let sz = spans[idx].bytes;
        if used + sz > budget {
            continue;
        }
        used += sz;
        selected.push(idx);
    }
    selected
}

pub struct Gpu {
    cu: CuContextState,
    k: CudaKernels,
    xf: GpuAlloc,
    xq: GpuAlloc,
    y: GpuAlloc,
    keep: Vec<GpuAlloc>,
    pub bytes: usize,
    /// Whole-device VRAM already in use before the engine created its CUDA context / buffers.
    pub pre_alloc_vram_used: usize,
    /// Routed-expert file pages touched by the load-time prefault (evictable; reported in the status).
    pub prefault_bytes: usize,
    /// Bytes the load-time VirtualLock actually locked (`done` from win::lock_in_ram; pinned RAM).
    pub locked_bytes: usize,
    ram_limit_bytes: usize,
    ram_keep_free_bytes: usize,
    fixed_ram_bytes: std::sync::atomic::AtomicUsize,
    all_expert_spans: Vec<(usize, usize)>,
    expert_mem_spans: Vec<ExpertMemSpan>,
    locked_expert_indices: Mutex<Vec<usize>>,
    locked_spans: Mutex<Vec<(usize, usize)>>,
    locked_bytes_live: std::sync::atomic::AtomicUsize,
    experts: Option<Mutex<ExpertCache>>,
    mtp_experts: Option<Mutex<ExpertCache>>,
    host_tier: Option<Mutex<HostTier>>,
    hx: SPtr,  // pinned host staging for inputs (GPU_X_FLOATS)
    hy: SPtr,  // pinned host staging for outputs (GPU_Y_FLOATS)
    hstage: usize, // pinned staging for expert uploads (STAGE_BYTES), as an address
    files: Vec<std::fs::File>, // one handle per pool thread for positional expert reads
    map_base: usize,           // address of the GGUF mapping, to turn slices into file offsets
    cpu: Option<CpuMoe>,       // hybrid decode MoE: VRAM-missed experts run on the CPU from RAM
}

const RING: usize = 8; // promotion ring slots (pinned)
const TAB_N: usize = 64 * 256; // device slot table entries (layer * 256 + expert)

#[derive(Clone, Copy)]
struct RingEnt {
    st: RingSt,
    key: (u16, u16),
    slot: usize,  // cache slot index (reserved)
    ev: usize,    // CUDA event after the DMA
    bytes: usize,
    seq: u64,     // DMA issue order (one stream: completion is in this order)
}

#[derive(Clone, Copy, PartialEq)]
enum RingSt {
    Free,
    Copying,
    Dma,
}

/// The bell of the hybrid MoE (`QWEN4_BELL=1`), the Inkling path's `ExpertBell` (`src/main.rs`:5264): pinned memory that the card
/// writes and the host thread answers. Its mirror is `struct Q4Bell` of the kernel source: the flags sit on a cache line each,
/// because the card writes `ring` while the host writes `ack` and `abort_flag`.
#[repr(C)]
pub struct Q4Bell {
    pub ring: u32, // the card: the number of the last ring; layer, n, rows, e, w, row are valid under it
    pub pad0: [u32; 15],
    pub ack: u32, // the host: the last ring whose CPU rows are in `hout`
    pub pad1: [u32; 15],
    pub abort_flag: u32, // the host: 1 ends every wait on the card at once (what it adds is then spoiled)
    pub pad2: [u32; 15],
    pub layer: i32,
    pub n: i32, // jobs under the last ring, at most HYB_PAIRS
    pub rows: i32,
    pub late: i32, // the card: it stopped waiting for the last ring after a second; the CPU rows of that layer are missing
    pub e: [i32; HYB_PAIRS], // the expert of job j
    pub w: [f32; HYB_PAIRS], // its routing weight (the combine weights the row; the host does not read it)
    pub row: [i32; HYB_PAIRS], // its pair: the job's row of `hout`; its row of `x` is row / k
}

impl Q4Bell {
    fn zeroed() -> Self {
        Self { ring: 0, pad0: [0; 15], ack: 0, pad1: [0; 15], abort_flag: 0, pad2: [0; 15], layer: 0, n: 0, rows: 0, late: 0,
            e: [0; HYB_PAIRS], w: [0.0; HYB_PAIRS], row: [0; HYB_PAIRS] }
    }
}

/// The bell's buffers: the pinned `Q4Bell` and its device address, two device words, and the thread that answers. `seq`: [0] the
/// ring counter, [1] the ring that awaits an answer (0: none), the word the combine spins on. `mask`: the CPU pairs of the layer,
/// a bit a pair.
struct Bell {
    host: usize, // pinned: the Q4Bell (kept for the life of the process, like the other pinned buffers of CpuMoe)
    dev: u64,
    seq: GpuAlloc,
    mask: GpuAlloc,
    combine: std::sync::atomic::AtomicBool, // the MoE just queued rang, fused: r_moe_post_norm launches the combine that waits
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>, // Drop: the thread ends after the ring it is on
    thread: Option<std::thread::JoinHandle<()>>,
    shared: std::sync::Arc<BellShared>,
}

/// What the bell thread shares with the engine thread, each piece behind its own lock and no two held together across the
/// threads. The expert cache is not among them: the bell thread hands the ids of its pairs to `touched`, and the engine thread
/// makes the LRU stamps under its own cache lock.
struct BellShared {
    pool: std::sync::Arc<crate::qwen4_cpu::SpinPool>,
    scratch: std::sync::Arc<Mutex<crate::qwen4_cpu::Scratch>>,
    pending: std::sync::Arc<Mutex<Vec<(usize, usize)>>>,
    miss_cnt: std::sync::Arc<Mutex<(Vec<u8>, u64)>>,
    touched: Mutex<Vec<(usize, Vec<usize>)>>, // a layer and the ids of all its pairs, in ring order
    cpu_experts: std::sync::Arc<std::sync::atomic::AtomicU64>,
    cpu_distinct: std::sync::Arc<std::sync::atomic::AtomicU64>, // the GPU timer's per-unit counter (merge of 7 Dec)
    fail: Mutex<Option<String>>, // why a ring was answered without its rows: the engine thread fails at its next hybrid layer
    hx: usize, hout: usize, hids: usize,
    layers: Vec<BellLayer>,
    ne: usize, ff: usize, k: usize,
}

/// The three expert tensors of a layer, for the bell thread: the slices the engine thread's own job reads, with the borrow of
/// the GGUF mapping let go. Sound while the thread runs: `CpuMoe` joins it (its Drop), and the mapping outlives the model.
#[derive(Clone, Copy)]
struct BellLayer { gate: Mat<'static>, up: Mat<'static>, down: Mat<'static> }

impl BellLayer {
    fn of(l: &Layer) -> Self {
        let unbounded = |m: &Mat| -> Mat<'static> {
            Mat { dev: 0, dev_ty: m.dev_ty, ty: m.ty, data: unsafe { std::slice::from_raw_parts(m.data.as_ptr(), m.data.len()) }, n_in: m.n_in, n_out: m.n_out, rb: m.rb }
        };
        Self { gate: unbounded(&l.gate_exps), up: unbounded(&l.up_exps), down: unbounded(&l.down_exps) }
    }
}

/// Hybrid decode MoE. Routed experts missing from the VRAM cache are computed by `pool` straight from the
/// GGUF mapping (RAM), overlapped with the GPU's cached experts; a copy thread meanwhile stages missed experts
/// into a pinned ring, and the main thread DMAs them into reserved cache slots on the copy stream (promotion).
pub struct CpuMoe {
    pool: std::sync::Arc<crate::qwen4_cpu::SpinPool>, // shared with the bell thread (QWEN4_BELL=1)
    scratch: std::sync::Arc<Mutex<crate::qwen4_cpu::Scratch>>,
    hx: usize,   // pinned: activations of up to HYB_ROWS tokens
    hout: usize, // pinned: expert outputs of up to HYB_PAIRS pairs
    hids: usize, // pinned: routing ids of up to HYB_PAIRS pairs
    dx: u64, dout: u64, dids: u64, // device addresses of the three mapped buffers
    tabk: std::sync::atomic::AtomicUsize, // q4_tab_set kernel (0 until the resident path set it)
    ring: usize, // pinned: RING expert slots
    slot_bytes: usize,
    st: Mutex<Vec<RingEnt>>,
    ready: std::sync::Arc<Vec<std::sync::atomic::AtomicBool>>,
    inflight: Mutex<std::collections::HashSet<(u16, u16)>>,
    tx: Mutex<mpsc::Sender<(usize, Vec<(usize, usize)>)>>, // ring index, pieces (src addr, len)
    /// shared with the bell thread, which computes a ring's experts while the engine thread queues the rest of the layer
    pub cpu_experts: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// distinct experts the CPU computed: the units of every `qwen4_cpu::moe` call summed. The price of a call is
    /// per unit, not per pair, so this and not `cpu_experts` is what the miss path costs. An Arc too: with the bell on,
    /// the units are computed on the bell thread (merge of the GPU timer and the bell, 7 Dec).
    pub cpu_distinct: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub promoted: std::sync::atomic::AtomicU64,
    seq: std::sync::atomic::AtomicU64,
    miss_cnt: std::sync::Arc<Mutex<(Vec<u8>, u64)>>, // per (layer, expert) recent misses, and misses since the last decay
    // device slot table [layer][expert] -> VRAM address of the cached expert, 0 = not cached (pinned mirror on the host)
    dtab: GpuAlloc,
    htab: usize,
    dirty: std::sync::atomic::AtomicBool, // the cache changed outside the hybrid path: rebuild the table
    ev_ids: usize,   // after the routing ids/activations download
    ev_evict: usize, // after the last table update that evicted a slot: promotion DMAs wait for it
    pending: std::sync::Arc<Mutex<Vec<(usize, usize)>>>, // (layer, expert) misses queued for promotion
    mask: std::sync::atomic::AtomicU64,   // CPU-computed pairs of the current layer, for the fused combine: a bit a pair
    warm: Mutex<Option<Warm>>,            // asynchronous warm start after a prefill
    bell: Option<Bell>,                   // QWEN4_BELL=1: the card rings the misses, a host thread computes them
}

/// Warm start in the background: a CPU thread stages one layer's hot experts at a time in a pinned half; the decode
/// thread (poll) DMAs a staged layer and publishes its slots once the copy has landed.
struct WarmJob { dsts: Vec<(u64, usize, usize, (u16, u16), usize)>, half: usize, ev: usize, st: u8 } // (slot ptr, staging off, bytes, key, slot); 0 copying, 1 staged, 2 dma, 3 done
struct Warm {
    jobs: Vec<WarmJob>,
    staged: std::sync::Arc<Vec<std::sync::atomic::AtomicBool>>,
    free: std::sync::Arc<Vec<std::sync::atomic::AtomicBool>>, // job i may use its half (job i-2 done)
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    stage: usize, half_bytes: usize, t0: Instant, bytes: usize,
}

const STAGE_BYTES: usize = 256 << 20; // two halves, double-buffered
// engine MoeGpuGroups: n_groups, eid[256], cnt[256], slot[256][8], row[256][8]
const GRP_BYTES: usize = 4 + 256 * 4 * 2 + 256 * 8 * 4 * 2;
const MAX_GRP: usize = 16;
const PRE_BYTES: usize = 600 << 20;

/// LRU cache of routed experts in VRAM. One slot holds one expert's gate, up and down rows.
pub struct ExpertCache {
    base: u64,
    slot_bytes: usize,
    n_slots: usize,
    map: std::collections::HashMap<(u16, u16), usize>,
    owner: Vec<Option<(u16, u16)>>,
    stamp: Vec<u64>,
    freq: Vec<u32>,
    lfu: bool,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    _mem: GpuAlloc,
    resv: Vec<bool>, // slot reserved for a promotion in flight: never a victim, never a hit
}

impl ExpertCache {
    /// Slot pointer for (layer, expert) and whether it must be filled.
    fn slot(&mut self, layer: usize, e: usize) -> (u64, bool) {
        self.clock += 1;
        let key = (layer as u16, e as u16);
        if let Some(&s) = self.map.get(&key) {
            self.stamp[s] = self.clock;
            self.freq[s] = self.freq[s].saturating_add(1);
            self.hits += 1;
            return (self.base + (s * self.slot_bytes) as u64, false);
        }
        self.misses += 1;
        let s = if self.lfu {
            if self.misses % (self.n_slots as u64 * 4) == 0 {
                self.freq.iter_mut().for_each(|f| *f >>= 1); // ageing
            }
            (0..self.n_slots).min_by_key(|&i| (self.resv[i], self.freq[i], self.stamp[i])).unwrap()
        } else {
            (0..self.n_slots).min_by_key(|&i| (self.resv[i], self.stamp[i])).unwrap()
        };
        self.freq[s] = 1;
        if let Some(old) = self.owner[s].take() {
            self.map.remove(&old);
        }
        self.owner[s] = Some(key);
        self.map.insert(key, s);
        self.stamp[s] = self.clock;
        (self.base + (s * self.slot_bytes) as u64, true)
    }
    /// Hit lookup only (counts hits and misses, refreshes the LRU stamp).
    fn peek(&mut self, layer: usize, e: usize) -> Option<u64> {
        self.clock += 1;
        if let Some(&s) = self.map.get(&(layer as u16, e as u16)) {
            self.stamp[s] = self.clock;
            self.hits += 1;
            return Some(self.base + (s * self.slot_bytes) as u64);
        }
        self.misses += 1;
        None
    }
    /// Take the least recently used slot for a promotion: its old content stops being visible now.
    fn reserve(&mut self) -> (usize, Option<(u16, u16)>) {
        let s = (0..self.n_slots).min_by_key(|&i| (self.resv[i], self.stamp[i])).unwrap();
        let old = self.owner[s].take();
        if let Some(o) = old {
            self.map.remove(&o);
        }
        self.resv[s] = true;
        (s, old)
    }
    fn commit(&mut self, key: (u16, u16), s: usize) {
        self.clock += 1;
        self.resv[s] = false;
        self.owner[s] = Some(key);
        self.map.insert(key, s);
        self.stamp[s] = self.clock;
    }
    fn release(&mut self, s: usize) {
        self.resv[s] = false;
    }
    /// Device pointer of (layer, expert); uploads the three row blocks on a miss.
    fn get(&mut self, cu: &CuContextState, layer: usize, e: usize, parts: [&[u8]; 3]) -> Result<u64, String> {
        self.clock += 1;
        let key = (layer as u16, e as u16);
        if let Some(&s) = self.map.get(&key) {
            self.stamp[s] = self.clock;
            self.hits += 1;
            return Ok(self.base + (s * self.slot_bytes) as u64);
        }
        self.misses += 1;
        let s = (0..self.n_slots).min_by_key(|&i| self.stamp[i]).unwrap();
        if let Some(old) = self.owner[s].take() {
            self.map.remove(&old);
        }
        let mut off = 0usize;
        let dst = self.base + (s * self.slot_bytes) as u64;
        for part in parts {
            cu.htod_async(dst + off as u64, part, cu.st_main)?;
            off += part.len();
        }
        self.owner[s] = Some(key);
        self.map.insert(key, s);
        self.stamp[s] = self.clock;
        Ok(dst)
    }
}

/// Second expert tier: pinned host RAM (LRU). A VRAM miss that hits here is one DMA, no CPU copy.
pub struct HostTier {
    base: usize,
    slot_bytes: usize,
    n_slots: usize,
    map: std::collections::HashMap<(u16, u16), usize>,
    owner: Vec<Option<(u16, u16)>>,
    stamp: Vec<u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl CpuMoe {
    fn warm_poll(&self, g: &Gpu, c: &mut ExpertCache) {
        use std::sync::atomic::Ordering;
        let mut wg = self.warm.lock().unwrap();
        let Some(w) = wg.as_mut() else { return };
        let mut all_done = true;
        for i in 0..w.jobs.len() {
            let j = &mut w.jobs[i];
            if j.st == 0 && w.staged[i].load(Ordering::Acquire) {
                let base = w.stage + j.half * w.half_bytes;
                for &(p, so, m, _, _) in &j.dsts {
                    g.cu.htod_async(p, unsafe { std::slice::from_raw_parts((base + so) as *const u8, m) }, g.cu.st_swap).unwrap();
                }
                unsafe { g.cu.api.ck((g.cu.api.cu_event_record)(j.ev as crate::cu::CuEvent, g.cu.st_swap), "warm rec").unwrap() };
                j.st = 2;
            }
            if j.st == 2 && unsafe { (g.cu.api.cu_event_query)(j.ev as crate::cu::CuEvent) } == 0 {
                for &(_, _, m, key, sl) in &j.dsts {
                    c.commit(key, sl);
                    self.tab_set(g, key, c.base + (sl * c.slot_bytes) as u64);
                    w.bytes += m;
                }
                j.st = 3;
                if i + 2 < w.free.len() { w.free[i + 2].store(true, Ordering::Release); }
            }
            if j.st != 3 { all_done = false; }
        }
        if all_done {
            if let Some(t) = w.thread.take() { let _ = t.join(); }
            if envv("QWEN4_PROGRESS").is_some() {
                eprintln!("[qwen4] warm start (background): {:.2} GB of hot experts in VRAM {:.2}s after the prefill", w.bytes as f64 / 1e9, w.t0.elapsed().as_secs_f64());
            }
            *wg = None;
        }
    }
    /// Stop a background warm start (a new prefill reuses its staging and the cache memory)
    fn warm_cancel(&self, g: &Gpu, c: &mut ExpertCache) {
        let mut wg = self.warm.lock().unwrap();
        if let Some(mut w) = wg.take() {
            w.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = w.thread.take() { let _ = t.join(); }
            let _ = g.cu.sync();
            for j in &w.jobs { if j.st != 3 { for &(_, _, _, _, sl) in &j.dsts { c.release(sl); } } }
        }
    }
    fn new(g: &Gpu, slot_bytes: usize, ne: usize, layers: &[Layer], ff: usize, k: usize) -> Result<Self, String> {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        let nt = envv("QWEN4_CPU_THREADS").and_then(|v| v.parse().ok()).unwrap_or(8usize);
        let (hx, dx) = g.cu.alloc_pinned(HYB_ROWS * ne * 4)?;
        let (hout, dout) = g.cu.alloc_pinned(HYB_PAIRS * ne * 4)?;
        let (hids, dids) = g.cu.alloc_pinned(HYB_PAIRS * 4)?;
        let (ring, _) = g.cu.alloc_pinned(RING * slot_bytes)?;
        let dtab = GpuAlloc::zero(&g.cu, TAB_N * 8)?;
        let (htab, _) = g.cu.alloc_pinned(TAB_N * 8)?;
        unsafe { std::ptr::write_bytes(htab as *mut u8, 0, TAB_N * 8) };
        let mk_ev = || -> Result<usize, String> {
            let mut ev: crate::cu::CuEvent = std::ptr::null_mut();
            unsafe { g.cu.api.ck((g.cu.api.cu_event_create)(&mut ev, 2), "event")? };
            Ok(ev as usize)
        };
        let (ev_ids, ev_evict) = (mk_ev()?, mk_ev()?);
        // behind an Arc where the bell thread shares them (QWEN4_BELL=1)
        let pool = std::sync::Arc::new(crate::qwen4_cpu::SpinPool::new(nt));
        let scratch = std::sync::Arc::new(Mutex::new(crate::qwen4_cpu::Scratch::new()));
        let miss_cnt = std::sync::Arc::new(Mutex::new((vec![0u8; 64 * 256], 0)));
        let pending = std::sync::Arc::new(Mutex::new(Vec::new()));
        let cpu_experts = std::sync::Arc::new(AtomicU64::new(0));
        // the GPU timer's per-unit counter: with the bell on, the units are computed on the bell thread
        let cpu_distinct = std::sync::Arc::new(AtomicU64::new(0));
        // the bell's pinned struct is zeroed by alloc_pinned: ring 0, ack 0 (nothing rung, nothing answered)
        let bell = if bell_on() {
            let (h, d) = g.cu.alloc_pinned(std::mem::size_of::<Q4Bell>())?;
            let shared = std::sync::Arc::new(BellShared {
                pool: std::sync::Arc::clone(&pool), scratch: std::sync::Arc::clone(&scratch), pending: std::sync::Arc::clone(&pending),
                miss_cnt: std::sync::Arc::clone(&miss_cnt), cpu_experts: std::sync::Arc::clone(&cpu_experts),
                cpu_distinct: std::sync::Arc::clone(&cpu_distinct),
                touched: Mutex::new(Vec::new()), fail: Mutex::new(None),
                hx: hx as usize, hout: hout as usize, hids: hids as usize,
                layers: layers.iter().map(BellLayer::of).collect(), ne, ff, k,
            });
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let thread = bell_thread(h as usize, std::sync::Arc::clone(&shared), std::sync::Arc::clone(&stop));
            Some(Bell { host: h as usize, dev: d, seq: GpuAlloc::zero(&g.cu, 16)?, mask: GpuAlloc::zero(&g.cu, 8)?, combine: AtomicBool::new(false), stop, thread: Some(thread), shared })
        } else { None };
        let mut ents = Vec::new();
        for _ in 0..RING {
            let mut ev: crate::cu::CuEvent = std::ptr::null_mut();
            unsafe { g.cu.api.ck((g.cu.api.cu_event_create)(&mut ev, 2), "ring event")? }; // 2 = no timing
            ents.push(RingEnt { st: RingSt::Free, key: (0, 0), slot: 0, ev: ev as usize, bytes: 0, seq: 0 });
        }
        let ready: std::sync::Arc<Vec<AtomicBool>> = std::sync::Arc::new((0..RING).map(|_| AtomicBool::new(false)).collect());
        let (tx, rx) = mpsc::channel::<(usize, Vec<(usize, usize)>)>();
        let rd = ready.clone();
        let ring_addr = ring as usize;
        std::thread::Builder::new().name("q4promote".into()).spawn(move || {
            while let Ok((idx, pieces)) = rx.recv() {
                let mut o = ring_addr + idx * slot_bytes;
                for (src, n) in pieces {
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, o as *mut u8, n) };
                    o += n;
                }
                rd[idx].store(true, Ordering::Release);
            }
        }).map_err(|e| e.to_string())?;
        eprintln!("[qwen4] hybrid MoE: VRAM-missed experts on {} CPU threads (AVX2), async promotion ring {} x {:.2} MB", nt, RING, slot_bytes as f64 / 1e6);
        if bell.is_some() { eprintln!("[qwen4] bell on (QWEN4_BELL=1): the card rings the misses of a layer, a host thread computes them, the engine thread does not wait"); }
        Ok(Self {
            pool,
            scratch,
            hx: hx as usize, hout: hout as usize, hids: hids as usize, dx: dx as u64, dout: dout as u64, dids: dids as u64,
            tabk: std::sync::atomic::AtomicUsize::new(0), ring: ring_addr, slot_bytes,
            st: Mutex::new(ents), ready, inflight: Mutex::new(std::collections::HashSet::new()), tx: Mutex::new(tx),
            cpu_experts, cpu_distinct, promoted: AtomicU64::new(0), seq: AtomicU64::new(1),
            miss_cnt,
            dtab, htab: htab as usize, dirty: AtomicBool::new(true), ev_ids, ev_evict, pending, mask: std::sync::atomic::AtomicU64::new(0), warm: Mutex::new(None),
            bell,
        })
    }

    /// Advance promotions: staged ones get their DMA, finished DMAs become cache hits.
    fn poll(&self, g: &Gpu, c: &mut ExpertCache) {
        use std::sync::atomic::Ordering;
        self.warm_poll(g, c);
        let mut st = self.st.lock().unwrap();
        // finished DMAs, oldest first; stop at the first one still running
        loop {
            let Some(i) = (0..RING).filter(|&i| st[i].st == RingSt::Dma).min_by_key(|&i| st[i].seq) else { break };
            let e = st[i];
            if unsafe { (g.cu.api.cu_event_query)(e.ev as crate::cu::CuEvent) } != 0 {
                break;
            }
            c.commit(e.key, e.slot);
            self.tab_set(g, e.key, c.base + (e.slot * c.slot_bytes) as u64);
            self.inflight.lock().unwrap().remove(&e.key);
            st[i].st = RingSt::Free;
            self.promoted.fetch_add(1, Ordering::Relaxed);
        }
        for i in 0..RING {
            let e = st[i];
            if e.st == RingSt::Copying && self.ready[i].load(Ordering::Acquire) {
                self.ready[i].store(false, Ordering::Relaxed);
                let src = unsafe { std::slice::from_raw_parts((self.ring + i * self.slot_bytes) as *const u8, e.bytes) };
                // kernels queued before the victim's table entry was cleared may still read the slot
                unsafe { g.cu.api.ck((g.cu.api.cu_stream_wait_event)(g.cu.st_swap, self.ev_evict as crate::cu::CuEvent, 0), "evict wait").unwrap() };
                g.cu.htod_async(c.base + (e.slot * c.slot_bytes) as u64, src, g.cu.st_swap).unwrap();
                unsafe { g.cu.api.ck((g.cu.api.cu_event_record)(e.ev as crate::cu::CuEvent, g.cu.st_swap), "ring rec").unwrap() };
                st[i].st = RingSt::Dma;
                st[i].seq = self.seq.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Admission: promote an expert on its `QWEN4_PROMOTE_MIN`-th recent miss (counters halve every 4096 misses).
    fn admit(&self, layer: usize, e: usize) -> bool { admit_in(&self.miss_cnt, layer, e) }

    /// Queue (layer, expert) for promotion into VRAM if a ring slot is free.
    fn request(&self, g: &Gpu, c: &mut ExpertCache, key: (u16, u16), parts: [&[u8]; 3]) {
        let mut inf = self.inflight.lock().unwrap();
        if inf.contains(&key) {
            return;
        }
        let mut st = self.st.lock().unwrap();
        let Some(i) = (0..RING).find(|&i| st[i].st == RingSt::Free) else { return };
        let bytes: usize = parts.iter().map(|p| p.len()).sum();
        let (slot, old) = c.reserve();
        if let Some(o) = old {
            self.tab_set(g, o, 0);
            unsafe { g.cu.api.ck((g.cu.api.cu_event_record)(self.ev_evict as crate::cu::CuEvent, g.cu.st_main), "evict rec").unwrap() };
        }
        st[i] = RingEnt { st: RingSt::Copying, key, slot, ev: st[i].ev, bytes, seq: 0 };
        inf.insert(key);
        let pieces: Vec<(usize, usize)> = parts.iter().map(|p| (p.as_ptr() as usize, p.len())).collect();
        self.tx.lock().unwrap().send((i, pieces)).unwrap();
    }

    /// Set one table entry (host mirror + an 8-byte copy in stream order on the main stream).
    fn tab_set(&self, g: &Gpu, key: (u16, u16), v: u64) {
        let i = key.0 as usize * 256 + key.1 as usize;
        if i >= TAB_N {
            return;
        }
        unsafe { *(self.htab as *mut u64).add(i) = v };
        let f = self.tabk.load(std::sync::atomic::Ordering::Relaxed);
        if f != 0 {
            // by value in a kernel: an H2D copy would queue behind the promotion DMAs on the copy engine
            let (mut a0, mut a1, mut a2) = (self.dtab.ptr, i as i32, v);
            g.k.launch(&g.cu, f as crate::cu::CuFunction, (1, 1, 1), (1, 1, 1), 0, g.cu.st_main, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2)]).unwrap();
        } else {
            let src = unsafe { std::slice::from_raw_parts((self.htab + i * 8) as *const u8, 8) };
            g.cu.htod_async(self.dtab.ptr + (i * 8) as u64, src, g.cu.st_main).unwrap();
        }
    }
    fn tab_get(&self, layer: usize, e: usize) -> u64 {
        unsafe { *(self.htab as *const u64).add(layer * 256 + e) }
    }
    /// Rebuild the whole table from the cache map (after the cache changed outside the hybrid path).
    fn tab_rebuild(&self, g: &Gpu, c: &ExpertCache) {
        let h = self.htab as *mut u64;
        unsafe { std::ptr::write_bytes(h, 0, TAB_N) };
        for (&(l, e), &s) in &c.map {
            let i = l as usize * 256 + e as usize;
            if i < TAB_N {
                unsafe { *h.add(i) = c.base + (s * c.slot_bytes) as u64 };
            }
        }
        let src = unsafe { std::slice::from_raw_parts(self.htab as *const u8, TAB_N * 8) };
        g.cu.htod_async(self.dtab.ptr, src, g.cu.st_main).unwrap();
    }

    /// Finish or cancel every promotion (before the cache memory is reused as prefill scratch).
    fn drain(&self, g: &Gpu, c: &mut ExpertCache) {
        loop {
            self.poll(g, c);
            if self.st.lock().unwrap().iter().all(|e| e.st == RingSt::Free) {
                return;
            }
            std::thread::yield_now();
        }
    }

    /// QWEN4_BELL=1: why the bell thread answered a ring without its rows, once the card is past it.
    fn bell_failure(&self) -> Option<String> {
        let b = self.bell.as_ref()?;
        let late = unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*(b.host as *const Q4Bell)).late)) };
        let fail = b.shared.fail.lock().unwrap();
        if let Some(m) = fail.as_ref() { return Some(m.clone()); }
        (late != 0).then(|| format!("the card stopped waiting for ring {} after a second: the host did not answer it", unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*(b.host as *const Q4Bell)).ring)) }))
    }
}

impl Drop for CpuMoe {
    /// QWEN4_BELL=1: the thread ends after the ring it is on, and the card's waits end at once (a combine may still be
    /// queued: what it adds is then spoiled, as the engine is going). The Inkling path's shutdown (`src/main.rs`:17080).
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if let Some(b) = self.bell.as_mut() {
            b.stop.store(true, Ordering::Release);
            unsafe { std::ptr::write_volatile(std::ptr::addr_of_mut!((*(b.host as *mut Q4Bell)).abort_flag), 1) };
            std::sync::atomic::fence(Ordering::SeqCst);
            if let Some(h) = b.thread.take() {
                let _ = h.join();
            }
        }
    }
}

/// Admission (`CpuMoe::admit`), on either thread: promote an expert on its `QWEN4_PROMOTE_MIN`-th recent miss (counters halve
/// every 4096 misses).
fn admit_in(mc: &Mutex<(Vec<u8>, u64)>, layer: usize, e: usize) -> bool {
    let need = envv("QWEN4_PROMOTE_MIN").and_then(|v| v.parse().ok()).unwrap_or(4u8);
    let mut mc = mc.lock().unwrap();
    mc.1 += 1;
    if mc.1 >= 4096 {
        mc.1 = 0;
        mc.0.iter_mut().for_each(|x| *x >>= 1);
    }
    let k = (layer.min(63)) * 256 + e;
    mc.0[k] = mc.0[k].saturating_add(1);
    mc.0[k] >= need
}

const BELL_EXPERTS: usize = 256; // the slot table's experts a layer (dtab: layer * 256 + expert)

/// The jobs a ring lists, checked before anything is read through them: `(layer, rows, [(expert, pair)])` for j < n, in the
/// card's order. That is the pair order, lowest first, of the list the engine thread builds from its own decision.
fn bell_jobs(bell: &Q4Bell, k: usize, layers: usize) -> Result<(usize, usize, Vec<(usize, usize)>), String> {
    let say = |what: &str| format!("ring {}: {what} (layer {}, {} jobs, {} rows)", bell.ring, bell.layer, bell.n, bell.rows);
    let (il, n, rows) = (bell.layer as usize, bell.n as usize, bell.rows as usize);
    if il >= layers {
        return Err(say("a layer the model does not have"));
    }
    if rows == 0 || rows > HYB_ROWS || n == 0 || n > HYB_PAIRS || rows * k > HYB_PAIRS {
        return Err(say("a count the pinned buffers do not hold"));
    }
    let pairs = rows * k;
    let jobs = (0..n)
        .map(|j| {
            let (e, s) = (bell.e[j] as usize, bell.row[j] as usize);
            if e >= BELL_EXPERTS || s >= pairs {
                return Err(say(&format!("job {j}: expert {e}, pair {s} of {pairs}")));
            }
            Ok((e, s))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((il, rows, jobs))
}

/// One CPU job of the hybrid MoE, as both threads build it: pair `s` (row `s / k`) of expert `e`, its unweighted down row at
/// `hout + s * ne`. The same list gives `qwen4_cpu::moe` the same groups and the same results on either thread.
fn cpu_expert<'m>(gate: &Mat<'m>, up: &Mat<'m>, down: &Mat<'m>, e: usize, s: usize, k: usize, ff: usize, ne: usize, hout: usize) -> crate::qwen4_cpu::CpuExpert<'m> {
    let (gm, um, dm) = (gate.expert(e, ff), up.expert(e, ff), down.expert(e, ne));
    crate::qwen4_cpu::CpuExpert { gate: gm.data, up: um.data, down: dm.data, tg: gm.ty, tu: um.ty, td: dm.ty, x: s / k, out: (hout + s * ne * 4) as *mut f32 }
}

/// The card's wait in Rust (`q4_moe_post_norm_hb`, `q4_import_rows_bell`): `s` is the ring it waits for, 0 for none, and the
/// wait is over when `ack` is that ring (one ring is outstanding at a time: the next is rung behind the combine of the last),
/// or when the card stopped waiting for an earlier ring (`late`): then every later layer waits no longer, or a stuck host
/// thread would cost each of them its full second (review of 7 Dec).
fn bell_wait_over(ack: u32, s: u32, late: bool) -> bool { s == 0 || ack == s || late }

/// The ring counter of `q4_tab_bell`: one up, and never 0, which the combine reads as "no ring".
fn next_ring(counter: &mut u32) -> u32 {
    *counter = counter.wrapping_add(1);
    if *counter == 0 {
        *counter = 1;
    }
    *counter
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() { (*s).into() } else if let Some(s) = p.downcast_ref::<String>() { s.clone() } else { "a panic without a message".into() }
}

impl BellShared {
    /// Ring `r`: the jobs it lists (rows `s` of `hout`), then the ack the card waits for. Then what is not on the card's path:
    /// the LRU stamps (through `touched`) and the promotions, the bookkeeping of the engine thread's own decision.
    fn answer(&self, bell: *const Q4Bell, r: u32) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let t0 = Instant::now();
        // il is read before the ack and kept: after the ack the card may be ringing the next layer into the same words
        let (b, mut ids, mut jobs, mut il) = (unsafe { &*bell }, Vec::new(), Vec::new(), 0usize);
        let failed = match bell_jobs(b, self.k, self.layers.len()) {
            Ok((layer, rows, js)) => {
                il = layer;
                let l = &self.layers[il];
                // every pair's id, before the ack: the next layer's router overwrites them once the card is past the combine
                ids = (0..rows * self.k).map(|i| unsafe { std::ptr::read_volatile((self.hids as *const i32).add(i)) } as usize).collect();
                let x = unsafe { std::slice::from_raw_parts(self.hx as *const f32, rows * self.ne) };
                let list: Vec<crate::qwen4_cpu::CpuExpert> = js.iter().map(|&(e, s)| cpu_expert(&l.gate, &l.up, &l.down, e, s, self.k, self.ff, self.ne, self.hout)).collect();
                jobs = js;
                let mut sc = self.scratch.lock().unwrap();
                // a debug build catches a panic here and still gives the ack; the release profile of this crate aborts on a
                // panic, so there the process ends at once (the card's own bound of a second ends each of its waits)
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::qwen4_cpu::moe(&self.pool, &mut sc, x, self.ne, self.ff, &list)));
                let m = list.len().min(HYB_PAIRS);
                CPU_HIST[m].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                CPU_HISTN[m].fetch_add(1, Relaxed);
                self.cpu_experts.fetch_add(list.len() as u64, Relaxed);
                // the GPU timer's per-unit counter: `moe` returns the units it computed (the price is per unit)
                if let Ok(nu) = &run { self.cpu_distinct.fetch_add(*nu as u64, Relaxed); }
                run.err().map(panic_text)
            }
            Err(e) => Some(e),
        };
        prof_add(9, t0);
        // the card goes on as soon as this lands: the rows of `hout` are complete, or the ring was not one the host could answer
        std::sync::atomic::fence(Release);
        unsafe { std::ptr::write_volatile(std::ptr::addr_of_mut!((*bell.cast_mut()).ack), r) };
        let il = match (failed, jobs.is_empty()) {
            (Some(m), _) => {
                let mut f = self.fail.lock().unwrap();
                if f.is_none() { *f = Some(format!("ring {r}: {m}")); }
                return;
            }
            // the card rings only for a layer with a miss: no job under a ring is a ring misread
            (None, true) => {
                let mut f = self.fail.lock().unwrap();
                if f.is_none() { *f = Some(format!("ring {r}: layer {il} lists no job")); }
                return;
            }
            (None, false) => il,
        };
        self.touched.lock().unwrap().push((il, ids));
        if envv("QWEN4_NO_PROMOTE").is_none() {
            let mut missed: Vec<usize> = Vec::new();
            for &(e, _) in &jobs {
                if !missed.contains(&e) {
                    missed.push(e);
                }
            }
            let mut pend = self.pending.lock().unwrap();
            for &e in missed.iter().filter(|&&e| admit_in(&self.miss_cnt, il, e)) {
                pend.push((il, e));
            }
        }
    }
}

/// The bell thread (`q4bell`): each new ring is a layer's CPU experts, answered with `ack`. The Inkling loop (`src/main.rs`:
/// 16482) with its idle ladder: spin, then yield after 250,000 turns, then sleep 500 us. Issue #83 there: one core at full speed
/// for the life of the process was heat this PC does not need, and a decode rings every layer, so the sleep is never inside one.
fn bell_thread(bell_addr: usize, sh: std::sync::Arc<BellShared>, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> std::thread::JoinHandle<()> {
    use std::sync::atomic::Ordering;
    std::thread::Builder::new().name("q4bell".into()).spawn(move || {
        let bell = bell_addr as *const Q4Bell;
        let mut last = 0u32;
        let mut idle_spins = 0u32;
        while !stop.load(Ordering::Acquire) {
            let r = unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*bell).ring)) };
            if r == last {
                idle_spins += 1;
                if idle_spins < 250_000 {
                    std::hint::spin_loop();
                } else if idle_spins < 4_000_000 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(500));
                }
                continue;
            }
            idle_spins = 0;
            last = r;
            std::sync::atomic::fence(Ordering::Acquire);
            sh.answer(bell, r);
        }
    }).expect("spawn the bell thread")
}

impl HostTier {
    /// (host address of the slot, whether it must be filled from the file)
    fn slot(&mut self, layer: usize, e: usize) -> (usize, bool) {
        self.clock += 1;
        let key = (layer as u16, e as u16);
        if let Some(&s) = self.map.get(&key) {
            self.stamp[s] = self.clock;
            self.hits += 1;
            return (self.base + s * self.slot_bytes, false);
        }
        self.misses += 1;
        let s = (0..self.n_slots).min_by_key(|&i| self.stamp[i]).unwrap();
        if let Some(old) = self.owner[s].take() {
            self.map.remove(&old);
        }
        self.owner[s] = Some(key);
        self.map.insert(key, s);
        self.stamp[s] = self.clock;
        (self.base + s * self.slot_bytes, true)
    }
}

const GPU_X_FLOATS: usize = 1 << 19;
const GPU_Y_FLOATS: usize = 1 << 20;

impl Gpu {
    pub fn new() -> Result<Self, String> {
        let mut pre_fr = 0usize;
        let mut pre_tot = 0usize;
        let cu = CuContextState::new(0)?;
        unsafe { (cu.api.cu_mem_get_info)(&mut pre_fr, &mut pre_tot) };
        let pre_alloc_vram_used = pre_tot.saturating_sub(pre_fr);
        let k = CudaKernels::compile(&cu)?;
        let xf = GpuAlloc::new(&cu, GPU_X_FLOATS * 4)?;
        let xq = GpuAlloc::new(&cu, GPU_X_FLOATS / 32 * 36)?;
        let y = GpuAlloc::new(&cu, GPU_Y_FLOATS * 4)?;
        let (hx, _) = cu.alloc_pinned(GPU_X_FLOATS * 4)?;
        let (hy, _) = cu.alloc_pinned(GPU_Y_FLOATS * 4)?;
        let (hs, _) = cu.alloc_pinned(STAGE_BYTES)?;
        Ok(Self { cu, k, xf, xq, y, keep: Vec::new(), bytes: 0, pre_alloc_vram_used, prefault_bytes: 0, locked_bytes: 0,
                  ram_limit_bytes: 0, ram_keep_free_bytes: 0, fixed_ram_bytes: std::sync::atomic::AtomicUsize::new(0),
                  all_expert_spans: Vec::new(), expert_mem_spans: Vec::new(), locked_expert_indices: Mutex::new(Vec::new()), locked_spans: Mutex::new(Vec::new()), locked_bytes_live: std::sync::atomic::AtomicUsize::new(0),
                  experts: None, mtp_experts: None, host_tier: None,
                  hx: SPtr(hx as *mut f32), hy: SPtr(hy as *mut f32), hstage: hs as usize, files: Vec::new(), map_base: 0, cpu: None })
    }
    /// Device copy in F16, used with exact f32 activations (for matrices whose outputs cancel strongly).
    fn upload_f16(&mut self, m: &mut Mat) -> Result<(), String> {
        let mut row = vec![0.0f32; m.n_in];
        let mut h = Vec::with_capacity(m.n_in * m.n_out * 2);
        for r in 0..m.n_out {
            m.row(r, &mut row);
            for v in &row {
                h.extend_from_slice(&quant::f32_to_f16_rne(*v).to_le_bytes());
            }
        }
        let a = GpuAlloc::from_bytes(&self.cu, &h)?;
        m.dev = a.ptr;
        m.dev_ty = GgmlType::F16;
        self.bytes += h.len();
        self.keep.push(a);
        Ok(())
    }
    /// Q8_0 matrix in the Q8R layout: int8 rows [N][K], then f16 scales [N][K/32]. dev_ty Q8R marks it.
    /// as upload_q8r, rows of an HC up-projection [hc*ne] reordered stream-minor (row h*ne + i -> i*hc + h), so a
    /// GEMM tile holds every stream of its elements (fused gated mean in the epilogue)
    fn upload_q8r_hcperm(&mut self, m: &mut Mat, hc: usize) -> Result<(), String> {
        if m.ty != GgmlType::Q8_0 || m.n_in % 32 != 0 || m.n_out % hc != 0 { return self.upload_q8r(m); }
        let (n, k, nb, ne) = (m.n_out, m.n_in, m.n_in / 32, m.n_out / hc);
        let mut b = vec![0u8; n * k + n * nb * 2];
        let (qs, ds) = b.split_at_mut(n * k);
        for r in 0..n {
            let rr = (r % ne) * hc + r / ne;
            for j in 0..nb {
                let blk = &m.data[r * m.rb + j * 34..r * m.rb + j * 34 + 34];
                ds[(rr * nb + j) * 2..(rr * nb + j) * 2 + 2].copy_from_slice(&blk[0..2]);
                qs[rr * k + j * 32..rr * k + j * 32 + 32].copy_from_slice(&blk[2..34]);
            }
        }
        let a = GpuAlloc::from_bytes(&self.cu, &b)?;
        m.dev = a.ptr;
        m.dev_ty = Q8R;
        self.bytes += b.len();
        self.keep.push(a);
        Ok(())
    }
    fn upload_q8r(&mut self, m: &mut Mat) -> Result<(), String> {
        if m.ty != GgmlType::Q8_0 || m.n_in % 32 != 0 {
            return self.upload_f16(m);
        }
        let (n, k, nb) = (m.n_out, m.n_in, m.n_in / 32);
        let mut b = vec![0u8; n * k + n * nb * 2];
        let (qs, ds) = b.split_at_mut(n * k);
        for r in 0..n {
            for j in 0..nb {
                let blk = &m.data[r * m.rb + j * 34..r * m.rb + j * 34 + 34];
                ds[(r * nb + j) * 2..(r * nb + j) * 2 + 2].copy_from_slice(&blk[0..2]);
                qs[r * k + j * 32..r * k + j * 32 + 32].copy_from_slice(&blk[2..34]);
            }
        }
        let a = GpuAlloc::from_bytes(&self.cu, &b)?;
        m.dev = a.ptr;
        m.dev_ty = Q8R;
        self.bytes += b.len();
        self.keep.push(a);
        Ok(())
    }
    /// upload_cat into the Q8R layout (all Q8_0, same width).
    fn upload_cat_q8r<'a>(&mut self, ms: &[&Mat<'a>]) -> Result<Mat<'a>, String> {
        let (k, rb) = (ms[0].n_in, ms[0].rb);
        if ms.iter().any(|m| m.ty != GgmlType::Q8_0 || m.n_in != k) || k % 32 != 0 {
            return self.upload_cat(ms);
        }
        let n: usize = ms.iter().map(|m| m.n_out).sum();
        let nb = k / 32;
        let mut b = vec![0u8; n * k + n * nb * 2];
        let (qs, ds) = b.split_at_mut(n * k);
        let mut r0 = 0;
        for m in ms {
            for r in 0..m.n_out {
                let rr = r0 + r;
                for j in 0..nb {
                    let blk = &m.data[r * rb + j * 34..r * rb + j * 34 + 34];
                    ds[(rr * nb + j) * 2..(rr * nb + j) * 2 + 2].copy_from_slice(&blk[0..2]);
                    qs[rr * k + j * 32..rr * k + j * 32 + 32].copy_from_slice(&blk[2..34]);
                }
            }
            r0 += m.n_out;
        }
        let a = GpuAlloc::from_bytes(&self.cu, &b)?;
        let out = Mat { dev: a.ptr, dev_ty: Q8R, ty: GgmlType::Q8_0, data: &[], n_in: k, n_out: n, rb };
        self.bytes += b.len();
        self.keep.push(a);
        Ok(out)
    }
    /// Several matrices with the same input and type as one device matrix (rows stacked).
    fn upload_cat<'a>(&mut self, ms: &[&Mat<'a>]) -> Result<Mat<'a>, String> {
        let (ty, n_in, rb) = (ms[0].ty, ms[0].n_in, ms[0].rb);
        if ms.iter().any(|m| m.ty != ty || m.n_in != n_in) {
            return Err("upload_cat: mixed types or widths".into());
        }
        let mut b = Vec::with_capacity(ms.iter().map(|m| m.data.len()).sum());
        for m in ms {
            b.extend_from_slice(m.data);
        }
        let a = GpuAlloc::from_bytes(&self.cu, &b)?;
        let out = Mat { dev: a.ptr, dev_ty: ty, ty, data: &[], n_in, n_out: ms.iter().map(|m| m.n_out).sum(), rb };
        self.bytes += b.len();
        self.keep.push(a);
        Ok(out)
    }
    fn upload(&mut self, m: &mut Mat) -> Result<(), String> {
        if m.dev == 0 {
            let a = GpuAlloc::from_bytes(&self.cu, m.data)?;
            m.dev = a.ptr;
            self.bytes += m.data.len();
            self.keep.push(a);
        }
        Ok(())
    }
}

/// Run jobs with a device copy on the GPU and the rest on the CPU pool, overlapped.
fn mv(gpu: Option<&Gpu>, jobs: &[Job]) {
    let g = match gpu {
        Some(g) if jobs.iter().any(|j| j.w.dev != 0) => g,
        _ => return cpu_matvec_multi(jobs),
    };
    let (gj, cj): (Vec<&Job>, Vec<&Job>) = jobs.iter().partition(|j| j.w.dev != 0);
    // distinct inputs, staged once
    let mut stage_len = 0usize;
    let hx = g.hx.get();
    let mut x_off: Vec<usize> = Vec::with_capacity(gj.len());
    let mut seen: Vec<(*const f32, usize, usize, usize)> = Vec::new(); // ptr, len, offset, n_in
    for j in &gj {
        let key = (j.x.as_ptr(), j.x.len());
        let off = match seen.iter().find(|s| s.0 == key.0 && s.1 == key.1) {
            Some(s) => s.2,
            None => {
                let off = stage_len;
                assert!(j.w.n_in % 32 == 0);
                assert!(off + j.x.len() <= GPU_X_FLOATS, "gpu x staging overflow");
                unsafe { std::ptr::copy_nonoverlapping(j.x.as_ptr(), hx.add(off), j.x.len()) };
                stage_len += j.x.len();
                seen.push((key.0, key.1, off, j.w.n_in));
                off
            }
        };
        x_off.push(off);
    }
    let sb = unsafe { std::slice::from_raw_parts(hx as *const u8, stage_len * 4) };
    g.cu.htod_async(g.xf.ptr, sb, g.cu.st_main).unwrap();
    let st = g.cu.st_main;
    for s in &seen {
        let (mut px, mut pq) = (g.xf.ptr + (s.2 * 4) as u64, g.xq.ptr + (s.2 / 32 * 36) as u64);
        let (mut ni, mut nr) = (s.3 as i32, (s.1 / s.3) as i32);
        g.k.launch(&g.cu, g.k.quantize_q8_1, (nr as u32, 1, 1), (256, 1, 1), 0, st, &mut [cp(&mut px), cp(&mut pq), cp(&mut ni), cp(&mut nr)]).unwrap();
    }
    let mut y_off = Vec::with_capacity(gj.len());
    let mut yo = 0usize;
    for (j, &xo) in gj.iter().zip(&x_off) {
        let float_in = matches!(j.w.dev_ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16);
        let mut xp = if float_in { g.xf.ptr + (xo * 4) as u64 } else { g.xq.ptr + (xo / 32 * 36) as u64 };
        let (mut ty, mut wp, mut yp) = (j.w.dev_ty as i32, j.w.dev, g.y.ptr + (yo * 4) as u64);
        assert!(j.nc >= 1 && j.nc <= 8);
        let (mut ni, mut no, mut nc) = (j.w.n_in as i32, j.w.n_out as i32, j.nc as i32);
        g.k.launch(&g.cu, g.k.mmvq, (((j.w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, st,
            &mut [cp(&mut ty), cp(&mut wp), cp(&mut xp), cp(&mut yp), cp(&mut ni), cp(&mut no), cp(&mut nc)]).unwrap();
        y_off.push(yo);
        yo += j.w.n_out * j.nc;
    }
    assert!(yo <= GPU_Y_FLOATS, "gpu y overflow");
    let hy = g.hy.get();
    let ydst = unsafe { std::slice::from_raw_parts_mut(hy as *mut u8, yo * 4) };
    g.cu.dtoh_async(ydst, g.y.ptr, st).unwrap();
    // CPU share runs while the GPU works
    if !cj.is_empty() {
        let owned: Vec<Job> = cj.iter().map(|j| Job { w: j.w, x: j.x, y: j.y, nc: j.nc }).collect();
        cpu_matvec_multi(&owned);
    }
    g.cu.sync().unwrap();
    for (j, &o) in gj.iter().zip(&y_off) {
        unsafe { std::ptr::copy_nonoverlapping(hy.add(o), j.y.get(), j.w.n_out * j.nc) };
    }
}

// ---------------------------------------------------------------- small ops

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}
fn rms_inv(x: &[f32], eps: f32) -> f32 {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    1.0 / ((ms as f32) + eps).sqrt()
}
fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let inv = rms_inv(x, eps);
    for (v, g) in x.iter_mut().zip(w) {
        *v *= inv * g;
    }
}

// ---------------------------------------------------------------- model

struct Hp {
    n_layer: usize, // trunk layers (40); layer n_layer is MTP
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    eps: f32,
    n_expert: usize,
    n_used: usize,
    n_ff_exp: usize,
    ssm_conv: usize,
    ssm_state: usize,
    ssm_groups: usize,
    ssm_vheads: usize,
    recr: Vec<bool>,
    ple_layer: Option<usize>,
    ple_ngram: usize,
    ple_conv: usize,
    ple_dim: usize,
    idx_heads: usize,
    idx_dim: usize,
    idx_topk: usize,
    kpool: usize,
}

struct HcW<'a> {
    norm: Vec<f32>,
    down: Mat<'a>, // [hc*n_embd -> low_rank (+hc inject rows when merged)]
    up: Mat<'a>,   // [low_rank -> hc*n_embd]
}

enum Mixer<'a> {
    Gdn { qkvz: Mat<'a>, ba: Mat<'a>, conv: Vec<f32>, dt: Vec<f32>, a: Vec<f32>, norm: Vec<f32>, out: Mat<'a> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, qn: Vec<f32>, kn: Vec<f32>,
           iq: Mat<'a>, ik: Mat<'a>, iqn: Vec<f32>, ikn: Vec<f32> },
}

struct Layer<'a> {
    cat_mix: Mat<'a>, // GPU: qkvz|ba (GDN) or q|k|v (attention) in one matrix
    cat_idx: Mat<'a>, // GPU: indexer q|k
    cat_sh: Mat<'a>,  // GPU: shared expert gate|up
    hc_attn: HcW<'a>,
    hc_ffn: HcW<'a>,
    mixer: Mixer<'a>,
    gate_inp: Mat<'a>,
    gate_exps: Mat<'a>,
    up_exps: Mat<'a>,
    down_exps: Mat<'a>,
    gate_inp_sh: Vec<f32>,
    gate_sh: Mat<'a>,
    up_sh: Mat<'a>,
    down_sh: Mat<'a>,
}

type PleReply = mpsc::Sender<Result<Vec<f32>, String>>;

struct PleWorker {
    requests: Option<mpsc::Sender<(Vec<u32>, PleReply)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PleWorker {
    fn new(reader: std::sync::Arc<Mutex<crate::qwen4_ple::PleReader>>, width: usize) -> Result<Self, String> {
        let (requests, rx) = mpsc::channel::<(Vec<u32>, PleReply)>();
        let thread = std::thread::Builder::new().name("q4-ple-decode".into()).spawn(move || {
            while let Ok((rows, reply)) = rx.recv() {
                let t0 = Instant::now();
                let mut values = vec![0.0; rows.len() * width];
                let result = reader.lock().unwrap().gather(&rows, &mut values)
                    .map(|_| values).map_err(|err| format!("PLE gather: {err}"));
                PLE_US.fetch_add(t0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                PLE_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let _ = reply.send(result);
            }
        }).map_err(|err| format!("Starting the PLE decode worker: {err}"))?;
        Ok(Self { requests: Some(requests), thread: Some(thread) })
    }

    fn submit(&self, rows: Vec<u32>) -> Result<mpsc::Receiver<Result<Vec<f32>, String>>, String> {
        let (reply, rx) = mpsc::channel();
        self.requests.as_ref().unwrap().send((rows, reply))
            .map_err(|_| "PLE decode worker stopped".to_string())?;
        Ok(rx)
    }
}

impl Drop for PleWorker {
    fn drop(&mut self) {
        drop(self.requests.take());
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

struct PleW<'a> {
    hash: crate::qwen4_ple::PleHash,
    reader: std::sync::Arc<Mutex<crate::qwen4_ple::PleReader>>,
    decode_worker: Option<PleWorker>,
    /// extra readers (own handles and row caches; rows go to reader row % n) that split prefill gathers: the reader issues 256-page waves, so
    /// one thread leaves the SSD mostly idle on a cold prompt
    extra: Vec<Mutex<crate::qwen4_ple::PleReader>>,
    key: Mat<'a>,
    value: Mat<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [hc_dim][kernel]
}

struct Mtp<'a> {
    layer: Layer<'a>,
    eh: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head: HcW<'a>,
}

struct PromptEndSnap {
    tokens: Vec<i32>,
    pos: usize,
    mtp_pos: usize,
    hm_last: Vec<u8>,
    fixed_bufs: Vec<Vec<u8>>,
}

struct LiveSession {
    tokens: Vec<i32>,
    pos: usize,
    mtp_pos: usize,
    hm_last: Vec<u8>,
    prompt_snap: Option<PromptEndSnap>,
    flushed_to_disk: bool,
}

pub struct Model<'a> {
    mtp: Option<Mtp<'a>>,
    hp: Hp,
    layers: Vec<Layer<'a>>,
    tok_embd: Mat<'a>,
    output: Mat<'a>,
    head: HcW<'a>,
    ple: Option<PleW<'a>>,
    gpu: Option<Gpu>,
    res_gpu: Option<Resident>,
    pub dense_attn: bool,
    pub kv_fmt: (i32, i32), // K, V cache formats: 0 f16, 1 fp8, 2 q8_0, 3 q4_0, 4 nvfp4c (E2M1 microscaled, 5.0 bits/val)
    force_cpu: std::sync::atomic::AtomicBool,
    /// routed-expert use of the last prompt tokens of the latest prefill (layer-major), for warm starts after a cache restore
    last_hot: Mutex<Option<Vec<u32>>>,
    trace: Mutex<Option<Vec<(String, Vec<f32>)>>>,
    vram_plan: Option<VramBudgetPlan>,
    live_session: Mutex<Option<LiveSession>>,
}

fn meta_i(g: &GgufFile, k: &str) -> Result<usize, String> {
    g.meta.get(&format!("qwen4exp.{}", k)).and_then(|v| v.as_i64()).map(|v| v as usize).ok_or_else(|| format!("missing qwen4exp.{}", k))
}
fn meta_f(g: &GgufFile, k: &str) -> Result<f32, String> {
    g.meta.get(&format!("qwen4exp.{}", k)).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| format!("missing qwen4exp.{}", k))
}
fn meta_arr(g: &GgufFile, k: &str) -> Result<Vec<i64>, String> {
    let a = g.meta.get(&format!("qwen4exp.{}", k)).and_then(|v| v.as_arr()).ok_or_else(|| format!("missing qwen4exp.{}", k))?;
    a.iter().map(|v| v.as_i64().ok_or_else(|| format!("bad qwen4exp.{}", k))).collect()
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufFile, path: &Path) -> Result<Self, String> {
        let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "qwen4exp" {
            return Err(format!("not a qwen4exp GGUF (architecture '{}')", arch));
        }
        let n_all = meta_i(g, "block_count")?;
        let n_mtp = meta_i(g, "nextn_predict_layers").unwrap_or(0);
        let recr_raw = meta_arr(g, "attention.recurrent_layers")?;
        let ple_layers = meta_arr(g, "ple.layers").unwrap_or_default();
        let hp = Hp {
            n_layer: n_all - n_mtp,
            n_embd: meta_i(g, "embedding_length")?,
            n_head: meta_i(g, "attention.head_count")?,
            n_head_kv: meta_i(g, "attention.head_count_kv")?,
            head_dim: meta_i(g, "attention.key_length")?,
            n_rot: meta_i(g, "rope.dimension_count")?,
            rope_base: meta_f(g, "rope.freq_base")?,
            eps: meta_f(g, "attention.layer_norm_rms_epsilon")?,
            n_expert: meta_i(g, "expert_count")?,
            n_used: meta_i(g, "expert_used_count")?,
            n_ff_exp: meta_i(g, "expert_feed_forward_length")?,
            ssm_conv: meta_i(g, "ssm.conv_kernel")?,
            ssm_state: meta_i(g, "ssm.state_size")?,
            ssm_groups: meta_i(g, "ssm.group_count")?,
            ssm_vheads: meta_i(g, "ssm.time_step_rank")?,
            recr: recr_raw.iter().map(|&v| v != 0).collect(),
            ple_layer: ple_layers.first().map(|&v| v as usize),
            ple_ngram: meta_i(g, "ple.ngram_size").unwrap_or(0),
            ple_conv: meta_i(g, "ple.conv_kernel").unwrap_or(0),
            ple_dim: meta_i(g, "embedding_length_per_layer_input").unwrap_or(0),
            idx_heads: meta_i(g, "attention.indexer.head_count")?,
            idx_dim: meta_i(g, "attention.indexer.key_length")?,
            idx_topk: meta_i(g, "attention.indexer.top_k")?,
            kpool: meta_arr(g, "attention.compress_ratios")?.into_iter().find(|&r| r > 0).unwrap_or(0) as usize,
        };
        if meta_i(g, "hyper_connection.count")? != HC {
            return Err("expected 4 hyper-connection streams".into());
        }
        let f = |n: &str| g.tensor_f32(n);
        let m = |n: &str| Mat::get(g, n);
        let hcw = |pfx: &str, down: &str| -> Result<HcW<'a>, String> {
            Ok(HcW { norm: f(&format!("{}_norm.weight", pfx))?, down: m(&format!("{}_{}.weight", pfx, down))?, up: m(&format!("{}_up.weight", pfx))? })
        };
        let mk_layer = |il: usize| -> Result<Layer<'a>, String> {
            let p = |s: &str| format!("blk.{}.{}", il, s);
            let mixer = if il < hp.recr.len() && hp.recr[il] {
                Mixer::Gdn {
                    qkvz: m(&p("attn_qkv_gate.weight"))?,
                    ba: m(&p("ssm_beta_alpha.weight"))?,
                    conv: f(&p("ssm_conv1d.weight"))?,
                    dt: f(&p("ssm_dt.bias"))?,
                    a: f(&p("ssm_a"))?,
                    norm: f(&p("ssm_norm.weight"))?,
                    out: m(&p("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    q: m(&p("attn_q.weight"))?,
                    k: m(&p("attn_k.weight"))?,
                    v: m(&p("attn_v.weight"))?,
                    o: m(&p("attn_output.weight"))?,
                    qn: f(&p("attn_q_norm.weight"))?,
                    kn: f(&p("attn_k_norm.weight"))?,
                    iq: m(&p("indexer.q_proj.weight"))?,
                    ik: m(&p("indexer.k_proj.weight"))?,
                    iqn: f(&p("indexer.q_norm.weight"))?,
                    ikn: f(&p("indexer.k_norm.weight"))?,
                }
            };
            Ok(Layer {
                cat_mix: Mat::none(),
                cat_idx: Mat::none(),
                cat_sh: Mat::none(),
                hc_attn: hcw(&p("hc_attn"), "down_inject")?,
                hc_ffn: hcw(&p("hc_ffn"), "down_inject")?,
                mixer,
                gate_inp: m(&p("ffn_gate_inp.weight"))?,
                gate_exps: m(&p("ffn_gate_exps.weight"))?,
                up_exps: m(&p("ffn_up_exps.weight"))?,
                down_exps: m(&p("ffn_down_exps.weight"))?,
                gate_inp_sh: f(&p("ffn_gate_inp_shexp.weight"))?,
                gate_sh: m(&p("ffn_gate_shexp.weight"))?,
                up_sh: m(&p("ffn_up_shexp.weight"))?,
                down_sh: m(&p("ffn_down_shexp.weight"))?,
            })
        };
        let mut layers = Vec::new();
        for il in 0..hp.n_layer {
            layers.push(mk_layer(il)?);
        }
        let mtp = if n_all > hp.n_layer && g.by_name.contains_key(&format!("blk.{}.nextn.eh_proj.weight", hp.n_layer)) {
            let il = hp.n_layer;
            let p = |s: &str| format!("blk.{}.{}", il, s);
            Some(Mtp {
                layer: mk_layer(il)?,
                eh: m(&p("nextn.eh_proj.weight"))?,
                enorm: f(&p("nextn.enorm.weight"))?,
                hnorm: f(&p("nextn.hnorm.weight"))?,
                head: HcW { norm: f(&p("nextn.hc_head_norm.weight"))?, down: m(&p("nextn.hc_head_down.weight"))?, up: m(&p("nextn.hc_head_up.weight"))? },
            })
        } else {
            None
        };
        let head = HcW { norm: f("output_hc_norm.weight")?, down: m("output_hc_down.weight")?, up: m("output_hc_up.weight")? };
        let ple = match hp.ple_layer {
            None => None,
            Some(il) => {
                let u = |k: &str| -> Result<Vec<u64>, String> { Ok(meta_arr(g, k)?.into_iter().map(|v| v as u64).collect()) };
                let (ti, _) = g.tensor_bytes("per_layer_token_embd.weight").ok_or("missing per_layer_token_embd.weight")?;
                let rows = ti.dims[1] as u64;
                let n_heads = (hp.ple_ngram - 1) * meta_i(g, "ple.heads_per_ngram")?;
                let mut vs = u("ple.head_vocab_sizes")?;
                let mut off = u("ple.head_offsets")?;
                vs.truncate(n_heads);
                off.truncate(n_heads);
                let hash = crate::qwen4_ple::PleHash::new(
                    meta_i(g, "ple.eos_token_id")? as i32,
                    meta_i(g, "ple.heads_per_ngram")?,
                    &u("ple.layer_multipliers")?[..hp.ple_ngram],
                    &vs,
                    &off,
                    rows,
                )
                .map_err(|e| format!("PLE hash: {}", e))?;
                let fmt = crate::qwen4_ple::PleFormat::from_ggml_type(ti.ty as u32).map_err(|e| e.to_string())?;
                let (t_off, t_len) = ((g.data_start + ti.offset) as u64, rows * fmt.row_bytes(ti.dims[0]).map_err(|e| e.to_string())? as u64);
                let side = if envv("QWEN4_PLE_SIDECAR").map(|v| v == "0").unwrap_or(false) { None } else {
                    crate::qwen4_ple::ensure_sidecar(path, t_off, t_len).map_err(|e| format!("PLE sidecar: {}", e))?
                };
                let reader = match side.as_ref() {
                    Some(sp) => crate::qwen4_ple::PleReader::open(sp, 0, rows, ti.dims[0], fmt),
                    None => crate::qwen4_ple::PleReader::open(path, t_off, rows, ti.dims[0], fmt),
                }.map_err(|e| format!("PLE reader: {}", e))?;
                if let Some(sp) = side.as_ref() {
                    eprintln!("[qwen4] PLE rows read from {} (unmapped file: parallel direct reads)", sp.display());
                }
                let mut extra = Vec::new();
                if let Some(sp) = side.as_ref() {
                    let nx: usize = envv("QWEN4_PLE_READERS").and_then(|v| v.parse().ok()).unwrap_or(4);
                    for _ in 1..nx.max(1) {
                        let o = crate::qwen4_ple::PleIoOptions::default();
                        extra.push(Mutex::new(crate::qwen4_ple::PleReader::open_with_options(sp, 0, rows, ti.dims[0], fmt, o).map_err(|e| format!("PLE reader: {}", e))?));
                    }
                }
                let p = |s: &str| format!("blk.{}.{}", il, s);
                let reader = std::sync::Arc::new(Mutex::new(reader));
                let decode_worker = if envv("QWEN4_PLE_PERSISTENT").as_deref() != Some("0") {
                    Some(PleWorker::new(reader.clone(), hp.ple_dim)?)
                } else { None };
                Some(PleW {
                    hash,
                    reader,
                    decode_worker,
                    extra,
                    key: m(&p("ple_key.weight"))?,
                    value: m(&p("ple_value.weight"))?,
                    norm_key: f(&p("ple_norm_key.weight"))?,
                    norm_query: f(&p("ple_norm_query.weight"))?,
                    norm_conv: f(&p("ple_norm_conv.weight"))?,
                    conv: f(&p("ple_conv1d.weight"))?,
                })
            }
        };
        Ok(Self { mtp, hp, layers, tok_embd: m("token_embd.weight")?, output: m("output.weight")?, head, ple, gpu: None, res_gpu: None, dense_attn: false, kv_fmt: (0, 0), force_cpu: std::sync::atomic::AtomicBool::new(false), last_hot: Mutex::new(None), trace: Mutex::new(None), vram_plan: None, live_session: Mutex::new(None) })
    }
}

// ---------------------------------------------------------------- state

struct GdnState {
    conv: Vec<f32>, // (kernel-1) past inputs, oldest first, each [channels]
    s: Vec<f32>,    // [v_heads][v_lane][k] = S[k][v_lane]
}

/// Snapshot rows a verify window may keep: `--mtp-drafts` takes 1 to 7 and a step keeps one state a draft (issue #120).
const SNAP_ROWS_MAX: usize = 7;

/// Drafts a speculative step: `--mtp-drafts N` (1 to 7), `QWEN4_MTP_DRAFTS` overriding it so one binary can be swept.
/// One process-wide setting: it sizes the snapshot buffers at load and both generation loops read it (issue #120).
static MTP_DRAFTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

fn mtp_drafts_set(n: usize) {
    MTP_DRAFTS.store(n.clamp(1, SNAP_ROWS_MAX), std::sync::atomic::Ordering::Relaxed);
}

/// The draft count of a step, 1 when nothing set it (the one-draft path this engine had).
fn mtp_drafts_n() -> usize {
    MTP_DRAFTS.load(std::sync::atomic::Ordering::Relaxed).clamp(1, SNAP_ROWS_MAX)
}

/// How a rejected draft of a verify window is undone, a setting of the process: a snapshot a row, copied back (issue
/// #120), or the commit, the kept rows run again from the state before the window (the reference's `commit`,
/// `q36_engine.cu:3099`; llama.cpp's "GDN: use replay instead of rollback", PR 31669). `QWEN4_COMMIT=1` is the commit,
/// off until the card proves the parity; `QWEN4_COMMIT_CHECK=1` the commit with its check on the card.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Roll {
    Snap,           // one snapshot a row
    Commit,         // QWEN4_COMMIT: the state before the window only; the kept rows run again
    CommitChecked,  // QWEN4_COMMIT_CHECK: the commit, and the window keeps the snapshots too, to compare each commit with
}
impl Roll {
    /// The kept rows run again (with the check or without).
    fn commit(self) -> bool { self != Roll::Snap }
}
const ENV_COMMIT: &str = "QWEN4_COMMIT";
const ENV_CHECK: &str = "QWEN4_COMMIT_CHECK";
fn roll_of(commit: Option<&str>, check: Option<&str>) -> Roll {
    if check == Some("1") { Roll::CommitChecked } else if commit == Some("1") { Roll::Commit } else { Roll::Snap }
}
/// The same from what `get` gives for a switch's name: the environment in `roll_mode`, a table in the tests.
fn roll_env(get: &dyn Fn(&str) -> Option<&'static str>) -> Roll { roll_of(get(ENV_COMMIT), get(ENV_CHECK)) }
fn roll_mode() -> Roll { roll_env(&envv) }
fn commit_on() -> bool { roll_mode().commit() }
fn commit_check_on() -> bool { roll_mode() == Roll::CommitChecked }

/// Rows a verify window has at most: the certain token and `SNAP_ROWS_MAX` drafts.
const WINDOW_ROWS_MAX: usize = SNAP_ROWS_MAX + 1;

/// What the recurrent kernels keep of the state on a pass (the `snap` pointer and `nsnap` of their launches): 0 nothing;
/// 1..=SNAP_ROWS_MAX, one snapshot a row of a verify window, slot c after row c (issue #120, and the check, which moves
/// them one slot up: `Resident::snap_off`); `SNAP_PRE_PASS` with the commit: slot 0 alone, the state before the first
/// row, written as the kernel starts.
const SNAP_PRE_PASS: i32 = -1;
fn snap_mode(snap: bool, roll: Roll, rows: usize) -> i32 {
    if !snap { 0 } else if roll == Roll::Commit { SNAP_PRE_PASS } else { rows.clamp(1, SNAP_ROWS_MAX) as i32 }
}

/// Snapshot rows a verify window is given at load: one a draft; with the commit the one before the window; with the
/// check that one and a row a draft.
fn snap_rows_alloc(drafts: usize, roll: Roll) -> usize {
    match roll {
        Roll::Snap => drafts.clamp(1, SNAP_ROWS_MAX),
        Roll::Commit => 1,
        Roll::CommitChecked => drafts.clamp(1, SNAP_ROWS_MAX) + 1,
    }
}

/// The snapshot slot that holds the state after row `keep - 1` of a window (what a commit of `keep` rows must leave):
/// with the check, slot `keep`, above the state before the window in slot 0. `None` without the check.
fn check_slot(roll: Roll, keep: usize) -> Option<usize> {
    (roll == Roll::CommitChecked).then_some(keep)
}

/// The rows a window of `rows` rows runs again when `keep` of them stay (the commit): none when all stay, since the live
/// state is already the state after the last row; else rows 0..keep, from the state before the window. `(first, count)`.
fn commit_replay(rows: usize, keep: usize) -> Option<(usize, usize)> {
    debug_assert!((1..=rows).contains(&keep), "{keep} rows kept of a window of {rows}");
    (keep < rows).then_some((0, keep))
}

/// Device bytes a commit window keeps for one row, all of it the pass computed anyway: the projection row
/// [qkvz | beta alpha] (`nq` floats) of each of `n_gdn` recurrent layers, which is new VRAM, and the PLE's gated-value
/// inputs (`value`, `pg`, `pmv` of the row), which stay in the pass's own buffers.
fn commit_row_bytes(n_gdn: usize, nq: usize, n_embd: usize) -> (usize, usize) {
    (n_gdn * nq * 4, (n_embd + HC + 1) * 4)
}
/// The new VRAM of the rows above, for every row a window can have: [layer][row][nq].
fn keep_bytes(n_gdn: usize, nq: usize) -> usize { n_gdn * WINDOW_ROWS_MAX * nq * 4 }

/// The VRAM a draft setting takes beyond the one-draft path, in bytes: the snapshot rows beyond the first; with the
/// commit, the rows the window keeps for the replay instead of them. `snap_row` is `snap_row_bytes`.
fn mtp_extra_bytes(drafts: usize, roll: Roll, snap_row: (usize, usize), keep: usize) -> usize {
    (snap_rows_alloc(drafts, roll) - 1) * (snap_row.0 + snap_row.1) + if roll.commit() { keep } else { 0 }
}

/// The check's counters (`QWEN4_COMMIT_CHECK`): commits compared with the snapshot of the row they kept, and how many
/// of them differ from it, bit for bit.
static CHECK_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static CHECK_DIFF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static CHECK_PRINTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn commit_check_line_of(n: usize, d: usize) -> String {
    format!("[qwen4] QWEN4_COMMIT_CHECK: {} commits compared with the snapshot of the row each kept, {} of them differ{}", n, d,
        if n > 0 && d == 0 { " (bit for bit the same)" } else { "" })
}
fn commit_check_line() -> String {
    commit_check_line_of(CHECK_N.load(std::sync::atomic::Ordering::Relaxed), CHECK_DIFF.load(std::sync::atomic::Ordering::Relaxed))
}

/// The early stop of a chained draft (`QWEN4_MTP_PMIN`, issue #120): a draft whose top-1 probability is under it ends
/// the chain before it. 0 is off, the default; llama.cpp's `--spec-draft-p-min` is the same rule.
fn mtp_pmin() -> f32 {
    envv("QWEN4_MTP_PMIN").and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && *v > 0.0).map(|v| v.min(1.0)).unwrap_or(0.0)
}

/// `h_row0` of `mtp_forward` that takes the seed row of a chained draft from the block's own output buffer (one device
/// row next to `r.hm`) instead of a trunk residual row (issue #120).
const MTP_SEED_ROW: usize = usize::MAX;

pub struct State {
    res: Vec<f32>, // [HC][n_embd]
    gdn: Vec<Option<GdnState>>,
    kv: Vec<(Vec<f32>, Vec<f32>)>, // per layer: K, V as [pos][kv_head][head_dim]
    ple_hist: Vec<f32>,            // (kernel-1)*ngram past normalized PLE inputs, oldest first
    pub tokens: Vec<i32>,
    pub pos: usize,
    pub mtp_pos: usize,
    /// Drafts of the verify window, which has `snap_rows + 1` rows: the kernels keep one snapshot a row of it, so a
    /// step can go back to the state after any of them (issue #120), or with QWEN4_COMMIT the state before the window.
    /// 1 is the one-draft path.
    pub snap_rows: usize,
}

impl State {
    pub fn new(m: &Model) -> Self {
        let hp = &m.hp;
        let ch = hp.ssm_state * (2 * hp.ssm_groups + hp.ssm_vheads);
        Self {
            res: vec![0.0; HC * hp.n_embd],
            gdn: (0..hp.n_layer)
                .map(|il| {
                    hp.recr[il].then(|| GdnState {
                        conv: vec![0.0; (hp.ssm_conv - 1) * ch],
                        s: vec![0.0; hp.ssm_vheads * hp.ssm_state * hp.ssm_state],
                    })
                })
                .collect(),
            kv: (0..hp.n_layer).map(|_| (Vec::new(), Vec::new())).collect(),
            ple_hist: vec![0.0; hp.ple_conv.saturating_sub(1) * hp.ple_ngram * HC * hp.n_embd],
            tokens: Vec::new(),
            pos: 0,
            mtp_pos: 0,
            snap_rows: 1,
        }
    }
}

// ---- during-prefill chunk checkpoints (Q4KC1): resumable KV at 16K boundaries, env-gated off by default ----
//
// With `QWEN4_KV_DISK_DIR` set, a long prefill appends one chunk file (`chunk-<start>-<end>.kvchunk`) per
// 16K-token boundary crossed, so a client disconnect mid-prefill leaves a resumable checkpoint at the last
// boundary instead of restarting from token 0. Unset (the default) nothing is written or read and the
// prefill loops take a single `None` test a super-chunk. Chunk linkage is an FNV-1a 64-bit chain over the
// token ids (std has no SHA-256; the SHA-256 block chain of the whole-prompt store lives in `kvstore`):
// each chunk header stores the chain value before its range (`prev`) and after it (`chunk`), seeded with
// the FNV offset basis at token 0. The loader recomputes the chain over the request's ids and only
// restores a contiguous run of chunks from token 0 whose hashes match exactly.
//
// Buffer slicing follows `state_buffers`: `kc`/`vc` grow linearly with pos (`pos * row`), so a chunk
// stores only the new cells `[prev_pos*row, pos*row]` — the proportional rule in `chunk_slices` is exact
// for them. `pk` grows by pooled blocks (`(pos/kpool + 1) * idx_dim * 2`, capped at the allocation), so
// its slice is `[pk_bytes_at(prev), pk_bytes_at(pos])` computed with the exact block formula in
// `chunk_plan` (the proportional rule would misalign every pooled block after the first seam).
// Everything else is a fixed-size allocation whose *contents* are the current state — the GDN conv and
// recurrent buffers, the raw-key ring `rk` (`4096 * idx_dim * 4` bytes whatever the pos) and the PLE
// history buffer — so chunks store them whole and the loader takes them from the last chunk only;
// slicing a ring proportionally would keep stale heads. Fixed buffers are therefore rewritten each chunk
// (v1; an async writer that overlaps the copy with the next super-chunk is the follow-up).

/// Chunk-checkpoint due rule: write a snapshot when prefill crosses the next boundary in
/// (last, pos] — log-spaced early boundaries (1K, 2K, 4K, 8K) so a prompt diverging after a few
/// thousand shared tokens still resumes from a snapshot, then every 16K tokens. KV blocks are
/// indexed at 256 tokens (`kvstore::BLOCK_TOKENS`); snapshots are coarser because the fixed GDN
/// recurrent/conv buffers are rewritten whole in every chunk.
fn kvck_due(pos: usize, last: usize) -> bool {
    if pos <= last {
        return false;
    }
    if pos / 16384 > last / 16384 {
        return true;
    }
    let mut b = 1024usize;
    while b <= pos {
        if b > last {
            return true;
        }
        b *= 2;
    }
    false
}
const KVCK_FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const KVCK_FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const KVCK_MAGIC: &[u8; 8] = b"Q4KC1\0\0\0";
const KVCK_HDR_LEN: usize = 64;

/// Fold token ids (little-endian bytes) into a running FNV-1a 64-bit chain value.
fn kvck_fnv_update(mut h: u64, toks: &[i32]) -> u64 {
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(KVCK_FNV_PRIME);
        }
    }
    h
}

/// The chunk directory from `QWEN4_KV_DISK_DIR` (unset or empty = off, the default).
fn kv_disk_dir() -> Option<PathBuf> {
    envv("QWEN4_KV_DISK_DIR").filter(|s| !s.trim().is_empty()).map(PathBuf::from)
}

/// Bytes of one attention layer's pooled keys (`pk`) filled at `pos`, capped at the allocation: the
/// size `state_buffers(pos)` reports for `pk`, factored out so writer and loader agree on the seam.
fn kvck_pk_bytes_at(pos: usize, kpool: usize, idx_dim: usize, cap: usize) -> usize {
    (((pos / kpool.max(1)) + 1) * idx_dim * 2).min(cap)
}

/// Byte offset where a chunk's pooled-key (`pk`) slice starts: the filled size at `prev_pos`,
/// backed up one pooled block, except at 0 — `kvck_pk_bytes_at(0)` counts one pooled block (the
/// `state_buffers` size rule at pos 0), but a first chunk must store from byte 0 or the first
/// pooled block is lost on restore. The one-block overlap matters at every later seam: the block
/// straddling `prev_pos` is incomplete in the previous chunk (pooling only writes a block when it
/// completes) and complete by this chunk's end, so this chunk re-stores it completed; the loader
/// copies chunks in order, so the completed copy wins.
fn kvck_pk_seam(prev_pos: usize, kpool: usize, idx_dim: usize, cap: usize, endb: usize) -> usize {
    if prev_pos == 0 { return 0; }
    kvck_pk_bytes_at(prev_pos, kpool, idx_dim, cap).saturating_sub(idx_dim * 2).min(endb)
}

/// The byte-slicing decision for one chunk `[prev_pos, pos]`, pure (no GPU): buffers named `*.kc`,
/// `*.vc` or `*.pk` are position-scaled and contribute `[bytes*prev_pos/pos, bytes]`; every other
/// buffer (conv/recurrent state, the `rk` ring, the PLE history) is fixed-size and contributes its
/// whole bytes. Exact for `kc`/`vc` (linear through the origin); `pk` is refined to the exact block
/// seam by `Model::chunk_plan`.
fn chunk_slices(buffers: &[(&str, usize)], prev_pos: usize, pos: usize) -> Vec<(String, usize, usize)> {
    buffers.iter().map(|(name, bytes)| {
        let scaled = name.ends_with(".kc") || name.ends_with(".vc") || name.ends_with(".pk");
        if scaled && pos > 0 {
            let off = bytes * prev_pos / pos;
            (name.to_string(), off, bytes - off)
        } else {
            (name.to_string(), 0, *bytes)
        }
    }).collect()
}

/// nvfp4c (`--kv nvfp4c`, KV format 4): per-head-vector groups of 16 elements along head_dim, each group
/// stored as 8 bytes of packed E2M1 codes (2 a byte, low nibble = the even element in the group) plus one
/// FP16 scale: 10 bytes a group, 5.0 bits a value. A code is bit 3 sign and bits 2..0 magnitude index m
/// with value `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}[m]`, negated under the sign bit. This scalar reference
/// mirrors the GPU kernels in `Q4_CU` exactly (warp quantize in `kv_put_warp`, paired `prmt` dequant in
/// `q4_attn_tc`, scalar reads in `kv_get`); the CPU forward keeps its f32 state and never reads these bytes.
#[allow(dead_code)]
const NVFP4C_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
#[allow(dead_code)]
const NVFP4C_THRESH: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

/// The E2M1 code of `x` at group scale `scale` (the f32 `amax / 6`, before its FP16 rounding): the nearest
/// magnitude at the midpoints above, ties away from zero; 0 (positive zero) for `x == 0` or a zero scale.
#[allow(dead_code)]
fn nvfp4c_code(x: f32, scale: f32) -> u8 {
    if x == 0.0 || scale == 0.0 { return 0; }
    let t = x.abs() / scale;
    let m = NVFP4C_THRESH.iter().take_while(|&&th| t >= th).count();
    (m as u8) | if x < 0.0 { 8 } else { 0 }
}

/// Quantize one head vector (length a multiple of 16) into nvfp4c bytes.
#[allow(dead_code)]
fn nvfp4c_quantize_head(xs: &[f32]) -> Vec<u8> {
    debug_assert!(xs.len() % 16 == 0);
    let mut out = vec![0u8; xs.len() / 16 * 10];
    for (g, grp) in xs.chunks_exact(16).enumerate() {
        let amax = grp.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let scale = amax / 6.0;
        for k in 0..8 {
            out[g * 10 + k] = nvfp4c_code(grp[2 * k], scale) | (nvfp4c_code(grp[2 * k + 1], scale) << 4);
        }
        out[g * 10 + 8..g * 10 + 10].copy_from_slice(&quant::f32_to_f16_rne(scale).to_le_bytes());
    }
    out
}

/// Dequantize nvfp4c bytes (a multiple of 10) back to f32 values, by the stored FP16 scale.
#[allow(dead_code)]
fn nvfp4c_dequantize_head(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 10 * 16);
    for grp in bytes.chunks_exact(10) {
        let s = quant::f16_to_f32(u16::from_le_bytes([grp[8], grp[9]]));
        for k in 0..8 {
            for hi in [0u8, 4] {
                let code = (grp[k] >> hi) & 15;
                let v = NVFP4C_MAG[(code & 7) as usize] * s;
                out.push(if code & 8 != 0 { -v } else { v });
            }
        }
    }
    out
}

/// Header of one `.kvchunk` file (64 bytes): magic, token range, the FNV chain values around the
/// range, the buffer count and the model/KV-format compatibility fields `prompt_cache_load` checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KvChunkHeader {
    token_start: u32,
    token_end: u32,
    prev_fnv: u64,
    chunk_fnv: u64,
    n_buffers: u64,
    n_layer: u64,
    n_embd: u64,
    kv_fmt0: i32,
    kv_fmt1: i32,
}

fn kvck_header_encode(h: &KvChunkHeader) -> [u8; KVCK_HDR_LEN] {
    let mut b = [0u8; KVCK_HDR_LEN];
    b[..8].copy_from_slice(KVCK_MAGIC);
    b[8..12].copy_from_slice(&h.token_start.to_le_bytes());
    b[12..16].copy_from_slice(&h.token_end.to_le_bytes());
    let kvp = (h.kv_fmt0 as u32 as u64) | ((h.kv_fmt1 as u32 as u64) << 32);
    for (i, x) in [h.prev_fnv, h.chunk_fnv, h.n_buffers, h.n_layer, h.n_embd, kvp].iter().enumerate() {
        b[16 + 8 * i..24 + 8 * i].copy_from_slice(&x.to_le_bytes());
    }
    b
}

fn kvck_header_decode(b: &[u8]) -> Option<KvChunkHeader> {
    if b.len() < KVCK_HDR_LEN || &b[..8] != KVCK_MAGIC { return None; }
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let kvp = u64at(56);
    Some(KvChunkHeader {
        token_start: u32at(8),
        token_end: u32at(12),
        prev_fnv: u64at(16),
        chunk_fnv: u64at(24),
        n_buffers: u64at(32),
        n_layer: u64at(40),
        n_embd: u64at(48),
        kv_fmt0: (kvp & 0xffff_ffff) as u32 as i32,
        kv_fmt1: (kvp >> 32) as u32 as i32,
    })
}

#[cfg(test)]
mod kv_chunk_tests {
    use super::*;

    #[test]
    fn chunk_slices_scaled_and_fixed_offsets() {
        // at pos=32768: kc/vc are exactly proportional, pk is proportional in this helper, and the
        // fixed-size buffers (conv, recurrent, rk ring, PLE history) are taken whole at offset 0
        let bufs: Vec<(&str, usize)> = vec![
            ("l0.conv", 1000), ("l0.rec", 2000),
            ("l1.kc", 32768 * 64), ("l1.vc", 32768 * 32),
            ("l1.rk", 4096 * 128 * 4), ("l1.pk", (32768 / 4 + 1) * 128 * 2),
            ("ple", 999),
        ];
        let s = chunk_slices(&bufs, 16384, 32768);
        let get = |n: &str| s.iter().find(|(x, _, _)| x == n).unwrap().clone();
        assert_eq!(get("l1.kc"), ("l1.kc".into(), 16384 * 64, 16384 * 64));
        assert_eq!(get("l1.vc"), ("l1.vc".into(), 16384 * 32, 16384 * 32));
        let (_, off, len) = get("l1.pk");
        assert_eq!((off, len), (((32768 / 4 + 1) * 256) / 2, ((32768 / 4 + 1) * 256) / 2));
        assert_eq!(get("l0.conv"), ("l0.conv".into(), 0, 1000));
        assert_eq!(get("l0.rec"), ("l0.rec".into(), 0, 2000));
        assert_eq!(get("l1.rk"), ("l1.rk".into(), 0, 4096 * 128 * 4));
        assert_eq!(get("ple"), ("ple".into(), 0, 999));
        // the first chunk starts at 0: scaled buffers contribute everything, still no partial write
        let s0 = chunk_slices(&bufs, 0, 32768);
        assert!(s0.iter().all(|(_, o, _)| *o == 0));
        // pos=0 never divides by zero and slices nothing for scaled buffers of size 0
        let s1 = chunk_slices(&[("l1.kc", 0), ("l0.rec", 5)], 0, 0);
        assert_eq!(s1, vec![("l1.kc".into(), 0, 0), ("l0.rec".into(), 0, 5)]);
    }

    #[test]
    fn chunk_header_roundtrip_and_rejects() {
        let h = KvChunkHeader { token_start: 16384, token_end: 32768, prev_fnv: 0x0123_4567_89ab_cdef, chunk_fnv: 0xfedc_ba98_7654_3210, n_buffers: 170, n_layer: 40, n_embd: 2048, kv_fmt0: 2, kv_fmt1: 0 };
        let b = kvck_header_encode(&h);
        assert_eq!(&b[..8], b"Q4KC1\0\0\0");
        assert_eq!(kvck_header_decode(&b), Some(h));
        let h2 = KvChunkHeader { kv_fmt0: -1, kv_fmt1: 3, ..h };
        assert_eq!(kvck_header_decode(&kvck_header_encode(&h2)), Some(h2));
        assert_eq!(kvck_header_decode(&b[..63]), None);
        let mut bad = b;
        bad[0] = b'X';
        assert_eq!(kvck_header_decode(&bad), None);
    }

    #[test]
    fn fnv_chain_determinism_split_and_sensitivity() {
        // the same values the PFHASH line folds: determinism, chain split across chunks, sensitivity
        assert_eq!(kvck_fnv_update(KVCK_FNV_OFFSET, &[]), KVCK_FNV_OFFSET);
        assert_eq!(kvck_fnv_update(KVCK_FNV_OFFSET, &[1, 2, 3]), 0xfd1f_0f43_81eb_0395);
        let whole = kvck_fnv_update(KVCK_FNV_OFFSET, &[1, 2, 3, 4, 5]);
        let split = kvck_fnv_update(kvck_fnv_update(KVCK_FNV_OFFSET, &[1, 2]), &[3, 4, 5]);
        assert_eq!(whole, split);
        assert_eq!(whole, kvck_fnv_update(KVCK_FNV_OFFSET, &[1, 2, 3, 4, 5]));
        assert_ne!(kvck_fnv_update(KVCK_FNV_OFFSET, &[1, 2, 3]), kvck_fnv_update(KVCK_FNV_OFFSET, &[1, 2, 4]));
        // a negative token id hashes its two's-complement bytes like any other
        assert_ne!(kvck_fnv_update(KVCK_FNV_OFFSET, &[-1]), kvck_fnv_update(KVCK_FNV_OFFSET, &[1]));
    }

    #[test]
    fn pk_bytes_at_blocks_and_cap() {
        let big = usize::MAX / 2;
        assert_eq!(kvck_pk_bytes_at(0, 4, 128, big), 256);
        assert_eq!(kvck_pk_bytes_at(16384, 4, 128, big), (16384 / 4 + 1) * 256);
        assert_eq!(kvck_pk_bytes_at(16385, 4, 128, big), (16384 / 4 + 1) * 256);
        assert_eq!(kvck_pk_bytes_at(413000, 4, 128, big), (413000 / 4 + 1) * 256);
        assert_eq!(kvck_pk_bytes_at(413000, 4, 128, 1000), 1000);
        assert_eq!(kvck_pk_bytes_at(100, 0, 128, big), 101 * 256);
    }

    #[test]
    fn pk_seam_first_chunk_starts_at_zero() {
        let big = usize::MAX / 2;
        // the first chunk stores the pooled keys from byte 0, not from the pos-0 size rule
        assert_eq!(kvck_pk_seam(0, 4, 128, big, 9999), 0);
        // later seams back up one pooled block (256 bytes here): the straddling block is
        // incomplete in the previous chunk and complete by this chunk's end
        assert_eq!(kvck_pk_seam(16384, 4, 128, big, usize::MAX), (16384 / 4) * 256);
        assert_eq!(kvck_pk_seam(16385, 4, 128, big, usize::MAX), (16384 / 4) * 256);
        assert_eq!(kvck_pk_seam(16384, 4, 128, big, 1000), 1000);
    }
}

#[cfg(test)]
mod nvfp4c_tests {
    use super::*;

    #[test]
    fn nvfp4c_code_thresholds_and_sign() {
        // scale 1: each value sits just beside a midpoint of {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        let cases: [(f32, u8); 15] = [
            (0.0, 0), (0.24, 0), (0.26, 1), (0.74, 1), (0.76, 2), (1.24, 2), (1.26, 3), (1.74, 3),
            (1.76, 4), (2.49, 4), (2.51, 5), (3.49, 5), (3.51, 6), (4.99, 6), (5.01, 7),
        ];
        for (x, want) in cases {
            assert_eq!(nvfp4c_code(x, 1.0), want, "x={x}");
            if x > 0.0 { assert_eq!(nvfp4c_code(-x, 1.0), want | 8, "x={}", -x); }
        }
        assert_eq!(nvfp4c_code(6.0, 1.0), 7);
        assert_eq!(nvfp4c_code(-6.0, 1.0), 15);
        assert_eq!(nvfp4c_code(-0.0, 1.0), 0);
        assert_eq!(nvfp4c_code(3.0, 0.0), 0);
    }

    #[test]
    fn nvfp4c_packing_order_and_scale() {
        // amax 6 -> scale 1.0 (f16 0x3C00); elem0 = 1.0 (code 2), elem1 = -1.0 (code 10)
        let mut xs = vec![0.0f32; 16];
        xs[0] = 1.0; xs[1] = -1.0; xs[2] = 6.0; xs[3] = -0.5;
        let b = nvfp4c_quantize_head(&xs);
        assert_eq!(b.len(), 10);
        assert_eq!(b[0], 2 | (10 << 4), "low nibble = even element, high nibble = odd");
        assert_eq!(b[1], 7 | (9 << 4));
        assert_eq!(&b[8..10], &[0x00, 0x3C]);
        assert!(b[2..8].iter().all(|&v| v == 0));
    }

    #[test]
    fn nvfp4c_exact_on_grid() {
        // every magnitude with both signs at scale 1 (amax 6 present): the round-trip is exact
        let xs = [6.0, -4.0, 3.0, -1.5, 0.5, -0.5, 0.0, 1.0, 2.0, -2.0, 1.5, -3.0, 4.0, -6.0, -1.0, 0.0];
        assert_eq!(nvfp4c_dequantize_head(&nvfp4c_quantize_head(&xs)), xs.to_vec());
    }

    #[test]
    fn nvfp4c_zero_group() {
        let mut xs = vec![0.0f32; 32];
        xs[16] = -6.0; xs[31] = 3.0;
        let b = nvfp4c_quantize_head(&xs);
        assert_eq!(&b[..10], &[0u8; 10], "a zero group stores scale 0 and code 0 everywhere");
        let out = nvfp4c_dequantize_head(&b);
        assert!(out[..16].iter().all(|&v| v == 0.0));
        assert_eq!(out[16], -6.0);
        assert_eq!(out[31], 3.0);
    }

    #[test]
    fn nvfp4c_roundtrip_bound() {
        // a deterministic pseudo-random head vector (256 = a full head_dim: 160 stored bytes)
        let mut s = 0x1234_5678u32;
        let mut next = move || { s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 };
        let xs: Vec<f32> = (0..256).map(|_| next() * 3.0).collect();
        let b = nvfp4c_quantize_head(&xs);
        assert_eq!(b.len(), 256 / 16 * 10);
        let out = nvfp4c_dequantize_head(&b);
        // half the gap to the neighbouring magnitudes (at most 0.5 * scale for magnitudes up to 2 and
        // 1.0 * scale beyond), plus 1% of scale for the FP16 rounding of the stored scale
        let halfgap = [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 1.0, 1.0];
        for (g, grp) in xs.chunks_exact(16).enumerate() {
            let s = quant::f16_to_f32(u16::from_le_bytes([b[g * 10 + 8], b[g * 10 + 9]]));
            for (j, &x) in grp.iter().enumerate() {
                let code = (b[g * 10 + (j >> 1)] >> ((j & 1) * 4)) & 15;
                let m = (code & 7) as usize;
                let bound = s * (halfgap[m] + 0.01);
                assert!((x - out[g * 16 + j]).abs() <= bound, "group {g} elem {j}: x={x} deq={} code={code}", out[g * 16 + j]);
            }
        }
    }
}

/// Chosen VRAM layout for `--vram-limit-gb` (or default behavior when `vram_limit_bytes == 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct VramBudgetPlan {
    pk_in_host: bool,
    tb: usize,
    isc_bytes: usize,
    kvc_blocks: usize,
    mtp_slots: usize,
    auto_commit: bool,
    trunk_slots: usize,
    est_resident_vram: usize,
    est_total_vram: usize,
}

fn kv_head_bytes(fmt: i32, head_dim: usize) -> usize {
    match fmt {
        0 => head_dim * 2,
        1 => head_dim,
        2 => head_dim / 32 * 34,
        4 => head_dim / 16 * 10,
        _ => head_dim / 32 * 18,
    }
}

fn est_resident_vram_bytes(
    hp: &Hp, n_attn: usize, n_gdn: usize, kv_fmt: (i32, i32), max_ctx: usize,
    kv_host: bool, pk_in_host: bool, tb: usize, isc_bytes: usize, kvc_blocks: usize,
    use_mtp: bool, snap_n: usize, ple_heads: usize, n_out: usize, keep_b: usize,
) -> usize {
    let ne = hp.n_embd;
    let ff = hp.n_ff_exp;
    let hcd = HC * ne;
    let d = hp.ssm_state;
    let ch = d * (2 * hp.ssm_groups + hp.ssm_vheads);
    let gdn_fuse = envv("QWEN4_GDN_FUSE").as_deref() != Some("0");
    let gdn_layers = n_gdn * ((if gdn_fuse { 2 } else { 1 }) * 3 * ch * 4 + hp.ssm_vheads * d * d * 4)
        + if use_mtp { n_gdn * snap_n * (3 * ch * 4 + hp.ssm_vheads * d * d * 4) } else { 0 };
    let rkb = 4096 * hp.idx_dim * 4;
    let pkb = (max_ctx / hp.kpool.max(1) + 1) * hp.idx_dim * 2;
    let kv_vram_layer = if kv_host { 0 } else { max_ctx * hp.n_head_kv * (kv_head_bytes(kv_fmt.0, hp.head_dim) + kv_head_bytes(kv_fmt.1, hp.head_dim)) };
    let pk_vram_layer = if kv_host && pk_in_host { 0 } else { pkb };
    let kvc_layer = if kv_host && kvc_blocks > 0 {
        let kblk = hp.kpool * hp.n_head_kv * kv_head_bytes(kv_fmt.0, hp.head_dim);
        let vblk = hp.kpool * hp.n_head_kv * kv_head_bytes(kv_fmt.1, hp.head_dim);
        kvc_blocks * (kblk + vblk) + (max_ctx / hp.kpool.max(1) + 2) * 8 + kvc_blocks * 12
    } else { 0 };
    let attn_layers = n_attn * (rkb + pk_vram_layer + kv_vram_layer + kvc_layer);
    let t = tb.max(8);
    let pairs = t * hp.n_used;
    let ple_bytes = if ple_heads > 0 {
        let hist = (hp.ple_conv.saturating_sub(1)) * hp.ple_ngram;
        t * (ple_heads * hp.ple_dim * 4 + hcd * 4 + ne * 4 + HC * 4 + 4) + (1 + usize::from(use_mtp) * snap_n) * hist * hcd * 4
    } else { 0 };
    let act_bytes = t * (5 * hp.n_used * 4 + hp.n_used * q8b(ne) + 3 * hcd * 4 + 3 * ne * 4
        + (hp.idx_heads + 1) * hp.idx_dim * 4 + hp.idx_heads * hp.idx_dim * 4
        + (hp.idx_topk + hp.kpool) * 4 + 4 + HC * 8 + 1024 * 4 + 16384 * 4 + 128 * 4 + ch * 4
        + 8192 * 4 + q8b(8192) + (2 * hp.n_head + 2 * hp.n_head_kv) * hp.head_dim * 4 + 2048 * 4
        + hp.n_head * hp.head_dim * 4 + hp.n_expert * 4 + 3 * ff * 4 + q8b(ff) + ne * 4)
        + pairs * (8 + 2 * ff * 4 + q8b(ff) + ne * 4)
        + if use_mtp { t * HC * (2 * ne * 4 + q8b(2 * ne)) } else { 0 };
    let apart = 2 * t.max(64) * hp.n_head * (hp.head_dim + 2) * 4;
    let fixed_res = isc_bytes + apart + ISEL_TN * ISEL_STRIDE * 8 + 2 * (PF_TOP * 4 + 8) * 4 + 64
        + 4 * n_out * 4 + 4 * 128 * 32 * 8 + 4 * 64 * 4 + 1024 + GRP_BYTES * MAX_GRP + keep_b
        + t * (hp.idx_dim * 4);
    gdn_layers + attn_layers + ple_bytes + act_bytes + fixed_res
}

fn plan_vram_budget(
    vram_limit_bytes: usize, base_used_bytes: usize, hp: &Hp, n_attn: usize, n_gdn: usize,
    kv_fmt: (i32, i32), max_ctx: usize, kv_host: bool, use_mtp: bool, mtp_drafts: usize,
    slot_bytes: usize, mtp_slot_bytes: usize, ple_heads: usize, n_out: usize, keep_b: usize,
    user_expert_cache_gb: f64, user_chunk: Option<usize>, user_kvc: Option<usize>,
    pk_host_override: Option<bool>, commit_override: bool,
) -> Result<VramBudgetPlan, String> {
    if vram_limit_bytes == 0 {
        let pk_in_host = kv_host && pk_host_override.unwrap_or(false);
        let tb = user_chunk.unwrap_or(512).max(8);
        let kvc_blocks = if kv_host { user_kvc.unwrap_or(4096) } else { 0 };
        let mtp_slots = if use_mtp { 96 } else { 0 };
        let trunk_slots = ((user_expert_cache_gb * 1e9) as usize / slot_bytes.max(1)).max(hp.n_used * 2);
        let snap_n = if use_mtp && !commit_override { mtp_drafts } else { 1 };
        let est_res = est_resident_vram_bytes(hp, n_attn, n_gdn, kv_fmt, max_ctx, kv_host, pk_in_host, tb, 64 << 20, kvc_blocks, use_mtp, snap_n, ple_heads, n_out, keep_b);
        return Ok(VramBudgetPlan {
            pk_in_host, tb, isc_bytes: 64 << 20, kvc_blocks, mtp_slots, auto_commit: false,
            trunk_slots, est_resident_vram: est_res,
            est_total_vram: base_used_bytes + est_res + trunk_slots * slot_bytes + mtp_slots * mtp_slot_bytes,
        });
    }
    let auto_commit = use_mtp && mtp_drafts >= 2 && !commit_override;
    let snap_n = if use_mtp && !(commit_override || auto_commit) { mtp_drafts } else { 1 };
    let min_isc = (16 * (max_ctx / hp.kpool.max(1) + 1) * 4).min(64 << 20).max(16 << 20);
    let pk_vram_total = n_attn * (max_ctx / hp.kpool.max(1) + 1) * hp.idx_dim * 2;
    let headroom = vram_limit_bytes.saturating_sub(base_used_bytes);
    let pk_in_host = match pk_host_override {
        Some(v) => kv_host && v,
        None => kv_host && headroom.saturating_sub(pk_vram_total) < 1_200_000_000,
    };
    let headroom_after_pk = if pk_in_host { headroom } else { headroom.saturating_sub(pk_vram_total) };
    let (def_tb, def_isc, def_kvc, def_mtp) = if headroom_after_pk >= 2_200_000_000 {
        (512, 64 << 20, 4096, 96)
    } else if headroom_after_pk >= 900_000_000 {
        (128, min_isc, 1024, 24)
    } else {
        (64, min_isc, 512, 16)
    };
    let tb = user_chunk.unwrap_or(def_tb).max(8);
    let kvc_blocks = if kv_host { user_kvc.unwrap_or(def_kvc) } else { 0 };
    let mtp_slots = if use_mtp { def_mtp } else { 0 };
    let mtp_bytes = mtp_slots * mtp_slot_bytes;
    let est_res = est_resident_vram_bytes(hp, n_attn, n_gdn, kv_fmt, max_ctx, kv_host, pk_in_host, tb, def_isc, kvc_blocks, use_mtp, snap_n, ple_heads, n_out, keep_b);
    let min_trunk_slots = hp.n_used * 2;
    let fixed_need = base_used_bytes + est_res + mtp_bytes + min_trunk_slots * slot_bytes;
    if vram_limit_bytes < fixed_need {
        return Err(format!(
            "--vram-limit-gb {:.2} is too small for this model + context {} (minimum ~{:.2} GB{}; try --no-mtp or a higher limit)",
            vram_limit_bytes as f64 / 1e9, max_ctx, fixed_need as f64 / 1e9,
            if use_mtp { " with MTP" } else { "" }
        ));
    }
    let trunk_slots = (vram_limit_bytes - (base_used_bytes + est_res + mtp_bytes)) / slot_bytes.max(1);
    let est_total_vram = base_used_bytes + est_res + mtp_bytes + trunk_slots * slot_bytes;
    Ok(VramBudgetPlan { pk_in_host, tb, isc_bytes: def_isc, kvc_blocks, mtp_slots, auto_commit, trunk_slots, est_resident_vram: est_res, est_total_vram })
}

/// Step-friendly growth ladder for host KV / pooled-key stores (reduces peak overshoot vs pure 2x above 256K).
fn kv_next_cells(cur: usize, need: usize, max_ctx: usize) -> usize {
    const LADDER: [usize; 7] = [65_536, 131_072, 262_144, 393_216, 524_288, 786_432, 1_048_576];
    let target = need.min(max_ctx);
    if target <= cur {
        return cur.min(max_ctx);
    }
    for &step in &LADDER {
        if step >= target && step > cur {
            return step.min(max_ctx);
        }
    }
    let mut next = cur.max(1);
    while next < target {
        next = next.saturating_mul(2);
    }
    next.min(max_ctx)
}

/// Remaining RAM budget for locking routed experts after subtracting fixed pinned, staging, PLE cache, and host KV/pk.
fn ram_expert_lock_budget(ram_limit: usize, fixed_pinned: usize, pf_stage: usize, ple_cache: usize, host_kv: usize, host_pk: usize) -> usize {
    ram_limit.saturating_sub(fixed_pinned.saturating_add(pf_stage).saturating_add(ple_cache).saturating_add(host_kv).saturating_add(host_pk))
}

// ---------------------------------------------------------------- forward

#[derive(Clone, Debug, Default)]
pub struct BudgetOpts {
    pub vram_limit_gb: f64,
    pub ram_limit_gb: f64,
    pub ram_keep_free_gb: f64,
    pub max_ctx: usize,
    pub kv_host: bool,
    pub user_chunk: Option<usize>,
}

impl<'a> Model<'a> {
    /// Upload every dense (non-expert) matrix to VRAM, compute `VramBudgetPlan` when `--vram-limit-gb > 0`,
    /// and record RAM budget spans. Expert locking runs in `lock_experts_budgeted` after `enable_resident`
    /// so initial host KV + host pk bytes are subtracted from the RAM ceiling.
    pub fn enable_gpu(&mut self, expert_cache_gb: f64, hc_f16: bool, path: &Path, map_base: usize, fused: bool, host_gb: f64, mtp_on: bool, budget: &BudgetOpts) -> Result<(), String> {
        if !mtp_on {
            self.mtp = None; // no VRAM for layer 40 unless speculative decoding is on
        }
        let mut g = Gpu::new()?;
        let cpu_on = envv("QWEN4_NO_CPU").is_none();
        if envv("QWEN4_MISS_IO").map(|v| v == "read").unwrap_or(false) {
            for _ in 0..n_threads() {
                g.files.push(std::fs::File::open(path).map_err(|e| format!("open for expert reads: {}", e))?);
            }
            g.map_base = map_base;
        }
        let mtp_layer = self.mtp.as_mut().map(|m| &mut m.layer);
        for l in self.layers.iter_mut().chain(mtp_layer) {
            for m in [&mut l.hc_attn.down, &mut l.hc_ffn.down] {
                if !hc_f16 { g.upload(m)?; } else if hc_q8r() { g.upload_q8r(m)?; } else { g.upload_f16(m)?; }
            }
            for m in [&mut l.hc_attn.up, &mut l.hc_ffn.up] {
                if !hc_f16 { g.upload(m)?; } else if hc_q8r() { if hc_perm() { g.upload_q8r_hcperm(m, HC)?; } else { g.upload_q8r(m)?; } } else { g.upload_f16(m)?; }
            }
            g.upload(&mut l.gate_inp)?;
            g.upload(&mut l.down_sh)?;
            if fused {
                l.cat_sh = g.upload_cat(&[&l.gate_sh, &l.up_sh])?;
                let dq = envv("QWEN4_DENSE_Q8_0").is_none(); // mixer matrices as Q8R (tiled int8 prefill GEMM)
                match &mut l.mixer {
                    Mixer::Gdn { qkvz, ba, out, .. } => {
                        l.cat_mix = if dq { g.upload_cat_q8r(&[&*qkvz, &*ba])? } else { g.upload_cat(&[&*qkvz, &*ba])? };
                        if dq { g.upload_q8r(out)?; } else { g.upload(out)?; }
                    }
                    Mixer::Attn { q, k, v, o, iq, ik, .. } => {
                        l.cat_mix = if dq { g.upload_cat_q8r(&[&*q, &*k, &*v])? } else { g.upload_cat(&[&*q, &*k, &*v])? };
                        l.cat_idx = g.upload_cat(&[&*iq, &*ik])?;
                        if dq { g.upload_q8r(o)?; } else { g.upload(o)?; }
                    }
                }
            } else {
                g.upload(&mut l.gate_sh)?;
                g.upload(&mut l.up_sh)?;
                match &mut l.mixer {
                    Mixer::Gdn { qkvz, ba, out, .. } => { g.upload(qkvz)?; g.upload(ba)?; g.upload(out)?; }
                    Mixer::Attn { q, k, v, o, iq, ik, .. } => { g.upload(q)?; g.upload(k)?; g.upload(v)?; g.upload(o)?; g.upload(iq)?; g.upload(ik)?; }
                }
            }
        }
        if hc_f16 && hc_q8r() {
            g.upload_q8r(&mut self.head.down)?;
            if hc_perm() { g.upload_q8r_hcperm(&mut self.head.up, HC)?; } else { g.upload_q8r(&mut self.head.up)?; }
        } else if hc_f16 {
            g.upload_f16(&mut self.head.down)?;
            g.upload_f16(&mut self.head.up)?;
        } else {
            g.upload(&mut self.head.down)?;
            g.upload(&mut self.head.up)?;
        }
        g.upload(&mut self.output)?;
        if let Some(mt) = self.mtp.as_mut() {
            g.upload(&mut mt.eh)?;
            if hc_f16 && hc_q8r() { g.upload_q8r(&mut mt.head.down)?; if hc_perm() { g.upload_q8r_hcperm(&mut mt.head.up, HC)?; } else { g.upload_q8r(&mut mt.head.up)?; } } else if hc_f16 { g.upload_f16(&mut mt.head.down)?; g.upload_f16(&mut mt.head.up)?; } else { g.upload(&mut mt.head.down)?; g.upload(&mut mt.head.up)?; }
        }
        if let Some(p) = self.ple.as_mut() {
            g.upload(&mut p.key)?;
            g.upload(&mut p.value)?;
        }
        eprintln!("[qwen4] GPU: {:.2} GB of dense weights in VRAM", g.bytes as f64 / 1e9);
        let ram_limit_bytes = if budget.ram_limit_gb > 0.0 { (budget.ram_limit_gb * 1e9) as usize } else { 0 };
        let ram_keep_free_bytes = if budget.ram_keep_free_gb > 0.0 { (budget.ram_keep_free_gb * 1e9) as usize } else { 0 };
        g.ram_limit_bytes = ram_limit_bytes;
        g.ram_keep_free_bytes = ram_keep_free_bytes;

        let vram_limit_bytes = if budget.vram_limit_gb > 0.0 { (budget.vram_limit_gb * 1e9) as usize } else { 0 };
        let ff = self.hp.n_ff_exp;
        let ne = self.hp.n_embd;
        let slot = self.layers.iter().map(|l| (l.gate_exps.rb + l.up_exps.rb) * ff + l.down_exps.rb * ne).max().unwrap();
        let mtp_slot = self.mtp.as_ref().map(|mt| {
            let l = &mt.layer;
            (l.gate_exps.rb + l.up_exps.rb) * ff + l.down_exps.rb * ne
        }).unwrap_or(0);
        let n_attn = self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
        let n_gdn = self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).filter(|l| matches!(l.mixer, Mixer::Gdn { .. })).count();
        let ple_heads = self.ple.as_ref().map(|p| p.hash.head_count()).unwrap_or(0);
        let user_kvc = envv("QWEN4_KVC").and_then(|v| v.parse::<usize>().ok());
        let pk_host_override = envv("QWEN4_PK_HOST").map(|v| v == "1");
        let commit_override = roll_mode().commit();
        let keep_b_est = if mtp_on && (commit_override || mtp_drafts_n() >= 2) { self.keep_bytes().0 } else { 0 };
        // ~450 MB covers CUDA context + PTX module + Gpu::{xf,xq,y} + cuBLAS driver scratch.
        let base_used_bytes = g.bytes + 450_000_000;
        let plan = if fused && (expert_cache_gb > 0.0 || vram_limit_bytes > 0) {
            Some(plan_vram_budget(
                vram_limit_bytes, base_used_bytes, &self.hp, n_attn, n_gdn,
                self.kv_fmt, budget.max_ctx.max(16384), budget.kv_host, mtp_on, mtp_drafts_n(),
                slot, mtp_slot, ple_heads, self.output.n_out, keep_b_est,
                expert_cache_gb, budget.user_chunk, user_kvc, pk_host_override, commit_override,
            )?)
        } else {
            None
        };

        if let Some(ref pl) = plan {
            if let Some(mt) = self.mtp.as_ref().filter(|_| fused && mtp_on && pl.mtp_slots > 0) {
                let mn = pl.mtp_slots;
                let mem = GpuAlloc::new(&g.cu, mn * mtp_slot)?;
                g.mtp_experts = Some(Mutex::new(ExpertCache {
                    base: mem.ptr, slot_bytes: mtp_slot, n_slots: mn, map: std::collections::HashMap::new(), owner: vec![None; mn], stamp: vec![0; mn],
                    clock: 0, freq: vec![0; mn], lfu: false, hits: 0, misses: 0, _mem: mem, resv: vec![false; mn],
                }));
            }
            let n_slots = pl.trunk_slots;
            let mem = GpuAlloc::new(&g.cu, n_slots * slot)?;
            eprintln!("[qwen4] GPU expert cache: {} slots of {:.2} MB ({:.2} GB)", n_slots, slot as f64 / 1e6, (n_slots * slot) as f64 / 1e9);
            if host_gb > 0.0 && (!cpu_on || envv("QWEN4_HOST_TIER").is_some()) {
                let slot = if mtp_on { self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).map(|l| (l.gate_exps.rb + l.up_exps.rb) * ff + l.down_exps.rb * ne).max().unwrap() } else { slot };
                let n2 = (host_gb * 1e9) as usize / slot;
                let (h, _) = g.cu.alloc_pinned(n2 * slot)?;
                eprintln!("[qwen4] pinned host expert tier: {} slots ({:.2} GB)", n2, (n2 * slot) as f64 / 1e9);
                g.host_tier = Some(Mutex::new(HostTier {
                    base: h as usize, slot_bytes: slot, n_slots: n2, map: std::collections::HashMap::new(),
                    owner: vec![None; n2], stamp: vec![0; n2], clock: 0, hits: 0, misses: 0,
                }));
            }
            g.experts = Some(Mutex::new(ExpertCache {
                base: mem.ptr, slot_bytes: slot, n_slots,
                map: std::collections::HashMap::new(), owner: vec![None; n_slots], stamp: vec![0; n_slots], clock: 0,
                freq: vec![0; n_slots], lfu: envv("QWEN4_EVICT").map(|v| v == "lfu").unwrap_or(false),
                hits: 0, misses: 0, _mem: mem, resv: vec![false; n_slots],
            }));
            if cpu_on {
                g.cpu = Some(CpuMoe::new(&g, slot, ne, &self.layers, ff, self.hp.n_used)?);
                if envv("QWEN4_NO_PREFAULT").is_none() && (ram_limit_bytes == 0 || envv("QWEN4_FORCE_PREFAULT").as_deref() == Some("1")) {
                    // map every routed-expert page into the working set now: a soft fault per 4 KB page on the
                    // decode path costs more than the dot products themselves
                    let tp = Instant::now();
                    let mut spans: Vec<(usize, usize)> = Vec::new();
                    for l in &self.layers {
                        for m in [&l.gate_exps, &l.up_exps, &l.down_exps] {
                            spans.push((m.data.as_ptr() as usize, m.data.len()));
                        }
                    }
                    let tot: usize = spans.iter().map(|x| x.1).sum();
                    let nt = n_threads();
                    let sp = &spans;
                    let sink = std::sync::atomic::AtomicU64::new(0);
                    par(&|tid| {
                        let mut acc = 0u64;
                        for (k, &(a, n)) in sp.iter().enumerate() {
                            let (o0, o1) = (n * tid / nt, n * (tid + 1) / nt);
                            let mut o = o0 & !4095;
                            while o < o1 {
                                acc = acc.wrapping_add(unsafe { std::ptr::read_volatile((a + o) as *const u8) } as u64);
                                o += 4096;
                            }
                            let _ = k;
                        }
                        sink.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                    });
                    g.prefault_bytes = tot;
                    eprintln!("[qwen4] prefaulted {:.1} GB of routed experts in {:.1}s", tot as f64 / 1e9, tp.elapsed().as_secs_f64());
                }
            }
        }
        // Keep them there. The prefault only maps the pages; under memory pressure the file cache drops them again
        // and a decode step reads its experts from the SSD (measured on the 32 GB PC: 1 to 2.7 GB/s, 20 tok/s
        // instead of 43). Locked pages stay. Whole tensors in layer order while they fit in the budget.
        // Locking is independent of the prefault: NO_PREFAULT skips touching every page, but the budgeted
        // locked subset still pins (and faults in) only its own tensors.
        if cpu_on && envv("QWEN4_NO_LOCK").is_none() {
            for (il, l) in self.layers.iter().enumerate() {
                for e in 0..self.hp.n_expert {
                    let g_sp = l.gate_exps.expert(e, ff).data;
                    let u_sp = l.up_exps.expert(e, ff).data;
                    let d_sp = l.down_exps.expert(e, ne).data;
                    let spans = [
                        (g_sp.as_ptr() as usize, g_sp.len()),
                        (u_sp.as_ptr() as usize, u_sp.len()),
                        (d_sp.as_ptr() as usize, d_sp.len()),
                    ];
                    let bytes = g_sp.len() + u_sp.len() + d_sp.len();
                    g.expert_mem_spans.push(ExpertMemSpan { layer: il, expert: e, is_mtp: false, spans, bytes });
                }
                for mt in [&l.gate_exps, &l.up_exps, &l.down_exps] {
                    g.all_expert_spans.push((mt.data.as_ptr() as usize, mt.data.len()));
                }
            }
            if let Some(m) = self.mtp.as_ref() {
                let l = &m.layer;
                for e in 0..self.hp.n_expert {
                    let g_sp = l.gate_exps.expert(e, ff).data;
                    let u_sp = l.up_exps.expert(e, ff).data;
                    let d_sp = l.down_exps.expert(e, ne).data;
                    let spans = [
                        (g_sp.as_ptr() as usize, g_sp.len()),
                        (u_sp.as_ptr() as usize, u_sp.len()),
                        (d_sp.as_ptr() as usize, d_sp.len()),
                    ];
                    let bytes = g_sp.len() + u_sp.len() + d_sp.len();
                    g.expert_mem_spans.push(ExpertMemSpan { layer: self.hp.n_layer, expert: e, is_mtp: true, spans, bytes });
                }
                for mt in [&l.gate_exps, &l.up_exps, &l.down_exps] {
                    g.all_expert_spans.push((mt.data.as_ptr() as usize, mt.data.len()));
                }
            }
        }
        {
            let (mut fr, mut tot) = (0usize, 0usize);
            unsafe { (g.cu.api.cu_mem_get_info)(&mut fr, &mut tot) };
            eprintln!("[qwen4] VRAM after weights + expert cache: {:.2} GB free of {:.2} GB", fr as f64 / 1e9, tot as f64 / 1e9);
        }
        self.vram_plan = plan;
        self.gpu = Some(g);
        if !fused {
            self.lock_experts_budgeted();
        }
        Ok(())
    }
    /// GPU vs CPU on routed-expert matrices of every quant type in the file.
    pub fn check_kernels(&self) -> Result<(), String> {
        let g = self.gpu.as_ref().ok_or("--check needs the GPU")?;
        let mut seen = Vec::new();
        let mut rng = Rng(12345);
        for (il, l) in self.layers.iter().enumerate() {
            for (name, m, rows) in [("gate", l.gate_exps, self.hp.n_ff_exp), ("down", l.down_exps, self.hp.n_embd)] {
                if seen.contains(&(name, m.ty as i32)) { continue; }
                seen.push((name, m.ty as i32));
                let mut e = m.expert(3, rows);
                let a = GpuAlloc::from_bytes(&g.cu, e.data)?;
                let x: Vec<f32> = (0..e.n_in).map(|_| rng.next() * 2.0 - 1.0).collect();
                let mut yc = vec![0.0; rows];
                cpu_matvec_multi(&[Job { w: e, x: &x, y: SPtr(yc.as_mut_ptr()), nc: 1 }]);
                e.dev = a.ptr;
                let mut yg = vec![0.0; rows];
                mv(Some(g), &[Job { w: e, x: &x, y: SPtr(yg.as_mut_ptr()), nc: 1 }]);
                let num: f64 = yc.iter().zip(&yg).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                let den: f64 = yc.iter().map(|a| (*a as f64).powi(2)).sum();
                eprintln!("[check] layer {:2} {} {:?}: rel err {:.4}  cpu[0..3] {:?} gpu[0..3] {:?}", il, name, m.ty, (num / den.max(1e-30)).sqrt(), &yc[..3], &yg[..3]);
            }
        }
        if let Some(r) = self.res_gpu.as_ref() {
            // fused v2 kernels vs the v1 kernels they replace, on identical random inputs
            let up = |v: &[f32]| GpuAlloc::from_bytes(&g.cu, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) });
            let down = |a: &GpuAlloc, n: usize| -> Vec<f32> {
                let mut b = vec![0u8; n * 4];
                g.cu.dtoh(&mut b, a.ptr).unwrap();
                b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            };
            let rel = |a: &[f32], b: &[f32]| -> f64 {
                let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
                let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
                (num / den.max(1e-30)).sqrt()
            };
            let mut rng = Rng(4242);
            let mut rnd = |n: usize, sc: f32| -> Vec<f32> { (0..n).map(|_| (rng.next() * 2.0 - 1.0) * sc).collect() };
            let ne = self.hp.n_embd;
            {
                // hc_up_mix v1 vs v2
                let (t, nd, nlo) = (3usize, 260usize, 256usize);
                let lo = up(&rnd(t * nd, 2.0))?;
                let xn = up(&rnd(t * HC * ne, 1.0))?;
                let wh: Vec<u16> = rnd(HC * ne * nlo, 0.05).iter().map(|v| quant::f32_to_f16_rne(*v)).collect();
                let w = GpuAlloc::from_bytes(&g.cu, unsafe { std::slice::from_raw_parts(wh.as_ptr() as *const u8, wh.len() * 2) })?;
                let mut outs = Vec::new();
                for (f, bs) in [(r.f.hc_up_mix, 256u32), (r.f.hc_up_mix2, 512u32)] {
                    let mixed = GpuAlloc::zero(&g.cu, t * ne * 4)?;
                    let mq8 = GpuAlloc::zero(&g.cu, t * q8b(ne))?;
                    let inj = GpuAlloc::zero(&g.cu, t * HC * 4)?;
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (lo.ptr, nd as i32, nlo as i32, w.ptr, xn.ptr, mixed.ptr, mq8.ptr, inj.ptr);
                    let (mut b0, mut b1, mut b2) = (ne as i32, HC as i32, t as i32);
                    self.rl(f, ((ne / 32) as u32, 1, 1), bs, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut b0), cp(&mut b1), cp(&mut b2)]);
                    outs.push((down(&mixed, t * ne), down(&inj, t * HC)));
                }
                eprintln!("[check] hc_up_mix v2 vs v1: mixed rel {:.2e}, inject rel {:.2e}", rel(&outs[1].0, &outs[0].0), rel(&outs[1].1, &outs[0].1));
            }
            {
                // gdn recurrence v1 vs v2 (two tokens, shared starting state)
                let (t, d, nk, nv) = (2usize, 128usize, self.hp.ssm_groups, self.hp.ssm_vheads);
                let ch = d * (2 * nk + nv);
                let nq = ch + nv * d + 2 * nv;
                let mut co = rnd(t * ch, 1.0);
                for c in 0..t { for hb in 0..2 * nk { let r0 = &mut co[c * ch + hb * d..c * ch + (hb + 1) * d]; let n: f32 = r0.iter().map(|x| x * x).sum::<f32>().sqrt(); r0.iter_mut().for_each(|x| *x /= n); } }
                let co = up(&co)?;
                let qz = up(&rnd(t * nq, 1.0))?;
                let dt = up(&rnd(nv, 1.0))?;
                let aa = up(&rnd(nv, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>())?;
                let nm = up(&rnd(d, 1.0))?;
                let s0 = rnd(nv * d * d, 0.3);
                let mut outs = Vec::new();
                for (f, bs) in [(r.f.gdn_rec, d as u32), (r.f.gdn_rec2, 4 * d as u32)] {
                    let sb = up(&s0)?;
                    let o = GpuAlloc::zero(&g.cu, t * nv * d * 4)?;
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9) =
                        (co.ptr, qz.ptr, nq as i32, qz.ptr + ((nq - 2 * nv) * 4) as u64, nq as i32, dt.ptr, aa.ptr, nm.ptr, sb.ptr, o.ptr);
                    let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6, mut b7) = (t as i32, nk as i32, nv as i32, d as i32, ch as i32, self.hp.eps, 0u64, 0u64);
                    self.rl(f, (nv as u32, 1, 1), bs, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut a9),
                        cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6), cp(&mut b7)]);
                    outs.push((down(&o, t * nv * d), down(&sb, nv * d * d)));
                }
                eprintln!("[check] gdn_rec v2 vs v1: out rel {:.2e}, state rel {:.2e}", rel(&outs[1].0, &outs[0].0), rel(&outs[1].1, &outs[0].1));
            }
            {
                // The fused decode call must leave both state buffers and the
                // result exactly as the original two launches do.
                let (d, nk, nv) = (128, self.hp.ssm_groups, self.hp.ssm_vheads);
                let ch = d * (2 * nk + nv);
                let nq = ch + nv * d + 2 * nv;
                let qz = up(&rnd(nq, 1.0))?;
                let conv0 = rnd(3 * ch, 0.3);
                let conv_ref = up(&conv0)?;
                let conv_in = up(&conv0)?;
                let conv_out = GpuAlloc::zero(&g.cu, 3 * ch * 4)?;
                let w = up(&rnd(ch * 4, 0.5))?;
                let co = GpuAlloc::zero(&g.cu, ch * 4)?;
                let dt = up(&rnd(nv, 1.0))?;
                let a = up(&rnd(nv, 1.0).into_iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>())?;
                let norm = up(&rnd(d, 1.0))?;
                let state0 = rnd(nv * d * d, 0.3);
                let state_ref = up(&state0)?;
                let state_fused = up(&state0)?;
                let out_ref = GpuAlloc::zero(&g.cu, nv * d * 4)?;
                let out_fused = GpuAlloc::zero(&g.cu, nv * d * 4)?;
                let (mut qz, mut nq_i, mut ci, mut cw, mut co_ptr, mut ch_i, mut one, mut qk, mut eps, mut nil) =
                    (qz.ptr, nq as i32, conv_ref.ptr, w.ptr, co.ptr, ch as i32, 1i32, (2 * nk) as i32, self.hp.eps, 0u64);
                self.rl(r.f.gdn_conv_l2, ((ch / d) as u32, 1, 1), d as u32, &mut [
                    cp(&mut qz), cp(&mut nq_i), cp(&mut ci), cp(&mut cw), cp(&mut co_ptr), cp(&mut ch_i), cp(&mut one),
                    cp(&mut qk), cp(&mut eps), cp(&mut nil),
                ]);
                let (mut ba, mut dt, mut a, mut norm, mut sr, mut or_, mut nk_i, mut nv_i, mut d_i) =
                    (qz + ((nq - 2 * nv) * 4) as u64, dt.ptr, a.ptr, norm.ptr, state_ref.ptr, out_ref.ptr, nk as i32, nv as i32, d as i32);
                self.rl(r.f.gdn_rec2, (nv as u32, 1, 1), (4 * d) as u32, &mut [
                    cp(&mut co_ptr), cp(&mut qz), cp(&mut nq_i), cp(&mut ba), cp(&mut nq_i), cp(&mut dt), cp(&mut a),
                    cp(&mut norm), cp(&mut sr), cp(&mut or_), cp(&mut one), cp(&mut nk_i), cp(&mut nv_i), cp(&mut d_i),
                    cp(&mut ch_i), cp(&mut eps), cp(&mut nil), cp(&mut nil),
                ]);
                let (mut ci, mut cn, mut sf, mut of) = (conv_in.ptr, conv_out.ptr, state_fused.ptr, out_fused.ptr);
                self.rl(r.f.gdn_conv_rec, (nv as u32, 1, 1), (4 * d) as u32, &mut [
                    cp(&mut qz), cp(&mut nq_i), cp(&mut ci), cp(&mut cw), cp(&mut cn), cp(&mut dt), cp(&mut a),
                    cp(&mut norm), cp(&mut sf), cp(&mut of), cp(&mut nk_i), cp(&mut nv_i), cp(&mut d_i),
                    cp(&mut ch_i), cp(&mut eps), cp(&mut nil),
                ]);
                for (name, x, y, len) in [
                    ("convolution state", &conv_ref, &conv_out, 3 * ch),
                    ("recurrent state", &state_ref, &state_fused, nv * d * d),
                    ("output", &out_ref, &out_fused, nv * d),
                ] {
                    let (x, y) = (down(x, len), down(y, len));
                    if x.iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) {
                        return Err(format!("fused GDN {name} differs (relative error {:.2e})", rel(&x, &y)));
                    }
                }
                eprintln!("[check] fused GDN convolution state, recurrent state and output match bit for bit");
            }
            {
                // MoE combine + residual + norm: v1 single kernel vs combine2 + post_norm
                let (t, k) = (2usize, self.hp.n_used);
                let res0 = rnd(t * HC * ne, 1.0);
                let ed = up(&rnd(t * k * ne, 1.0))?;
                let wts = up(&rnd(t * k, 1.0))?;
                let dsh = up(&rnd(t * ne, 1.0))?;
                let sg = up(&rnd(t, 1.0))?;
                let inj = up(&rnd(t * HC, 1.0))?;
                let nw = up(&rnd(HC * ne, 1.0))?;
                let mut outs = Vec::new();
                for v in 0..2 {
                    let res = up(&res0)?;
                    let xn = GpuAlloc::zero(&g.cu, t * HC * ne * 4)?;
                    let out = GpuAlloc::zero(&g.cu, t * ne * 4)?;
                    if v == 0 {
                        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (res.ptr, ed.ptr, wts.ptr, k as i32, dsh.ptr, sg.ptr, inj.ptr, nw.ptr, xn.ptr);
                        let (mut b0, mut b1, mut b2) = (ne as i32, HC as i32, self.hp.eps);
                        self.rl(r.f.moe_post_norm, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut b0), cp(&mut b1), cp(&mut b2)]);
                    } else {
                        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) = (ed.ptr, wts.ptr, k as i32, dsh.ptr, sg.ptr, out.ptr, ne as i32);
                        self.rl(r.f.moe_combine2, (((ne + 255) / 256) as u32, t as u32, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6)]);
                        let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7) = (res.ptr, out.ptr, inj.ptr, nw.ptr, xn.ptr, ne as i32, HC as i32, self.hp.eps);
                        self.rl(r.f.post_norm, ((t * HC) as u32, 1, 1), 1024, &mut [cp(&mut c0), cp(&mut c1), cp(&mut c2), cp(&mut c3), cp(&mut c4), cp(&mut c5), cp(&mut c6), cp(&mut c7), cp(&mut 0u64)]);
                    }
                    outs.push((down(&res, t * HC * ne), down(&xn, t * HC * ne)));
                }
                eprintln!("[check] moe combine+post+norm v2 vs v1: res rel {:.2e}, xn rel {:.2e}", rel(&outs[1].0, &outs[0].0), rel(&outs[1].1, &outs[0].1));
            }
            if envv("QWEN4_BENCH").is_some() {
                // microbenchmark: routed-expert kernels on real weights, 8 distinct experts vs one expert 8 times
                let api = &g.cu.api;
                let ev = || -> crate::cu::CuEvent { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e };
                let (e0, e1) = (ev(), ev());
                let (ff, ne, nx) = (self.hp.n_ff_exp, self.hp.n_embd, self.hp.n_expert);
                let mut combos: Vec<(&str, Mat, usize, usize, usize)> = Vec::new();
                for (il, l) in self.layers.iter().enumerate() {
                    for (name, m, rows, nin) in [("down", l.down_exps, ne, ff), ("gate", l.gate_exps, ff, ne)] {
                        if !combos.iter().any(|c| c.0 == name && c.1.ty == m.ty) { combos.push((name, m, rows, nin, il)); }
                    }
                }
                let tycount = |name: &str, ty: GgmlType| self.layers.iter().filter(|l| (if name == "down" { l.down_exps.ty } else { l.gate_exps.ty }) == ty).count();
                for (name, m, rows, nin, il) in combos {
                    eprintln!("[bench] layer {} {} {:?} used by {} layers", il, name, m.ty, tycount(name, m.ty));
                    let mut bytes = Vec::new();
                    for e in 0..8 { bytes.extend_from_slice(m.expert(e, rows).data); }
                    let w = GpuAlloc::from_bytes(&g.cu, &bytes)?;
                    let x = GpuAlloc::zero(&g.cu, 8 * q8b(nin))?;
                    let y = GpuAlloc::zero(&g.cu, 8 * rows * 4)?;
                    let ids: Vec<i32> = (0..8).collect();
                    let idd = GpuAlloc::from_bytes(&g.cu, unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, 32) })?;
                    let cache = g.experts.as_ref().unwrap().lock().unwrap();
                    let (cb, csz, cn) = (cache.base, cache.slot_bytes, cache.n_slots);
                    drop(cache);
                    // also place the 8 experts in far-apart slots of the real VRAM expert cache (its contents are scratch here)
                    let far: Vec<u64> = (0..8).map(|e| cb + ((e * (cn / 8) + 3) * csz) as u64).collect();
                    for e in 0..8 { g.cu.htod(far[e], m.expert(e, rows).data)?; }
                    // zero-copy: the same 8 experts in pinned, device-mapped host memory
                    let (hzc, dzc) = g.cu.alloc_pinned(bytes.len())?;
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), hzc as *mut u8, bytes.len()) };
                    for mode in [0usize, 5] {
                        let same = mode == 1;
                        let mut sl = vec![0u64; nx];
                        for e in 0..8 { sl[e] = if mode == 2 { far[e] } else { w.ptr + if same { 0 } else { (e * m.expert(0, rows).data.len()) as u64 } }; }
                        if mode >= 3 && mode < 5 { for e in 0..8 { sl[e] = far[e]; } }
                        if mode == 5 { for e in 0..8 { sl[e] = dzc + (e * m.expert(0, rows).data.len()) as u64; } }
                        let sld = GpuAlloc::from_bytes(&g.cu, unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, nx * 8) })?;
                        // mode 3: resident x/y buffers (eq8, ed); mode 4: also the resident ids/slots tables
                        if mode == 4 {
                            g.cu.htod(r.ids.ptr, unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, 32) })?;
                            g.cu.htod(r.d_slots.ptr, unsafe { std::slice::from_raw_parts(sl.as_ptr() as *const u8, nx * 8) })?;
                        }
                        let (xb, yb) = if mode == 3 || mode == 4 { (r.eq8.ptr, r.ed.ptr) } else { (x.ptr, y.ptr) };
                        let (sb, ib) = if mode == 4 { (r.d_slots.ptr, r.ids.ptr) } else { (sld.ptr, idd.ptr) };
                        for (kname, k4) in [("ids4", true)] {
                            let run = || {
                                let (mut ty, mut slp, mut ip, mut xp, mut yp) = (m.ty as i32, sb, ib, xb, yb);
                                if k4 {
                                    let (mut xe, mut ni, mut no) = (1i32, nin as i32, rows as i32);
                                    self.rl(r.f.moe_ids4, ((rows / 16) as u32, 8, 1), 128, &mut [cp(&mut ty), cp(&mut slp), cp(&mut ip), cp(&mut xp), cp(&mut yp), cp(&mut xe), cp(&mut ni), cp(&mut no), cp(&mut 0i64)]);
                                } else {
                                    let (mut xe, mut cnt, mut ni, mut no, mut nxx, mut zm) = (1i32, 8i32, nin as i32, rows as i32, nx as i32, 0i32);
                                    g.k.launch(&g.cu, g.k.moe_ids_mmvq, (((rows + 3) / 4) as u32, 8, 1), (128, 1, 1), 0, g.cu.st_main,
                                        &mut [cp(&mut ty), cp(&mut slp), cp(&mut ip), cp(&mut xp), cp(&mut yp), cp(&mut xe), cp(&mut cnt), cp(&mut ni), cp(&mut no), cp(&mut nxx), cp(&mut zm)]).unwrap();
                                }
                            };
                            run();
                            unsafe { (api.cu_event_record)(e0, g.cu.st_main) };
                            for _ in 0..50 { run(); }
                            unsafe { (api.cu_event_record)(e1, g.cu.st_main) };
                            g.cu.sync()?;
                            let mut ms = 0f32;
                            unsafe { (api.cu_event_elapsed_time)(&mut ms, e0, e1) };
                            let us = ms * 1000.0 / 50.0;
                            let mb = (8 * m.expert(0, rows).data.len()) as f64 / 1e6;
                            eprintln!("[bench] {} {:?} {:6} {}: {:7.1} us  ({:.0} GB/s of distinct-expert bytes)", name, m.ty, kname, ["distinct", "same x8 ", "cacheslot", "res x/y", "res all", "zero-copy host"][mode], us, mb / 1e3 / (us as f64 / 1e6));
                        }
                    }
                }
            }
            {
                // prefill GEMMs vs the matrix-vector kernel on real weights (layer 0 qkvz|ba Q8_0, HC down F16), 100 tokens
                let t = 100usize;
                for (name, m) in [("gemm_q8 qkvz", self.layers[0].cat_mix), ("gemm_f16 hc_down", self.layers[0].hc_attn.down)] {
                    let xs = up(&rnd(t * m.n_in, 1.0))?;
                    let xq = GpuAlloc::zero(&g.cu, t * q8b(m.n_in))?;
                    let (mut px, mut pq, mut ni, mut nr) = (xs.ptr, xq.ptr, m.n_in as i32, t as i32);
                    g.k.launch(&g.cu, g.k.quantize_q8_1, (t as u32, 1, 1), (256, 1, 1), 0, g.cu.st_main, &mut [cp(&mut px), cp(&mut pq), cp(&mut ni), cp(&mut nr)]).unwrap();
                    let y1 = GpuAlloc::zero(&g.cu, t * m.n_out * 4)?;
                    let y2 = GpuAlloc::zero(&g.cu, t * m.n_out * 4)?;
                    self.rmv(&m, xs.ptr, xq.ptr, y1.ptr, t);              // GEMM path
                    let mut c0 = 0;                                       // reference: <= 8 columns a launch
                    while c0 < t {
                        let n = (t - c0).min(8);
                        let fl = matches!(m.dev_ty, GgmlType::F16);
                        self.rmv(&m, xs.ptr + (c0 * m.n_in * 4) as u64, xq.ptr + (c0 * q8b(m.n_in)) as u64, y2.ptr + (c0 * m.n_out * 4) as u64, n);
                        let _ = fl;
                        c0 += n;
                    }
                    eprintln!("[check] {} vs matvec: rel {:.2e}", name, rel(&down(&y1, t * m.n_out), &down(&y2, t * m.n_out)));
                }
            }
            // attention kernels vs an exact CPU softmax over n cells (f16 K/V as stored)
            let (nh, nkv, hd) = (self.hp.n_head, self.hp.n_head_kv, self.hp.head_dim);
            for &n in &[200usize, 300, 700] {
                let mut rng = Rng(99 + n as u64);
                let kf: Vec<f32> = (0..n * nkv * hd).map(|_| (rng.next() * 2.0 - 1.0) * 3.0).collect();
                let vf: Vec<f32> = (0..n * nkv * hd).map(|_| rng.next() * 2.0 - 1.0).collect();
                let tt = 8usize;
                let q: Vec<f32> = (0..tt * nh * hd).map(|_| rng.next() * 2.0 - 1.0).collect();
                let qf: Vec<f32> = (0..tt * nh * 2 * hd).map(|i| if (i / hd) % 2 == 1 { 3.0 } else { 0.0 }).collect();
                let kh: Vec<u16> = kf.iter().map(|v| quant::f32_to_f16_rne(*v)).collect();
                let vh: Vec<u16> = vf.iter().map(|v| quant::f32_to_f16_rne(*v)).collect();
                let k16: Vec<f32> = kh.iter().map(|h| quant::f16_to_f32(*h)).collect();
                let v16: Vec<f32> = vh.iter().map(|h| quant::f16_to_f32(*h)).collect();
                let b = |v: &[u16]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }.to_vec();
                let bf = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
                let dk = GpuAlloc::from_bytes(&g.cu, &b(&kh))?;
                let dv = GpuAlloc::from_bytes(&g.cu, &b(&vh))?;
                let dq = GpuAlloc::from_bytes(&g.cu, &bf(&q))?;
                let dqf = GpuAlloc::from_bytes(&g.cu, &bf(&qf))?;
                let sc = GpuAlloc::new(&g.cu, tt * nh * n * 4)?;
                let dout = GpuAlloc::new(&g.cu, tt * nh * hd * 4)?;
                let scale = 1.0 / (hd as f32).sqrt();
                let mut want = vec![0.0f32; tt * nh * hd];
                for cc in 0..tt {
                let ncell = n - tt + cc + 1;
                for h in 0..nh {
                    let gk = h / (nh / nkv);
                    let qo = (cc * nh + h) * hd;
                    let sc: Vec<f64> = (0..ncell).map(|t| (0..hd).map(|i| q[qo + i] as f64 * k16[(t * nkv + gk) * hd + i] as f64).sum::<f64>() * scale as f64).collect();
                    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for i in 0..hd {
                        let a: f64 = (0..ncell).map(|t| e[t] * v16[(t * nkv + gk) * hd + i] as f64).sum::<f64>() / z;
                        want[qo + i] = (a / (1.0 + (-3.0f64).exp())) as f32;
                    }
                }
                }
                for (name, f) in [("online", r.f.attn), ("twopass", r.f.attn2p)] {
                    let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6) = (dq.ptr, dqf.ptr, dk.ptr, dv.ptr, sc.ptr, n as i32, dout.ptr);
                    let (mut d0, mut d1, mut d2, mut d3, mut d4) = ((n - tt) as i32, nh as i32, nkv as i32, hd as i32, scale);
                    let (mut x0, mut x1, mut x2, mut x3, mut x4, mut x5, mut x6) = (0u64, 0i32, 0u64, (nh * 2 * hd) as i32, 0u64, 0i32, 0i32);
                    self.rl(f, (nh as u32, tt as u32, 1), hd as u32, &mut [cp(&mut c0), cp(&mut c1), cp(&mut c2), cp(&mut c3), cp(&mut c4), cp(&mut c5), cp(&mut c6),
                        cp(&mut d0), cp(&mut d1), cp(&mut d2), cp(&mut d3), cp(&mut d4), cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4), cp(&mut x5), cp(&mut x6)]);
                    let mut got = vec![0u8; tt * nh * hd * 4];
                    g.cu.dtoh(&mut got, dout.ptr)?;
                    let got: Vec<f32> = got.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let num: f64 = got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                    let den: f64 = want.iter().map(|a| (*a as f64).powi(2)).sum();
                    eprintln!("[check] attention n={:4} {:8}: rel err {:.2e}", n, name, (num / den).sqrt());
                }
                for ns in [1usize, 4, 16] {
                    // grouped split attention + merge (qbuf = q, gates from qf, f16 cells)
                    let part = GpuAlloc::zero(&g.cu, tt * nh * ns * (hd + 2) * 4)?;
                    let (mut g0, mut g1, mut g2, mut g3) = (dq.ptr, dk.ptr, dv.ptr, part.ptr);
                    let (mut g4, mut g5, mut g6, mut g7, mut g8) = ((n - tt) as i32, nh as i32, nkv as i32, hd as i32, scale);
                    let (mut g9, mut g10, mut g11, mut g12, mut g13, mut g14) = (0u64, 0i32, 0u64, 0i32, 0i32, ns as i32);
                    let (mut z0, mut z1, mut z2) = (0u64, 0u64, 0u64);
                    self.rl(r.f.attn_g, (nkv as u32, tt as u32, ns as u32), 256, &mut [cp(&mut g0), cp(&mut g1), cp(&mut g2), cp(&mut g3), cp(&mut g4), cp(&mut g5), cp(&mut g6), cp(&mut g7), cp(&mut g8),
                        cp(&mut g9), cp(&mut g10), cp(&mut g11), cp(&mut g12), cp(&mut g13), cp(&mut g14), cp(&mut z0), cp(&mut z1), cp(&mut z2)]);
                    let (mut m0, mut m1, mut m2, mut m3, mut m4) = (part.ptr, dqf.ptr, (nh * 2 * hd) as i32, dout.ptr, 0u64);
                    let (mut m5, mut m6, mut m7, mut m8) = (nh as i32, nkv as i32, hd as i32, ns as i32);
                    self.rl(r.f.attn_merge, (nh as u32, tt as u32, 1), hd as u32, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7), cp(&mut m8)]);
                    let mut got = vec![0u8; tt * nh * hd * 4];
                    g.cu.dtoh(&mut got, dout.ptr)?;
                    let got: Vec<f32> = got.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let num: f64 = got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                    let den: f64 = want.iter().map(|a| (*a as f64).powi(2)).sum();
                    eprintln!("[check] attention n={:4} grouped split {:2}: rel err {:.2e}", n, ns, (num / den).sqrt());
                }
            }
        }
        Ok(())
    }
    fn mvj(&self, jobs: &[Job]) {
        if self.force_cpu.load(std::sync::atomic::Ordering::Relaxed) { cpu_matvec_multi(jobs) } else { mv(self.gpu.as_ref(), jobs) }
    }
    fn tr(&self, name: &str, il: usize, v: &[f32]) {
        if let Some(t) = self.trace.lock().unwrap().as_mut() {
            t.push((format!("L{:02} {}", il, name), v.to_vec()));
        }
    }
    /// Same tokens through the CPU and the GPU paths; relative error after every block.
    pub fn parity(&self, toks: &[i32]) -> Result<(), String> {
        let run = |cpu: bool| -> Result<Vec<(String, Vec<f32>)>, String> {
            self.force_cpu.store(cpu, std::sync::atomic::Ordering::Relaxed);
            *self.trace.lock().unwrap() = Some(Vec::new());
            let mut st = State::new(self);
            let lg = self.step_batch(&mut st, toks, true)?.unwrap();
            let mut t = self.trace.lock().unwrap().take().unwrap();
            t.push(("logits".into(), lg));
            Ok(t)
        };
        let a = run(true)?;
        let b = run(false)?;
        self.force_cpu.store(false, std::sync::atomic::Ordering::Relaxed);
        for ((n, x), (_, y)) in a.iter().zip(&b) {
            let num: f64 = x.iter().zip(y).map(|(p, q)| ((p - q) as f64).powi(2)).sum();
            let den: f64 = x.iter().map(|p| (*p as f64).powi(2)).sum();
            let mx = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!("[parity] {:24} rel {:.5}  max|cpu| {:.3e}", n, (num / den.max(1e-30)).sqrt(), mx);
        }
        Ok(())
    }
    fn mv1(&self, w: &Mat, x: &[f32], y: &mut [f32]) {
        assert_eq!(y.len(), w.n_out);
        mv(self.gpu.as_ref(), &[Job { w: *w, x, y: SPtr(y.as_mut_ptr()), nc: 1 }]);
    }

    fn mvb(&self, w: &Mat, x: &[f32], y: &mut [f32], t: usize) {
        let mut jobs = Vec::new();
        push_cols(&mut jobs, *w, x, y.as_mut_ptr(), t);
        self.mvj(&jobs);
    }

    /// Hyper-connection mixer for T tokens: res [T][HC*ne] -> (mixed [T][ne], inject [T][HC]).
    fn hc_mix(&self, res: &[f32], w: &HcW, t: usize) -> (Vec<f32>, Vec<f32>) {
        let ne = self.hp.n_embd;
        let hcd = HC * ne;
        let mut xn = res[..t * hcd].to_vec();
        for r in 0..t * HC {
            let h = r % HC;
            let s = &mut xn[r * ne..(r + 1) * ne];
            let inv = rms_inv(s, self.hp.eps);
            for (i, v) in s.iter_mut().enumerate() {
                *v *= inv * w.norm[h * ne + i];
            }
        }
        let nd = w.down.n_out;
        let n_lo = w.up.n_in;
        let mut lo = vec![0.0; t * nd];
        self.mvb(&w.down, &xn, &mut lo, t);
        let mut inject = vec![0.0; t * HC];
        let mut act = vec![0.0; t * n_lo];
        for c in 0..t {
            for i in 0..n_lo {
                act[c * n_lo + i] = silu(lo[c * nd + i] / HC as f32);
            }
            if nd == n_lo + HC {
                for h in 0..HC {
                    inject[c * HC + h] = lo[c * nd + n_lo + h] / HC as f32;
                }
            }
        }
        let mut gate = vec![0.0; t * hcd];
        self.mvb(&w.up, &act, &mut gate, t);
        let mut mixed = vec![0.0; t * ne];
        for c in 0..t {
            let m = &mut mixed[c * ne..(c + 1) * ne];
            for h in 0..HC {
                let o = c * hcd + h * ne;
                for i in 0..ne {
                    m[i] += xn[o + i] * sigmoid(gate[o + i]);
                }
            }
            m.iter_mut().for_each(|v| *v /= HC as f32);
        }
        (mixed, inject)
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32], t: usize) {
        let ne = self.hp.n_embd;
        for c in 0..t {
            for h in 0..HC {
                let w = 2.0 * sigmoid(inject[c * HC + h]);
                let r = &mut res[(c * HC + h) * ne..(c * HC + h + 1) * ne];
                for i in 0..ne {
                    r[i] += out[c * ne + i] * w;
                }
            }
        }
    }

    /// PLE n-gram embedding block (layer 1) for the T newest tokens of st.tokens.
    fn ple_block(&self, st: &mut State, res: &mut [f32], t: usize) -> Result<(), String> {
        let p = self.ple.as_ref().unwrap();
        let hp = &self.hp;
        let ne = hp.n_embd;
        let hcd = HC * ne;
        let nh = p.hash.head_count();
        let hl = p.hash.history_len();
        let n_all = st.tokens.len();
        let mut rows = vec![0u32; t * nh];
        for c in 0..t {
            let at = n_all - t + c;
            let prev = &st.tokens[at.saturating_sub(hl)..at];
            p.hash.rows(st.tokens[at], prev, &mut rows[c * nh..(c + 1) * nh]).map_err(|e| e.to_string())?;
        }
        let mut emb = vec![0.0; t * nh * hp.ple_dim];
        p.reader.lock().unwrap().gather(&rows, &mut emb).map_err(|e| format!("PLE gather: {}", e))?;
        let mut key = vec![0.0; t * hcd];
        let mut value = vec![0.0; t * ne];
        let mut jobs = Vec::new();
        push_cols(&mut jobs, p.key, &emb, key.as_mut_ptr(), t);
        push_cols(&mut jobs, p.value, &emb, value.as_mut_ptr(), t);
        self.mvj(&jobs);
        let grouped = |x: &mut [f32], w: &[f32]| {
            for h in 0..HC {
                rms_norm(&mut x[h * ne..(h + 1) * ne], &w[h * ne..(h + 1) * ne], hp.eps);
            }
        };
        let kern = hp.ple_conv;
        let dil = hp.ple_ngram;
        let hist = (kern - 1) * dil; // past frames kept, oldest first
        for c in 0..t {
            let key = &mut key[c * hcd..(c + 1) * hcd];
            let value = &value[c * ne..(c + 1) * ne];
            let r = &mut res[c * hcd..(c + 1) * hcd];
            grouped(key, &p.norm_key);
            let mut query = r.to_vec();
            grouped(&mut query, &p.norm_query);
            let mut gated = vec![0.0; hcd];
            for h in 0..HC {
                let s = dot(&key[h * ne..(h + 1) * ne], &query[h * ne..(h + 1) * ne]) / (ne as f32).sqrt();
                let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
                let gate = sigmoid(sgn * s.abs().max(1e-6).sqrt());
                for i in 0..ne {
                    gated[h * ne + i] = value[i] * gate;
                }
            }
            let mut normalized = gated.clone();
            grouped(&mut normalized, &p.norm_conv);
            // depthwise causal conv, dilation = ngram size: out[c] = sum_k w[c,k] * x[c, t-(K-1-k)*dil]
            for ch in 0..hcd {
                let mut acc = 0.0;
                for k in 0..kern {
                    let back = (kern - 1 - k) * dil;
                    let x = if back == 0 { normalized[ch] } else { st.ple_hist[(hist - back) * hcd + ch] };
                    acc += p.conv[ch * kern + k] * x;
                }
                r[ch] += gated[ch] + silu(acc);
            }
            st.ple_hist.copy_within(hcd.., 0);
            let last = (hist - 1) * hcd;
            st.ple_hist[last..last + hcd].copy_from_slice(&normalized);
        }
        Ok(())
    }

    fn gdn_block(&self, l: &Layer, gs: &mut GdnState, cur: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let (qkvz_w, ba_w, convw, dt, a, norm, outw) = match &l.mixer {
            Mixer::Gdn { qkvz, ba, conv, dt, a, norm, out } => (qkvz, ba, conv, dt, a, norm, out),
            _ => unreachable!(),
        };
        let d = hp.ssm_state;
        let nk = hp.ssm_groups;
        let nv = hp.ssm_vheads;
        let ch = d * (2 * nk + nv);
        let (nq, nb) = (qkvz_w.n_out, ba_w.n_out);
        let mut qkvz = vec![0.0; t * nq];
        let mut ba = vec![0.0; t * nb];
        let mut jobs = Vec::new();
        push_cols(&mut jobs, *qkvz_w, cur, qkvz.as_mut_ptr(), t);
        push_cols(&mut jobs, *ba_w, cur, ba.as_mut_ptr(), t);
        self.mvj(&jobs);
        let kc = hp.ssm_conv;
        let scale = 1.0 / (d as f32).sqrt();
        let mut o = vec![0.0; t * nv * d];
        let tr0 = Instant::now();
        for c in 0..t {
            let xq = &qkvz[c * nq..(c + 1) * nq];
            let bac = &ba[c * nb..(c + 1) * nb];
            let mut co = vec![0.0; ch];
            for i in 0..ch {
                let mut acc = convw[i * kc + kc - 1] * xq[i];
                for k in 0..kc - 1 {
                    acc += convw[i * kc + k] * gs.conv[k * ch + i];
                }
                co[i] = silu(acc);
            }
            gs.conv.copy_within(ch.., 0);
            let last = (kc - 2) * ch;
            gs.conv[last..last + ch].copy_from_slice(&xq[..ch]);
            for row in co[..2 * nk * d].chunks_exact_mut(d) {
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss + hp.eps).sqrt();
                row.iter_mut().for_each(|v| *v *= inv);
            }
            let (q, rest) = co.split_at(nk * d);
            let (k, v) = rest.split_at(nk * d);
            let z = &xq[ch..];
            let sp = SPtr(gs.s.as_mut_ptr());
            let op = SPtr(unsafe { o.as_mut_ptr().add(c * nv * d) });
            let body = |h: usize| {
                let hk = h % nk; // ggml repeats q/k heads: iq1 = iv1 % neq1
                let qh = &q[hk * d..(hk + 1) * d];
                let kh = &k[hk * d..(hk + 1) * d];
                let vh = &v[h * d..(h + 1) * d];
                let decay = (softplus(bac[nv + h] + dt[h]) * a[h]).exp();
                let beta = sigmoid(bac[h]);
                let s = unsafe { std::slice::from_raw_parts_mut(sp.get().add(h * d * d), d * d) };
                let out = unsafe { std::slice::from_raw_parts_mut(op.get().add(h * d), d) };
                for j in 0..d {
                    let row = &mut s[j * d..(j + 1) * d];
                    row.iter_mut().for_each(|x| *x *= decay);
                    let delta = (vh[j] - dot(row, kh)) * beta;
                    for i in 0..d {
                        row[i] += kh[i] * delta;
                    }
                    out[j] = dot(row, qh) * scale;
                }
                let inv = rms_inv(out, hp.eps);
                for j in 0..d {
                    out[j] = out[j] * inv * norm[j] * sigmoid(z[h * d + j]); // Qwen4: sigmoid gate, not silu
                }
            };
            let nt = n_threads();
            par(&|tid| {
                let mut h = tid;
                while h < nv {
                    body(h);
                    h += nt;
                }
            });
        }
        prof_add(7, tr0);
        let mut y = vec![0.0; t * outw.n_out];
        self.mvb(outw, &o, &mut y, t);
        y
    }

    fn rope(&self, x: &mut [f32], pos: usize) {
        let half = self.hp.n_rot / 2;
        for i in 0..half {
            let theta = pos as f32 * self.hp.rope_base.powf(-2.0 * i as f32 / self.hp.n_rot as f32);
            let (s, c) = theta.sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
    }

    fn attn_block(&self, l: &Layer, kv: &mut (Vec<f32>, Vec<f32>), cur: &[f32], pos0: usize, t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let (qw, kw, vw, ow, qn, kn) = match &l.mixer {
            Mixer::Attn { q, k, v, o, qn, kn, .. } => (q, k, v, o, qn, kn),
            _ => unreachable!(),
        };
        let hd = hp.head_dim;
        let (nh, nkv) = (hp.n_head, hp.n_head_kv);
        let (nqf, nkk) = (qw.n_out, kw.n_out);
        let mut qf = vec![0.0; t * nqf];
        let mut k = vec![0.0; t * nkk];
        let mut v = vec![0.0; t * vw.n_out];
        let mut jobs = Vec::new();
        push_cols(&mut jobs, *qw, cur, qf.as_mut_ptr(), t);
        push_cols(&mut jobs, *kw, cur, k.as_mut_ptr(), t);
        push_cols(&mut jobs, *vw, cur, v.as_mut_ptr(), t);
        self.mvj(&jobs);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; t * nh * hd];
        let ta0 = Instant::now();
        for c in 0..t {
            let pos = pos0 + c;
            let kc_ = &mut k[c * nkk..(c + 1) * nkk];
            for h in 0..nkv {
                let kh = &mut kc_[h * hd..(h + 1) * hd];
                rms_norm(kh, kn, hp.eps);
                self.rope(kh, pos);
            }
            kv.0.extend_from_slice(kc_);
            kv.1.extend_from_slice(&v[c * vw.n_out..(c + 1) * vw.n_out]);
            let n_ctx = pos + 1;
            let op = SPtr(unsafe { out.as_mut_ptr().add(c * nh * hd) });
            let (kcache, vcache) = (&kv.0, &kv.1);
            let qfc = &qf[c * nqf..(c + 1) * nqf];
            let body = |h: usize| {
                let mut qh = qfc[h * 2 * hd..h * 2 * hd + hd].to_vec();
                let gate = &qfc[h * 2 * hd + hd..(h + 1) * 2 * hd];
                rms_norm(&mut qh, qn, hp.eps);
                self.rope(&mut qh, pos);
                let g = h / (nh / nkv);
                let mut sc: Vec<f32> = (0..n_ctx).map(|s| dot(&qh, &kcache[(s * nkv + g) * hd..(s * nkv + g + 1) * hd]) * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(h * hd), hd) };
                for s in 0..n_ctx {
                    let p = sc[s] / sum;
                    let vr = &vcache[(s * nkv + g) * hd..(s * nkv + g + 1) * hd];
                    for i in 0..hd {
                        o[i] += p * vr[i];
                    }
                }
                for i in 0..hd {
                    o[i] *= sigmoid(gate[i]);
                }
            };
            let nt = n_threads();
            par(&|tid| {
                let mut h = tid;
                while h < nh {
                    body(h);
                    h += nt;
                }
            });
        }
        prof_add(8, ta0);
        let mut y = vec![0.0; t * ow.n_out];
        self.mvb(ow, &out, &mut y, t);
        y
    }

    fn moe_block(&self, il: usize, l: &Layer, cur: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let ne = hp.n_embd;
        let ff = hp.n_ff_exp;
        let nx = hp.n_expert;
        let mut logits = vec![0.0; t * nx];
        self.mvb(&l.gate_inp, cur, &mut logits, t);
        // per token: softmax over all experts, top n_used, renormalised weights
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); nx];
        for c in 0..t {
            let lg = &logits[c * nx..(c + 1) * nx];
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let probs: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
            let mut idx: Vec<usize> = (0..nx).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(hp.n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum();
            for &e in &idx {
                by_expert[e].push((c, probs[e] / wsum));
            }
        }
        let used: Vec<usize> = (0..nx).filter(|&e| !by_expert[e].is_empty()).collect();
        let mut ex: Vec<(Mat, Mat, Mat)> = used.iter().map(|&e| (l.gate_exps.expert(e, ff), l.up_exps.expert(e, ff), l.down_exps.expert(e, ne))).collect();
        let tu = Instant::now();
        if let Some((g, c)) = self.gpu.as_ref().and_then(|g| g.experts.as_ref().map(|c| (g, c))) {
            let mut c = c.lock().unwrap();
            let mut miss: Vec<(usize, u64)> = Vec::new(); // (index into used, device slot)
            for (s, &e) in used.iter().enumerate() {
                let (gm, um, dm) = &mut ex[s];
                let (p, fill) = c.slot(il, e);
                gm.dev = p;
                um.dev = p + gm.data.len() as u64;
                dm.dev = p + (gm.data.len() + um.data.len()) as u64;
                if fill {
                    miss.push((s, p));
                }
            }
            drop(c);
            // copy the missing experts out of the file mapping in parallel (page faults overlap), then DMA
            let sz = |s: usize| ex[s].0.data.len() + ex[s].1.data.len() + ex[s].2.data.len();
            let mut i0 = 0;
            while i0 < miss.len() {
                let mut i1 = i0;
                let mut bytes = 0;
                while i1 < miss.len() && bytes + sz(miss[i1].0) <= STAGE_BYTES {
                    bytes += sz(miss[i1].0);
                    i1 += 1;
                }
                let batch = &miss[i0..i1];
                let mut offs = Vec::with_capacity(batch.len());
                let mut o = 0;
                for &(s, _) in batch {
                    offs.push(o);
                    o += sz(s);
                }
                let hs = SPtr(g.hstage as *mut f32);
                let nt = n_threads();
                let ex_ref = &ex;
                par(&|tid| {
                    let mut k = tid;
                    while k < batch.len() {
                        let s = batch[k].0;
                        let mut dst = unsafe { (hs.get() as *mut u8).add(offs[k]) };
                        for part in [ex_ref[s].0.data, ex_ref[s].1.data, ex_ref[s].2.data] {
                            unsafe {
                                std::ptr::copy_nonoverlapping(part.as_ptr(), dst, part.len());
                                dst = dst.add(part.len());
                            }
                        }
                        k += nt;
                    }
                });
                for (k, &(s, p)) in batch.iter().enumerate() {
                    let src = unsafe { std::slice::from_raw_parts((g.hstage as *const u8).add(offs[k]), sz(s)) };
                    g.cu.htod_async(p, src, g.cu.st_main).unwrap();
                }
                if i1 < miss.len() {
                    g.cu.sync().unwrap(); // staging is reused by the next batch
                }
                i0 = i1;
            }
        }
        prof_add(4, tu);
        // gather each expert's token columns
        let xs: Vec<Vec<f32>> = used.iter().map(|&e| by_expert[e].iter().flat_map(|&(c, _)| cur[c * ne..(c + 1) * ne].iter().cloned()).collect()).collect();
        let mut gu: Vec<(Vec<f32>, Vec<f32>)> = used.iter().map(|&e| (vec![0.0; by_expert[e].len() * ff], vec![0.0; by_expert[e].len() * ff])).collect();
        let mut gsh = vec![0.0; t * ff];
        let mut ush = vec![0.0; t * ff];
        let mut jobs = Vec::new();
        for (s, &e) in used.iter().enumerate() {
            let n = by_expert[e].len();
            let (gp, up) = (gu[s].0.as_mut_ptr(), gu[s].1.as_mut_ptr());
            push_cols(&mut jobs, ex[s].0, &xs[s], gp, n);
            push_cols(&mut jobs, ex[s].1, &xs[s], up, n);
        }
        push_cols(&mut jobs, l.gate_sh, cur, gsh.as_mut_ptr(), t);
        push_cols(&mut jobs, l.up_sh, cur, ush.as_mut_ptr(), t);
        self.mvj(&jobs);
        drop(jobs);
        let acts: Vec<Vec<f32>> = gu.iter().map(|(g, u)| g.iter().zip(u).map(|(a, b)| silu(*a) * b).collect()).collect();
        let act_sh: Vec<f32> = gsh.iter().zip(&ush).map(|(a, b)| silu(*a) * b).collect();
        let mut ds: Vec<Vec<f32>> = used.iter().map(|&e| vec![0.0; by_expert[e].len() * ne]).collect();
        let mut dsh = vec![0.0; t * ne];
        let mut jobs = Vec::new();
        for (s, &e) in used.iter().enumerate() {
            let n = by_expert[e].len();
            let dp = ds[s].as_mut_ptr();
            push_cols(&mut jobs, ex[s].2, &acts[s], dp, n);
        }
        push_cols(&mut jobs, l.down_sh, &act_sh, dsh.as_mut_ptr(), t);
        self.mvj(&jobs);
        drop(jobs);
        let mut out = vec![0.0; t * ne];
        for (s, &e) in used.iter().enumerate() {
            for (j, &(c, w)) in by_expert[e].iter().enumerate() {
                for i in 0..ne {
                    out[c * ne + i] += w * ds[s][j * ne + i];
                }
            }
        }
        for c in 0..t {
            let sg = sigmoid(dot(&l.gate_inp_sh, &cur[c * ne..(c + 1) * ne]));
            for i in 0..ne {
                out[c * ne + i] += sg * dsh[c * ne + i];
            }
        }
        out
    }

    /// Feed up to 8 tokens at once; returns the last token's logits when `want_logits`.
    pub fn step_batch(&self, st: &mut State, toks: &[i32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let hp = &self.hp;
        let ne = hp.n_embd;
        let hcd = HC * ne;
        let t = toks.len();
        assert!(t >= 1 && t <= 8);
        st.tokens.extend_from_slice(toks);
        let mut res = vec![0.0; t * hcd];
        let mut emb = vec![0.0; ne];
        for (c, &tk) in toks.iter().enumerate() {
            self.tok_embd.row(tk as usize, &mut emb);
            for h in 0..HC {
                res[c * hcd + h * ne..c * hcd + (h + 1) * ne].copy_from_slice(&emb);
            }
        }
        for il in 0..hp.n_layer {
            if Some(il) == hp.ple_layer {
                let t0 = Instant::now();
                self.ple_block(st, &mut res, t)?;
                prof_add(5, t0);
            }
            let l = &self.layers[il];
            let t0 = Instant::now();
            let (mixed, inject) = self.hc_mix(&res, &l.hc_attn, t);
            prof_add(0, t0);
            self.tr("attn_in", il, &mixed);
            let t0 = Instant::now();
            let out = if hp.recr[il] {
                let gs = st.gdn[il].as_mut().unwrap();
                self.gdn_block(l, gs, &mixed, t)
            } else {
                let mut kv = std::mem::take(&mut st.kv[il]);
                let y = self.attn_block(l, &mut kv, &mixed, st.pos, t);
                st.kv[il] = kv;
                y
            };
            prof_add(if hp.recr[il] { 1 } else { 2 }, t0);
            self.tr(if hp.recr[il] { "gdn_out" } else { "attn_out" }, il, &out);
            self.hc_combine(&mut res, &out, &inject, t);
            let t0 = Instant::now();
            let (mixed, inject) = self.hc_mix(&res, &l.hc_ffn, t);
            prof_add(0, t0);
            self.tr("ffn_in", il, &mixed);
            let t0 = Instant::now();
            let out = self.moe_block(il, l, &mixed, t);
            prof_add(3, t0);
            self.tr("moe_out", il, &out);
            self.hc_combine(&mut res, &out, &inject, t);
            self.tr("res", il, &res);
        }
        st.pos += t;
        st.res.copy_from_slice(&res[(t - 1) * hcd..]);
        if !want_logits {
            return Ok(None);
        }
        let t0 = Instant::now();
        let (mixed, _) = self.hc_mix(&st.res, &self.head, 1);
        let mut logits = vec![0.0; self.output.n_out];
        self.mvb(&self.output, &mixed, &mut logits, 1);
        prof_add(6, t0);
        Ok(Some(logits))
    }

    pub fn step(&self, st: &mut State, token: i32, want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        self.step_batch(st, &[token], want_logits)
    }
}

// ---------------------------------------------------------------- CLI

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

const TOPK: usize = 32;
const TOPK_TAG: u32 = 0x7fc0_beef;
/// The k best (index, logit) of a logits row, descending: either a full row, or the GPU's compact top-K row
/// [tag, idx x K (bits), logit x K]
fn cands(v: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    if v.len() == 1 + 2 * TOPK && v[0].to_bits() == TOPK_TAG {
        let k = k.min(TOPK);
        let idx: Vec<usize> = (0..k).map(|j| v[1 + j].to_bits() as usize).collect();
        let val: Vec<f32> = (0..k).map(|j| v[1 + TOPK + j]).collect();
        return (idx, val);
    }
    let idx = top_k_idx(v, k);
    let val = idx.iter().map(|&i| v[i]).collect();
    (idx, val)
}

/// Indices of the k largest logits, sorted descending. Exact: only logits within `w` of the max can be in the top k
/// when at least k of them are; otherwise widen, and finally fall back to a full selection (248K entries cost ~1 ms).
fn top_k_idx(logits: &[f32], top_k: usize) -> Vec<usize> {
    let k = top_k.min(logits.len()).max(1);
    let m = logits.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    let mut idx: Vec<usize> = Vec::new();
    for w in [8.0f32, 24.0] {
        idx.clear();
        let th = m - w;
        for (i, &v) in logits.iter().enumerate() {
            if v >= th {
                idx.push(i);
            }
        }
        if idx.len() >= k {
            break;
        }
    }
    if idx.len() < k || !m.is_finite() {
        idx = (0..logits.len()).collect();
    }
    if idx.len() > k {
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(k);
    }
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx
}

/// Set for the length of one request that needs the whole logits row: a penalty has to reach the tokens outside the
/// GPU's compact top-K row, and a `top_k` above `TOPK` needs more candidates than the row holds. `head_logits_n` reads
/// it next to QWEN4_FULL_LOGITS; `FullRow` clears it again on every exit path. One request is served at a time, so a
/// process-wide flag is enough.
static FULL_ROW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn full_row() -> bool {
    FULL_ROW.load(std::sync::atomic::Ordering::Relaxed)
}

/// Puts `FULL_ROW` back to the value it had before the request (it is set in `serve_generate`, which returns from
/// several places, so the restore rides on `Drop`).
struct FullRow(bool);

impl FullRow {
    fn set(on: bool) -> FullRow {
        FullRow(FULL_ROW.swap(on, std::sync::atomic::Ordering::Relaxed))
    }
}

impl Drop for FullRow {
    fn drop(&mut self) {
        FULL_ROW.store(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Per-request sampling controls (issue #96). The `Default` is the sampler as it was before: top_k 20, top_p 0.95,
/// greedy temperature, no penalty. The order is penalties on the logits, top-k, temperature, min-p, top-p, draw.
/// With every penalty at its default `penalised` returns `None`, so the logits are read as they are (no copy, no
/// arithmetic) and the tokens stay bit-identical to the pre-change sampler for the same seed.
#[derive(Clone, Copy)]
pub struct Sampling {
    pub temp: f32,              // 0 = greedy
    pub top_k: usize,           // candidates kept before min-p/top-p
    pub top_p: f32,
    pub min_p: f32,             // 0 = keep every candidate
    pub repeat_penalty: f32,    // 1 = off
    pub presence_penalty: f32,  // 0 = off
    pub frequency_penalty: f32, // 0 = off
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temp: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0, repeat_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0 }
    }
}

impl Sampling {
    /// Temperature, top-k and top-p given, every penalty at its default (the command-line path).
    fn plain(temp: f32, top_k: usize, top_p: f32) -> Sampling {
        Sampling { temp, top_k, top_p, ..Sampling::default() }
    }

    /// Any penalty set: the logits then need the counts of `Counts` and the whole row (see `FULL_ROW`).
    fn penalises(&self) -> bool {
        self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    /// How many of the front entries of a normalised, logit-descending candidate list survive min_p: those whose
    /// probability is at least `min_p` times the best one. Every entry at `min_p == 0` (no arithmetic at the default).
    fn min_p_keep(&self, p: &[f32]) -> usize {
        if self.min_p <= 0.0 {
            return p.len();
        }
        let cut = self.min_p * p[0];
        p.iter().position(|&v| v < cut).unwrap_or(p.len()).max(1)
    }
}

/// The context counts of one request for the penalties: one `u32` per token id (0 = not in the context) plus the
/// context tokens counted so far, in order. `sync` moves the counts to a context slice in O(difference) — the decode
/// loops only ever extend the context, and the MTP verify row asks for the prefix without the draft it just appended,
/// so a token costs one increment and at most one decrement instead of a walk over the whole context. `None` (no
/// allocation at all) until a request sets a penalty.
struct Counts {
    n: Vec<u32>,
    seen: Vec<i32>,
}

impl Counts {
    /// `vocab` counts with `ctx` (the prompt) already in them.
    fn new(vocab: usize, ctx: &[i32]) -> Counts {
        let mut c = Counts { n: vec![0u32; vocab], seen: Vec::with_capacity(ctx.len()) };
        c.sync(ctx);
        c
    }

    /// Make the counted tokens equal `ctx`: drop the tail while the counted list is longer, append while it is shorter.
    fn sync(&mut self, ctx: &[i32]) {
        while self.seen.len() > ctx.len() {
            if let Some(t) = self.seen.pop() {
                self.bump(t, false);
            }
        }
        while self.seen.len() < ctx.len() {
            let t = ctx[self.seen.len()];
            self.seen.push(t);
            self.bump(t, true);
        }
    }

    fn bump(&mut self, t: i32, up: bool) {
        if t < 0 {
            return;
        }
        let i = t as usize;
        if i >= self.n.len() {
            self.n.resize(i + 1, 0);
        }
        let cur = self.n[i];
        self.n[i] = if up { cur.saturating_add(1) } else { cur.saturating_sub(1) };
    }

    /// Occurrences of token `i` in the counted context.
    fn at(&self, i: usize) -> u32 {
        self.n.get(i).copied().unwrap_or(0)
    }
}

/// `logits` with the penalties of `sp` applied to the tokens of the context `ctx` (the prompt plus the tokens generated
/// so far): repeat_penalty divides a positive logit and multiplies a negative one, presence_penalty is subtracted once
/// for a token that occurs, frequency_penalty once per occurrence. `None` when no penalty is set: the caller then reads
/// `logits` as it is. `cnt` is the request's count array, built here on the first penalised token and only ever moved
/// to `ctx` by the difference; a compact top-K row is handled too, but with a penalty set the row is the whole
/// vocabulary (see `FULL_ROW`), so every context token can be reached.
fn penalised(logits: &[f32], sp: &Sampling, ctx: &[i32], cnt: &mut Option<Counts>) -> Option<Vec<f32>> {
    if !sp.penalises() {
        return None;
    }
    if cnt.is_none() {
        *cnt = Some(Counts::new(logits.len(), ctx));
    }
    let c = cnt.as_mut().unwrap();
    c.sync(ctx);
    let mut row = logits.to_vec();
    let pen = |l: f32, n: u32| {
        let mut v = l;
        if sp.repeat_penalty != 1.0 {
            v = if v > 0.0 { v / sp.repeat_penalty } else { v * sp.repeat_penalty };
        }
        if sp.presence_penalty != 0.0 {
            v -= sp.presence_penalty;
        }
        if sp.frequency_penalty != 0.0 {
            v -= sp.frequency_penalty * n as f32;
        }
        v
    };
    if row.len() == 1 + 2 * TOPK && row[0].to_bits() == TOPK_TAG {
        // compact row: [tag, idx x K (bits), logit x K]. The penalties move the candidates against each other, and
        // the sampler reads the row as sorted by its logit: sort the K candidates again (ties by token id)
        let mut pairs: Vec<(usize, f32)> = (0..TOPK)
            .map(|j| {
                let t = row[1 + j].to_bits() as usize;
                let v = row[1 + TOPK + j];
                let n = c.at(t);
                (t, if n != 0 { pen(v, n) } else { v })
            })
            .collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
        for (j, &(t, v)) in pairs.iter().enumerate() {
            row[1 + j] = f32::from_bits(t as u32);
            row[1 + TOPK + j] = v;
        }
    } else {
        // full row: one pass over it, the count array read alongside (0 = the token is not in the context)
        for i in 0..row.len() {
            let n = c.at(i);
            if n != 0 {
                let v = pen(row[i], n);
                row[i] = v;
            }
        }
    }
    Some(row)
}

fn sample(logits: &[f32], sp: &Sampling, ctx: &[i32], cnt: &mut Option<Counts>, rng: &mut Rng) -> i32 {
    let pen = penalised(logits, sp, ctx, cnt);
    let logits: &[f32] = pen.as_deref().unwrap_or(logits);
    if sp.temp <= 0.0 {
        return cands(logits, 1).0[0] as i32;
    }
    let (idx, lv) = cands(logits, sp.top_k.max(1));
    let mx = lv[0];
    let mut p: Vec<f32> = lv.iter().map(|&l| ((l - mx) / sp.temp).exp()).collect();
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let nmax = sp.min_p_keep(&p);
    let mut cum = 0.0;
    let mut n = nmax;
    for (i, v) in p.iter().enumerate().take(nmax) {
        cum += v;
        if cum >= sp.top_p {
            n = i + 1;
            break;
        }
    }
    let tot: f32 = p[..n].iter().sum();
    let mut r = rng.next() * tot;
    for i in 0..n {
        r -= p[i];
        if r <= 0.0 {
            return idx[i] as i32;
        }
    }
    idx[n - 1] as i32
}

/// Speculative check of a greedy draft d against the target logits. Greedy: accept iff argmax == d.
/// Sampling: accept with the target probability of d — the same penalties, top-k, min-p, top-p and temperature as
/// `sample`, so the check and the draw use one distribution — and on rejection draw from the target with d removed.
/// Either way the output follows the target distribution.
fn spec_accept(logits: &[f32], d: i32, sp: &Sampling, ctx: &[i32], cnt: &mut Option<Counts>, rng: &mut Rng) -> (bool, i32) {
    let pen = penalised(logits, sp, ctx, cnt);
    let logits: &[f32] = pen.as_deref().unwrap_or(logits);
    if sp.temp <= 0.0 {
        let y = cands(logits, 1).0[0] as i32;
        return (y == d, y);
    }
    let (mut idx, lv) = cands(logits, sp.top_k.max(1));
    let mx = lv[0];
    let mut pr: Vec<f32> = lv.iter().map(|&l| ((l - mx) / sp.temp).exp()).collect();
    let sm: f32 = pr.iter().sum();
    pr.iter_mut().for_each(|v| *v /= sm);
    let nmax = sp.min_p_keep(&pr);
    let mut cum = 0.0;
    let mut n = nmax;
    for (i, v) in pr.iter().enumerate().take(nmax) {
        cum += v;
        if cum >= sp.top_p { n = i + 1; break; }
    }
    idx.truncate(n);
    pr.truncate(n);
    let tot: f32 = pr.iter().sum();
    pr.iter_mut().for_each(|v| *v /= tot);
    let pd = idx.iter().position(|&i| i as i32 == d).map(|k| pr[k]).unwrap_or(0.0);
    if rng.next() < pd {
        return (true, d);
    }
    let rest: f32 = 1.0 - pd;
    let mut r = rng.next() * rest;
    for (k, &i) in idx.iter().enumerate() {
        if i as i32 == d { continue; }
        r -= pr[k];
        if r <= 0.0 { return (false, i as i32); }
    }
    let last = idx.iter().rev().find(|&&i| i as i32 != d).copied().unwrap_or(idx[0]);
    (false, last as i32)
}

/// The top-1 probability of a draft logits row as the call returns it (issue #120's early stop): the softmax over the
/// candidates the row holds — the whole vocabulary for a full row, the GPU's compact row's K best entries otherwise —
/// at the temperature the logits come with (none: the draft is greedy). The draft's token is the row's best entry.
fn top1_prob(row: &[f32]) -> f32 {
    let lv: &[f32] = if row.len() == 1 + 2 * TOPK && row[0].to_bits() == TOPK_TAG { &row[1 + TOPK..] } else { row };
    let mx = lv.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    if !mx.is_finite() {
        return 0.0;
    }
    let sum: f32 = lv.iter().map(|&l| (l - mx).exp()).sum();
    if sum > 0.0 { 1.0 / sum } else { 0.0 }
}

/// The acceptance walk of a verify window (issue #120): `rows` holds `drafts.len() + 1` logits rows of `w` values each,
/// row i checks `drafts[i]` against the target, and `ctx` is the token list with the whole window appended — row i reads
/// the prefix that ends at the row's own token, `ctx[..len - (k - i)]`, so the penalties see the tokens before it only.
/// The first rejection ends the walk: it returns the drafts accepted and the target's token at that position (`None`
/// when every draft was accepted and the target's next token is a sample from the last row).
fn window_accept(rows: &[f32], w: usize, drafts: &[i32], sp: &Sampling, ctx: &[i32], cnt: &mut Option<Counts>, rng: &mut Rng) -> (usize, Option<i32>) {
    let k = drafts.len();
    debug_assert!(rows.len() >= k * w && w > 0, "row k, the token after the window, is the caller's");
    for i in 0..k {
        let end = ctx.len().saturating_sub(k - i);
        let (ok, y) = spec_accept(&rows[i * w..(i + 1) * w], drafts[i], sp, &ctx[..end], cnt, rng);
        if !ok {
            return (i, Some(y));
        }
    }
    (k, None)
}

/// The acceptance of each draft position of a chained-draft run, as the `MTP:` line prints it:
/// `80/102 (78%), 15/38 (39%)` — accepted over tested, position by position (issue #120).
fn mtp_pos_line(by_pos: &[(usize, usize)]) -> String {
    let mut s = String::new();
    for (i, &(tested, acc)) in by_pos.iter().enumerate() {
        if tested == 0 {
            break;
        }
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("{}/{} ({:.0}%)", acc, tested, 100.0 * acc as f64 / tested as f64));
    }
    s
}

/// Counters of the chained-draft step (issue #120): every draft position a window tested, the totals the server
/// returns, and the wall time of the three parts of a step. With `QWEN4_COMMIT`: the commits that replayed rows.
struct MtpStats {
    drafted: usize,
    accepted: usize,
    by_pos: Vec<(usize, usize)>, // (tested, accepted) per draft position
    t_verify: f64,
    t_draft: f64,
    t_rollback: f64,
    steps: usize,
    commits: usize,    // steps whose commit ran the kept rows again (a draft was rejected)
    commit_rows: usize, // the rows they ran
}

impl MtpStats {
    fn new(drafts: usize) -> MtpStats {
        MtpStats { drafted: 0, accepted: 0, by_pos: vec![(0, 0); drafts.max(1)], t_verify: 0.0, t_draft: 0.0, t_rollback: 0.0, steps: 0, commits: 0, commit_rows: 0 }
    }
}

/// The part of the `MTP:` line that names the commits (`QWEN4_COMMIT` on only): `; commit replayed 12 steps (25 rows)`.
fn mtp_commit_line(commit: bool, stats: &MtpStats) -> String {
    if commit { format!("; commit replayed {} steps ({} rows)", stats.commits, stats.commit_rows) } else { String::new() }
}

/// `QWEN4_GEN_IDS` (a command-line run): every token the run generates is collected, and its end prints them with an
/// FNV-1a over their bits. Two runs with the same count and hash generated the same tokens (a greedy parity check).
static GEN_IDS: Mutex<Vec<i32>> = Mutex::new(Vec::new());
fn gen_ids_on() -> bool { envv("QWEN4_GEN_IDS").is_some() }
fn gen_id(id: i32) {
    if gen_ids_on() {
        GEN_IDS.lock().unwrap().push(id);
    }
}
fn ids_hash(ids: &[i32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}
/// The line a run prints under `QWEN4_GEN_IDS`.
fn gen_ids_line(ids: &[i32]) -> String {
    format!("[qwen4] generated {} ids, hash {:016x}: {}", ids.len(), ids_hash(ids), ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "))
}

/// What one chained step committed (issue #120): the tokens to emit in order — the certain token and the drafts the
/// window accepted — the next certain token (not yet through the model) and the next step's first draft.
struct MtpStep {
    emit: Vec<i32>,
    next_x: i32,
    next_d: i32,
    /// the context had no room for the window: `emit` holds the certain token only and the run stops
    stop: bool,
}

/// strata8gb --qwen4 <model.gguf> [--prompt TEXT] [--raw] [-n N] [--temp T] [--threads N] [--top 5]
/// --warm-ptx compiles the CUDA kernels into the PTX cache and exits before any model file is opened (issue #81).
pub fn cli(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut prompt = String::from("Write one short paragraph about the ocean.");
    let mut raw = false;
    let mut n_gen = 64usize;
    let mut temp = 0.0f32;
    let mut top_show = 0usize;
    let mut think = false;
    let mut use_gpu = true;
    let mut cache_gb = 4.2f64;
    let mut cache_set = false;
    let mut host_gb = 8.0f64;
    let mut check = false;
    let mut batch = 8usize;
    let mut parity = false;
    let mut hc_f16 = true;
    let mut fast = true;
    let mut dense = false;
    let mut kv_fmt = (0i32, 0i32);
    let mut kv_host = false;
    let mut kv_vram = false;
    let mut use_mtp = false;
    let mut max_ctx = 16384usize;
    let mut chunk = 512usize;
    let mut chunk_set = false;
    let mut vram_limit_gb = 0.0f64;
    let mut ram_limit_gb = 0.0f64;
    let mut ram_keep_free_gb: Option<f64> = None;
    let mut idle_ram_release_s: Option<u64> = None;
    let mut prompt_cache: Option<String> = None;
    let mut pc_prefix = 0usize; // save the state after this many prompt tokens (0: the whole prompt)
    let mut warm = false;
    // --serve: OpenAI-compatible HTTP server (src/qwen4_serve.rs) with the full --ctx allocated up front
    let (mut serve, mut host, mut port, mut api_key) = (false, "127.0.0.1".to_string(), 8092u16, String::new());
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("{} needs a value", a))
        };
        match a {
            "--prompt" | "-p" => prompt = val()?,
            "--prompt-file" => prompt = std::fs::read_to_string(val()?).map_err(|e| format!("prompt file: {}", e))?.trim().to_string(),
            "--raw" => raw = true,
            "--think" => think = true,
            "--cpu" => use_gpu = false,
            "--check" => check = true,
            "--parity" => parity = true,
            "--hc-q8" => hc_f16 = false,
            "--fast" => fast = true,
            "--slow" => fast = false,
            "--dense-attn" => dense = true,
            "--kv-host" => kv_host = true,
            "--kv-vram" => kv_vram = true,
            "--no-mtp" => use_mtp = false,
            "--mtp" => use_mtp = true,
            "--mtp-drafts" => {
                let n: usize = val()?.parse().map_err(|_| "bad --mtp-drafts")?;
                if n < 1 || n > SNAP_ROWS_MAX { return Err(format!("--mtp-drafts {}: use 1 to {}", n, SNAP_ROWS_MAX)); }
                mtp_drafts_set(n);
            }
            "--serve" => serve = true,
            "--warm-ptx" => warm = true,
            "--host" => host = val()?,
            "--port" => port = val()?.parse().map_err(|_| "bad --port")?,
            "--api-key" => api_key = val()?,
            "--kv" => {
                kv_fmt = match val()?.as_str() {
                    "f16" => (0, 0), "fp8" => (1, 1), "q8_0" => (2, 2), "q4_0" => (3, 3), "k8v4" => (2, 3), "nvfp4c" => (4, 4),
                    other => return Err(format!("--kv {}: use f16, fp8, q8_0, q4_0, k8v4 or nvfp4c", other)),
                }
            }
            "--ctx" => max_ctx = val()?.parse().map_err(|_| "bad --ctx")?,
            "--chunk" => { chunk = val()?.parse().map_err(|_| "bad --chunk")?; chunk_set = true; }
            "--vram-limit-gb" => vram_limit_gb = val()?.parse().map_err(|_| "bad --vram-limit-gb")?,
            "--ram-limit-gb" => ram_limit_gb = val()?.parse().map_err(|_| "bad --ram-limit-gb")?,
            "--ram-keep-free-gb" => ram_keep_free_gb = Some(val()?.parse().map_err(|_| "bad --ram-keep-free-gb")?),
            "--idle-ram-release-s" => idle_ram_release_s = Some(val()?.parse().map_err(|_| "bad --idle-ram-release-s")?),
            "--prompt-cache" => prompt_cache = Some(val()?.to_string()),
            "--prompt-cache-prefix" => pc_prefix = val()?.parse().map_err(|_| "bad --prompt-cache-prefix")?,
            "--batch" => batch = val()?.parse::<usize>().map_err(|_| "bad --batch")?.clamp(1, 8),
            "--expert-cache-gb" => { cache_gb = val()?.parse().map_err(|_| "bad --expert-cache-gb")?; cache_set = true; }
            "--host-cache-gb" => host_gb = val()?.parse().map_err(|_| "bad --host-cache-gb")?,
            "-n" | "--n-predict" => n_gen = val()?.parse().map_err(|_| "bad -n")?,
            "--temp" => temp = val()?.parse().map_err(|_| "bad --temp")?,
            "--threads" => {
                let n: usize = val()?.parse().map_err(|_| "bad --threads")?;
                let _ = N_THREADS.set(n);
            }
            "--top" => top_show = val()?.parse().map_err(|_| "bad --top")?,
            _ if model_path.is_none() && !a.starts_with('-') => model_path = Some(PathBuf::from(a)),
            _ => return Err(format!("unknown qwen4 argument {}", a)),
        }
        i += 1;
    }
    // --warm-ptx (issue #81): the kernels of the cache, then the end of the program, before any model file is opened
    if warm { return crate::warm_ptx(); }
    // QWEN4_MTP_DRAFTS overrides --mtp-drafts, so one binary can be swept (issue #120); 1 to 7 as the flag
    if let Some(v) = envv("QWEN4_MTP_DRAFTS") {
        let n: usize = v.trim().parse().map_err(|_| format!("QWEN4_MTP_DRAFTS {}: use 1 to {}", v, SNAP_ROWS_MAX))?;
        if n < 1 || n > SNAP_ROWS_MAX { return Err(format!("QWEN4_MTP_DRAFTS {}: use 1 to {}", v, SNAP_ROWS_MAX)); }
        mtp_drafts_set(n);
    }
    let path = model_path.ok_or("usage: strata8gb --qwen4 <model.gguf> [--prompt TEXT] [-n N] [--temp T]")?;
    let ram_keep_free_gb = ram_keep_free_gb.unwrap_or(if ram_limit_gb > 0.0 { 4.0 } else { 0.0 });
    let idle_ram_release_s = idle_ram_release_s.unwrap_or(if serve && ram_limit_gb > 0.0 { 120 } else { 0 });
    if ram_limit_gb > 0.0 && envv("QWEN4_PLE_CACHE_ROWS").is_none() {
        let cap_bytes = ((256usize << 20).min(((ram_limit_gb * 1e9) as usize) / 16)) as usize;
        let rows_cap = (cap_bytes / 640).max(16_384);
        if rows_cap < 262_144 {
            unsafe { std::env::set_var("QWEN4_PLE_CACHE_ROWS", rows_cap.to_string()) };
        }
    }
    let t0 = Instant::now();
    let g = GgufFile::open(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut model = Model::load(&g, &path)?;
    model.dense_attn = dense;
    model.kv_fmt = kv_fmt;
    let text = if raw {
        prompt.clone()
    } else {
        let effort = if think { "high" } else { "off" };
        let tail = if think { "<think>" } else { "<think></think>" };
        format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}", effort, prompt, tail)
    };
    let ids = tok.encode(&text, true)?;
    // K/V for the cells this run can use (prompt + generation), up to --ctx: a 1M --ctx with a short prompt does not
    // pin gigabytes of host RAM the expert pages need
    let ctx_req = max_ctx;
    let max_ctx = if serve || envv("QWEN4_CTX_FULL").is_some() { max_ctx } else { max_ctx.min(((ids.len() + n_gen + 256 + 4095) / 4096 * 4096).max(16384)) };
    if max_ctx < ctx_req { eprintln!("[qwen4] K/V for {} cells (prompt {} + {} new; --ctx {})", max_ctx, ids.len(), n_gen, ctx_req); }
    // past 16K cells K/V live in pinned host RAM: the VRAM block cache (decode) and per-layer staging (prefill) keep
    // them fast, and the expert cache keeps its full size
    if max_ctx > 16384 && !kv_vram { kv_host = true; }
    if use_gpu && fast && !cache_set {
        // VRAM budget: 4.2 GB of experts fits next to a 16K f16 KV cache. A longer context or MTP takes its VRAM
        // from the expert cache: an oversubscribed card pages under WDDM and runs several times slower.
        let hp = &model.hp;
        let hb = |f: i32| match f { 0 => hp.head_dim * 2, 1 => hp.head_dim, 2 => hp.head_dim / 32 * 34, 4 => hp.head_dim / 16 * 10, _ => hp.head_dim / 32 * 18 };
        let n_attn = (0..hp.n_layer).filter(|&il| !hp.recr[il]).count();
        let kv = |ctx: usize, host: bool| -> f64 {
            let cells = if host { 0 } else { ctx * hp.n_head_kv * (hb(kv_fmt.0) + hb(kv_fmt.1)) };
            // host K/V: the VRAM block cache and its tables instead
            let kvc = if host {
                let c = envv("QWEN4_KVC").and_then(|v| v.parse::<usize>().ok()).unwrap_or(4096);
                c * hp.kpool * hp.n_head_kv * (hb(kv_fmt.0) + hb(kv_fmt.1)) + (ctx / hp.kpool.max(1) + 2) * 8 + c * 12
            } else { 0 };
            (n_attn * (cells + kvc + (ctx / hp.kpool.max(1) + 1) * hp.idx_dim * 2)) as f64 / 1e9
        };
        let extra_conv = if envv("QWEN4_GDN_FUSE").as_deref() != Some("0") {
            let ch = hp.ssm_state * (2 * hp.ssm_groups + hp.ssm_vheads);
            let layers = hp.n_layer - n_attn + usize::from(use_mtp);
            (layers * 3 * ch * 4) as f64 / 1e9
        } else { 0.0 };
        // the MTP share: the block's K/V, its 96-slot expert cache and the verify window's snapshots. A step that drafts
        // D tokens keeps one recurrent state a draft, and the one-draft path already held one of those rows (0.5 GB).
        // With QWEN4_COMMIT the window keeps that one row, the state before it, and the rows of its replay instead.
        let mtp_take = if use_mtp {
            let (row, ple) = model.snap_row_bytes();
            0.5 + mtp_extra_bytes(mtp_drafts_n(), roll_mode(), (row, ple), model.keep_bytes().0) as f64 / 1e9
        } else { 0.0 };
        let extra = (kv(max_ctx, kv_host) - kv(16384, false)).max(0.0) + extra_conv + mtp_take;
        cache_gb = (4.17 - extra).max(1.0); // ~30 MB margin: an over-full card fails launches (error 2) or pages
        if extra > 0.0 {
            eprintln!("[qwen4] expert cache {:.2} GB (context {} / MTP take {:.2} GB of the 4.2 GB default)", cache_gb, max_ctx, extra);
        }
    }
    if use_gpu {
        let budget = BudgetOpts {
            vram_limit_gb,
            ram_limit_gb,
            ram_keep_free_gb,
            max_ctx,
            kv_host,
            user_chunk: if chunk_set { Some(chunk) } else { None },
        };
        model.enable_gpu(cache_gb, hc_f16, &path, g.mmap.as_bytes().as_ptr() as usize, fast, host_gb, use_mtp, &budget)?;
        if fast {
            model.enable_resident(max_ctx, chunk, kv_host)?;
            let eff_tb = model.vram_plan.as_ref().map(|p| p.tb).unwrap_or(chunk);
            let _ = eff_tb;
            if envv("QWEN4_NO_PREALLOC").is_none() && model.can_prefill_lm(256).is_none() {
                let lay_bytes = model.hp.n_expert * model.gpu.as_ref().and_then(|g| g.experts.as_ref()).map(|c| c.lock().unwrap().slot_bytes).unwrap_or(0);
                let ram_lim = if ram_limit_gb > 0.0 { (ram_limit_gb * 1e9) as usize } else { 0 };
                if ram_lim == 0 || 2 * lay_bytes <= ram_lim / 4 {
                    model.prefill_prealloc();
                }
            }
        }
    } else {
        fast = false;
    }
    if check {
        return model.check_kernels();
    }
    eprintln!("[qwen4] loaded {} layers in {:.1}s, {} threads", model.hp.n_layer, t0.elapsed().as_secs_f32(), n_threads());
    if serve {
        if !fast || model.res_gpu.is_none() { return Err("--serve needs the GPU-resident path".into()); }
        let use_mtp = use_mtp && model.mtp.is_some();
        let hp = &model.hp;
        let hb = |f: i32| match f { 0 => hp.head_dim * 2, 1 => hp.head_dim, 2 => hp.head_dim / 32 * 34, 4 => hp.head_dim / 16 * 10, _ => hp.head_dim / 32 * 18 };
        let fname = |f: i32| match f { 0 => "f16", 1 => "fp8", 2 => "q8_0", 4 => "nvfp4c", _ => "q4_0" };
        let n_attn = (0..hp.n_layer).filter(|&il| !hp.recr[il]).count() + usize::from(use_mtp);
        let kv_bytes = (n_attn * max_ctx * hp.n_head_kv * (hb(kv_fmt.0) + hb(kv_fmt.1))) as u64;
        let slots = model.gpu.as_ref().and_then(|g| g.experts.as_ref()).map(|c| c.lock().unwrap().n_slots).unwrap_or(0);
        // Memory accounting for the Studio status panel. Every value is an allocation size taken
        // where the allocation happens: dense weights are Gpu::bytes (the "dense weights in VRAM"
        // line), expert cache is slots * slot_bytes of both caches, K/V and indexer bytes are the
        // Resident split recorded in enable_resident, locked/prefault are the enable_gpu totals.
        // Workspace derivation: Resident::setup_vram_used is the whole-device VRAM in use at the
        // end of enable_resident (cuMemGetInfo total - free, the "VRAM after setup" line, taken
        // after every setup allocation). Workspace = that total minus the itemized dense, expert
        // cache, K/V and indexer bytes, so it holds everything else allocated at setup:
        // activations and staging, the block-cache tables (btab/sown/ctr), selection buffers,
        // the CUDA context and driver reservation, and any VRAM another process holds.
        let gpu = model.gpu.as_ref();
        let dense_vram_bytes = gpu.map(|g| g.bytes as u64).unwrap_or(0);
        let expert_cache_vram_bytes = gpu.map(|g| {
            let mut t = 0u64;
            if let Some(c) = g.experts.as_ref() {
                let c = c.lock().unwrap();
                t += (c.n_slots * c.slot_bytes) as u64;
            }
            if let Some(c) = g.mtp_experts.as_ref() {
                let c = c.lock().unwrap();
                t += (c.n_slots * c.slot_bytes) as u64;
            }
            t
        }).unwrap_or(0);
        let res = model.res_gpu.as_ref();
        let kv_vram_bytes = res.map(|r| r.kv_vram_bytes as u64).unwrap_or(0);
        let setup_vram_used = res.map(|r| r.setup_vram_used as u64).unwrap_or(0);
        let pre_alloc = gpu.map(|g| g.pre_alloc_vram_used as u64).unwrap_or(0);
        let engine_setup_vram = setup_vram_used.saturating_sub(pre_alloc);
        let indexer_vram_bytes = res.map(|r| r.indexer_vram_bytes as u64).unwrap_or(0);
        let workspace_vram_bytes = engine_setup_vram.saturating_sub(
            dense_vram_bytes + expert_cache_vram_bytes + kv_vram_bytes + indexer_vram_bytes,
        );
        let info = crate::qwen4_serve::Info {
            kv_format: format!("K {} / V {}", fname(kv_fmt.0), fname(kv_fmt.1)),
            kv_vram_bytes,
            kv_host_bytes: if kv_host { kv_bytes } else { 0 },
            expert_slots: slots,
            total_experts: hp.n_layer * hp.n_expert,
            dense_vram_bytes,
            expert_cache_vram_bytes,
            kv_vram_cells: res.map(|r| r.kv_vram_cells as u64).unwrap_or(0),
            indexer_vram_bytes: res.map(|r| r.indexer_vram_bytes as u64).unwrap_or(0),
            workspace_vram_bytes,
            locked_expert_bytes: gpu.map(|g| g.locked_bytes as u64).unwrap_or(0),
            prefault_bytes: gpu.map(|g| g.prefault_bytes as u64).unwrap_or(0),
            host_kv_capacity_bytes: if kv_host { kv_bytes } else { 0 },
            host_kv_first_cells: res.map(|r| r.kv_cells.load(std::sync::atomic::Ordering::Relaxed) as u64).unwrap_or(0),
            host_kv_per_cell_bytes: if kv_host { (n_attn * hp.n_head_kv * (hb(kv_fmt.0) + hb(kv_fmt.1))) as u64 } else { 0 },
            pf_stage_bytes: PF_STAGE_BYTES.load(std::sync::atomic::Ordering::Relaxed) as u64,
            ple_cache_bytes: model.ple_cache_bytes(),
            vram_limit_bytes: if vram_limit_gb > 0.0 { (vram_limit_gb * 1e9) as u64 } else { 0 },
            ram_limit_bytes: if ram_limit_gb > 0.0 { (ram_limit_gb * 1e9) as u64 } else { 0 },
            ram_keep_free_bytes: if ram_keep_free_gb > 0.0 { (ram_keep_free_gb * 1e9) as u64 } else { 0 },
            idle_ram_release_s,
        };
        let eff_chunk = model.vram_plan.as_ref().map(|p| p.tb).unwrap_or(chunk);
        return crate::qwen4_serve::run(&model, &tok, &host, port, &api_key, max_ctx, use_mtp, eff_chunk, info);
    }
    if parity {
        return model.parity(&ids[..ids.len().min(8)]);
    }
    eprintln!("[qwen4] prompt {} tokens: {:?}", ids.len(), &ids[..ids.len().min(48)]);
    // QWEN4_IGNORE_EOS: decode the full -n tokens (sustained decode measurements)
    let stop: Vec<i32> = if envv("QWEN4_IGNORE_EOS").is_some() { Vec::new() } else { [tok.eos_id, tok.eot_id, model.ple.as_ref().map(|_| 248044).unwrap_or(-1)].to_vec() };
    let mut st = State::new(&model);
    gt_decode(false); // the prefill that follows is not decode
    let tp = Instant::now();
    let mut logits = None;
    let use_mtp = fast && use_mtp && model.mtp.is_some();
    // the routing trace (QWEN4_TRACE) is this run, from the prompt's first chunk to the last decode step: a pass
    // before the end of the prompt is a prompt chunk (`p`), a later one a decode step (`d`)
    if let Some(tr) = crate::qwen4_trace::get() { tr.begin(ids.len()); }
    // prompt cache: restore a saved prefix of this prompt, prefill only the rest
    let mut pc_skip = 0usize;
    if let (Some(pcp), true) = (prompt_cache.as_ref(), fast && !use_mtp) {
        if let Some((n, lg)) = model.prompt_cache_load(&mut st, pcp, &ids)? {
            pc_skip = n;
            if lg.is_some() { logits = lg; }
        }
    }
    // during-prefill chunk checkpoints (env off by default): resume from the last 16K boundary;
    // a whole-prompt restore carries no logits, so it runs in full
    if let (Some(dir), 0, true) = (kv_disk_dir(), pc_skip, fast) {
        // minus the last token, as in serve_generate: a whole-prompt chunk restore carries no
        // logits, so leave a tail to prefill instead of discarding the restore and redoing all
        let upto = if ids.len() > 1 { ids.len() - 1 } else { ids.len() };
        let n = model.prompt_cache_load_chunks(&mut st, &dir, &ids[..upto]);
        if n > 0 && n < ids.len() {
            pc_skip = n;
        } else if n > 0 {
            st = State::new(&model);
        }
    }
    // first run with --prompt-cache-prefix N: prefill N tokens, save them, then go on with the rest
    let mut pc_saved = false;
    if let (Some(pcp), true) = (prompt_cache.as_ref(), fast && !use_mtp && pc_skip == 0 && pc_prefix > 0 && pc_prefix < ids.len()) {
        let pre = &ids[..pc_prefix];
        if pre.len() >= 2048 && envv("QWEN4_NO_LM").is_none() && model.can_prefill_lm(pre.len()).is_none() {
            model.prefill_lm(&mut st, pre, false)?;
        } else {
            if let Some((have, need)) = model.can_prefill_lm(pre.len()) {
                if pre.len() >= 2048 && envv("QWEN4_NO_LM").is_none() {
                    eprintln!("[qwen4] expert cache ({:.2} GB) too small for layer-major prefill (needs >= {:.2} GB); falling back to chunked prefill", have as f64 / 1e9, need as f64 / 1e9);
                }
            }
            for ch in pre.chunks(chunk.max(1)) { model.step_fast(&mut st, ch, false)?; }
        }
        model.prompt_cache_save(&st, pcp, None)?;
        pc_skip = pc_prefix;
        pc_saved = true;
    }
    let rest: &[i32] = &ids[pc_skip..];
    let chunks: Vec<&[i32]> = rest.chunks(if fast { chunk.max(1) } else { batch }).collect();
    let mut c0 = pc_skip;
    let mut last_len = 0usize;
    // after a cache restore the remainder goes through the layer-major prefill from 256 tokens on (the chunked path
    // runs missed experts on the CPU and is several times slower)
    let lm_min = if pc_skip > 0 { 256 } else { 2048 };
    // with MTP the layer-major prefill also fills the MTP layer's KV (QWEN4_MTP_CHUNKED: the old chunked path)
    let mtp_lm = use_mtp && pc_skip == 0 && envv("QWEN4_MTP_CHUNKED").is_none();
    let want_lm = fast && (!use_mtp || mtp_lm) && rest.len() >= lm_min && envv("QWEN4_NO_LM").is_none();
    let lm = if want_lm {
        match model.can_prefill_lm(rest.len()) {
            None => true,
            Some((have, need)) => {
                eprintln!("[qwen4] expert cache ({:.2} GB) too small for layer-major prefill (needs >= {:.2} GB); falling back to chunked prefill", have as f64 / 1e9, need as f64 / 1e9);
                false
            }
        }
    } else {
        false
    };
    if lm {
        logits = model.prefill_lm2(&mut st, rest, true, use_mtp)?;
        if use_mtp { last_len = 1; }
    }
    let ckpt_dir = kv_disk_dir();
    let mut ckpt_last = pc_skip;
    let mut ckpt_logged = false;
    for (k, ch) in chunks.iter().enumerate() {
        if lm { break; }
        logits = if fast { model.step_fast(&mut st, ch, k + 1 == chunks.len())? } else { model.step_batch(&mut st, ch, k + 1 == chunks.len())? };
        if use_mtp {
            // fill the MTP layer's KV over the prompt: cell i takes (h_i, token i+1)
            let next: Vec<i32> = ids[c0 + 1..(c0 + ch.len() + 1).min(ids.len())].to_vec();
            if !next.is_empty() {
                model.mtp_forward(&mut st, &next, 0, c0, false)?;
            }
        }
        c0 += ch.len();
        last_len = ch.len();
        // same boundary rule as the layer-major loop; never fails the prefill
        if let (true, Some(dir)) = (fast, &ckpt_dir) {
            if kvck_due(st.pos, ckpt_last) {
                match model.prompt_cache_append_chunk(&st, dir, ckpt_last, st.pos) {
                    Ok(()) => ckpt_last = st.pos,
                    Err(e) => {
                        if !ckpt_logged {
                            ckpt_logged = true;
                            eprintln!("[qwen4] kv chunk checkpoint failed (prefill continues): {}", e);
                        }
                    }
                }
            }
        }
    }
    let pf = tp.elapsed().as_secs_f32();
    eprintln!("[qwen4] prefill {} tok in {:.2}s ({:.2} tok/s){}", ids.len(), pf, ids.len() as f32 / pf,
        if pc_skip > 0 && !pc_saved { format!(" ({} from the prompt cache)", pc_skip) } else { String::new() });
    gt_decode(true); // from here the steps are decode: the last prefill chunk, 8 rows or fewer, was not
    if let (Some(pcp), true) = (prompt_cache.as_ref(), fast && !use_mtp && pc_skip < ids.len() && !pc_saved && pc_prefix == 0) {
        model.prompt_cache_save(&st, pcp, logits.as_ref())?;
    }
    let mut logits = logits.unwrap();
    if envv("QWEN4_PFHASH").is_some() {
        // FNV-1a over the bits of the prefill logits (or top-K candidates): equal hashes = bit-identical prefill output
        let mut h = 0xcbf29ce484222325u64;
        for v in &logits { for b in v.to_bits().to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
        eprintln!("[qwen4] prefill logits hash {:016x} ({} values)", h, logits.len());
    }
    if top_show > 0 {
        let (idx, lv) = cands(&logits, top_show);
        for (j, &i) in idx.iter().enumerate() {
            eprintln!("[qwen4] top {:6} {:10.4} {:?}", i, lv[j], tok.decode(&[i as i32]));
        }
    }
    let mut rng = Rng(0x9e3779b97f4a7c15);
    // keep the SSD out of its low-power states while decoding: PLE rows are ~16 random 4 KB reads per token and a
    // drive that dozes between tokens answers them in ~1.8 ms instead of ~0.1 ms
    let ssd_awake = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(model.ple.is_some() && envv("QWEN4_NO_SSD_AWAKE").is_none()));
    if ssd_awake.load(std::sync::atomic::Ordering::Relaxed) {
        let flag = ssd_awake.clone();
        let p2 = path.clone();
        let us: u64 = envv("QWEN4_SSD_US").and_then(|v| v.parse().ok()).unwrap_or(300);
        std::thread::Builder::new().name("ssdawake".into()).spawn(move || {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            let Ok(f) = std::fs::OpenOptions::new().read(true).custom_flags(0x2000_0000).open(&p2) else { return };
            let len = f.metadata().map(|m| m.len()).unwrap_or(0) / 4096;
            let mut buf = vec![0u8; 8192];
            let off = (4096 - (buf.as_ptr() as usize % 4096)) % 4096;
            let mut x = 0x9e37_79b9_7f4a_7c15u64;
            while flag.load(std::sync::atomic::Ordering::Relaxed) && len > 0 {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                let _ = f.seek_read(&mut buf[off..off + 4096], (x % len) * 4096);
                std::thread::sleep(std::time::Duration::from_micros(us));
            }
        }).ok();
    }
    let td = Instant::now();
    let mut bytes: Vec<u8> = Vec::new();
    let mut printed = 0usize;
    let mut n_done = 0;
    use std::io::Write;
    let argmax = |v: &[f32]| cands(v, 1).0[0] as i32;
    // the command-line path keeps its sampler: top_k 20, top_p 0.95, the --temp given, no penalty
    let sp = Sampling::plain(temp, 20, 0.95);
    let mut cnt: Option<Counts> = None;
    if use_mtp && model.mtp_drafts() >= 2 {
        // issue #120: chained drafts. The loop is `mtp_chain_generate`, which the server calls too; the draft count and
        // the early stop are settings of the process here (--mtp-drafts, QWEN4_MTP_DRAFTS, QWEN4_MTP_PMIN); the server
        // also takes a lower count from a request's "spec": {"drafts": N}.
        let mut sink = |id: i32| -> bool {
            gen_id(id);
            bytes.extend(tok.token_bytes(id));
            let valid = match std::str::from_utf8(&bytes[printed..]) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
            print!("{}", String::from_utf8_lossy(&bytes[printed..printed + valid]));
            let _ = std::io::stdout().flush();
            printed += valid;
            n_done += 1;
            true
        };
        model.mtp_chain_generate(&mut st, &logits, last_len, ids.len(), n_gen, &stop, mtp_pmin(), model.mtp_drafts(), &sp, &mut cnt, &mut rng, &mut sink)?;
    }
    if use_mtp && model.mtp_drafts() < 2 {
        let (mut drafted, mut accepted) = (0usize, 0usize);
        let (mut t_verify, mut t_draft) = (0f64, 0f64);
        let mut t_rb = 0f64; // the rejected drafts' rollback (QWEN4_COMMIT: the commit of the first row)
        let margin_gate = envv("QWEN4_MTP_MARGIN").and_then(|v| v.parse::<f32>().ok())
            .filter(|v| temp == 0.0 && v.is_finite() && *v > 0.0);
        let margin_stats = envv("QWEN4_MTP_MARGIN_STATS").as_deref() == Some("1");
        let margins = [0.25, 0.5, 1.0, 2.0, 4.0];
        let mut margin_hist = [(0usize, 0usize); 6];
        let (mut skipped, mut t_single) = (0usize, 0f64);
        let pick_draft = |v: &[f32]| {
            if margin_gate.is_none() && !margin_stats {
                return (argmax(v), f32::INFINITY);
            }
            let (ids, logits) = cands(v, 2);
            (ids[0] as i32, logits[0] - logits[1])
        };
        let mut x = sample(&logits, &sp, &st.tokens, &mut cnt, &mut rng);
        let dl = model.mtp_forward(&mut st, &[x], last_len - 1, ids.len() - 1, true)?.unwrap();
        let (mut d, mut margin) = pick_draft(&dl);
        let mut emit = |id: i32, bytes: &mut Vec<u8>, printed: &mut usize, n_done: &mut usize| {
            gen_id(id);
            bytes.extend(tok.token_bytes(id));
            let valid = match std::str::from_utf8(&bytes[*printed..]) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
            print!("{}", String::from_utf8_lossy(&bytes[*printed..*printed + valid]));
            let _ = std::io::stdout().flush();
            *printed += valid;
            *n_done += 1;
        };
        while n_done < n_gen {
            if stop.contains(&x) {
                break;
            }
            emit(x, &mut bytes, &mut printed, &mut n_done);
            if n_done >= n_gen {
                break;
            }
            if margin_gate.is_some_and(|cutoff| margin < cutoff) {
                // Verify only the known token. This still takes the next token
                // from the target distribution and advances MTP on that token.
                let ts = Instant::now();
                let row = model.step_fast(&mut st, &[x], true)?.unwrap();
                t_single += ts.elapsed().as_secs_f64();
                skipped += 1;
                x = argmax(&row);
                if stop.contains(&x) { break; }
                let tm = Instant::now();
                let p1 = st.pos - 1;
                let dl = model.mtp_forward(&mut st, &[x], 0, p1, true)?.unwrap();
                t_draft += tm.elapsed().as_secs_f64();
                (d, margin) = pick_draft(&dl);
                continue;
            }
            // verify [x, d] in one pass; logits row 0 checks the draft, row 1 gives the token after it
            let tv = Instant::now();
            let lg = model.step_fast2(&mut st, &[x, d], true, true, true)?.unwrap();
            t_verify += tv.elapsed().as_secs_f64();
            let nv = lg.len() / 2;
            let (l0, l1) = lg.split_at(nv);
            let (ok, y) = spec_accept(l0, d, &sp, &st.tokens[..st.tokens.len() - 1], &mut cnt, &mut rng);
            drafted += 1;
            if margin_stats {
                let bin = margins.partition_point(|cutoff| margin >= *cutoff);
                margin_hist[bin].0 += 1;
                margin_hist[bin].1 += usize::from(ok);
            }
            if ok {
                accepted += 1;
                if stop.contains(&d) {
                    break;
                }
                emit(d, &mut bytes, &mut printed, &mut n_done);
                let x2 = sample(l1, &sp, &st.tokens, &mut cnt, &mut rng);
                let p2 = st.pos - 2;
                let tm = Instant::now();
                let dl = model.mtp_forward(&mut st, &[d, x2], 0, p2, true)?.unwrap();
                t_draft += tm.elapsed().as_secs_f64();
                x = x2;
                (d, margin) = pick_draft(&dl);
            } else {
                let tr = Instant::now();
                model.rollback1(&mut st)?;
                t_rb += tr.elapsed().as_secs_f64();
                let p1 = st.pos - 1;
                let tm = Instant::now();
                let dl = model.mtp_forward(&mut st, &[y], 0, p1, true)?.unwrap();
                t_draft += tm.elapsed().as_secs_f64();
                x = y;
                (d, margin) = pick_draft(&dl);
            }
        }
        eprintln!("[qwen4] MTP: {} of {} drafts accepted ({:.1}%); verify {:.1} ms/step, draft {:.1} ms/step{}",
            accepted, drafted, 100.0 * accepted as f64 / drafted.max(1) as f64, 1e3 * t_verify / drafted.max(1) as f64,
            1e3 * t_draft / (drafted + skipped).max(1) as f64,
            if commit_on() { format!("; rollback {:.1} ms/step", 1e3 * t_rb / drafted.max(1) as f64) } else { String::new() });
        if skipped != 0 {
            eprintln!("[qwen4] MTP: skipped {} low-margin drafts; single-token verify {:.1} ms/step",
                skipped, 1e3 * t_single / skipped as f64);
        }
        if margin_stats {
            eprintln!("[qwen4] MTP margin bins {:?}, (attempts, accepted) {:?}", margins, margin_hist);
        }
    }
    for _ in 0..if use_mtp { 0 } else { n_gen } {
        let th = Instant::now();
        let id = sample(&logits, &sp, &st.tokens, &mut cnt, &mut rng);
        if stop.contains(&id) {
            break;
        }
        gen_id(id);
        bytes.extend(tok.token_bytes(id));
        let valid = match std::str::from_utf8(&bytes[printed..]) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        print!("{}", String::from_utf8_lossy(&bytes[printed..printed + valid]));
        let _ = std::io::stdout().flush();
        printed += valid;
        n_done += 1;
        if n_done % 100 == 0 && envv("QWEN4_PROGRESS").is_some() {
            static LAST: Mutex<Option<Instant>> = Mutex::new(None);
            let mut l = LAST.lock().unwrap();
            let now = Instant::now();
            let from = l.unwrap_or(td);
            eprintln!("[qwen4] tokens {}..{}: {:.2} tok/s", n_done - 100, n_done, 100.0 / now.duration_since(from).as_secs_f32());
            *l = Some(now);
        }
        prof_add(6, th);
        logits = if fast { model.step_fast(&mut st, &[id], true)?.unwrap() } else { model.step(&mut st, id, true)?.unwrap() };
    }
    if let Some(tr) = crate::qwen4_trace::get() { tr.flush(); }
    println!();
    ssd_awake.store(false, std::sync::atomic::Ordering::Relaxed);
    let dt = td.elapsed().as_secs_f32();
    eprintln!("[qwen4] decode {} tok in {:.2}s ({:.2} tok/s)", n_done, dt, n_done as f32 / dt.max(1e-6));
    gt_report();
    if gen_ids_on() {
        eprintln!("{}", gen_ids_line(&GEN_IDS.lock().unwrap()));
    }
    if commit_check_on() {
        eprintln!("{}", commit_check_line());
    }
    if let Some(p) = model.ple.as_ref() {
        let n = PLE_N.load(std::sync::atomic::Ordering::Relaxed).max(1);
        let st = p.reader.lock().unwrap().stats();
        eprintln!("[qwen4] PLE decode gathers: {:.0} us average over {}; reader {:?}", PLE_US.load(std::sync::atomic::Ordering::Relaxed) as f64 / n as f64, n, st);
    }
    if DOWN_N.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        eprintln!("[qwen4] in-run routed down kernel: {:.1} us average over {} launches",
            DOWN_US.load(std::sync::atomic::Ordering::Relaxed) as f64 / DOWN_N.load(std::sync::atomic::Ordering::Relaxed) as f64, DOWN_N.load(std::sync::atomic::Ordering::Relaxed));
    }
    if envv("QWEN4_BENCHMV").is_some() {
        model.bench_mv()?;
        return Ok(());
    }
    if envv("QWEN4_BENCHGEMM").is_some() {
        model.bench_gemm()?;
        return Ok(());
    }
    if envv("QWEN4_BENCHDOWN").is_some() {
        model.bench_last_down()?;
    }
    if envv("QWEN4_PROF").is_some() {
        let tot: u64 = (0..7).map(|i| PROF[i].load(std::sync::atomic::Ordering::Relaxed)).sum();
        for i in 0..11 {
            let v = PROF[i].load(std::sync::atomic::Ordering::Relaxed);
            eprintln!("[prof] {:11} {:8.1} ms ({:4.1}%)", PROF_NAMES[i], v as f64 / 1e3, 100.0 * v as f64 / tot.max(1) as f64);
        }
    }
    if envv("QWEN4_KVC_STATS").is_some() { model.kvc_stats(); }
    if let Some(c) = model.gpu.as_ref().and_then(|g| g.experts.as_ref()) {
        let c = c.lock().unwrap();
        eprintln!("[qwen4] expert cache: {} hits, {} misses ({:.1}% hit)", c.hits, c.misses, 100.0 * c.hits as f64 / (c.hits + c.misses).max(1) as f64);
        if let Some(r) = model.res_gpu.as_ref() {
            let (h, t) = (r.pred_hit.load(std::sync::atomic::Ordering::Relaxed), r.pred_tot.load(std::sync::atomic::Ordering::Relaxed));
            if t > 0 { eprintln!("[qwen4] next-layer expert prediction covered {:.1}% of routed experts", 100.0 * h as f64 / t as f64); }
        }
        if let Some(cm) = model.gpu.as_ref().and_then(|g| g.cpu.as_ref()) {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("[qwen4] hybrid MoE: {} expert evaluations on the CPU, {} distinct experts, {} experts promoted to VRAM", cm.cpu_experts.load(Relaxed), cm.cpu_distinct.load(Relaxed), cm.promoted.load(Relaxed));
            for m in 1..=HYB_PAIRS {
                let n = CPU_HISTN[m].load(Relaxed);
                if n > 0 {
                    eprintln!("[qwen4]   {} experts/call: {} calls, {:.1} us/call", m, n, CPU_HIST[m].load(Relaxed) as f64 / 1e3 / n as f64);
                }
            }
        }
        if let Some(h) = model.gpu.as_ref().and_then(|g| g.host_tier.as_ref()) {
            let h = h.lock().unwrap();
            eprintln!("[qwen4] host tier: {} hits, {} misses ({:.1}% of VRAM misses served from pinned RAM)", h.hits, h.misses, 100.0 * h.hits as f64 / (h.hits + h.misses).max(1) as f64);
        }
    }
    Ok(())
}

// ================================================================ GPU-resident forward (--fast)
//
// Every block runs on the GPU; the host only reads the 8 expert ids per token once per layer
// (to fill the VRAM expert cache) and the final logits. Numerics follow the CPU reference above;
// `--fast --parity` style checks compare the two paths.

/// dynamic shared memory of the v6 expert GEMM for this weight type, or None where it does not apply
fn mma6_smem(ty: GgmlType, k: usize) -> Option<u32> {
    // opt-in: bit-identical to v3 but slower on this card (fragment unpack per warp costs more than the deeper pipeline saves)
    if envv("QWEN4_MMA6").is_none() || k % 256 != 0 { return None; }
    let ws = match ty as i32 { 23 | 12 => 48, 13 => 80, _ => return None };
    Some((3 * 128 * ws + 20992) as u32)
}

const Q4_CU: &str = r#"
__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }


// ---- KV cache formats. A cell head is hd=256 values: f16 512 B, fp8 (E4M3) 256 B, q8_0 8x34 B, q4_0 8x18 B (ggml layouts),
// nvfp4c (fmt 4) 16x10 B: per group of 16, 8 packed E2M1 bytes + one f16 scale (5.0 bits a value)
__device__ __forceinline__ int kv_head_bytes(int fmt, int hd) {
    return fmt == 0 ? hd * 2 : fmt == 1 ? hd : fmt == 2 ? (hd >> 5) * 34 : fmt == 4 ? (hd >> 4) * 10 : (hd >> 5) * 18;
}
// write element i (0..hd) of a head; must be called by a full warp holding 32 consecutive elements
__device__ __forceinline__ void kv_put_warp(int fmt, uint8_t* __restrict__ h, int i, float x) {
    int lane = i & 31, b = i >> 5;
    if (fmt == 0) { ((uint16_t*)h)[i] = f32_to_f16(x); return; }
    if (fmt == 1) { h[i] = e4m3_of(x); return; }
    if (fmt == 2) {
        float amax = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* blk = h + b * 34;
        blk[2 + lane] = (uint8_t)(int8_t)__float2int_rn(x * id);
        if (lane == 0) { uint16_t dh = f32_to_f16(d); blk[0] = dh & 0xff; blk[1] = dh >> 8; }
        return;
    }
    if (fmt == 4) {
        // nvfp4c: groups of 16 along the head dim, and this warp holds 32 consecutive elements = 2 groups,
        // so the group amax is a half-warp butterfly (offsets 1..8 stay inside each group of 16 lanes)
        int g = i >> 4, j = i & 15;
        float amax = fabsf(x);
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float scale = amax / 6.0f;
        float t = scale != 0.0f ? fabsf(x) / scale : 0.0f;
        int m = t < 0.25f ? 0 : t < 0.75f ? 1 : t < 1.25f ? 2 : t < 1.75f ? 3 : t < 2.5f ? 4 : t < 3.5f ? 5 : t < 5.0f ? 6 : 7;
        int code = x == 0.0f ? 0 : (m | (x < 0.0f ? 8 : 0));
        int partner = __shfl_xor_sync(0xffffffffu, code, 1);
        uint8_t* grp = h + g * 10;
        if ((j & 1) == 0) grp[j >> 1] = (uint8_t)(code | (partner << 4));
        if (j == 0) { uint16_t sh = f32_to_f16(scale); grp[8] = sh & 0xff; grp[9] = sh >> 8; }
        return;
    }
    // q4_0 (ggml quantize_row_q4_0_ref): d = max / -8 where max is the signed value of largest magnitude
    float amax = fabsf(x), mx = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, amax, o), om = __shfl_xor_sync(0xffffffffu, mx, o);
        if (oa > amax || (oa == amax && om < mx)) { amax = oa; mx = om; }
    }
    float d = mx / -8.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = min(15, (int)(x * id + 8.5f));
    int qhi = __shfl_down_sync(0xffffffffu, q, 16);
    uint8_t* blk = h + b * 18;
    if (lane < 16) blk[2 + lane] = (uint8_t)(q | (qhi << 4));
    if (lane == 0) { uint16_t dh = f32_to_f16(d); blk[0] = dh & 0xff; blk[1] = dh >> 8; }
}
__device__ __forceinline__ float kv_get(int fmt, const uint8_t* __restrict__ h, int i) {
    if (fmt == 0) return f16_to_f32(((const uint16_t*)h)[i]);
    if (fmt == 1) return e4m3_val(h[i]);
    int b = i >> 5, j = i & 31;
    if (fmt == 2) {
        const uint8_t* blk = h + b * 34;
        float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        return d * (float)(int8_t)blk[2 + j];
    }
    if (fmt == 4) {
        const uint8_t* grp = h + (i >> 4) * 10;
        float s = f16_to_f32((uint16_t)(grp[8] | (grp[9] << 8)));
        int jj = i & 15;
        uint32_t code = (grp[jj >> 1] >> ((jj & 1) * 4)) & 15u;
        int m = (int)code & 7;
        float mag = m == 0 ? 0.0f : m == 1 ? 0.5f : m == 2 ? 1.0f : m == 3 ? 1.5f : m == 4 ? 2.0f : m == 5 ? 3.0f : m == 6 ? 4.0f : 6.0f;
        return (code & 8u) ? -s * mag : s * mag;
    }
    const uint8_t* blk = h + b * 18;
    float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
    int q = j < 16 ? (blk[2 + j] & 15) : (blk[2 + j - 16] >> 4);
    return d * (float)(q - 8);
}

// nvfp4c paired dequant for the tensor-core tile: one packed byte holds elements 2k (low nibble) and 2k+1
// (high nibble) of a group. The magnitude FP16 high bytes {00,38,3C,3E,40,42,44,46} (low bytes all zero) sit
// in two table words; prmt.b32 picks bytes 1 and 3 (bytes 0 and 2 stay the zero low bytes), the sign bits
// land in bits 15 and 31, and one mul.f16x2 by the broadcast group scale finishes the pair.
__device__ __forceinline__ uint32_t nvfp4c_pack_h2(uint32_t code_byte, uint32_t scale2) {
    uint32_t sel = ((code_byte & 7u) << 4) | (((code_byte >> 4) & 7u) << 12);
    uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    mag |= ((code_byte & 8u) << 12) | ((code_byte & 0x80u) << 24);
    uint32_t r;
    asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(mag), "r"(scale2));
    return r;
}

// rms-normalise each (token, stream) row and scale by the [hc][ne] gamma
extern "C" __global__ void q4_hc_norm(const float* __restrict__ res, const float* __restrict__ w,
                                      float* __restrict__ xn, int ne, int hc, float eps, float* __restrict__ rstd) {
    __shared__ float part[32];
    int r = blockIdx.x, h = r % hc;
    const float* x = res + (size_t)r * ne;
    float* y = xn + (size_t)r * ne;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) { float v = x[i]; ss += v * v; }
    float inv = rsqrtf(block_sum(ss, part) / (float)ne + eps);
    if (rstd != nullptr) { if (threadIdx.x == 0) rstd[r] = inv; return; }
    for (int i = threadIdx.x; i < ne; i += blockDim.x) y[i] = x[i] * inv * w[h * ne + i];
}

extern "C" __global__ void q4_hc_act(const float* __restrict__ lo, float* __restrict__ act, float* __restrict__ inj,
                                     int nd, int nlo, int hc) {
    int c = blockIdx.x;
    float s = 1.0f / (float)hc;
    for (int i = threadIdx.x; i < nlo; i += blockDim.x) { float v = lo[c * nd + i] * s; act[c * nlo + i] = v * q4_sigmoid(v); }
    if (nd > nlo && (int)threadIdx.x < hc) inj[c * hc + threadIdx.x] = lo[c * nd + nlo + threadIdx.x] * s;
}

extern "C" __global__ void q4_hc_mixout(const float* __restrict__ xn, const float* __restrict__ gate,
                                        float* __restrict__ mixed, int ne, int hc) {
    int c = blockIdx.x;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        float s = 0.0f;
        for (int h = 0; h < hc; ++h) { size_t o = ((size_t)c * hc + h) * ne + i; s += xn[o] * q4_sigmoid(gate[o]); }
        mixed[(size_t)c * ne + i] = s / (float)hc;
    }
}

// hc_mixout + Q8_1 in one pass (ne % blockDim == 0, so every warp holds 32 consecutive elements)
extern "C" __global__ void q4_hc_mixout_q8(const float* __restrict__ xn, const float* __restrict__ gate,
                                           float* __restrict__ mixed, Q81Block* __restrict__ mq8, int ne, int hc) {
    int c = blockIdx.x;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        float s = 0.0f;
        for (int h = 0; h < hc; ++h) { size_t o = ((size_t)c * hc + h) * ne + i; s = fmaf(xn[o], q4_sigmoid(gate[o]), s); }
        float m = s / (float)hc;
        mixed[(size_t)c * ne + i] = m;
        q8_1_put_warp(mq8 + (size_t)c * (ne >> 5), i, m);
    }
}

extern "C" __global__ void q4_hc_post(float* __restrict__ res, const float* __restrict__ out,
                                      const float* __restrict__ inj, int ne, int hc) {
    int r = blockIdx.x, c = r / hc;
    float w = 2.0f * q4_sigmoid(inj[r]);
    for (int i = threadIdx.x; i < ne; i += blockDim.x) res[(size_t)r * ne + i] += out[(size_t)c * ne + i] * w;
}

// GDN depthwise causal conv (kernel 4) + silu, state = last 3 inputs per channel, tokens in order
extern "C" __global__ void q4_gdn_conv(const float* __restrict__ qkvz, int nq, float* __restrict__ st,
                                       const float* __restrict__ w, float* __restrict__ co, int ch, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch) return;
    float s0 = st[i], s1 = st[ch + i], s2 = st[2 * ch + i];
    float w0 = w[i * 4], w1 = w[i * 4 + 1], w2 = w[i * 4 + 2], w3 = w[i * 4 + 3];
    for (int c = 0; c < T; ++c) {
        float x = qkvz[(size_t)c * nq + i];
        float a = w3 * x + w0 * s0 + w1 * s1 + w2 * s2;
        co[(size_t)c * ch + i] = a * q4_sigmoid(a);
        s0 = s1; s1 = s2; s2 = x;
    }
    st[i] = s0; st[ch + i] = s1; st[2 * ch + i] = s2;
}

// L2-normalise the q and k heads: x / sqrt(sum x^2 + eps)
extern "C" __global__ void q4_gdn_l2(float* __restrict__ co, int ch, int nhead, int d, float eps) {
    __shared__ float part[32];
    int c = blockIdx.x / nhead, hb = blockIdx.x % nhead;
    float* x = co + (size_t)c * ch + (size_t)hb * d;
    float v = x[threadIdx.x];
    float ss = block_sum(v * v, part);
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}

// gated delta rule; one block per value head, thread j = value lane; S stored [k][v] so reads coalesce
extern "C" __global__ void q4_gdn_rec(const float* __restrict__ co, const float* __restrict__ qkvz, int nq,
                                      const float* __restrict__ ba, int nba, const float* __restrict__ dt,
                                      const float* __restrict__ A, const float* __restrict__ norm,
                                      float* __restrict__ S, float* __restrict__ o,
                                      int T, int nk, int nv, int d, int ch, float eps, Q81Block* __restrict__ oq8) {
    __shared__ float qs[128], ks[128], part[32];
    int h = blockIdx.x, j = threadIdx.x, hk = h % nk;
    float* Sh = S + (size_t)h * d * d;
    float scale = rsqrtf((float)d);
    for (int c = 0; c < T; ++c) {
        const float* r = co + (size_t)c * ch;
        qs[j] = r[hk * d + j];
        ks[j] = r[nk * d + hk * d + j];
        float v = r[2 * nk * d + h * d + j];
        float decay = expf(q4_softplus(ba[c * nba + nv + h] + dt[h]) * A[h]);
        float beta = q4_sigmoid(ba[c * nba + h]);
        __syncthreads();
        float pred = 0.0f;
        for (int i = 0; i < d; ++i) { float s = Sh[i * d + j] * decay; Sh[i * d + j] = s; pred += s * ks[i]; }
        float delta = (v - pred) * beta;
        float out = 0.0f;
        for (int i = 0; i < d; ++i) { float s = Sh[i * d + j] + ks[i] * delta; Sh[i * d + j] = s; out += s * qs[i]; }
        out *= scale;
        float inv = rsqrtf(block_sum(out * out, part) / (float)d + eps);
        float z = qkvz[(size_t)c * nq + ch + h * d + j];
        float val = out * inv * norm[j] * q4_sigmoid(z);
        o[((size_t)c * nv + h) * d + j] = val;
        if (oq8 != nullptr) q8_1_put_warp(oq8 + (size_t)c * ((nv * d) >> 5), h * d + j, val);
        __syncthreads();
    }
}

// q/k rms-norm + neox RoPE on the first n_rot dims; k,v appended to the f16 cache at pos0+c
extern "C" __global__ void q4_attn_prep(const float* __restrict__ qf, const float* __restrict__ kin,
                                        const float* __restrict__ vin, const float* __restrict__ qn,
                                        const float* __restrict__ kn, float* __restrict__ qbuf,
                                        uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                                        int pos0, int nh, int nkv, int hd, int n_rot, float base, float eps, int qs, int ks, int vs,
                                        int kf, int vf) {
    __shared__ float buf[256], part[32];
    int b = blockIdx.x, c = b / (nh + nkv), hh = b % (nh + nkv), i = threadIdx.x, pos = pos0 + c;
    float x = hh < nh ? qf[(size_t)c * qs + hh * 2 * hd + i] : kin[(size_t)c * ks + (hh - nh) * hd + i];
    float ss = block_sum(x * x, part);
    x = x * rsqrtf(ss / (float)hd + eps) * (hh < nh ? qn[i] : kn[i]);
    buf[i] = x;
    __syncthreads();
    int half = n_rot / 2;
    if (i < n_rot) {
        int p = i < half ? i : i - half;
        float theta = (float)pos * powf(base, -2.0f * (float)p / (float)n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        x = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (hh < nh) {
        qbuf[((size_t)c * nh + hh) * hd + i] = x;
    } else {
        int kv = hh - nh;
        size_t cell = (size_t)pos * nkv + kv;
        kv_put_warp(kf, kc + cell * kv_head_bytes(kf, hd), i, x);
        kv_put_warp(vf, vc + cell * kv_head_bytes(vf, hd), i, vin[(size_t)c * vs + kv * hd + i]);
    }
}

// causal attention for token c over cells 0..pos0+c, sigmoid output gate
extern "C" __global__ void q4_attn(const float* __restrict__ qbuf, const float* __restrict__ qf,
                                   const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                   float* __restrict__ unused, int max_ctx, float* __restrict__ out,
                                   int pos0, int nh, int nkv, int hd, float scale,
                                   const int* __restrict__ selc, int max_sel, const int* __restrict__ selcnt,
                                   int qfs, Q81Block* __restrict__ oq8, int kf, int vf) {
    // one block per (head, token); single pass with an online softmax over tiles of 256 cells
    __shared__ float q[256], st[256], part[32];
    int h = blockIdx.x, c = blockIdx.y, n = pos0 + c + 1, g = h / (nh / nkv);
    const int* sel = nullptr;
    if (selcnt != nullptr && selcnt[c] >= 0) { sel = selc + (size_t)c * max_sel; n = selcnt[c]; }
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    q[tid] = qbuf[((size_t)c * nh + h) * hd + tid];
    __syncthreads();
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int t0 = 0; t0 < n; t0 += 256) {
        int tn = min(256, n - t0);
        for (int tt = warp; tt < tn; tt += nw) {
            int cell = sel ? sel[t0 + tt] : t0 + tt;
            const uint8_t* kr = kc + ((size_t)cell * nkv + g) * kv_head_bytes(kf, hd);
            float a = 0.0f;
            for (int i = lane; i < hd; i += 32) a += q[i] * kv_get(kf, kr, i);
            a = warp_sum(a);
            if (lane == 0) st[tt] = a * scale;
        }
        __syncthreads();
        float tm = -INFINITY;
        for (int tt = tid; tt < tn; tt += blockDim.x) tm = fmaxf(tm, st[tt]);
        tm = block_max(tm, part);
        float mn = fmaxf(m, tm);
        float corr = expf(m - mn);
        for (int tt = tid; tt < tn; tt += blockDim.x) st[tt] = expf(st[tt] - mn);
        __syncthreads();
        float ts = 0.0f;
        for (int tt = tid; tt < tn; tt += blockDim.x) ts += st[tt];
        ts = block_sum(ts, part);
        acc *= corr;
        for (int tt = 0; tt < tn; ++tt) {
            int cell = sel ? sel[t0 + tt] : t0 + tt;
            acc += st[tt] * kv_get(vf, vc + ((size_t)cell * nkv + g) * kv_head_bytes(vf, hd), tid);
        }
        l = l * corr + ts;
        m = mn;
        __syncthreads();
    }
    float gate = qf[(size_t)c * qfs + h * 2 * hd + hd + tid];
    float val = acc / l * q4_sigmoid(gate);
    out[((size_t)c * nh + h) * hd + tid] = val;
    if (oq8 != nullptr) q8_1_put_warp(oq8 + (size_t)c * ((nh * hd) >> 5), h * hd + tid, val);
}

extern "C" __global__ void q4_attn2p(const float* __restrict__ qbuf, const float* __restrict__ qf,
                                   const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                                   float* __restrict__ sc, int max_ctx, float* __restrict__ out,
                                   int pos0, int nh, int nkv, int hd, float scale,
                                   const int* __restrict__ selc, int max_sel, const int* __restrict__ selcnt) {
    __shared__ float q[256], part[32];
    int h = blockIdx.x, c = blockIdx.y, n = pos0 + c + 1, g = h / (nh / nkv);
    const int* sel = nullptr;
    if (selcnt != nullptr && selcnt[c] >= 0) { sel = selc + (size_t)c * max_sel; n = selcnt[c]; }
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    q[tid] = qbuf[((size_t)c * nh + h) * hd + tid];
    __syncthreads();
    float* s = sc + ((size_t)c * nh + h) * max_ctx;
    for (int t = warp; t < n; t += nw) {
        const uint16_t* kr = kc + ((size_t)(sel ? sel[t] : t) * nkv + g) * hd;
        float a = 0.0f;
        for (int i = lane; i < hd; i += 32) a += q[i] * f16_to_f32(kr[i]);
        a = warp_sum(a);
        if (lane == 0) s[t] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int t = tid; t < n; t += blockDim.x) m = fmaxf(m, s[t]);
    m = block_max(m, part);
    float sum = 0.0f;
    for (int t = tid; t < n; t += blockDim.x) { float e = expf(s[t] - m); s[t] = e; sum += e; }
    sum = block_sum(sum, part);
    __syncthreads();
    float acc = 0.0f;
    for (int t = 0; t < n; ++t) acc += s[t] * f16_to_f32(vc[((size_t)(sel ? sel[t] : t) * nkv + g) * hd + tid]);
    float gate = qf[((size_t)c * nh + h) * 2 * hd + hd + tid];
    out[((size_t)c * nh + h) * hd + tid] = acc / sum * q4_sigmoid(gate);
}

// QSA indexer, part 1: store the raw key (no norm, no rope) and the normed+roped query heads
extern "C" __global__ void q4_idx_prep(const float* __restrict__ iqf, const float* __restrict__ ikr,
                                       const float* __restrict__ qn, float* __restrict__ rk, float* __restrict__ iq,
                                       int pos0, int nh, int d, int n_rot, float base, float eps, int iqs, int iks) {
    __shared__ float buf[128], part[32];
    int c = blockIdx.x / (nh + 1), h = blockIdx.x % (nh + 1), i = threadIdx.x, pos = pos0 + c;
    if (h == nh) { rk[(size_t)(pos & 4095) * d + i] = ikr[(size_t)c * iks + i]; return; }   // ring of 4096 raw keys
    float x = iqf[(size_t)c * iqs + h * d + i];
    float ss = block_sum(x * x, part);
    x = x * rsqrtf(ss / (float)d + eps) * qn[i];
    buf[i] = x;
    __syncthreads();
    int half = n_rot / 2;
    if (i < n_rot) {
        int p = i < half ? i : i - half;
        float theta = (float)pos * powf(base, -2.0f * (float)p / (float)n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        x = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    iq[((size_t)c * nh + h) * d + i] = x;
}

// QSA indexer, part 2: pooled key of each block this batch completes: mean -> rms norm -> rope at the first member
extern "C" __global__ void q4_idx_pool(const float* __restrict__ rk, const float* __restrict__ kn, uint16_t* __restrict__ pk,
                                       int pos0, int T, int kp, int d, int n_rot, float base, float eps) {
    __shared__ float buf[128], part[32];
    int c = blockIdx.x, i = threadIdx.x, pos = pos0 + c;
    if ((pos + 1) % kp != 0) return;
    int j = pos / kp, p0 = j * kp;
    float x = 0.0f;
    for (int m = 0; m < kp; ++m) x += rk[(size_t)((p0 + m) & 4095) * d + i];
    x /= (float)kp;
    float ss = block_sum(x * x, part);
    x = x * rsqrtf(ss / (float)d + eps) * kn[i];
    buf[i] = x;
    __syncthreads();
    int half = n_rot / 2;
    if (i < n_rot) {
        int p = i < half ? i : i - half;
        float theta = (float)p0 * powf(base, -2.0f * (float)p / (float)n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        x = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    pk[(size_t)j * d + i] = f32_to_f16(x);
}

// QSA indexer, part 3: score every visible complete block: sum_h relu(q_h . k_pool) / sqrt(d)
extern "C" __global__ void q4_idx_score(const float* __restrict__ iq, const uint16_t* __restrict__ pk,
                                        float* __restrict__ sc, int max_pools, int pos0, int kp, int nh, int d) {
    int c = blockIdx.y, nv = (pos0 + c + 1) / kp;
    int lane = threadIdx.x & 31, w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= nv) return;
    const uint16_t* k = pk + (size_t)w * d;
    float kr[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) kr[u] = f16_to_f32(k[lane + 32 * u]);
    float s = 0.0f;
    for (int h = 0; h < nh; ++h) {
        const float* q = iq + ((size_t)c * nh + h) * d;
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) a += q[lane + 32 * u] * kr[u];
        a = warp_sum(a);
        s += fmaxf(a, 0.0f);
    }
    if (lane == 0) sc[(size_t)c * max_pools + w] = s * rsqrtf((float)d);
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo, float hi);
// QSA scores on tensor cores (4 indexer heads, d = 128): CTA = 16 tokens x 128 pooled blocks; a warp takes 4 tokens
// (rows = token x head) x 64 blocks. Q is split into f16 hi + lo (two MMAs) so with f16 keys and f32 accumulation the
// score keeps ~f32 precision; relu per head, heads summed by quad shuffles.
extern "C" __global__ void __launch_bounds__(256) q4_idx_score_tc(const float* __restrict__ iq, const uint16_t* __restrict__ pk,
        float* __restrict__ sc, int max_pools, int pos0, int kp, int T) {
    const int NH = 4, D = 128;
    __shared__ __align__(16) uint16_t Ks[128][D + 8];
    {   // 16-token tile blockIdx.y
        int cb = blockIdx.y * 16;
        iq += (size_t)cb * NH * D; sc += (size_t)cb * max_pools; pos0 += cb; T = min(16, T - cb);
    }
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int b0 = blockIdx.x * 128;
    int nvb = (pos0 + T) / kp;   // blocks complete for the last token
    for (int i = tid; i < 128 * (D / 8); i += 256) {
        int r = i / (D / 8), q = i % (D / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (b0 + r < nvb) v = *(const uint4*)(pk + (size_t)(b0 + r) * D + q * 8);
        *(uint4*)&Ks[r][q * 8] = v;
    }
    int mt = warp & 3, nh0 = (warp >> 2) * 64;
    // A fragments: rows r = token (r >> 2), head (r & 3); tokens mt*4 .. mt*4+3
    uint32_t ah[8][4], al[8][4];
    {
        int ra = grp, rb = grp + 8;
        int ta = mt * 4 + (ra >> 2), tb = mt * 4 + (rb >> 2);
        const float* qa = iq + ((size_t)(ta < T ? ta : 0) * NH + (ra & 3)) * D;
        const float* qb = iq + ((size_t)(tb < T ? tb : 0) * NH + (rb & 3)) * D;
        bool va = ta < T, vb = tb < T;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k0 = ks * 16 + tig * 2;
            float x[8] = { va ? qa[k0] : 0.f, va ? qa[k0 + 1] : 0.f, vb ? qb[k0] : 0.f, vb ? qb[k0 + 1] : 0.f,
                           va ? qa[k0 + 8] : 0.f, va ? qa[k0 + 9] : 0.f, vb ? qb[k0 + 8] : 0.f, vb ? qb[k0 + 9] : 0.f };
            float hi[8], lo[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { hi[j] = f16_to_f32((uint16_t)(q4_pack_h2(x[j], 0.0f) & 0xFFFFu)); lo[j] = x[j] - hi[j]; }
            ah[ks][0] = q4_pack_h2(hi[0], hi[1]); ah[ks][1] = q4_pack_h2(hi[2], hi[3]); ah[ks][2] = q4_pack_h2(hi[4], hi[5]); ah[ks][3] = q4_pack_h2(hi[6], hi[7]);
            al[ks][0] = q4_pack_h2(lo[0], lo[1]); al[ks][1] = q4_pack_h2(lo[2], lo[3]); al[ks][2] = q4_pack_h2(lo[4], lo[5]); al[ks][3] = q4_pack_h2(lo[6], lo[7]);
        }
    }
    __syncthreads();
    float scale = rsqrtf((float)D);
#pragma unroll 1
    for (int nt = 0; nt < 8; ++nt) {
        int nb = nh0 + nt * 8;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t bb0 = *(const uint32_t*)&Ks[nb + grp][ks * 16 + tig * 2];
            uint32_t bb1 = *(const uint32_t*)&Ks[nb + grp][ks * 16 + 8 + tig * 2];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(ah[ks][0]), "r"(ah[ks][1]), "r"(ah[ks][2]), "r"(ah[ks][3]), "r"(bb0), "r"(bb1));
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(al[ks][0]), "r"(al[ks][1]), "r"(al[ks][2]), "r"(al[ks][3]), "r"(bb0), "r"(bb1));
        }
        // relu per head, then sum the 4 heads of a token (rows grp & 3 = head: lanes differing in bits 2..3)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = fmaxf(c[j], 0.0f);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            c[j] = v;
        }
        if ((grp & 3) == 0) {
            int ta = mt * 4 + (grp >> 2), tb = ta + 2;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                int w = b0 + nb + tig * 2 + q;
                if (ta < T && w < (pos0 + ta + 1) / kp) sc[(size_t)ta * max_pools + w] = c[q] * scale;
                if (tb < T && w < (pos0 + tb + 1) / kp) sc[(size_t)tb * max_pools + w] = c[2 + q] * scale;
            }
        }
    }
}

__device__ __forceinline__ void q4_pick_bin(const unsigned int* hist, unsigned int k, unsigned int prefix, int shift, unsigned int* s_pk, int* s_best);
__device__ __forceinline__ int q4_bscan_excl(int v, int* wtmp, int& total);
// QSA part 4: per token, the cells to attend: the top `ntop` blocks (exact, ties to lower index) and the tail.
// cnt[c] = -1 means dense (every block selected).
extern "C" __global__ void q4_idx_select(const float* __restrict__ sc, int max_pools, int* __restrict__ cells,
                                         int max_sel, int* __restrict__ cnt, int pos0, int kp, int ntop) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_prefix, s_k, s_gt;
    __shared__ int s_off[1024], s_eq[1024];
    int c = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    int pos = pos0 + c, nv = (pos + 1) / kp;
    if (nv <= ntop) { if (tid == 0) cnt[c] = -1; return; }
    const unsigned int* bits = (const unsigned int*)(sc + (size_t)c * max_pools); // scores >= 0: bit order = value order
    unsigned int prefix = 0, mask = 0, k = (unsigned int)ntop; // find the k-th largest
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += nt) hist[b] = 0;
        __syncthreads();
        for (int j = tid; j < nv; j += nt) {
            unsigned int v = bits[j];
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255u], 1u);
        }
        __syncthreads();
        {
            __shared__ unsigned int s_pk3[3];
            q4_pick_bin(hist, k, prefix, shift, s_pk3, (int*)&s_pk3[2]);
            __syncthreads();
            s_prefix = s_pk3[0]; s_k = s_pk3[1];
        }
        __syncthreads();
        prefix = s_prefix; k = s_k; mask |= 255u << shift;
        __syncthreads();
    }
    unsigned int thr = prefix; // the k-th largest value; take every v > thr and the first k ties
    int per = (nv + nt - 1) / nt, j0 = tid * per, j1 = min(nv, j0 + per);
    int gt = 0, eq = 0;
    for (int j = j0; j < j1; ++j) { unsigned int v = bits[j]; gt += v > thr; eq += v == thr; }
    __shared__ int wtmp_s[32];
    int tgt_s, teq_s;
    int o_gt = q4_bscan_excl(gt, wtmp_s, tgt_s);   // exclusive scans (same integers as the old serial loop)
    int o_eq = q4_bscan_excl(eq, wtmp_s, teq_s);
    if (tid == 0) s_gt = (unsigned int)tgt_s;
    __syncthreads();
    int need_eq = (int)k;                 // ties still to take
    int base_eq = (int)s_gt;              // ties are written after all strictly greater blocks
    int* out = cells + (size_t)c * max_sel;
    for (int j = j0; j < j1; ++j) {
        unsigned int v = bits[j];
        int slot = -1;
        if (v > thr) slot = o_gt++;
        else if (v == thr) { if (o_eq < need_eq) slot = base_eq + o_eq; o_eq++; }
        if (slot >= 0) for (int m = 0; m < kp; ++m) out[slot * kp + m] = j * kp + m;
    }
    __syncthreads();
    if (tid == 0) {
        int n = ntop * kp, tail = (pos + 1) % kp;
        for (int m = 0; m < tail; ++m) out[n++] = pos - m;
        cnt[c] = n;
    }
}


// ---- QSA selection for long contexts in two steps (exact, same output as q4_idx_select). Step 1: the scores are cut
// into nchunk ranges, one CTA each keeps its own top `ntop` (ties to the lower index), written in index order. The
// global top ntop is contained in the union of the local ones (a chunk can hold at most ntop - 1 values strictly above
// the global threshold, and the global ties are the lowest-index ones, a prefix of each chunk's ties). Step 2 runs
// q4_idx_select's algorithm over the candidates (index order kept), so the cell list is identical.
// the radix bin holding the k-th largest: largest b with sum(hist[b..255]) >= k (b = 0 if none), and the count above
// it; 256 threads scan the bins in parallel (same result as the serial loop from the top bin down)
__device__ __forceinline__ void q4_pick_bin(const unsigned int* hist, unsigned int k, unsigned int prefix, int shift,
                                            unsigned int* s_pk, int* s_best) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) *s_best = 256;
    __shared__ unsigned int wsum8[8];
    unsigned int h = 0, x = 0;
    if (tid < 256) {
        h = hist[255 - tid];
        x = h;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum8[warp] = x;
    }
    __syncthreads();
    if (tid < 256) {
        unsigned int before = 0;
        for (int w = 0; w < warp; ++w) before += wsum8[w];
        x += before;                                  // sum of hist[255 - tid .. 255]
        if (x >= k && 255 - tid > 0) atomicMin(s_best, tid);
    }
    __syncthreads();
    if (tid < 256) {
        int bt = *s_best;                             // first (from the top) bin reaching k; 256: none above bin 0
        int b = bt < 256 ? 255 - bt : 0;
        if (tid == 255 - b) {                         // this thread holds bin b: count strictly above = x - h
            s_pk[0] = prefix | ((unsigned int)b << shift);
            s_pk[1] = k - (x - h);
        }
    }
}
__device__ __forceinline__ int q4_bscan_excl(int v, int* wtmp, int& total) {   // blockDim.x multiple of 32, <= 1024
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) wtmp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int t = lane < nw ? wtmp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, t, o); if (lane >= o) t += y; }
        if (lane < nw) wtmp[lane] = t;
    }
    __syncthreads();
    int before = warp > 0 ? wtmp[warp - 1] : 0;
    total = wtmp[nw - 1];
    __syncthreads();
    return before + x - v;
}
// radix select over vals[0..n) (or a strided accessor): the k-th largest value and how many of its ties to take
template <typename F>
__device__ __forceinline__ void q4_radix_kth(F val, int n, unsigned int k, unsigned int* hist, unsigned int* s_pk, unsigned int& thr, unsigned int& krem) {
    int tid = threadIdx.x, nt = blockDim.x;
    unsigned int prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += nt) hist[b] = 0;
        __syncthreads();
        for (int j = tid; j < n; j += nt) {
            unsigned int v = val(j);
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255u], 1u);
        }
        __syncthreads();
        q4_pick_bin(hist, k, prefix, shift, s_pk, (int*)&s_pk[2]);
        __syncthreads();
        prefix = s_pk[0]; k = s_pk[1]; mask |= 255u << shift;
        __syncthreads();
    }
    thr = prefix; krem = k;
}
extern "C" __global__ void __launch_bounds__(1024) q4_isel_local(const float* __restrict__ sc, int max_pools, unsigned int* __restrict__ candv,
        int* __restrict__ candi, int cand_stride, int pos0, int kp, int ntop, int nchunk) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_pk[3];
    __shared__ int wtmp[32];
    int ch = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, nt = blockDim.x;
    int pos = pos0 + c, nv = (pos + 1) / kp;
    if (nv <= ntop) return;
    int per_c = (nv + nchunk - 1) / nchunk, jc0 = min(nv, ch * per_c), jc1 = min(nv, jc0 + per_c), len = jc1 - jc0;
    if (len <= 0) return;
    const unsigned int* bits = (const unsigned int*)(sc + (size_t)c * max_pools);
    bool all = len <= ntop;
    unsigned int thr = 0, krem = 0;
    if (!all) q4_radix_kth([&](int j) { return bits[jc0 + j]; }, len, (unsigned int)ntop, hist, s_pk, thr, krem);
    int per = (len + nt - 1) / nt, j0 = jc0 + tid * per, j1 = min(jc1, j0 + per);
    int gt = 0, eq = 0;
    for (int j = j0; j < j1; ++j) { unsigned int v = bits[j]; if (all || v > thr) ++gt; else if (v == thr) ++eq; }
    int tot;
    int eqoff = q4_bscan_excl(eq, wtmp, tot);
    int take_eq = all ? 0 : max(0, min(eq, (int)krem - eqoff));
    int o = q4_bscan_excl(gt + take_eq, wtmp, tot);
    size_t base = (size_t)c * cand_stride + (size_t)ch * min(ntop, per_c);
    int eqseen = eqoff;
    for (int j = j0; j < j1; ++j) {
        unsigned int v = bits[j];
        bool take = all || v > thr;
        if (!take && v == thr) { take = eqseen < (int)krem; ++eqseen; }
        if (take) { candv[base + o] = v; candi[base + o] = j; ++o; }
    }
}
extern "C" __global__ void __launch_bounds__(1024) q4_isel_merge(const unsigned int* __restrict__ candv, const int* __restrict__ candi, int cand_stride,
        int nchunk, int* __restrict__ cells, int max_sel, int* __restrict__ cnt, int pos0, int kp, int ntop) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_pk[3];
    __shared__ int wtmp[32];
    int c = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    int pos = pos0 + c, nv = (pos + 1) / kp;
    if (nv <= ntop) { if (tid == 0) cnt[c] = -1; return; }
    int per_c = (nv + nchunk - 1) / nchunk, n = 0;
    for (int ch = 0; ch < nchunk; ++ch) { int jc0 = min(nv, ch * per_c), len = min(nv, jc0 + per_c) - jc0; n += min(ntop, max(len, 0)); }
    const unsigned int* bits = candv + (size_t)c * cand_stride;
    const int* idx = candi + (size_t)c * cand_stride;
    unsigned int thr, k;
    q4_radix_kth([&](int j) { return bits[j]; }, n, (unsigned int)ntop, hist, s_pk, thr, k);
    int per = (n + nt - 1) / nt, j0 = tid * per, j1 = min(n, j0 + per);
    int gt = 0, eq = 0;
    for (int j = j0; j < j1; ++j) { unsigned int v = bits[j]; gt += v > thr; eq += v == thr; }
    int tgt, teq;
    int o_gt = q4_bscan_excl(gt, wtmp, tgt);
    int o_eq = q4_bscan_excl(eq, wtmp, teq);
    int need_eq = (int)k, base_eq = tgt;
    int* out = cells + (size_t)c * max_sel;
    for (int j = j0; j < j1; ++j) {
        unsigned int v = bits[j];
        int slot = -1;
        if (v > thr) slot = o_gt++;
        else if (v == thr) { if (o_eq < need_eq) slot = base_eq + o_eq; o_eq++; }
        if (slot >= 0) { int J = idx[j]; for (int m = 0; m < kp; ++m) out[slot * kp + m] = J * kp + m; }
    }
    __syncthreads();
    if (tid == 0) {
        int nn = ntop * kp, tail = (pos + 1) % kp;
        for (int m = 0; m < tail; ++m) out[nn++] = pos - m;
        cnt[c] = nn;
    }
}

// ---------------- fused kernels (one launch where the unfused path used several) ----------------

// residual add of a block output with the 2*sigmoid(inject) stream weights, then the next block's grouped RMSNorm
extern "C" __global__ void q4_post_norm(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inj,
                                        const float* __restrict__ w, float* __restrict__ xn, int ne, int hc, float eps, float* __restrict__ rstd) {
    __shared__ float part[32];
    int r = blockIdx.x, c = r / hc, h = r % hc;
    float ws = 2.0f * q4_sigmoid(inj[r]);
    float* x = res + (size_t)r * ne;
    const float* o = out + (size_t)c * ne;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) { float v = x[i] + o[i] * ws; x[i] = v; ss += v * v; }
    if (w == nullptr) return;
    float inv = rsqrtf(block_sum(ss, part) / (float)ne + eps);
    if (rstd != nullptr) { if (threadIdx.x == 0) rstd[r] = inv; return; }   // consumers form (res * inv) * w themselves
    float* y = xn + (size_t)r * ne;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) y[i] = x[i] * inv * w[h * ne + i];
}

// decode: MoE combine + residual add + next grouped RMSNorm in one kernel; pairs set in `mask` come from the
// CPU (host-mapped `hout`), the rest from `ed`. One block per (token, stream), 2 elements a thread.
// `mask` is a bit a pair, 64 bits: 8 rows of 8 experts (a 32-bit mask had no bit for pair 32 and up).
extern "C" __global__ void __launch_bounds__(1024) q4_moe_post_norm_h(float* __restrict__ res, const float* __restrict__ ed,
        const float* __restrict__ hout, unsigned long long mask, const float* __restrict__ wts, int k,
        const float* __restrict__ dsh, const float* __restrict__ sg, const float* __restrict__ inj,
        const float* __restrict__ w, float* __restrict__ xn, int ne, int hc, float eps) {
    __shared__ float part[32];
    int r = blockIdx.x, c = r / hc, h = r % hc;
    float ws = 2.0f * q4_sigmoid(inj[r]);
    float* x = res + (size_t)r * ne;
    float g = sg[c];
    const float* src[16];
    float wj[16];
    for (int j = 0; j < k; ++j) {
        int p = c * k + j;
        src[j] = (((mask >> p) & 1u) ? hout : ed) + (size_t)p * ne;
        wj[j] = wts[p];
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        float o = g * dsh[(size_t)c * ne + i];
        for (int j = 0; j < k; ++j) o += wj[j] * src[j][i];
        float v = x[i] + o * ws; x[i] = v; ss += v * v;
    }
    if (w == nullptr) return;
    float inv = rsqrtf(block_sum(ss, part) / (float)ne + eps);
    float* y = xn + (size_t)r * ne;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) y[i] = x[i] * inv * w[h * ne + i];
}

// ns since an arbitrary point (sm_70+), and how long the card waits for the host's answer to a ring before it goes on and says
// so in `late`: the engine thread fails at its next hybrid layer, where an endless spin would have met the Windows watchdog.
#define Q4_BELL_WAIT_NS 1000000000ull
__device__ __forceinline__ unsigned long long q4_globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The bell of the hybrid MoE (QWEN4_BELL=1): the mirror of Rust's Q4Bell, pinned host memory that the card writes and a host
// thread answers (the Inkling path's ExpertBell, src/main.rs:7340). A cache line a flag: the card writes `ring` while the host
// writes `ack` and `abort_flag`.
struct Q4Bell {
    volatile uint32_t ring;
    uint32_t pad0[15];
    volatile uint32_t ack;
    uint32_t pad1[15];
    volatile uint32_t abort_flag;
    uint32_t pad2[15];
    int32_t layer, n, rows;
    volatile int32_t late;   // the card: it stopped waiting for the last ring (Q4_BELL_WAIT_NS); the CPU rows of that layer are missing
    int32_t e[64];    // the expert of job j
    float w[64];      // its routing weight (the combine weights the row; the host does not read it)
    int32_t row[64];  // its pair: the job's row of hout; its row of x is row / k
};

// q4_moe_post_norm_h under the bell: the CPU rows are not written when the block starts. Thread 0 spins until the host answered
// the layer's ring (ack is seq[1]; 0: no miss, nothing to wait for); the barrier and the system fence show the rows to the
// block (the Inkling bell_sum_fixed_kernel, src/main.rs:9076); the mask is the device word q4_tab_bell wrote. The rows are read
// volatile: they come from the host while this kernel runs.
extern "C" __global__ void __launch_bounds__(1024) q4_moe_post_norm_hb(float* __restrict__ res, const float* __restrict__ ed,
        const volatile float* hout, const unsigned long long* dmask, const float* __restrict__ wts, int k,
        const float* __restrict__ dsh, const float* __restrict__ sg, const float* __restrict__ inj,
        const float* __restrict__ w, float* __restrict__ xn, int ne, int hc, float eps, Q4Bell* bell, const uint32_t* seq) {
    uint32_t s = seq ? seq[1] : 0u;
    if (threadIdx.x == 0 && s != 0u && bell) {
        unsigned long long t0 = q4_globaltimer();
        while (bell->ack != s && !bell->abort_flag && !bell->late) {
            __nanosleep(500);
            __threadfence_system();
            if (q4_globaltimer() - t0 > Q4_BELL_WAIT_NS) { bell->late = 1; __threadfence_system(); break; }
        }
    }
    __syncthreads();
    if (s != 0u) __threadfence_system();
    unsigned long long mask = dmask ? *dmask : 0ull;
    __shared__ float part[32];
    int r = blockIdx.x, c = r / hc, h = r % hc;
    float ws = 2.0f * q4_sigmoid(inj[r]);
    float* x = res + (size_t)r * ne;
    float g = sg[c];
    const volatile float* src[16];
    float wj[16];
    for (int j = 0; j < k; ++j) {
        int p = c * k + j;
        src[j] = (((mask >> p) & 1u) ? hout : ed) + (size_t)p * ne;
        wj[j] = wts[p];
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        float o = g * dsh[(size_t)c * ne + i];
        for (int j = 0; j < k; ++j) o += wj[j] * src[j][i];
        float v = x[i] + o * ws; x[i] = v; ss += v * v;
    }
    if (w == nullptr) return;
    float inv = rsqrtf(block_sum(ss, part) / (float)ne + eps);
    float* y = xn + (size_t)r * ne;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) y[i] = x[i] * inv * w[h * ne + i];
}

// MoE combine (routed experts * weights + gated shared expert) + residual add + next block's grouped RMSNorm
extern "C" __global__ void q4_moe_post_norm(float* __restrict__ res, const float* __restrict__ ed, const float* __restrict__ wts, int k,
                                            const float* __restrict__ dsh, const float* __restrict__ sg, const float* __restrict__ inj,
                                            const float* __restrict__ w, float* __restrict__ xn, int ne, int hc, float eps) {
    __shared__ float part[32];
    int r = blockIdx.x, c = r / hc, h = r % hc;
    float ws = 2.0f * q4_sigmoid(inj[r]);
    float* x = res + (size_t)r * ne;
    float g = sg[c];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        float o = g * dsh[(size_t)c * ne + i];
        for (int j = 0; j < k; ++j) o += wts[c * k + j] * ed[((size_t)c * k + j) * ne + i];
        float v = x[i] + o * ws; x[i] = v; ss += v * v;
    }
    if (w == nullptr) return;
    float inv = rsqrtf(block_sum(ss, part) / (float)ne + eps);
    float* y = xn + (size_t)r * ne;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) y[i] = x[i] * inv * w[h * ne + i];
}

// HC mixer second half: silu(lo/hc) -> F16 up-projection -> sigmoid-gated mean over streams -> mixed (f32 + Q8_1).
// Block = 32 output columns for up to 8 tokens, so each weight row is read once per 8 tokens.
extern "C" __global__ void q4_hc_up_mix(const float* __restrict__ lo, int nd, int nlo, const uint16_t* __restrict__ W,
                                        const float* __restrict__ xn, float* __restrict__ mixed, Q81Block* __restrict__ mq8,
                                        float* __restrict__ inj, int ne, int hc, int T) {
    __shared__ float x[8][256];
    __shared__ float gs[8][4][32];
    int c0 = blockIdx.y * 8, tn = min(8, T - c0), i0 = blockIdx.x * 32;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float s = 1.0f / (float)hc;
    for (int q = tid; q < tn * nlo; q += blockDim.x) { int c = q / nlo, j = q % nlo; float v = lo[(size_t)(c0 + c) * nd + j] * s; x[c][j] = v * q4_sigmoid(v); }
    if (blockIdx.x == 0 && nd > nlo) for (int q = tid; q < tn * hc; q += blockDim.x) { int c = q / hc, h = q % hc; inj[(c0 + c) * hc + h] = lo[(size_t)(c0 + c) * nd + nlo + h] * s; }
    __syncthreads();
    for (int rr = warp; rr < hc * 32; rr += nw) {
        int h = rr >> 5, li = rr & 31;
        const uint16_t* wr = W + (size_t)(h * ne + i0 + li) * nlo;
        float a[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) a[c] = 0.0f;
        for (int j = lane; j < nlo; j += 32) {
            float wv = f16_to_f32(wr[j]);
#pragma unroll
            for (int c = 0; c < 8; ++c) if (c < tn) a[c] += wv * x[c][j];
        }
        for (int c = 0; c < tn; ++c) { float v = warp_sum(a[c]); if (lane == 0) gs[c][h][li] = v; }
    }
    __syncthreads();
    for (int c = warp; c < tn; c += nw) {
        int i = i0 + lane;
        float m = 0.0f;
        for (int h = 0; h < hc; ++h) m += xn[((size_t)(c0 + c) * hc + h) * ne + i] * q4_sigmoid(gs[c][h][lane]);
        m /= (float)hc;
        mixed[(size_t)(c0 + c) * ne + i] = m;
        q8_1_put_warp(mq8 + (size_t)(c0 + c) * (ne >> 5), i, m);
    }
}

// routing: softmax over the experts, top-k by a parallel argmax (ties to the lower id), renormalised; shared-expert gate
extern "C" __global__ void q4_route2(const float* __restrict__ logits, int nx, int k, int* __restrict__ ids, float* __restrict__ wts,
                                     const float* __restrict__ gsh, const float* __restrict__ mixed, int ne, float* __restrict__ sg) {
    __shared__ float part[32];
    __shared__ unsigned long long best[32];
    int c = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float v = logits[c * nx + tid];
    float m = block_max(v, part);
    float e = expf(v - m);
    float s = block_sum(e, part);
    float p = e / s;
    float d = 0.0f;
    for (int i = tid; i < ne; i += blockDim.x) d += gsh[i] * mixed[(size_t)c * ne + i];
    d = block_sum(d, part);
    unsigned long long key = ((unsigned long long)__float_as_uint(p) << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned)tid);
    float tot = 0.0f;
    for (int j = 0; j < k; ++j) {
        unsigned long long kk = key;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { unsigned long long ot = __shfl_xor_sync(0xffffffffu, kk, o); kk = kk > ot ? kk : ot; }
        if (lane == 0) best[warp] = kk;
        __syncthreads();
        unsigned long long win = best[0];
        for (int q = 1; q < nw; ++q) win = win > best[q] ? win : best[q];
        int idx = (int)(0xFFFFFFFFu - (unsigned)(win & 0xFFFFFFFFull));
        float pv = __uint_as_float((unsigned)(win >> 32));
        if (tid == idx) key = 0ull;
        if (tid == 0) { ids[c * k + j] = idx; wts[c * k + j] = pv; }
        tot += pv;
        __syncthreads();
    }
    if (tid < k) wts[c * k + tid] /= tot;
    if (tid == 0) sg[c] = q4_sigmoid(d);
}

// silu(gate) * up from a [rows][gate ff | up ff] buffer, straight to Q8_1 rows of ff
extern "C" __global__ void q4_silu_q8(const float* __restrict__ gu, int ff, Q81Block* __restrict__ q8) {
    int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    float g = gu[(size_t)row * 2 * ff + i], u = gu[(size_t)row * 2 * ff + ff + i];
    q8_1_put_warp(q8 + (size_t)row * (ff >> 5), i, g * q4_sigmoid(g) * u);
}

// GDN conv (kernel 4) + silu, and the L2 norm of q/k heads, one block per 128-channel head group
// snap: nsnap slots of the conv state, slot c written after row c (a verify window keeps one state a row); nsnap < 0
// (QWEN4_COMMIT): slot 0 alone, the state before the first row, written as the kernel starts
extern "C" __global__ void q4_gdn_conv_l2(const float* __restrict__ qkvz, int nq, float* __restrict__ st, const float* __restrict__ w,
                                          float* __restrict__ co, int ch, int T, int nl2, float eps, float* __restrict__ snap, int nsnap) {
    __shared__ float part[32];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool l2 = (int)blockIdx.x < nl2;
    float s0 = st[i], s1 = st[ch + i], s2 = st[2 * ch + i];
    if (snap != nullptr && nsnap < 0) { snap[i] = s0; snap[ch + i] = s1; snap[2 * ch + i] = s2; }
    float w0 = w[i * 4], w1 = w[i * 4 + 1], w2 = w[i * 4 + 2], w3 = w[i * 4 + 3];
    for (int c = 0; c < T; ++c) {
        float x = qkvz[(size_t)c * nq + i];
        float a = w3 * x + w0 * s0 + w1 * s1 + w2 * s2;
        a = a * q4_sigmoid(a);
        if (l2) { float ss = block_sum(a * a, part); a *= rsqrtf(ss + eps); }
        co[(size_t)c * ch + i] = a;
        s0 = s1; s1 = s2; s2 = x;
        if (snap != nullptr && c < nsnap) { snap[(size_t)c * (3 * ch) + i] = s0; snap[(size_t)c * (3 * ch) + ch + i] = s1; snap[(size_t)c * (3 * ch) + 2 * ch + i] = s2; }
    }
    st[i] = s0; st[ch + i] = s1; st[2 * ch + i] = s2;
}

// prefill: the same conv + silu + L2 norm with one block per (head group, token): every output needs only the
// last 3 inputs (state for the first tokens). The state update runs after, in q4_gdn_conv_state.
__device__ __forceinline__ float gdn_xin(const float* __restrict__ qkvz, int nq, const float* __restrict__ st, int ch, int i, int t) {
    return t >= 0 ? qkvz[(size_t)t * nq + i] : st[(size_t)(3 + t) * ch + i];
}
extern "C" __global__ void q4_gdn_conv_l2_par(const float* __restrict__ qkvz, int nq, const float* __restrict__ st, const float* __restrict__ w,
                                              float* __restrict__ co, int ch, int T, int nl2, float eps) {
    __shared__ float part[32];
    int i = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    bool l2 = (int)blockIdx.x < nl2;
    float a = w[i * 4 + 3] * gdn_xin(qkvz, nq, st, ch, i, c) + w[i * 4] * gdn_xin(qkvz, nq, st, ch, i, c - 3)
            + w[i * 4 + 1] * gdn_xin(qkvz, nq, st, ch, i, c - 2) + w[i * 4 + 2] * gdn_xin(qkvz, nq, st, ch, i, c - 1);
    a = a * q4_sigmoid(a);
    if (l2) { float ss = block_sum(a * a, part); a *= rsqrtf(ss + eps); }
    co[(size_t)c * ch + i] = a;
}
extern "C" __global__ void q4_gdn_conv_state(const float* __restrict__ qkvz, int nq, float* __restrict__ st, int ch, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch) return;
    float n0 = gdn_xin(qkvz, nq, st, ch, i, T - 3), n1 = gdn_xin(qkvz, nq, st, ch, i, T - 2), n2 = gdn_xin(qkvz, nq, st, ch, i, T - 1);
    st[i] = n0; st[ch + i] = n1; st[2 * ch + i] = n2;
}

// HC up/mix v2: 16 warps a block, one 16-byte load a lane a weight row (nlo must be 256), x interleaved in shared
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_mix2(const float* __restrict__ lo, int nd, int nlo, const uint16_t* __restrict__ W,
                                        const float* __restrict__ xn, float* __restrict__ mixed, Q81Block* __restrict__ mq8,
                                        float* __restrict__ inj, int ne, int hc, int T) {
    __shared__ float xs[8][8][32];   // [token][q][lane] = x[token][lane*8+q]
    __shared__ float gs[8][4][32];
    int c0 = blockIdx.y * 8, tn = min(8, T - c0), i0 = blockIdx.x * 32;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float s = 1.0f / (float)hc;
    for (int q = tid; q < tn * 256; q += blockDim.x) {
        int c = q >> 8, j = q & 255;
        float v = lo[(size_t)(c0 + c) * nd + j] * s;
        xs[c][j & 7][j >> 3] = v * q4_sigmoid(v);
    }
    if (blockIdx.x == 0 && nd > nlo) for (int q = tid; q < tn * hc; q += blockDim.x) { int c = q / hc, h = q % hc; inj[(c0 + c) * hc + h] = lo[(size_t)(c0 + c) * nd + nlo + h] * s; }
    __syncthreads();
    for (int rr = warp; rr < hc * 32; rr += nw) {
        int h = rr >> 5, li = rr & 31;
        uint4 wv = ((const uint4*)(W + (size_t)(h * ne + i0 + li) * 256))[lane];
        const uint16_t* hw = (const uint16_t*)&wv;
        float wf[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) wf[q] = f16_to_f32(hw[q]);
        for (int c = 0; c < tn; ++c) {
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) a += wf[q] * xs[c][q][lane];
            a = warp_sum(a);
            if (lane == 0) gs[c][h][li] = a;
        }
    }
    __syncthreads();
    for (int c = warp; c < tn; c += nw) {
        int i = i0 + lane;
        float m = 0.0f;
        for (int h = 0; h < hc; ++h) m += xn[((size_t)(c0 + c) * hc + h) * ne + i] * q4_sigmoid(gs[c][h][lane]);
        m /= (float)hc;
        mixed[(size_t)(c0 + c) * ne + i] = m;
        q8_1_put_warp(mq8 + (size_t)(c0 + c) * (ne >> 5), i, m);
    }
}

// MoE combine alone, wide: out[c][i] = sg * shared + sum_j w_j * routed_j
extern "C" __global__ void q4_moe_combine2(const float* __restrict__ ed, const float* __restrict__ wts, int k,
                                           const float* __restrict__ dsh, const float* __restrict__ sg, float* __restrict__ out, int ne) {
    int c = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float a = sg[c] * dsh[(size_t)c * ne + i];
    for (int j = 0; j < k; ++j) a += wts[c * k + j] * ed[((size_t)c * k + j) * ne + i];
    out[(size_t)c * ne + i] = a;
}

// gated delta rule v2: 4 threads per value lane (each owns 32 key rows), state held in registers between the passes
template <bool FUSE_CONV>
__device__ __forceinline__ void q4_gdn_rec2_body(const float* __restrict__ co, const float* __restrict__ qkvz, int nq,
                                      const float* __restrict__ ba, int nba, const float* __restrict__ dt,
                                      const float* __restrict__ A, const float* __restrict__ norm,
                                      float* __restrict__ S, float* __restrict__ o,
                                      int T, int nk, int nv, int d, int ch, float eps, Q81Block* __restrict__ oq8,
                                      float* __restrict__ snap, int nsnap,
                                      const float* __restrict__ conv_state, const float* __restrict__ conv_weight,
                                      float* __restrict__ conv_next) {
    __shared__ float qs[128], ks[128], red[4][128], part[8];
    __shared__ float conv_vs[128], conv_squares[2][4];
    int h = blockIdx.x, tid = threadIdx.x, j = tid & 127, pt = tid >> 7, i0 = pt * 32, hk = h % nk;
    float* Sh = S + (size_t)h * d * d;
    float scale = rsqrtf((float)d);
    // the 32 state values this thread owns stay in registers for all T tokens (one load, one store)
    float sr[32];
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) sr[ii] = Sh[(size_t)(i0 + ii) * d + j];
    if (snap != nullptr && nsnap < 0) {   // a commit window (QWEN4_COMMIT): slot 0 is the state before the first row
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) snap[(size_t)h * d * d + (size_t)(i0 + ii) * d + j] = sr[ii];
    }
    for (int c = 0; c < T; ++c) {
        float v;
        if (FUSE_CONV) {
            float conv_value = 0.0f;
            if (pt < 3) {
                // Groups 0 and 1 calculate Q and K; group 2 calculates V.
                // Q and K are shared by value heads. Every CTA reads the old
                // state, and only the first head writes those channels.
                int i = pt < 2 ? (pt * nk + hk) * d + j : (2 * nk + h) * d + j;
                float s0 = conv_state[i], s1 = conv_state[ch + i], s2 = conv_state[2 * ch + i];
                float x = qkvz[i];
                const float* w = conv_weight + 4 * i;
                // Match the split convolution: round w3*x first, then
                // contract the other products in their original order.
                conv_value = __fmaf_rn(w[0], s0, __fmul_rn(w[3], x));
                conv_value = __fmaf_rn(w[1], s1, conv_value);
                conv_value = __fmaf_rn(w[2], s2, conv_value);
                conv_value *= q4_sigmoid(conv_value);
                if (pt == 2 || h == hk) {
                    conv_next[i] = s1;
                    conv_next[ch + i] = s2;
                    conv_next[2 * ch + i] = x;
                }
                if (pt < 2) {
                    float ss = warp_sum(conv_value * conv_value);
                    if ((j & 31) == 0) conv_squares[pt][j >> 5] = ss;
                } else {
                    conv_vs[j] = conv_value;
                }
            }
            __syncthreads();
            if (pt < 2) {
                float ss = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) ss += conv_squares[pt][k];
                float* vals = pt == 0 ? qs : ks;
                vals[j] = conv_value * rsqrtf(ss + eps);
            }
            v = conv_vs[j];
        } else {
            const float* r = co + (size_t)c * ch;
            if (pt == 0) { qs[j] = r[hk * d + j]; ks[j] = r[nk * d + hk * d + j]; }
            v = r[2 * nk * d + h * d + j];
        }
        float decay = expf(q4_softplus(ba[c * nba + nv + h] + dt[h]) * A[h]);
        float beta = q4_sigmoid(ba[c * nba + h]);
        __syncthreads();
        float pred = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) { float x = sr[ii] * decay; sr[ii] = x; pred += x * ks[i0 + ii]; }
        red[pt][j] = pred;
        __syncthreads();
        pred = red[0][j] + red[1][j] + red[2][j] + red[3][j];
        float delta = (v - pred) * beta;
        float out = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) {
            float x = sr[ii] + ks[i0 + ii] * delta;
            sr[ii] = x;
            if (snap != nullptr && c < nsnap) snap[(size_t)(c * nv + h) * d * d + (size_t)(i0 + ii) * d + j] = x;
            out += x * qs[i0 + ii];
        }
        __syncthreads();
        red[pt][j] = out;
        __syncthreads();
        if (pt == 0) {
            out = (red[0][j] + red[1][j] + red[2][j] + red[3][j]) * scale;
            float ss = warp_sum(out * out);
            if ((tid & 31) == 0) part[tid >> 5] = ss;
        }
        __syncthreads();
        if (pt == 0) {
            float tot = part[0] + part[1] + part[2] + part[3];
            float inv = rsqrtf(tot / (float)d + eps);
            float z = qkvz[(size_t)c * nq + ch + h * d + j];
            float val = out * inv * norm[j] * q4_sigmoid(z);
            o[((size_t)c * nv + h) * d + j] = val;
            if (oq8 != nullptr) q8_1_put_warp(oq8 + (size_t)c * ((nv * d) >> 5), h * d + j, val);
        }
        __syncthreads();
    }
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) Sh[(size_t)(i0 + ii) * d + j] = sr[ii];
}

extern "C" __global__ void __launch_bounds__(512) q4_gdn_rec2(const float* __restrict__ co, const float* __restrict__ qkvz, int nq,
                                      const float* __restrict__ ba, int nba, const float* __restrict__ dt,
                                      const float* __restrict__ A, const float* __restrict__ norm,
                                      float* __restrict__ S, float* __restrict__ o,
                                      int T, int nk, int nv, int d, int ch, float eps, Q81Block* __restrict__ oq8,
                                      float* __restrict__ snap, int nsnap) {
    q4_gdn_rec2_body<false>(co, qkvz, nq, ba, nba, dt, A, norm, S, o, T, nk, nv, d, ch, eps, oq8, snap, nsnap, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(512) q4_gdn_conv_rec(const float* __restrict__ qkvz, int nq,
        const float* __restrict__ conv_state, const float* __restrict__ conv_weight, float* __restrict__ conv_next,
        const float* __restrict__ dt, const float* __restrict__ A, const float* __restrict__ norm,
        float* __restrict__ S, float* __restrict__ o, int nk, int nv, int d, int ch, float eps, Q81Block* __restrict__ oq8) {
    const float* ba = qkvz + nq - 2 * nv;
    q4_gdn_rec2_body<true>(nullptr, qkvz, nq, ba, nq, dt, A, norm, S, o, 1, nk, nv, d, ch, eps, oq8, nullptr, 0, conv_state, conv_weight, conv_next);
}

// GDN recurrence for prefill: CTA = (head, 32 value columns), one warp; lane j owns state column j (128 rows) in
// registers, so prediction and output are lane-local dot products (no reductions, no per-token barriers). q/k/v,
// beta and decay of 32 tokens are staged in shared memory per barrier pair. Writes the pre-norm output; q4_gdn_onorm
// finishes (per-head RMS norm, gate, Q8_1).
extern "C" __global__ void __launch_bounds__(32) q4_gdn_rec3(const float* __restrict__ co, const float* __restrict__ ba, int nba,
        const float* __restrict__ dt, const float* __restrict__ A, float* __restrict__ S, float* __restrict__ o,
        int T, int nk, int nv, int ch) {
    const int D = 128, TT = 32;
    __shared__ __align__(16) float qs[TT][D], ks[TT][D];
    __shared__ float vs[TT][32], bs[TT], gs[TT];
    int h = blockIdx.x, cg = blockIdx.y, lane = threadIdx.x, hk = h % nk;
    int j = cg * 32 + lane;
    float* Sh = S + (size_t)h * D * D;
    float sr[D];
#pragma unroll
    for (int i = 0; i < D; ++i) sr[i] = Sh[(size_t)i * D + j];
    float scale = rsqrtf((float)D);
    float dth = dt[h], Ah = A[h];
    for (int c0 = 0; c0 < T; c0 += TT) {
        int tn = min(TT, T - c0);
        __syncwarp();
#pragma unroll
        for (int c = 0; c < TT; ++c) {
            if (c >= tn) break;
            const float* r = co + (size_t)(c0 + c) * ch;
            const float4* q4 = (const float4*)(r + hk * D);
            const float4* k4 = (const float4*)(r + nk * D + hk * D);
            ((float4*)qs[c])[lane] = q4[lane];
            ((float4*)ks[c])[lane] = k4[lane];
            vs[c][lane] = r[2 * nk * D + h * D + j];
            if (lane == 0) {
                bs[c] = q4_sigmoid(ba[(size_t)(c0 + c) * nba + h]);
                gs[c] = expf(q4_softplus(ba[(size_t)(c0 + c) * nba + nv + h] + dth) * Ah);
            }
        }
        __syncwarp();
        for (int c = 0; c < tn; ++c) {
            float decay = gs[c], beta = bs[c];
            float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
            for (int i = 0; i < D; i += 4) {
                float4 kk = *(const float4*)&ks[c][i];
                sr[i] *= decay; sr[i + 1] *= decay; sr[i + 2] *= decay; sr[i + 3] *= decay;
                p0 += sr[i] * kk.x; p1 += sr[i + 1] * kk.y; p2 += sr[i + 2] * kk.z; p3 += sr[i + 3] * kk.w;
            }
            float delta = (vs[c][lane] - ((p0 + p1) + (p2 + p3))) * beta;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int i = 0; i < D; i += 4) {
                float4 kk = *(const float4*)&ks[c][i];
                float4 qq = *(const float4*)&qs[c][i];
                sr[i] += kk.x * delta; sr[i + 1] += kk.y * delta; sr[i + 2] += kk.z * delta; sr[i + 3] += kk.w * delta;
                o0 += sr[i] * qq.x; o1 += sr[i + 1] * qq.y; o2 += sr[i + 2] * qq.z; o3 += sr[i + 3] * qq.w;
            }
            o[((size_t)(c0 + c) * nv + h) * D + j] = ((o0 + o1) + (o2 + o3)) * scale;
        }
    }
#pragma unroll
    for (int i = 0; i < D; ++i) Sh[(size_t)i * D + j] = sr[i];
}
// ---- GDN recurrence for prefill, chunked (delta rule in WY form, as flash-linear-attention): chunks of C = 32 tokens.
// Phase 1 (all chunks and heads in parallel): within a chunk, with lg = cumulative log decay (inclusive),
//   A[s][t] = beta_s e^(lg_s - lg_t) k_s.k_t (t < s), T = (I + A)^-1 (unit lower triangular, forward substitution),
//   W = T diag(beta e^lg) K, U0 = T diag(beta) V, P[r][s] = e^(lg_r - lg_s) q_r.k_s (s <= r).
// Phase 2 (sequential over chunks, CTA = head x 32 value columns, state in registers as in rec4):
//   U = U0 - W S0;  o_r = scale (e^lg_r (S0^T q_r) + sum_{s<=r} P[r][s] u_s);  S = e^lg_C S0 + sum_s e^(lg_C - lg_s) k_s u_s^T.
// Same arithmetic as the token loop up to the order of the f32 sums (all exponents are <= 0: no overflow).
extern "C" __global__ void __launch_bounds__(256) q4_gdn_ck1(const float* __restrict__ co, const float* __restrict__ ba, int nba,
        const float* __restrict__ dt, const float* __restrict__ Ad, float* __restrict__ Wg, float* __restrict__ U0g,
        float* __restrict__ Pg, float* __restrict__ LGg, int T, int nk, int nv, int ch) {
    const int D = 128, C = 32;
    __shared__ float Ks[C][D + 1], Qs[C][D + 1];
    __shared__ float Am[C][C + 1], Tm[C][C + 1];
    __shared__ float bet[C], lg[C], bw[C];
    int cb = blockIdx.x, h = blockIdx.y, hk = h % nk, tid = threadIdx.x;
    int c0 = cb * C, tn = min(C, T - c0);
    for (int idx = tid; idx < C * D; idx += 256) {
        int s = idx >> 7, i = idx & 127;
        bool v = s < tn;
        const float* r = co + (size_t)(c0 + (v ? s : 0)) * ch;
        Ks[s][i] = v ? r[nk * D + hk * D + i] : 0.0f;
        Qs[s][i] = v ? r[hk * D + i] : 0.0f;
    }
    if (tid < C) {
        bool v = tid < tn;
        float x = v ? ba[(size_t)(c0 + tid) * nba + nv + h] + dt[h] : 0.0f;
        lg[tid] = v ? q4_softplus(x) * Ad[h] : 0.0f;           // log of the decay; padding tokens decay by 1
        bet[tid] = v ? q4_sigmoid(ba[(size_t)(c0 + tid) * nba + h]) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) { float a = 0.0f; for (int s = 0; s < C; ++s) { a += lg[s]; lg[s] = a; } }
    __syncthreads();
    if (tid < C) bw[tid] = bet[tid] * expf(lg[tid]);
    float* P = Pg + ((size_t)cb * nv + h) * C * C;
    for (int p = tid; p < C * C; p += 256) {
        int s = p >> 5, t = p & 31;
        float kk = 0.0f, qk = 0.0f;
        if (t <= s) {
#pragma unroll 8
            for (int i = 0; i < D; ++i) { float kt = Ks[t][i]; kk += Ks[s][i] * kt; qk += Qs[s][i] * kt; }
        }
        float e = t <= s ? expf(lg[s] - lg[t]) : 0.0f;
        Am[s][t] = t < s ? bet[s] * e * kk : 0.0f;
        P[p] = t <= s ? e * qk : 0.0f;
    }
    __syncthreads();
    if (tid < 32) {   // T = (I + A)^-1 by forward substitution, lane = column
        int t = tid;
        for (int s = 0; s < C; ++s) {
            float v = s == t ? 1.0f : 0.0f;
            if (t < s) { float a = 0.0f; for (int m = t; m < s; ++m) a += Am[s][m] * Tm[m][t]; v = -a; }
            Tm[s][t] = v;
            __syncwarp();
        }
    }
    __syncthreads();
    float* Wd = Wg + ((size_t)cb * nv + h) * C * D;
    for (int idx = tid; idx < C * D; idx += 256) {
        int r = idx >> 7, i = idx & 127;
        float a = 0.0f;
        for (int s = 0; s <= r; ++s) a += Tm[r][s] * (bw[s] * Ks[s][i]);
        Wd[idx] = a;
    }
    __syncthreads();
    for (int idx = tid; idx < C * D; idx += 256) {   // V of this value head into Qs
        int s = idx >> 7, j = idx & 127;
        Qs[s][j] = s < tn ? co[(size_t)(c0 + s) * ch + 2 * nk * D + h * D + j] : 0.0f;
    }
    __syncthreads();
    float* Ud = U0g + ((size_t)cb * nv + h) * C * D;
    for (int idx = tid; idx < C * D; idx += 256) {
        int r = idx >> 7, j = idx & 127;
        float a = 0.0f;
        for (int s = 0; s <= r; ++s) a += Tm[r][s] * (bet[s] * Qs[s][j]);
        Ud[idx] = a;
    }
    if (tid < C) LGg[((size_t)cb * nv + h) * C + tid] = lg[tid];
}

extern "C" __global__ void __launch_bounds__(128) q4_gdn_ck2(const float* __restrict__ co, const float* __restrict__ Wg,
        const float* __restrict__ U0g, const float* __restrict__ Pg, const float* __restrict__ LGg, float* __restrict__ S,
        float* __restrict__ o, int T, int nk, int nv, int ch) {
    const int D = 128, C = 32;
    __shared__ __align__(16) float Ts[C][D];
    __shared__ float red[4][C][33];
    __shared__ float Us[C][33], Pm[C][C + 1], lgs[C], es[C];
    int h = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x, lane = tid & 31, pt = tid >> 5, hk = h % nk;
    int j = cg * 32 + lane, i0 = pt * 32;
    float* Sh = S + (size_t)h * D * D;
    float sr[32];
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) sr[ii] = Sh[(size_t)(i0 + ii) * D + j];
    float scale = rsqrtf((float)D);
    int nch = (T + C - 1) / C;
    for (int cb = 0; cb < nch; ++cb) {
        int c0 = cb * C, tn = min(C, T - c0);
        size_t base = (size_t)cb * nv + h;
        __syncthreads();
        {
            const float4* w4 = (const float4*)(Wg + base * C * D);
            for (int q = tid; q < C * D / 4; q += 128) ((float4*)&Ts[0][0])[q] = w4[q];
            const float* P = Pg + base * C * C;
            for (int q = tid; q < C * C; q += 128) Pm[q >> 5][q & 31] = P[q];
            if (tid < C) lgs[tid] = LGg[base * C + tid];
        }
        __syncthreads();
        // U = U0 - W S0: partial over this warp's 32 state rows
#pragma unroll 4
        for (int r = 0; r < C; ++r) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int ii = 0; ii < 32; ii += 4) {
                float4 w = *(const float4*)&Ts[r][i0 + ii];
                a0 += w.x * sr[ii]; a1 += w.y * sr[ii + 1]; a2 += w.z * sr[ii + 2]; a3 += w.w * sr[ii + 3];
            }
            red[pt][r][lane] = (a0 + a1) + (a2 + a3);
        }
        if (tid < C) es[tid] = expf(lgs[C - 1] - lgs[tid]);
        __syncthreads();
        for (int r = pt * 8; r < pt * 8 + 8; ++r)
            Us[r][lane] = U0g[(base * C + r) * D + j] - ((red[0][r][lane] + red[1][r][lane]) + (red[2][r][lane] + red[3][r][lane]));
        __syncthreads();
        for (int q = tid; q < C * D / 4; q += 128) {   // Q of the chunk
            int s = q >> 5, i4 = q & 31;
            ((float4*)Ts[s])[i4] = s < tn ? ((const float4*)(co + (size_t)(c0 + s) * ch + hk * D))[i4] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
#pragma unroll 4
        for (int r = 0; r < C; ++r) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int ii = 0; ii < 32; ii += 4) {
                float4 w = *(const float4*)&Ts[r][i0 + ii];
                a0 += w.x * sr[ii]; a1 += w.y * sr[ii + 1]; a2 += w.z * sr[ii + 2]; a3 += w.w * sr[ii + 3];
            }
            red[pt][r][lane] = (a0 + a1) + (a2 + a3);
        }
        __syncthreads();
        for (int r = pt * 8; r < pt * 8 + 8; ++r) {
            if (r >= tn) break;
            float o1 = expf(lgs[r]) * ((red[0][r][lane] + red[1][r][lane]) + (red[2][r][lane] + red[3][r][lane]));
            float o2 = 0.0f;
            for (int s = 0; s <= r; ++s) o2 += Pm[r][s] * Us[s][lane];
            o[((size_t)(c0 + r) * nv + h) * D + j] = (o1 + o2) * scale;
        }
        __syncthreads();
        for (int q = tid; q < C * D / 4; q += 128) {   // K of the chunk
            int s = q >> 5, i4 = q & 31;
            ((float4*)Ts[s])[i4] = s < tn ? ((const float4*)(co + (size_t)(c0 + s) * ch + nk * D + hk * D))[i4] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        float eC = expf(lgs[C - 1]);
#pragma unroll
        for (int ii = 0; ii < 32; ++ii) {
            float a = 0.0f;
#pragma unroll 8
            for (int s = 0; s < C; ++s) a += (es[s] * Ts[s][i0 + ii]) * Us[s][lane];
            sr[ii] = eC * sr[ii] + a;
        }
    }
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) Sh[(size_t)(i0 + ii) * D + j] = sr[ii];
}

// Reuse the prefill FP32 GEMM's hi/lo representation with FP32 accumulators.
__device__ __forceinline__ void q4_split_h2(float a, float b, uint32_t& hi, uint32_t& lo);

template <bool TransposeA, bool TransposeB = false>
__device__ __forceinline__ void q4_gdn_tile_mma(const float* a, int pitch_a, const float* b, int pitch_b, int kdim,
        float* out, uint32_t (&ah)[32][9], uint32_t (&al)[32][9], uint32_t (&bh)[32][9], uint32_t (&bl)[32][9],
        int pitch_out = 32) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
    int m0 = (warp >> 1) * 16, n0 = (warp & 1) * 16;
    float sum[2][4] = {};
    for (int k0 = 0; k0 < kdim; k0 += 16) {
        for (int i = tid; i < 32 * 8; i += 128) {
            int row = i >> 3, j = i & 7, k = k0 + 2 * j;
            float a0 = TransposeA ? a[k * pitch_a + row] : a[row * pitch_a + k];
            float a1 = TransposeA ? a[(k + 1) * pitch_a + row] : a[row * pitch_a + k + 1];
            q4_split_h2(a0, a1, ah[row][j], al[row][j]);
            float b0 = TransposeB ? b[row * pitch_b + k] : b[k * pitch_b + row];
            float b1 = TransposeB ? b[row * pitch_b + k + 1] : b[(k + 1) * pitch_b + row];
            q4_split_h2(b0, b1, bh[row][j], bl[row][j]);
        }
        __syncthreads();
        uint32_t ua[4] = {ah[m0 + grp][q], ah[m0 + grp + 8][q], ah[m0 + grp][q + 4], ah[m0 + grp + 8][q + 4]};
        uint32_t la[4] = {al[m0 + grp][q], al[m0 + grp + 8][q], al[m0 + grp][q + 4], al[m0 + grp + 8][q + 4]};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n = n0 + nt * 8 + grp;
            float* c = sum[nt];
#define Q4_GDN_TILE(A, B) asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[n][q]), "r"(B[n][q + 4]))
            Q4_GDN_TILE(la, bh);
            Q4_GDN_TILE(ua, bl);
            Q4_GDN_TILE(ua, bh);
#undef Q4_GDN_TILE
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int m = m0 + grp, n = n0 + nt * 8 + 2 * q;
        out[m * pitch_out + n] = sum[nt][0];
        out[m * pitch_out + n + 1] = sum[nt][1];
        out[(m + 8) * pitch_out + n] = sum[nt][2];
        out[(m + 8) * pitch_out + n + 1] = sum[nt][3];
    }
    __syncthreads();
}

// Independent chunk setup. Products use the same split operands as phase
// two; the log-decay scan and triangular inverse stay in FP32.
extern "C" __global__ void __launch_bounds__(128) q4_gdn_ck1_tc(const float* __restrict__ co, const float* __restrict__ ba, int nba,
        const float* __restrict__ dt, const float* __restrict__ Ad, float* __restrict__ Wg, float* __restrict__ U0g,
        float* __restrict__ Pg, float* __restrict__ LGg, int T, int nk, int nv, int ch) {
    const int D = 128, C = 32;
    __shared__ float k_rows[C][D], data[C][D], a[C][C], inverse[C][C];
    __shared__ uint32_t ah[C][9], al[C][9], bh[C][9], bl[C][9];
    __shared__ float beta[C], lg[C], bw[C];
    int cb = blockIdx.x, h = blockIdx.y, hk = h % nk, tid = threadIdx.x;
    int c0 = cb * C, tn = min(C, T - c0);
    for (int i = tid; i < C * D; i += 128) {
        int r = i / D, j = i % D;
        const float* src = co + (size_t)(c0 + (r < tn ? r : 0)) * ch;
        k_rows[r][j] = r < tn ? src[(nk + hk) * D + j] : 0.0f;
        data[r][j] = r < tn ? src[hk * D + j] : 0.0f;
    }
    if (tid < C) {
        bool valid = tid < tn;
        const float* row = ba + (size_t)(c0 + (valid ? tid : 0)) * nba;
        lg[tid] = valid ? q4_softplus(row[nv + h] + dt[h]) * Ad[h] : 0.0f;
        beta[tid] = valid ? q4_sigmoid(row[h]) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < C; ++r) { sum += lg[r]; lg[r] = sum; }
    }
    __syncthreads();
    if (tid < C) bw[tid] = beta[tid] * expf(lg[tid]);

    size_t base = (size_t)cb * nv + h;
    float* p = Pg + base * C * C;
    q4_gdn_tile_mma<false, true>(&k_rows[0][0], D, &k_rows[0][0], D, D, &a[0][0], ah, al, bh, bl);
    q4_gdn_tile_mma<false, true>(&data[0][0], D, &k_rows[0][0], D, D, p, ah, al, bh, bl);
    for (int i = tid; i < C * C; i += 128) {
        int r = i / C, j = i % C;
        float e = j <= r ? expf(lg[r] - lg[j]) : 0.0f;
        a[r][j] = j < r ? beta[r] * e * a[r][j] : 0.0f;
        p[i] = j <= r ? e * p[i] : 0.0f;
    }
    __syncthreads();
    if (tid < C) {
        for (int r = 0; r < C; ++r) {
            float v = r == tid ? 1.0f : 0.0f;
            if (tid < r) {
                float sum = 0.0f;
                for (int k = tid; k < r; ++k) sum += a[r][k] * inverse[k][tid];
                v = -sum;
            }
            inverse[r][tid] = v;
            __syncwarp();
        }
    }
    for (int i = tid; i < C * D; i += 128) {
        int r = i / D, j = i % D;
        k_rows[r][j] *= bw[r];
        data[r][j] = r < tn ? beta[r] * co[(size_t)(c0 + r) * ch + (2 * nk + h) * D + j] : 0.0f;
    }
    if (tid < C) LGg[base * C + tid] = lg[tid];
    __syncthreads();
    float* w = Wg + base * C * D;
    float* u = U0g + base * C * D;
    for (int col = 0; col < D; col += C) {
        q4_gdn_tile_mma<false>(&inverse[0][0], C, &k_rows[0][col], D, C, w + col, ah, al, bh, bl, D);
        q4_gdn_tile_mma<false>(&inverse[0][0], C, &data[0][col], D, C, u + col, ah, al, bh, bl, D);
    }
}

// WY recurrence phase 2. Terms and masking match the FP32 version. The
// original recurrent state stays FP32 across chunks; only MMA operands split.
extern "C" __global__ void __launch_bounds__(128) q4_gdn_ck2_tc(const float* __restrict__ co, const float* __restrict__ Wg,
        const float* __restrict__ U0g, const float* __restrict__ Pg, const float* __restrict__ LGg, float* __restrict__ S,
        float* __restrict__ o, int T, int nk, int nv, int ch) {
    const int D = 128, C = 32;
    __shared__ float state[D][C], tile[C][D], out[C][C], u[C][C];
    __shared__ uint32_t ah[C][9], al[C][9], bh[C][9], bl[C][9];
    __shared__ float eq[C], ek[C];
    int h = blockIdx.x, vg = blockIdx.y * C, tid = threadIdx.x, hk = h % nk;
    float* Sh = S + (size_t)h * D * D + vg;
    for (int i = tid; i < D * C; i += 128) state[i / C][i % C] = Sh[(i / C) * D + i % C];
    __syncthreads();
    const float scale = rsqrtf((float)D);
    for (int c0 = 0; c0 < T; c0 += C) {
        int tn = min(C, T - c0);
        size_t base = (size_t)(c0 / C) * nv + h;
        const float* lg = LGg + base * C;
        q4_gdn_tile_mma<false>(Wg + base * C * D, D, &state[0][0], C, D, &out[0][0], ah, al, bh, bl);
        for (int i = tid; i < C * C; i += 128) {
            int r = i / C, j = i % C;
            u[r][j] = U0g[(base * C + r) * D + vg + j] - out[r][j];
        }
        for (int i = tid; i < C * D; i += 128) {
            int r = i / D, j = i % D;
            tile[r][j] = r < tn ? co[(size_t)(c0 + r) * ch + hk * D + j] : 0.0f;
        }
        if (tid < C) {
            eq[tid] = expf(lg[tid]);
            ek[tid] = expf(lg[C - 1] - lg[tid]);
        }
        __syncthreads();
        q4_gdn_tile_mma<false>(&tile[0][0], D, &state[0][0], C, D, &out[0][0], ah, al, bh, bl);
        for (int i = tid; i < C * C; i += 128) {
            int r = i / C, j = i % C;
            if (r < tn) o[((size_t)(c0 + r) * nv + h) * D + vg + j] = eq[r] * out[r][j];
        }
        __syncthreads();
        q4_gdn_tile_mma<false>(Pg + base * C * C, C, &u[0][0], C, C, &out[0][0], ah, al, bh, bl);
        for (int i = tid; i < C * C; i += 128) {
            int r = i / C, j = i % C;
            if (r < tn) {
                float* row = o + ((size_t)(c0 + r) * nv + h) * D + vg;
                row[j] = (row[j] + out[r][j]) * scale;
            }
        }
        for (int i = tid; i < C * D; i += 128) {
            int r = i / D, j = i % D;
            tile[r][j] = r < tn ? ek[r] * co[(size_t)(c0 + r) * ch + (nk + hk) * D + j] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < D; k += C) {
            q4_gdn_tile_mma<true>(&tile[0][k], D, &u[0][0], C, C, &out[0][0], ah, al, bh, bl);
            for (int i = tid; i < C * C; i += 128) {
                int r = i / C, j = i % C;
                state[k + r][j] = eq[C - 1] * state[k + r][j] + out[r][j];
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < D * C; i += 128) Sh[(i / C) * D + i % C] = state[i / C][i % C];
}

// GDN recurrence for prefill, v6: CTA = one warp = (head, 32 value columns); each lane holds all 128 state rows of its
// column (128 registers), so a token needs no barrier and no cross-warp reduction. The row sums keep v4's order (four
// 32-row partial sums, then (p0 + p1) + (p2 + p3)), so the results are bit-identical to v4. Inputs staged 16 tokens at a time.
extern "C" __global__ void __launch_bounds__(32) q4_gdn_rec6(const float* __restrict__ co, const float* __restrict__ ba, int nba,
        const float* __restrict__ dt, const float* __restrict__ A, float* __restrict__ S, float* __restrict__ o,
        int T, int nk, int nv, int ch) {
    const int D = 128, TT = 16;
    __shared__ __align__(16) float qs[TT][D], ks[TT][D];
    __shared__ float vs[TT][32], bs[TT], gs[TT];
    int h = blockIdx.x, cg = blockIdx.y, lane = threadIdx.x, hk = h % nk;
    int j = cg * 32 + lane;
    float* Sh = S + (size_t)h * D * D;
    float sr[D];
#pragma unroll
    for (int i = 0; i < D; ++i) sr[i] = Sh[(size_t)i * D + j];
    float scale = rsqrtf((float)D);
    float dth = dt[h], Ah = A[h];
    for (int c0 = 0; c0 < T; c0 += TT) {
        int tn = min(TT, T - c0);
        __syncwarp();
        for (int idx = lane; idx < tn * 64; idx += 32) {
            int c = idx >> 6, q = idx & 63;
            const float* r = co + (size_t)(c0 + c) * ch;
            if (q < 32) ((float4*)qs[c])[q] = ((const float4*)(r + hk * D))[q];
            else ((float4*)ks[c])[q - 32] = ((const float4*)(r + nk * D + hk * D))[q - 32];
        }
        for (int c = 0; c < tn; ++c) vs[c][lane] = co[(size_t)(c0 + c) * ch + 2 * nk * D + h * D + j];
        if (lane < tn) {
            bs[lane] = q4_sigmoid(ba[(size_t)(c0 + lane) * nba + h]);
            gs[lane] = expf(q4_softplus(ba[(size_t)(c0 + lane) * nba + nv + h] + dth) * Ah);
        }
        __syncwarp();
        for (int c = 0; c < tn; ++c) {
            float decay = gs[c];
            float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < D; i += 4) {
                float4 kk = *(const float4*)&ks[c][i];
                float x0 = sr[i] * decay, x1 = sr[i + 1] * decay, x2 = sr[i + 2] * decay, x3 = sr[i + 3] * decay;
                sr[i] = x0; sr[i + 1] = x1; sr[i + 2] = x2; sr[i + 3] = x3;
                float& pp = p[i >> 5];
                pp += x0 * kk.x; pp += x1 * kk.y; pp += x2 * kk.z; pp += x3 * kk.w;
            }
            float delta = (vs[c][lane] - ((p[0] + p[1]) + (p[2] + p[3]))) * bs[c];
            float op[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < D; i += 4) {
                float4 kk = *(const float4*)&ks[c][i];
                float4 qq = *(const float4*)&qs[c][i];
                float x0 = sr[i] + kk.x * delta, x1 = sr[i + 1] + kk.y * delta, x2 = sr[i + 2] + kk.z * delta, x3 = sr[i + 3] + kk.w * delta;
                sr[i] = x0; sr[i + 1] = x1; sr[i + 2] = x2; sr[i + 3] = x3;
                float& oo = op[i >> 5];
                oo += x0 * qq.x; oo += x1 * qq.y; oo += x2 * qq.z; oo += x3 * qq.w;
            }
            o[((size_t)(c0 + c) * nv + h) * D + j] = ((op[0] + op[1]) + (op[2] + op[3])) * scale;
        }
    }
#pragma unroll
    for (int i = 0; i < D; ++i) Sh[(size_t)i * D + j] = sr[i];
}

// GDN recurrence for prefill, v4: CTA = (head, 32 value columns), 4 warps; warp w owns state rows w*32..+32 of the
// CTA's columns (32 registers a lane). Per-token inputs staged 32 tokens at a time; two barriers a token.
extern "C" __global__ void __launch_bounds__(128) q4_gdn_rec4(const float* __restrict__ co, const float* __restrict__ ba, int nba,
        const float* __restrict__ dt, const float* __restrict__ A, float* __restrict__ S, float* __restrict__ o,
        int T, int nk, int nv, int ch) {
    const int D = 128, TT = 32;
    __shared__ __align__(16) float qs[TT][D], ks[TT][D];
    __shared__ float vs[TT][32], bs[TT], gs[TT];
    __shared__ float red[4][32], red2[4][32];
    int h = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x, lane = tid & 31, pt = tid >> 5, hk = h % nk;
    int j = cg * 32 + lane, i0 = pt * 32;
    float* Sh = S + (size_t)h * D * D;
    float sr[32];
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) sr[ii] = Sh[(size_t)(i0 + ii) * D + j];
    float scale = rsqrtf((float)D);
    float dth = dt[h], Ah = A[h];
    for (int c0 = 0; c0 < T; c0 += TT) {
        int tn = min(TT, T - c0);
        __syncthreads();
        for (int idx = tid; idx < tn * 64; idx += 128) {     // q and k: 32 float4 each a token
            int c = idx >> 6, q = idx & 63;
            const float* r = co + (size_t)(c0 + c) * ch;
            if (q < 32) ((float4*)qs[c])[q] = ((const float4*)(r + hk * D))[q];
            else ((float4*)ks[c])[q - 32] = ((const float4*)(r + nk * D + hk * D))[q - 32];
        }
        for (int idx = tid; idx < tn * 32; idx += 128) {
            int c = idx >> 5, l = idx & 31;
            vs[c][l] = co[(size_t)(c0 + c) * ch + 2 * nk * D + h * D + cg * 32 + l];
        }
        if (tid < tn) {
            bs[tid] = q4_sigmoid(ba[(size_t)(c0 + tid) * nba + h]);
            gs[tid] = expf(q4_softplus(ba[(size_t)(c0 + tid) * nba + nv + h] + dth) * Ah);
        }
        __syncthreads();
        for (int c = 0; c < tn; ++c) {
            float decay = gs[c];
            float p = 0.f;
#pragma unroll
            for (int ii = 0; ii < 32; ++ii) { float x = sr[ii] * decay; sr[ii] = x; p += x * ks[c][i0 + ii]; }
            red[pt][lane] = p;
            __syncthreads();
            float delta = (vs[c][lane] - ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]))) * bs[c];
            float op = 0.f;
#pragma unroll
            for (int ii = 0; ii < 32; ++ii) { float x = sr[ii] + ks[c][i0 + ii] * delta; sr[ii] = x; op += x * qs[c][i0 + ii]; }
            red2[pt][lane] = op;
            __syncthreads();
            if (pt == 0) o[((size_t)(c0 + c) * nv + h) * D + j] = ((red2[0][lane] + red2[1][lane]) + (red2[2][lane] + red2[3][lane])) * scale;
        }
    }
#pragma unroll
    for (int ii = 0; ii < 32; ++ii) Sh[(size_t)(i0 + ii) * D + j] = sr[ii];
}
// GDN recurrence for prefill, v5 (8 warps x 16 rows): CTA = (head, 32 value columns), 4 warps; warp w owns state rows w*32..+32 of the
// CTA's columns (32 registers a lane). Per-token inputs staged 32 tokens at a time; two barriers a token.
extern "C" __global__ void __launch_bounds__(256) q4_gdn_rec5(const float* __restrict__ co, const float* __restrict__ ba, int nba,
        const float* __restrict__ dt, const float* __restrict__ A, float* __restrict__ S, float* __restrict__ o,
        int T, int nk, int nv, int ch) {
    const int D = 128, TT = 32;
    __shared__ __align__(16) float qs[TT][D], ks[TT][D];
    __shared__ float vs[TT][32], bs[TT], gs[TT];
    __shared__ float red[8][32], red2[8][32];
    int h = blockIdx.x, cg = blockIdx.y, tid = threadIdx.x, lane = tid & 31, pt = tid >> 5, hk = h % nk;
    int j = cg * 32 + lane, i0 = pt * 16;
    float* Sh = S + (size_t)h * D * D;
    float sr[16];
#pragma unroll
    for (int ii = 0; ii < 16; ++ii) sr[ii] = Sh[(size_t)(i0 + ii) * D + j];
    float scale = rsqrtf((float)D);
    float dth = dt[h], Ah = A[h];
    for (int c0 = 0; c0 < T; c0 += TT) {
        int tn = min(TT, T - c0);
        __syncthreads();
        for (int idx = tid; idx < tn * 64; idx += 256) {     // q and k: 32 float4 each a token
            int c = idx >> 6, q = idx & 63;
            const float* r = co + (size_t)(c0 + c) * ch;
            if (q < 32) ((float4*)qs[c])[q] = ((const float4*)(r + hk * D))[q];
            else ((float4*)ks[c])[q - 32] = ((const float4*)(r + nk * D + hk * D))[q - 32];
        }
        for (int idx = tid; idx < tn * 32; idx += 256) {
            int c = idx >> 5, l = idx & 31;
            vs[c][l] = co[(size_t)(c0 + c) * ch + 2 * nk * D + h * D + cg * 32 + l];
        }
        if (tid < tn) {
            bs[tid] = q4_sigmoid(ba[(size_t)(c0 + tid) * nba + h]);
            gs[tid] = expf(q4_softplus(ba[(size_t)(c0 + tid) * nba + nv + h] + dth) * Ah);
        }
        __syncthreads();
        for (int c = 0; c < tn; ++c) {
            float decay = gs[c];
            float p = 0.f;
#pragma unroll
            for (int ii = 0; ii < 16; ++ii) { float x = sr[ii] * decay; sr[ii] = x; p += x * ks[c][i0 + ii]; }
            red[pt][lane] = p;
            __syncthreads();
            float pr = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) pr += red[w][lane];
            float delta = (vs[c][lane] - pr) * bs[c];
            float op = 0.f;
#pragma unroll
            for (int ii = 0; ii < 16; ++ii) { float x = sr[ii] + ks[c][i0 + ii] * delta; sr[ii] = x; op += x * qs[c][i0 + ii]; }
            red2[pt][lane] = op;
            __syncthreads();
            if (pt == 0) { float os = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) os += red2[w][lane];
                o[((size_t)(c0 + c) * nv + h) * D + j] = os * scale; }
        }
    }
#pragma unroll
    for (int ii = 0; ii < 16; ++ii) Sh[(size_t)(i0 + ii) * D + j] = sr[ii];
}
extern "C" __global__ void __launch_bounds__(128) q4_gdn_onorm(float* __restrict__ o, const float* __restrict__ qkvz, int nq, int ch,
        const float* __restrict__ norm, int nv, float eps, Q81Block* __restrict__ oq8) {
    __shared__ float part[32];
    int c = blockIdx.x / nv, h = blockIdx.x % nv, j = threadIdx.x, D = 128;
    float out = o[((size_t)c * nv + h) * D + j];
    float tot = block_sum(out * out, part);
    float inv = rsqrtf(tot / (float)D + eps);
    float z = qkvz[(size_t)c * nq + ch + h * D + j];
    float val = out * inv * norm[j] * q4_sigmoid(z);
    o[((size_t)c * nv + h) * D + j] = val;
    if (oq8 != nullptr) q8_1_put_warp(oq8 + (size_t)c * ((nv * D) >> 5), h * D + j, val);
}

// routed experts, decode: 4 rows a warp (independent loads in flight before the reductions); same dot code as mmvq
extern "C" __global__ void __launch_bounds__(128) q4_moe_ids4(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
                                                       const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                                                       int x_every, int n_in, int n_out, long long woff) {
    int pr = blockIdx.y;
    const uint64_t sp = slots[ids[pr]];
    if (sp == 0) return; // expert computed on the CPU (hybrid decode)
    const uint8_t* wp = (const uint8_t*)(uintptr_t)(sp + woff);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= n_out) return;
    size_t rb = type_row_bytes_dev(ty, n_in);
    const Q81Block* xr = x_q8 + (size_t)(pr / x_every) * (n_in >> 5);
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { float a[1]; mmvq_compute_row_t<1>(ty, wp + (size_t)(row0 + r) * rb, xr, n_in, a, d_iq3s_grid); acc[r] = a[0]; }
#pragma unroll
    for (int r = 0; r < 4; ++r) { float sm = warp_sum(acc[r]); if (lane == 0) y[(size_t)pr * n_out + row0 + r] = sm; }
}

// ---- lossless VRAM block cache for host-resident K/V (BasinKV-style). A pool block (4 cells) is cached only once
// complete, and cells never change after they are written, so a cached block is an exact copy. Per call:
// kvc_need stamps the blocks the tokens attend (epoch) and lists the uncached ones; kvc_alloc gives each a slot
// whose block is not needed by this call (clock hand); kvc_fill copies them over PCIe. Blocks without a slot (more
// misses than free slots) are simply read from host memory by the attention kernels.
extern "C" __global__ void q4_copy_u4(uint4* __restrict__ dst, const uint4* __restrict__ src, long long n) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) dst[i] = src[i];
}
// IQ4_NL token-embedding rows (raw, as in the file) decoded on the GPU and written to every hc stream; the same
// (float)kvalue * d as the CPU dequant, low nibbles first (bit-identical to expand_hc of the CPU-built rows)
extern "C" __global__ void q4_embed_iq4nl_hc(const uint8_t* __restrict__ raw, float* __restrict__ res, int ne, int hc, int t) {
    long long n = (long long)t * ne;
    int rb = ne / 32 * 18;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        long long c = i / ne; int j = (int)(i % ne), w = j & 31;
        const uint8_t* b = raw + c * rb + (j >> 5) * 18;
        float d = f16_to_f32((uint16_t)b[0] | ((uint16_t)b[1] << 8));
        uint8_t q = b[2 + (w & 15)];
        float v = (float)c_kvalues_iq4nl[w < 16 ? (q & 15) : (q >> 4)] * d;
        for (int h = 0; h < hc; ++h) res[(c * hc + h) * ne + j] = v;
    }
}
extern "C" __global__ void q4_expand_hc(const float* __restrict__ e, float* __restrict__ res, int ne, int hc, int t) {
    long long n = (long long)t * ne;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        long long c = i / ne; int j = (int)(i % ne);
        float v = e[i];
        for (int h = 0; h < hc; ++h) res[(c * hc + h) * ne + j] = v;
    }
}
// ---- expert sort for the prefill MoE on the GPU (no host round trip): histogram, one-block scan (segment starts and
// the list of 64-row tiles), atomic scatter (row order inside an expert does not change any result)
extern "C" __global__ void q4_sort_hist(const int* __restrict__ ids, int pairs, int* __restrict__ cnt) {
    __shared__ int h[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
    __syncthreads();
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < pairs; p += gridDim.x * blockDim.x) atomicAdd(&h[ids[p]], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) if (h[i]) atomicAdd(&cnt[i], h[i]);
}
extern "C" __global__ void __launch_bounds__(256) q4_sort_scan(const int* __restrict__ cnt, int* __restrict__ start, int* __restrict__ fill, int* __restrict__ tiles, int nx) {
    __shared__ int a[256], b[256];
    int e = threadIdx.x;
    int c = e < nx ? cnt[e] : 0, nt = (c + 63) / 64;
    a[e] = c; b[e] = nt;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        int va = e >= o ? a[e - o] : 0, vb = e >= o ? b[e - o] : 0;
        __syncthreads();
        a[e] += va; b[e] += vb;
        __syncthreads();
    }
    int st = a[e] - c, ts = b[e] - nt;
    if (e < nx) {
        start[e] = st; fill[e] = st;
        for (int t = 0; t < nt; ++t) { tiles[2 + 2 * (ts + t)] = e; tiles[3 + 2 * (ts + t)] = t * 64; }
    }
    if (e == 255) tiles[0] = b[255];
}
extern "C" __global__ void q4_sort_scatter(const int* __restrict__ ids, int pairs, int k, int* __restrict__ fill, int* __restrict__ perm, int* __restrict__ inv) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    int rank = atomicAdd(&fill[ids[p]], 1);
    perm[rank] = p / k; inv[p] = rank;
}
extern "C" __global__ void q4_hot_count(const int* __restrict__ ids, int p0, int pairs, int* __restrict__ hot) {
    int p = p0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (p < pairs) atomicAdd(&hot[ids[p]], 1);
}
extern "C" __global__ void q4_fill_i32(int* __restrict__ p, int n, int v) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = v;
}
__device__ __forceinline__ void kvc_touch(int b, int* bneed, const int* btab, int epoch, int* mlist, int* ctr, int maxmiss) {
    if (atomicExch(&bneed[b], epoch) != epoch && btab[b] < 0) {
        int i = atomicAdd(&ctr[0], 1);
        if (i < maxmiss) mlist[i] = b;
    }
}
__device__ __forceinline__ void kvc_need_row(const int* selc, int max_sel, const int* selcnt,
        int pos0, int kp, int* bneed, const int* btab, int epoch, int* mlist, int* ctr, int maxmiss,
        int c, int tid, int stride) {
    int cnt = selcnt != nullptr ? selcnt[c] : -1;
    if (cnt < 0) {
        int nb = (pos0 + c + 1) / kp;  // complete blocks
        for (int b = tid; b < nb; b += stride) kvc_touch(b, bneed, btab, epoch, mlist, ctr, maxmiss);
    } else {
        const int* sel = selc + (size_t)c * max_sel;
        int nb = cnt / kp;        // the selected blocks (complete); tail cells stay in host memory
        for (int j = tid; j < nb; j += stride) kvc_touch(sel[j * kp] / kp, bneed, btab, epoch, mlist, ctr, maxmiss);
    }
}
extern "C" __global__ void q4_kvc_need(const int* __restrict__ selc, int max_sel, const int* __restrict__ selcnt, int pos0, int kp,
        int* __restrict__ bneed, const int* __restrict__ btab, int epoch, int* __restrict__ mlist, int* __restrict__ ctr, int maxmiss) {
    kvc_need_row(selc, max_sel, selcnt, pos0, kp, bneed, btab, epoch, mlist, ctr, maxmiss,
                 blockIdx.x, threadIdx.x, blockDim.x);
}
__device__ __forceinline__ void kvc_alloc(const int* mlist, int* mslot, int* ctr, int maxmiss,
        int* sown, int* btab, const int* bneed, int epoch, int C) {
    __shared__ int wsum[32];
    __shared__ int s_tot;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    int m = min(ctr[0], maxmiss);
    int hand = ctr[1];
    int assigned = 0, scanned = 0;
    while (assigned < m && scanned < C) {
        int q = scanned + tid;
        int sl = (hand + q) % C;
        int own = q < C ? sown[sl] : 0;
        bool fr = q < C && (own < 0 || bneed[own] != epoch);
        unsigned bal = __ballot_sync(0xffffffffu, fr);
        if (lane == 0) wsum[warp] = __popc(bal);
        __syncthreads();
        int off = 0, tot = 0;
        for (int w2 = 0; w2 < nw; ++w2) { if (w2 < warp) off += wsum[w2]; tot += wsum[w2]; }
        int rank = off + __popc(bal & ((1u << lane) - 1u));
        if (fr && assigned + rank < m) {
            int k = assigned + rank, b = mlist[k];
            if (own >= 0) btab[own] = -1;
            sown[sl] = b; btab[b] = sl; mslot[k] = sl;
        }
        if (tid == 0) s_tot = tot;
        __syncthreads();
        assigned = min(m, assigned + s_tot);
        scanned += blockDim.x;
        __syncthreads();
    }
    if (tid == 0) {
        ctr[1] = (hand + min(scanned, C)) % C;
        ctr[5] = assigned;          // blocks to fill
        ctr[2] += ctr[0] - assigned; // misses left in host memory (statistics)
        ctr[3] += ctr[0];            // misses (statistics)
        ctr[0] = 0;
    }
}
extern "C" __global__ void __launch_bounds__(1024) q4_kvc_alloc(const int* __restrict__ mlist, int* __restrict__ mslot, int* __restrict__ ctr,
        int maxmiss, int* __restrict__ sown, int* __restrict__ btab, const int* __restrict__ bneed, int epoch, int C) {
    kvc_alloc(mlist, mslot, ctr, maxmiss, sown, btab, bneed, epoch, C);
}
extern "C" __global__ void __launch_bounds__(1024) q4_kvc_need_alloc(const int* __restrict__ selc, int max_sel,
        const int* __restrict__ selcnt, int pos0, int kp, int* __restrict__ bneed, int* __restrict__ btab, int epoch,
        int* __restrict__ mlist, int* __restrict__ ctr, int C, int* __restrict__ mslot, int* __restrict__ sown, int T) {
    // A single CTA covers both rows of a decode/verify call. Finish every
    // stamp before the allocator considers evictions or changes btab.
    int c = threadIdx.x / 256;
    if (c < T) {
        kvc_need_row(selc, max_sel, selcnt, pos0, kp, bneed, btab, epoch, mlist, ctr, C, c, threadIdx.x % 256, 256);
    }
    __syncthreads();
    kvc_alloc(mlist, mslot, ctr, C, sown, btab, bneed, epoch, C);
}
extern "C" __global__ void q4_kvc_fill(const int* __restrict__ mlist, const int* __restrict__ mslot, const int* __restrict__ ctr,
        const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, uint8_t* __restrict__ kcache, uint8_t* __restrict__ vcache,
        int kblk, int vblk) {
    int n = ctr[5];
    for (int k = blockIdx.x; k < n; k += gridDim.x) {
        size_t b = (size_t)mlist[k], s = (size_t)mslot[k];
        const uint4* ks = (const uint4*)(kc + b * kblk); uint4* kd = (uint4*)(kcache + s * kblk);
        for (int i = threadIdx.x; i < (kblk >> 4); i += blockDim.x) kd[i] = ks[i];
        const uint4* vs = (const uint4*)(vc + b * vblk); uint4* vd = (uint4*)(vcache + s * vblk);
        for (int i = threadIdx.x; i < (vblk >> 4); i += blockDim.x) vd[i] = vs[i];
    }
}

// ---- fused decode MoE (t <= 8; only t == 2 reads a weight row once for both of its rows, the rest row by row).
// Router: logits = W . x (F32 weights, exact) by every block; the last block to finish (atomic ticket) does
// softmax / top-k (ties to the lower id) / renormalise and the shared-expert gate.
// Every block also exports its slice of x, and the last block the ids, to host-mapped memory (hybrid MoE).
extern "C" __global__ void __launch_bounds__(128) q4_router_fused(const float* __restrict__ W, const float* __restrict__ x, int ne, int nx, int k, int t,
        float* __restrict__ logits, unsigned* __restrict__ counter, int* __restrict__ ids, float* __restrict__ wts,
        const float* __restrict__ gsh, float* __restrict__ sg, int* __restrict__ hid, float* __restrict__ hx) {
    __shared__ float part[32];
    __shared__ unsigned long long best[32];
    __shared__ int is_last;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    int row = blockIdx.x * nw + warp;
    if (row < nx && t == 2) {
        // both verify tokens in one pass over the weight row (each token's sum in the same order as below)
        const float4* w4 = (const float4*)(W + (size_t)row * ne);
        const float4* x0 = (const float4*)x;
        const float4* x1 = (const float4*)(x + (size_t)ne);
        float a = 0.0f, b = 0.0f;
#pragma unroll 4
        for (int i = lane; i < (ne >> 2); i += 32) {
            float4 wv = w4[i], xv = x0[i], yv = x1[i];
            a += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            b += wv.x * yv.x + wv.y * yv.y + wv.z * yv.z + wv.w * yv.w;
        }
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) { logits[row] = a; logits[nx + row] = b; }
    } else if (row < nx) {
        const float4* w4 = (const float4*)(W + (size_t)row * ne);
        for (int c = 0; c < t; ++c) {
            const float4* x4 = (const float4*)(x + (size_t)c * ne);
            float a = 0.0f;
            for (int i = lane; i < (ne >> 2); i += 32) { float4 wv = w4[i], xv = x4[i]; a += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w; }
            a = warp_sum(a);
            if (lane == 0) logits[c * nx + row] = a;
        }
    }
    {   // this block's slice of x to the host
        int tot = t * ne, per = (tot + gridDim.x - 1) / gridDim.x, b0 = blockIdx.x * per, b1 = min(tot, b0 + per);
        for (int i = b0 + tid; i < b1; i += blockDim.x) hx[i] = x[i];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!is_last) return;
    if (tid == 0) *counter = 0u;
    __threadfence();
    const volatile float* lg = logits;
    for (int c = 0; c < t; ++c) {
        // experts e = tid + j * blockDim.x
        float v[4]; unsigned long long key[4];
        int per_t = (nx + blockDim.x - 1) / blockDim.x;
        float m = -INFINITY;
        for (int j = 0; j < per_t; ++j) { int e = tid + j * blockDim.x; v[j] = e < nx ? lg[c * nx + e] : -INFINITY; m = fmaxf(m, v[j]); }
        m = block_max(m, part);
        float sl = 0.0f;
        for (int j = 0; j < per_t; ++j) { int e = tid + j * blockDim.x; if (e < nx) { v[j] = expf(v[j] - m); sl += v[j]; } }
        float s = block_sum(sl, part);
        for (int j = 0; j < per_t; ++j) {
            int e = tid + j * blockDim.x;
            key[j] = e < nx ? (((unsigned long long)__float_as_uint(v[j] / s) << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned)e)) : 0ull;
        }
        float d = 0.0f;
        for (int i = tid; i < ne; i += blockDim.x) d += gsh[i] * x[(size_t)c * ne + i];
        d = block_sum(d, part);
        float tot = 0.0f;
        for (int r = 0; r < k; ++r) {
            unsigned long long kk = 0ull;
            for (int j = 0; j < per_t; ++j) kk = kk > key[j] ? kk : key[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { unsigned long long ot = __shfl_xor_sync(0xffffffffu, kk, o); kk = kk > ot ? kk : ot; }
            if (lane == 0) best[warp] = kk;
            __syncthreads();
            unsigned long long win = best[0];
            for (int q = 1; q < nw; ++q) win = win > best[q] ? win : best[q];
            int idx = (int)(0xFFFFFFFFu - (unsigned)(win & 0xFFFFFFFFull));
            float pv = __uint_as_float((unsigned)(win >> 32));
            for (int j = 0; j < per_t; ++j) if (tid + j * (int)blockDim.x == idx) key[j] = 0ull;
            if (tid == 0) { ids[c * k + r] = idx; hid[c * k + r] = idx; wts[c * k + r] = pv; }
            tot += pv;
            __syncthreads();
        }
        if (tid < k) wts[c * k + tid] /= tot;
        if (tid == 0) sg[c] = q4_sigmoid(d);
        __syncthreads();
    }
}

// routed experts gate|up for every (token, slot) pair, plus the shared expert as pairs npairs.. (its own weights and
// type, the token's row of x); outputs row pr of y in both cases
extern "C" __global__ void __launch_bounds__(128) q4_moe_gu5(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
        const Q81Block* __restrict__ x_q8, float* __restrict__ y, int k, int n_in, int n_out, int npairs, int sh_ty, unsigned long long sh_w) {
    int pr = blockIdx.y;
    const uint8_t* wp; int tyy; const Q81Block* xr;
    if (pr < npairs) {
        const uint64_t sp = slots[ids[pr]];
        if (sp == 0) return;
        wp = (const uint8_t*)(uintptr_t)sp; tyy = ty; xr = x_q8 + (size_t)(pr / k) * (n_in >> 5);
    } else {
        wp = (const uint8_t*)(uintptr_t)sh_w; tyy = sh_ty; xr = x_q8 + (size_t)(pr - npairs) * (n_in >> 5);
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= n_out) return;
    size_t rb = type_row_bytes_dev(tyy, n_in);
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { float a[1]; mmvq_compute_row_t<1>(tyy, wp + (size_t)(row0 + r) * rb, xr, n_in, a, d_iq3s_grid); acc[r] = a[0]; }
#pragma unroll
    for (int r = 0; r < 4; ++r) { float sm = warp_sum(acc[r]); if (lane == 0) y[(size_t)pr * n_out + row0 + r] = sm; }
}

// down projection with silu(gate) * up -> Q8_1 done in the prologue (shared memory; same quantiser as q4_silu_q8),
// routed pairs and the shared expert (pairs npairs.., output ysh)
extern "C" __global__ void __launch_bounds__(256) q4_moe_down5(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
        const float* __restrict__ gu, float* __restrict__ y, int ff, int n_out, int npairs, long long woff, int sh_ty, unsigned long long sh_w,
        float* __restrict__ ysh) {
    __shared__ Q81Block xq[32];
    int pr = blockIdx.y;
    const uint8_t* wp; int tyy;
    if (pr < npairs) {
        const uint64_t sp = slots[ids[pr]];
        if (sp == 0) return;
        wp = (const uint8_t*)(uintptr_t)(sp + woff); tyy = ty;
    } else {
        wp = (const uint8_t*)(uintptr_t)sh_w; tyy = sh_ty;
    }
    const float* g = gu + (size_t)pr * 2 * ff;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) {
        float gv = g[i], uv = g[ff + i];
        q8_1_put_warp(xq, i, gv * q4_sigmoid(gv) * uv);
    }
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 4;
    if (row0 >= n_out) return;
    size_t rb = type_row_bytes_dev(tyy, ff);
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { float a[1]; mmvq_compute_row_t<1>(tyy, wp + (size_t)(row0 + r) * rb, xq, ff, a, d_iq3s_grid); acc[r] = a[0]; }
    float* yo = pr < npairs ? y + (size_t)pr * n_out : ysh + (size_t)(pr - npairs) * n_out;
#pragma unroll
    for (int r = 0; r < 4; ++r) { float sm = warp_sum(acc[r]); if (lane == 0) yo[row0 + r] = sm; }
}

// In two-token verification the same routed expert can occur in both
// rows. The first row owns the shared weight read and emits both results.
__device__ __forceinline__ int q4_verify_partner(const int32_t* ids, int pr, int npairs, int k) {
    if (pr >= npairs) return pr == npairs ? npairs + 1 : -2;
    int expert = ids[pr];
    int other = pr < k ? k : 0;
    for (int j = other; j < other + k; ++j) {
        if (ids[j] == expert) return pr < k ? j : -2;
    }
    return -1;
}

extern "C" __global__ void __launch_bounds__(128) q4_moe_gu5_verify(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
        const Q81Block* __restrict__ x_q8, float* __restrict__ y, int k, int n_in, int n_out, int npairs, int sh_ty, unsigned long long sh_w) {
    int pr = blockIdx.y;
    int partner = q4_verify_partner(ids, pr, npairs, k);
    if (partner == -2) return;
    bool routed = pr < npairs;
    uint64_t addr = routed ? slots[ids[pr]] : sh_w;
    if (addr == 0) return;
    const uint8_t* w = (const uint8_t*)(uintptr_t)addr;
    int wty = routed ? ty : sh_ty;
    int token = routed ? pr / k : pr - npairs;
    const Q81Block* x = x_q8 + (size_t)token * (n_in >> 5);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= n_out) return;
    size_t rb = type_row_bytes_dev(wty, n_in);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = row0 + j;
        const uint8_t* wrow = w + (size_t)row * rb;
        if (partner >= 0) {
            float a[2];
            mmvq_compute_row_t<2>(wty, wrow, x, n_in, a, d_iq3s_grid);
            float s0 = warp_sum(a[0]), s1 = warp_sum(a[1]);
            if (lane == 0) {
                y[(size_t)pr * n_out + row] = s0;
                y[(size_t)partner * n_out + row] = s1;
            }
        } else {
            float a[1];
            mmvq_compute_row_t<1>(wty, wrow, x, n_in, a, d_iq3s_grid);
            float sum = warp_sum(a[0]);
            if (lane == 0) y[(size_t)pr * n_out + row] = sum;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_down5_verify(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
        const float* __restrict__ gu, float* __restrict__ y, int ff, int n_out, int npairs, long long woff, int sh_ty, unsigned long long sh_w,
        float* __restrict__ ysh) {
    __shared__ Q81Block xq[64];
    int pr = blockIdx.y;
    int partner = q4_verify_partner(ids, pr, npairs, npairs / 2);
    if (partner == -2) return;
    bool routed = pr < npairs;
    uint64_t addr = routed ? slots[ids[pr]] : sh_w;
    if (addr == 0) return;
    const uint8_t* w = (const uint8_t*)(uintptr_t)(addr + (routed ? woff : 0));
    int wty = routed ? ty : sh_ty;
    const float* g0 = gu + (size_t)pr * 2 * ff;
    const float* g1 = partner >= 0 ? gu + (size_t)partner * 2 * ff : nullptr;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) {
        float gate = g0[i];
        q8_1_put_warp(xq, i, gate * q4_sigmoid(gate) * g0[ff + i]);
        if (g1 != nullptr) {
            gate = g1[i];
            q8_1_put_warp(xq + (ff >> 5), i, gate * q4_sigmoid(gate) * g1[ff + i]);
        }
    }
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 8 + warp) * 4;
    if (row0 >= n_out) return;
    size_t rb = type_row_bytes_dev(wty, ff);
    float* y0 = routed ? y + (size_t)pr * n_out : ysh + (size_t)(pr - npairs) * n_out;
    float* y1 = partner < 0 ? nullptr : (routed ? y + (size_t)partner * n_out : ysh + (size_t)(partner - npairs) * n_out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = row0 + j;
        const uint8_t* wrow = w + (size_t)row * rb;
        if (y1 != nullptr) {
            float a[2];
            mmvq_compute_row_t<2>(wty, wrow, xq, ff, a, d_iq3s_grid);
            float s0 = warp_sum(a[0]), s1 = warp_sum(a[1]);
            if (lane == 0) { y0[row] = s0; y1[row] = s1; }
        } else {
            float a[1];
            mmvq_compute_row_t<1>(wty, wrow, xq, ff, a, d_iq3s_grid);
            float sum = warp_sum(a[0]);
            if (lane == 0) y0[row] = sum;
        }
    }
}

// GQA attention, split over the cell range: block = (kv group, token, split); the gs query heads of a group share
// every K/V read (decisive when K/V sit in host RAM). Partials (max, sum, acc) go to `part`; q4_attn_merge finishes.
#define QA_TILE 64
extern "C" __global__ void __launch_bounds__(256) q4_attn_g(const float* __restrict__ qbuf, const uint8_t* __restrict__ kc,
        const uint8_t* __restrict__ vc, float* __restrict__ part, int pos0, int nh, int nkv, int hd, float scale,
        const int* __restrict__ selc, int max_sel, const int* __restrict__ selcnt, int kf, int vf, int nsplit,
        const int* __restrict__ btab, const uint8_t* __restrict__ kcache, const uint8_t* __restrict__ vcache) {
    __shared__ float q[8][256];
    __shared__ float st[8][QA_TILE];
    __shared__ float mh[8], ch[8], sh[8];
    int g = blockIdx.x, c = blockIdx.y, sp = blockIdx.z, gs = nh / nkv;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n = pos0 + c + 1;
    const int* sel = nullptr;
    if (selcnt != nullptr && selcnt[c] >= 0) { sel = selc + (size_t)c * max_sel; n = selcnt[c]; }
    int per = (n + nsplit - 1) / nsplit, b0 = sp * per, b1 = min(n, b0 + per);
    for (int h = 0; h < gs; ++h) q[h][tid] = qbuf[((size_t)c * nh + g * gs + h) * hd + tid];
    __syncthreads();
    int kb = kv_head_bytes(kf, hd), vb = kv_head_bytes(vf, hd);
    float m[8], l[8], acc[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) { m[h] = -INFINITY; l[h] = 0.0f; acc[h] = 0.0f; }
    for (int t0 = b0; t0 < b1; t0 += QA_TILE) {
        int tn = min(QA_TILE, b1 - t0);
        for (int tt = warp; tt < tn; tt += 8) {
            int cell = sel ? sel[t0 + tt] : t0 + tt;
            int kslot = btab ? btab[cell >> 2] : -1;   // VRAM block cache (host-resident K/V)
            const uint8_t* kr = kslot >= 0 ? kcache + ((size_t)(kslot * 4 + (cell & 3)) * nkv + g) * kb : kc + ((size_t)cell * nkv + g) * kb;
            float a[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) a[h] = 0.0f;
            for (int i = lane; i < hd; i += 32) {
                float kv = kv_get(kf, kr, i);
#pragma unroll
                for (int h = 0; h < 8; ++h) a[h] += q[h][i] * kv;
            }
#pragma unroll
            for (int h = 0; h < 8; ++h) { float v = warp_sum(a[h]); if (lane == 0) st[h][tt] = v * scale; }
        }
        __syncthreads();
        if (warp < gs) {   // warp h finishes head h's tile statistics
            int h = warp;
            float tm = -INFINITY;
            for (int tt = lane; tt < tn; tt += 32) tm = fmaxf(tm, st[h][tt]);
            tm = warp_max(tm);
            float mo = mh[h];
            float mn = fmaxf(t0 == b0 ? -INFINITY : mo, tm);
            float ts = 0.0f;
            for (int tt = lane; tt < tn; tt += 32) { float e = expf(st[h][tt] - mn); st[h][tt] = e; ts += e; }
            ts = warp_sum(ts);
            if (lane == 0) { ch[h] = t0 == b0 ? 0.0f : expf(mo - mn); mh[h] = mn; sh[h] = ts; }
        }
        __syncthreads();
        for (int h = 0; h < gs; ++h) { acc[h] *= ch[h]; l[h] = l[h] * ch[h] + sh[h]; }
        for (int tt = 0; tt < tn; ++tt) {
            int cell = sel ? sel[t0 + tt] : t0 + tt;
            int vslot = btab ? btab[cell >> 2] : -1;
            float v = kv_get(vf, vslot >= 0 ? vcache + ((size_t)(vslot * 4 + (cell & 3)) * nkv + g) * vb : vc + ((size_t)cell * nkv + g) * vb, tid);
#pragma unroll
            for (int h = 0; h < 8; ++h) acc[h] += st[h][tt] * v;
        }
        __syncthreads();
    }
    // partial record: [token][group][split][head] -> (m, l, acc[hd])
    for (int h = 0; h < gs; ++h) {
        float* pr = part + ((((size_t)c * nkv + g) * nsplit + sp) * gs + h) * (hd + 2);
        if (tid == 0) { pr[0] = b0 < b1 ? mh[h] : -INFINITY; pr[1] = b0 < b1 ? l[h] : 0.0f; }
        pr[2 + tid] = acc[h];
    }
}

// ---- prefill attention on tensor cores (f16 K/V, head dim 256, 8 query heads a KV group, pool blocks of 4 cells).
// Block = (KV group, tile of 16 tokens); warp w = tokens 2w, 2w+1 x the 8 heads (16 query rows). The union of the
// 16 tokens' selected blocks (QSA top blocks + tail, or every block when dense) is marked in shared memory with a
// per-token bit, compacted 256 blocks at a time, and streamed through shared memory 16 cells (4 blocks) at a time:
// S = Q K^T and O += P V with mma.m16n8k16, online softmax; cells a token did not select or past its position are
// masked. Writes the same partial records as q4_attn_g (one split), finished by q4_attn_merge.
#define ATC_MAXB 10240
__device__ __forceinline__ uint32_t q4_pack_h2(float lo, float hi);
extern "C" __global__ void __launch_bounds__(256, 1) q4_attn_tc(const float* __restrict__ qbuf, const uint8_t* __restrict__ kc,
        const uint8_t* __restrict__ vc, float* __restrict__ part, int pos0, int T, int nh, int nkv,
        const int* __restrict__ selc, int max_sel, const int* __restrict__ selcnt, int win,
        const int* __restrict__ btab, const uint8_t* __restrict__ kcache, const uint8_t* __restrict__ vcache, int kf, int vf) {
    const int HD = 256, GS = 8, KP = 4;
    __shared__ unsigned int mark[ATC_MAXB / 2];       // 16 token bits a block, two blocks a word (one window)
    __shared__ unsigned int ul[256];                  // compacted (block << 16 | token mask)
    __shared__ int ucnt, wsum[8];
    __shared__ __align__(16) uint16_t Ks[16][HD + 8];
    __shared__ __align__(16) uint16_t Vt[HD][16 + 8];
    int g = blockIdx.x, c0 = blockIdx.y * 16, tn = min(16, T - c0);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int pos_last = pos0 + c0 + tn - 1;
    int nvmax = pos_last / KP + 1;
    // Q fragments, pre-scaled by 1/sqrt(256) = 1/16 (exact in f16)
    int ta = c0 + 2 * warp, tb = ta + 1;
    bool va = 2 * warp < tn, vb = 2 * warp + 1 < tn;
    uint32_t qa[16][4];
    {
        const float* qra = qbuf + ((size_t)(va ? ta : c0) * nh + g * GS + grp) * HD;
        const float* qrb = qbuf + ((size_t)(vb ? tb : c0) * nh + g * GS + grp) * HD;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            int d0 = kk * 16 + tig * 2;
            qa[kk][0] = va ? q4_pack_h2(qra[d0] * 0.0625f, qra[d0 + 1] * 0.0625f) : 0u;
            qa[kk][1] = vb ? q4_pack_h2(qrb[d0] * 0.0625f, qrb[d0 + 1] * 0.0625f) : 0u;
            qa[kk][2] = va ? q4_pack_h2(qra[d0 + 8] * 0.0625f, qra[d0 + 9] * 0.0625f) : 0u;
            qa[kk][3] = vb ? q4_pack_h2(qrb[d0 + 8] * 0.0625f, qrb[d0 + 9] * 0.0625f) : 0u;
        }
    }
    float o[32][4];
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) { o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;
    int posA = pos0 + ta, posB = pos0 + tb;
    int bitA = 2 * warp, bitB = 2 * warp + 1;
    // the block range in windows of `win` blocks (the token masks of one window fit in shared memory); the online
    // softmax state carries across windows, so any context length takes this kernel
    if (win <= 0 || win > ATC_MAXB) win = ATC_MAXB;
    // split sp of gridDim.z takes an equal share of the block range (partials merged by q4_attn_merge)
    int nsp = gridDim.z, sp = blockIdx.z;
    int r0 = (int)((long long)nvmax * sp / nsp), r1 = (int)((long long)nvmax * (sp + 1) / nsp);
    for (int w0 = r0; w0 < r1; w0 += win) {
    int wn = min(win, r1 - w0);
    for (int i = tid; i < (wn + 1) / 2; i += 256) mark[i] = 0u;
    __syncthreads();
    // mark every token's blocks that fall in this window
    for (int i = warp; i < tn; i += 8) {
        int c = c0 + i, pos = pos0 + c;
        unsigned int bit = 1u << i;
        int cnt = selcnt != nullptr ? selcnt[c] : -1;
        if (cnt < 0) {
            int hi = min(pos / KP, w0 + wn - 1);
            for (int b = w0 + lane; b <= hi; b += 32) { int bb = b - w0; atomicOr(&mark[bb >> 1], bit << (16 * (bb & 1))); }
        } else {
            const int* sel = selc + (size_t)c * max_sel;
            int nb = cnt / KP;
            for (int j = lane; j < nb; j += 32) {
                int bb = sel[j * KP] / KP - w0;
                if (bb >= 0 && bb < wn) atomicOr(&mark[bb >> 1], bit << (16 * (bb & 1)));
            }
            if (lane == 0 && cnt % KP != 0) { int bb = pos / KP - w0; if (bb >= 0 && bb < wn) atomicOr(&mark[bb >> 1], bit << (16 * (bb & 1))); }
        }
    }
    __syncthreads();
    for (int cur = 0; cur < wn; cur += 256) {
        // compact the next 256 blocks of the window
        int bw = cur + tid, b = w0 + bw;
        unsigned int mk = bw < wn ? (mark[bw >> 1] >> (16 * (bw & 1))) & 0xFFFFu : 0u;
        unsigned int bal = __ballot_sync(0xffffffffu, mk != 0u);
        if (lane == 0) wsum[warp] = __popc(bal);
        __syncthreads();
        int off = 0;
        for (int w2 = 0; w2 < warp; ++w2) off += wsum[w2];
        if (mk != 0u) ul[off + __popc(bal & ((1u << lane) - 1u))] = ((unsigned int)bw << 16) | mk; // window-relative block
        if (tid == 0) { int t2 = 0; for (int w2 = 0; w2 < 8; ++w2) t2 += wsum[w2]; ucnt = t2; }
        __syncthreads();
        int nu = ucnt;
        for (int u0 = 0; u0 < nu; u0 += 4) {
            // load 16 cells (4 union blocks) of K (row-major) and V (transposed)
            {
                int cl = tid >> 4, part16 = tid & 15;           // cell 0..15, 16 dims a thread
                int ui = u0 + (cl >> 2);
                unsigned int e = ui < nu ? ul[ui] : 0u;
                int cell = (w0 + (int)(e >> 16)) * KP + (cl & 3);
                int cs = (btab != nullptr && ui < nu) ? btab[cell >> 2] : -1;   // VRAM block cache (host-resident K/V)
                size_t rc = cs >= 0 ? (size_t)(cs * 4 + (cell & 3)) * nkv + g : (size_t)cell * nkv + g;
                const uint8_t* krow = (cs >= 0 ? kcache : kc) + rc * kv_head_bytes(kf, HD);
                const uint8_t* vrow = (cs >= 0 ? vcache : vc) + rc * kv_head_bytes(vf, HD);
                if (kf == 0) {
                    const uint4* kr = (const uint4*)(krow + part16 * 32);
                    *(uint4*)&Ks[cl][part16 * 16] = kr[0];
                    *(uint4*)&Ks[cl][part16 * 16 + 8] = kr[1];
                } else if (kf == 4) {
                    // nvfp4c: this thread's 16 dims are exactly one group; paired prmt dequant by its scale
                    const uint8_t* grp = krow + part16 * 10;
                    uint32_t sh = (uint32_t)grp[8] | ((uint32_t)grp[9] << 8);
                    uint32_t scale2 = sh | (sh << 16);
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                        *(uint32_t*)&Ks[cl][part16 * 16 + 2 * q] = nvfp4c_pack_h2(grp[q], scale2);
                } else {
                    // fused dequantisation (fp8 / q8_0 / q4_0) into the f16 tile
#pragma unroll
                    for (int q = 0; q < 16; q += 2)
                        *(uint32_t*)&Ks[cl][part16 * 16 + q] = q4_pack_h2(kv_get(kf, krow, part16 * 16 + q), kv_get(kf, krow, part16 * 16 + q + 1));
                }
                if (vf == 0) {
                    const uint4* vr = (const uint4*)(vrow + part16 * 32);
                    uint4 v0 = vr[0], v1 = vr[1];
                    const uint16_t* vh0 = (const uint16_t*)&v0;
                    const uint16_t* vh1 = (const uint16_t*)&v1;
#pragma unroll
                    for (int q = 0; q < 8; ++q) { Vt[part16 * 16 + q][cl] = vh0[q]; Vt[part16 * 16 + 8 + q][cl] = vh1[q]; }
                } else if (vf == 4) {
                    const uint8_t* grp = vrow + part16 * 10;
                    uint32_t sh = (uint32_t)grp[8] | ((uint32_t)grp[9] << 8);
                    uint32_t scale2 = sh | (sh << 16);
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        uint32_t h2 = nvfp4c_pack_h2(grp[q], scale2);
                        Vt[part16 * 16 + 2 * q][cl] = (uint16_t)(h2 & 0xFFFFu); Vt[part16 * 16 + 2 * q + 1][cl] = (uint16_t)(h2 >> 16);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 16; q += 2) {
                        uint32_t h2 = q4_pack_h2(kv_get(vf, vrow, part16 * 16 + q), kv_get(vf, vrow, part16 * 16 + q + 1));
                        Vt[part16 * 16 + q][cl] = (uint16_t)(h2 & 0xFFFFu); Vt[part16 * 16 + q + 1][cl] = (uint16_t)(h2 >> 16);
                    }
                }
            }
            __syncthreads();
            // a warp whose two tokens selected none of these 16 cells skips the MMAs (exact: their scores are -inf)
            bool any = false;
#pragma unroll
            for (int q2 = 0; q2 < 4; ++q2) {
                unsigned int e2 = u0 + q2 < nu ? ul[u0 + q2] : 0u;
                any |= (va && ((e2 >> bitA) & 1u)) || (vb && ((e2 >> bitB) & 1u));
            }
            if (any) {
            // S = Q K^T: two n-tiles of 8 cells
            float sc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    uint32_t b0 = *(const uint32_t*)&Ks[nt * 8 + grp][kk * 16 + tig * 2];
                    uint32_t b1 = *(const uint32_t*)&Ks[nt * 8 + grp][kk * 16 + tig * 2 + 8];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                        : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]), "r"(b0), "r"(b1));
                }
            }
            // mask: the token's bit of the cell's block, and causality
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    int cl = nt * 8 + tig * 2 + q;
                    int ui = u0 + (cl >> 2);
                    unsigned int e = ui < nu ? ul[ui] : 0u;
                    int cell = (w0 + (int)(e >> 16)) * KP + (cl & 3);
                    bool okA = va && ((e >> bitA) & 1u) && cell <= posA;
                    bool okB = vb && ((e >> bitB) & 1u) && cell <= posB;
                    if (!okA) sc[nt][q] = -INFINITY;
                    if (!okB) sc[nt][2 + q] = -INFINITY;
                }
            // online softmax (rows grp: token A, grp + 8: token B; a row's 16 values sit in one lane quad)
            float tmA = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
            float tmB = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
            tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1)); tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
            tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1)); tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
            float nA = fmaxf(mA, tmA), nB = fmaxf(mB, tmB);
            float fA = nA == -INFINITY ? 1.0f : expf(mA - nA), fB = nB == -INFINITY ? 1.0f : expf(mB - nB);
            mA = nA; mB = nB;
            float p[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                p[nt][0] = sc[nt][0] == -INFINITY ? 0.0f : expf(sc[nt][0] - nA);
                p[nt][1] = sc[nt][1] == -INFINITY ? 0.0f : expf(sc[nt][1] - nA);
                p[nt][2] = sc[nt][2] == -INFINITY ? 0.0f : expf(sc[nt][2] - nB);
                p[nt][3] = sc[nt][3] == -INFINITY ? 0.0f : expf(sc[nt][3] - nB);
            }
            lA = lA * fA + p[0][0] + p[0][1] + p[1][0] + p[1][1];
            lB = lB * fB + p[0][2] + p[0][3] + p[1][2] + p[1][3];
            uint32_t pa0 = q4_pack_h2(p[0][0], p[0][1]), pa1 = q4_pack_h2(p[0][2], p[0][3]);
            uint32_t pa2 = q4_pack_h2(p[1][0], p[1][1]), pa3 = q4_pack_h2(p[1][2], p[1][3]);
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                o[nt][0] *= fA; o[nt][1] *= fA; o[nt][2] *= fB; o[nt][3] *= fB;
                uint32_t b0 = *(const uint32_t*)&Vt[nt * 8 + grp][tig * 2];
                uint32_t b1 = *(const uint32_t*)&Vt[nt * 8 + grp][tig * 2 + 8];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            }
            }
            __syncthreads();
        }
    }
    __syncthreads();
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    // partial records [token][group][split 0][head] -> (m, l, acc[256])
    if (va) {
        float* pr = part + ((((size_t)ta * nkv + g) * nsp + sp) * GS + grp) * (HD + 2);
        if (tig == 0) { pr[0] = mA; pr[1] = lA; }
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) { pr[2 + nt * 8 + tig * 2] = o[nt][0]; pr[2 + nt * 8 + tig * 2 + 1] = o[nt][1]; }
    }
    if (vb) {
        float* pr = part + ((((size_t)tb * nkv + g) * nsp + sp) * GS + grp) * (HD + 2);
        if (tig == 0) { pr[0] = mB; pr[1] = lB; }
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) { pr[2 + nt * 8 + tig * 2] = o[nt][2]; pr[2 + nt * 8 + tig * 2 + 1] = o[nt][3]; }
    }
}

#define ATC2_WIN 4096
__device__ __forceinline__ void q4_cpa16(void* s, const void* g, bool v);
extern "C" __global__ void __launch_bounds__(256, 1) q4_attn_tc2(const float* __restrict__ qbuf, const uint8_t* __restrict__ kc,
        const uint8_t* __restrict__ vc, float* __restrict__ part, int pos0, int T, int nh, int nkv,
        const int* __restrict__ selc, int max_sel, const int* __restrict__ selcnt, int win,
        const int* __restrict__ btab, const uint8_t* __restrict__ kcache, const uint8_t* __restrict__ vcache, int kf, int vf) {
    const int HD = 256, GS = 8, KP = 4;
    __shared__ unsigned int mark[ATC2_WIN / 2];       // 16 token bits a block, two blocks a word (one window)
    __shared__ unsigned int ul[256];                  // compacted (block << 16 | token mask)
    __shared__ int ucnt, wsum[8];
    __shared__ __align__(16) uint16_t Ks2[2][16][HD + 8];
    __shared__ __align__(16) uint16_t Vs2[2][16][HD + 8];   // V row-major, read with ldmatrix.trans
    int g = blockIdx.x, c0 = blockIdx.y * 16, tn = min(16, T - c0);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int pos_last = pos0 + c0 + tn - 1;
    int nvmax = pos_last / KP + 1;
    // Q fragments, pre-scaled by 1/sqrt(256) = 1/16 (exact in f16)
    int ta = c0 + 2 * warp, tb = ta + 1;
    bool va = 2 * warp < tn, vb = 2 * warp + 1 < tn;
    uint32_t qa[16][4];
    {
        const float* qra = qbuf + ((size_t)(va ? ta : c0) * nh + g * GS + grp) * HD;
        const float* qrb = qbuf + ((size_t)(vb ? tb : c0) * nh + g * GS + grp) * HD;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            int d0 = kk * 16 + tig * 2;
            qa[kk][0] = va ? q4_pack_h2(qra[d0] * 0.0625f, qra[d0 + 1] * 0.0625f) : 0u;
            qa[kk][1] = vb ? q4_pack_h2(qrb[d0] * 0.0625f, qrb[d0 + 1] * 0.0625f) : 0u;
            qa[kk][2] = va ? q4_pack_h2(qra[d0 + 8] * 0.0625f, qra[d0 + 9] * 0.0625f) : 0u;
            qa[kk][3] = vb ? q4_pack_h2(qrb[d0 + 8] * 0.0625f, qrb[d0 + 9] * 0.0625f) : 0u;
        }
    }
    float o[32][4];
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) { o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f; }
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;
    int posA = pos0 + ta, posB = pos0 + tb;
    int bitA = 2 * warp, bitB = 2 * warp + 1;
    // the block range in windows of `win` blocks (the token masks of one window fit in shared memory); the online
    // softmax state carries across windows, so any context length takes this kernel
    win = ATC2_WIN;
    // split sp of gridDim.z takes an equal share of the block range (partials merged by q4_attn_merge)
    int nsp = gridDim.z, sp = blockIdx.z;
    int r0 = (int)((long long)nvmax * sp / nsp), r1 = (int)((long long)nvmax * (sp + 1) / nsp);
    for (int w0 = r0; w0 < r1; w0 += win) {
    int wn = min(win, r1 - w0);
    for (int i = tid; i < (wn + 1) / 2; i += 256) mark[i] = 0u;
    __syncthreads();
    // mark every token's blocks that fall in this window
    for (int i = warp; i < tn; i += 8) {
        int c = c0 + i, pos = pos0 + c;
        unsigned int bit = 1u << i;
        int cnt = selcnt != nullptr ? selcnt[c] : -1;
        if (cnt < 0) {
            int hi = min(pos / KP, w0 + wn - 1);
            for (int b = w0 + lane; b <= hi; b += 32) { int bb = b - w0; atomicOr(&mark[bb >> 1], bit << (16 * (bb & 1))); }
        } else {
            const int* sel = selc + (size_t)c * max_sel;
            int nb = cnt / KP;
            for (int j = lane; j < nb; j += 32) {
                int bb = sel[j * KP] / KP - w0;
                if (bb >= 0 && bb < wn) atomicOr(&mark[bb >> 1], bit << (16 * (bb & 1)));
            }
            if (lane == 0 && cnt % KP != 0) { int bb = pos / KP - w0; if (bb >= 0 && bb < wn) atomicOr(&mark[bb >> 1], bit << (16 * (bb & 1))); }
        }
    }
    __syncthreads();
    for (int cur = 0; cur < wn; cur += 256) {
        // compact the next 256 blocks of the window
        int bw = cur + tid, b = w0 + bw;
        unsigned int mk = bw < wn ? (mark[bw >> 1] >> (16 * (bw & 1))) & 0xFFFFu : 0u;
        unsigned int bal = __ballot_sync(0xffffffffu, mk != 0u);
        if (lane == 0) wsum[warp] = __popc(bal);
        __syncthreads();
        int off = 0;
        for (int w2 = 0; w2 < warp; ++w2) off += wsum[w2];
        if (mk != 0u) ul[off + __popc(bal & ((1u << lane) - 1u))] = ((unsigned int)bw << 16) | mk; // window-relative block
        if (tid == 0) { int t2 = 0; for (int w2 = 0; w2 < 8; ++w2) t2 += wsum[w2]; ucnt = t2; }
        __syncthreads();
        int nu = ucnt;
        auto load2 = [&](int u0l, int bf) {
            int cl = tid >> 4, part16 = tid & 15;            // cell 0..15, 16 dims a thread
            int ui = u0l + (cl >> 2);
            bool v = ui < nu;
            unsigned int e = v ? ul[ui] : 0u;
            int cell = (w0 + (int)(e >> 16)) * KP + (cl & 3);
            int cs = (btab != nullptr && v) ? btab[cell >> 2] : -1;   // VRAM block cache (host-resident K/V)
            size_t rc = cs >= 0 ? (size_t)(cs * 4 + (cell & 3)) * nkv + g : (size_t)cell * nkv + g;
            const uint8_t* krow = (cs >= 0 ? kcache : kc) + rc * (HD * 2);
            const uint8_t* vrow = (cs >= 0 ? vcache : vc) + rc * (HD * 2);
            q4_cpa16(&Ks2[bf][cl][part16 * 16], krow + part16 * 32, v);
            q4_cpa16(&Ks2[bf][cl][part16 * 16 + 8], krow + part16 * 32 + 16, v);
            q4_cpa16(&Vs2[bf][cl][part16 * 16], vrow + part16 * 32, v);
            q4_cpa16(&Vs2[bf][cl][part16 * 16 + 8], vrow + part16 * 32 + 16, v);
            asm volatile("cp.async.commit_group;\n" ::);
        };
        if (nu > 0) load2(0, 0);
        for (int u0 = 0, it = 0; u0 < nu; u0 += 4, ++it) {
            int bf = it & 1;
            if (u0 + 4 < nu) { load2(u0 + 4, bf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
            else asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            // a warp whose two tokens selected none of these 16 cells skips the MMAs (exact: their scores are -inf)
            bool any = false;
#pragma unroll
            for (int q2 = 0; q2 < 4; ++q2) {
                unsigned int e2 = u0 + q2 < nu ? ul[u0 + q2] : 0u;
                any |= (va && ((e2 >> bitA) & 1u)) || (vb && ((e2 >> bitB) & 1u));
            }
            if (any) {
            // S = Q K^T: two n-tiles of 8 cells
            float sc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    uint32_t b0 = *(const uint32_t*)&Ks2[bf][nt * 8 + grp][kk * 16 + tig * 2];
                    uint32_t b1 = *(const uint32_t*)&Ks2[bf][nt * 8 + grp][kk * 16 + tig * 2 + 8];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                        : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]), "r"(b0), "r"(b1));
                }
            }
            // mask: the token's bit of the cell's block, and causality
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    int cl = nt * 8 + tig * 2 + q;
                    int ui = u0 + (cl >> 2);
                    unsigned int e = ui < nu ? ul[ui] : 0u;
                    int cell = (w0 + (int)(e >> 16)) * KP + (cl & 3);
                    bool okA = va && ((e >> bitA) & 1u) && cell <= posA;
                    bool okB = vb && ((e >> bitB) & 1u) && cell <= posB;
                    if (!okA) sc[nt][q] = -INFINITY;
                    if (!okB) sc[nt][2 + q] = -INFINITY;
                }
            // online softmax (rows grp: token A, grp + 8: token B; a row's 16 values sit in one lane quad)
            float tmA = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
            float tmB = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
            tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1)); tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
            tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1)); tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
            float nA = fmaxf(mA, tmA), nB = fmaxf(mB, tmB);
            float fA = nA == -INFINITY ? 1.0f : expf(mA - nA), fB = nB == -INFINITY ? 1.0f : expf(mB - nB);
            mA = nA; mB = nB;
            float p[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                p[nt][0] = sc[nt][0] == -INFINITY ? 0.0f : expf(sc[nt][0] - nA);
                p[nt][1] = sc[nt][1] == -INFINITY ? 0.0f : expf(sc[nt][1] - nA);
                p[nt][2] = sc[nt][2] == -INFINITY ? 0.0f : expf(sc[nt][2] - nB);
                p[nt][3] = sc[nt][3] == -INFINITY ? 0.0f : expf(sc[nt][3] - nB);
            }
            lA = lA * fA + p[0][0] + p[0][1] + p[1][0] + p[1][1];
            lB = lB * fB + p[0][2] + p[0][3] + p[1][2] + p[1][3];
            uint32_t pa0 = q4_pack_h2(p[0][0], p[0][1]), pa1 = q4_pack_h2(p[0][2], p[0][3]);
            uint32_t pa2 = q4_pack_h2(p[1][0], p[1][1]), pa3 = q4_pack_h2(p[1][2], p[1][3]);
            uint32_t vbase = (uint32_t)__cvta_generic_to_shared(&Vs2[bf][0][0]);
            int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lcol = (lane >> 4) * 8;
#pragma unroll
            for (int np = 0; np < 16; ++np) {
                uint32_t v0, v1, v2, v3;
                uint32_t addr = vbase + (uint32_t)((lrow * (HD + 8) + np * 16 + lcol) * 2);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(addr));
                int nt = 2 * np;
                o[nt][0] *= fA; o[nt][1] *= fA; o[nt][2] *= fB; o[nt][3] *= fB;
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(v0), "r"(v1));
                o[nt + 1][0] *= fA; o[nt + 1][1] *= fA; o[nt + 1][2] *= fB; o[nt + 1][3] *= fB;
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o[nt + 1][0]), "+f"(o[nt + 1][1]), "+f"(o[nt + 1][2]), "+f"(o[nt + 1][3])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(v2), "r"(v3));
            }
            }
            __syncthreads();
        }
    }
    __syncthreads();
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    // partial records [token][group][split 0][head] -> (m, l, acc[256])
    if (va) {
        float* pr = part + ((((size_t)ta * nkv + g) * nsp + sp) * GS + grp) * (HD + 2);
        if (tig == 0) { pr[0] = mA; pr[1] = lA; }
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) { pr[2 + nt * 8 + tig * 2] = o[nt][0]; pr[2 + nt * 8 + tig * 2 + 1] = o[nt][1]; }
    }
    if (vb) {
        float* pr = part + ((((size_t)tb * nkv + g) * nsp + sp) * GS + grp) * (HD + 2);
        if (tig == 0) { pr[0] = mB; pr[1] = lB; }
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) { pr[2 + nt * 8 + tig * 2] = o[nt][2]; pr[2 + nt * 8 + tig * 2 + 1] = o[nt][3]; }
    }
}

extern "C" __global__ void q4_attn_merge(const float* __restrict__ part, const float* __restrict__ qf, int qfs,
        float* __restrict__ out, Q81Block* __restrict__ oq8, int nh, int nkv, int hd, int nsplit) {
    int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, gs = nh / nkv, g = h / gs, hh = h % gs;
    float M = -INFINITY;
    for (int sp = 0; sp < nsplit; ++sp) M = fmaxf(M, part[((((size_t)c * nkv + g) * nsplit + sp) * gs + hh) * (hd + 2)]);
    float L = 0.0f, A = 0.0f;
    for (int sp = 0; sp < nsplit; ++sp) {
        const float* pr = part + ((((size_t)c * nkv + g) * nsplit + sp) * gs + hh) * (hd + 2);
        if (pr[0] == -INFINITY) continue;
        float w = expf(pr[0] - M);
        L += pr[1] * w;
        A += pr[2 + tid] * w;
    }
    float gate = qf[(size_t)c * qfs + h * 2 * hd + hd + tid];
    float val = A / L * q4_sigmoid(gate);
    out[((size_t)c * nh + h) * hd + tid] = val;
    if (oq8 != nullptr) q8_1_put_warp(oq8 + (size_t)c * ((nh * hd) >> 5), h * hd + tid, val);
}

// MTP input: per token and stream, [rmsnorm(e)*enorm | rmsnorm(h_s)*hnorm_s] (2*ne) as f32 and Q8_1
extern "C" __global__ void q4_mtp_in(const float* __restrict__ e, const float* __restrict__ h, const float* __restrict__ enorm,
                                     const float* __restrict__ hnorm, float* __restrict__ x, Q81Block* __restrict__ xq, int ne, int hc, float eps) {
    __shared__ float part[32];
    int r = blockIdx.x, c = r / hc, s = r % hc;
    const float* er = e + (size_t)c * ne;
    const float* hr = h + (size_t)r * ne;
    float se = 0.0f, sh = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) { se += er[i] * er[i]; sh += hr[i] * hr[i]; }
    float ie = rsqrtf(block_sum(se, part) / (float)ne + eps);
    float ih = rsqrtf(block_sum(sh, part) / (float)ne + eps);
    float* xr = x + (size_t)r * 2 * ne;
    Q81Block* qr = xq + (size_t)r * ((2 * ne) >> 5);
    for (int i = threadIdx.x; i < 2 * ne; i += blockDim.x) {
        float v = i < ne ? er[i] * ie * enorm[i] : hr[i - ne] * ih * hnorm[s * ne + i - ne];
        xr[i] = v;
        q8_1_put_warp(qr, i, v);
    }
}

extern "C" __global__ void q4_copy(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// prefill MoE on expert-sorted rows: group g = expert eid[g], rows start[g]..start[g]+cnt[g] (cnt <= 8, contiguous),
// so the multi-column dot decodes each weight block once for all the group's tokens
extern "C" __global__ void __launch_bounds__(128) q4_moe_grpc(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ geid,
        const int* __restrict__ gstart, const int* __restrict__ gcnt, const Q81Block* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, int n_groups) {
    int g = blockIdx.y;
    if (g >= n_groups) return;
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)slots[geid[g]] + (size_t)row * type_row_bytes_dev(ty, n_in);
    int r0 = gstart[g], cnt = gcnt[g];
    const Q81Block* xr = x + (size_t)r0 * (n_in >> 5);
    float acc[8];
    switch (cnt) {
        case 1: mmvq_compute_row_t<1>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        case 2: mmvq_compute_row_t<2>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        case 3: mmvq_compute_row_t<3>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        case 4: mmvq_compute_row_t<4>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        case 5: mmvq_compute_row_t<5>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        case 6: mmvq_compute_row_t<6>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        case 7: mmvq_compute_row_t<7>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
        default: mmvq_compute_row_t<8>(ty, w_row, xr, n_in, acc, d_iq3s_grid); break;
    }
    for (int c = 0; c < cnt; ++c) {
        float sm = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)(r0 + c) * n_out + row] = sm;
    }
}

// gather Q8_1 rows: dst[r] = src[idx[r]] (nb blocks a row)
extern "C" __global__ void q4_gather_q8(const Q81Block* __restrict__ src, const int* __restrict__ idx, Q81Block* __restrict__ dst, int nb) {
    int r = blockIdx.x;
    const int* s = (const int*)(src + (size_t)idx[r] * nb);
    int* d = (int*)(dst + (size_t)r * nb);
    for (int i = threadIdx.x; i < nb * 9; i += blockDim.x) d[i] = s[i];
}

// combine with routed rows in expert-sorted order: row of pair (c, j) is inv[c*k + j]
extern "C" __global__ void q4_moe_combine_perm(const float* __restrict__ ed, const int* __restrict__ inv, const float* __restrict__ wts, int k,
                                               const float* __restrict__ dsh, const float* __restrict__ sg, float* __restrict__ out, int ne) {
    int c = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float a = sg[c] * dsh[(size_t)c * ne + i];
    for (int j = 0; j < k; ++j) a += wts[c * k + j] * ed[(size_t)inv[c * k + j] * ne + i];
    out[(size_t)c * ne + i] = a;
}

// q4_moe_combine_perm followed by q4_post_norm's residual add (w == nullptr) in one pass: the combined row is added
// into the hc streams with 2*sigmoid(inject) weights, as post_norm does (same expressions: bit-identical)
extern "C" __global__ void q4_moe_combine_res(const float* __restrict__ ed, const int* __restrict__ inv, const float* __restrict__ wts, int k,
                                              const float* __restrict__ dsh, const float* __restrict__ sg, float* __restrict__ res,
                                              const float* __restrict__ inj, int ne, int hc) {
    int c = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    float a = sg[c] * dsh[(size_t)c * ne + i];
    for (int j = 0; j < k; ++j) a += wts[c * k + j] * ed[(size_t)inv[c * k + j] * ne + i];
    for (int h = 0; h < hc; ++h) {
        int r = c * hc + h;
        float ws = 2.0f * q4_sigmoid(inj[r]);
        float* x = res + (size_t)r * ne;
        x[i] = x[i] + a * ws;
    }
}

// ---- prefill GEMMs on tensor cores. Block = 4 warps; warp = 16 tokens x 64 weight rows (8 n-tiles of 8).
// Q8_0 weights x Q8_1 activations: mma.m16n8k32 s8 per 32-value block (the exact integer block dot), then both scales.
extern "C" __global__ void __launch_bounds__(128) q4_gemm_q8(const Q81Block* __restrict__ X, const uint8_t* __restrict__ W,
                                                       float* __restrict__ Y, int T, int N, int K) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tig = lane & 3;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 + warp * 16;
    int nkb = K >> 5;
    size_t wrb = (size_t)nkb * 34;
    int ta = m0 + grp, tb = ta + 8;
    bool va = ta < T, vb = tb < T;
    const Q81Block* xa = X + (size_t)(va ? ta : 0) * nkb;
    const Q81Block* xb = X + (size_t)(vb ? tb : 0) * nkb;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    for (int kb = 0; kb < nkb; ++kb) {
        const int* qa = (const int*)xa[kb].qs;
        const int* qb = (const int*)xb[kb].qs;
        int a0 = va ? qa[tig] : 0, a1 = vb ? qb[tig] : 0, a2 = va ? qa[tig + 4] : 0, a3 = vb ? qb[tig + 4] : 0;
        float da = va ? f16_to_f32(xa[kb].d) : 0.0f, db = vb ? f16_to_f32(xb[kb].d) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int nb_ = n0 + nt * 8 + grp;
            int b0 = 0, b1 = 0;
            if (nb_ < N) { const uint8_t* wb = W + (size_t)nb_ * wrb + (size_t)kb * 34; b0 = ld_i32_b2(wb + 2, tig); b1 = ld_i32_b2(wb + 2, tig + 4); }
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            int nc = n0 + nt * 8 + tig * 2;
            float dw0 = nc < N ? f16_to_f32(*(const uint16_t*)(W + (size_t)nc * wrb + (size_t)kb * 34)) : 0.0f;
            float dw1 = nc + 1 < N ? f16_to_f32(*(const uint16_t*)(W + (size_t)(nc + 1) * wrb + (size_t)kb * 34)) : 0.0f;
            acc[nt][0] += (float)c0 * da * dw0; acc[nt][1] += (float)c1 * da * dw1;
            acc[nt][2] += (float)c2 * db * dw0; acc[nt][3] += (float)c3 * db * dw1;
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = n0 + nt * 8 + tig * 2;
        if (va) { if (nc < N) Y[(size_t)ta * N + nc] = acc[nt][0]; if (nc + 1 < N) Y[(size_t)ta * N + nc + 1] = acc[nt][1]; }
        if (vb) { if (nc < N) Y[(size_t)tb * N + nc] = acc[nt][2]; if (nc + 1 < N) Y[(size_t)tb * N + nc + 1] = acc[nt][3]; }
    }
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo, float hi);
extern "C" __global__ void __launch_bounds__(128) q4_gemm_f16_sk(const float* __restrict__ X, const uint16_t* __restrict__ W,
                                                        float* __restrict__ P, int T, int N, int K, int ks) {
    // split K: block z covers K/ks columns and writes its partial to P[z][T][N]
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tig = lane & 3;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 + warp * 16;
    int kper = K / ks, kbeg = blockIdx.z * kper;
    int ta = m0 + grp, tb = ta + 8;
    bool va = ta < T, vb = tb < T;
    const float* xa = X + (size_t)(va ? ta : 0) * K;
    const float* xb = X + (size_t)(vb ? tb : 0) * K;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    for (int k0 = kbeg; k0 < kbeg + kper; k0 += 16) {
        int kc = k0 + tig * 2;
        uint32_t a0 = va ? q4_pack_h2(xa[kc], xa[kc + 1]) : 0u;
        uint32_t a1 = vb ? q4_pack_h2(xb[kc], xb[kc + 1]) : 0u;
        uint32_t a2 = va ? q4_pack_h2(xa[kc + 8], xa[kc + 9]) : 0u;
        uint32_t a3 = vb ? q4_pack_h2(xb[kc + 8], xb[kc + 9]) : 0u;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int nb_ = n0 + nt * 8 + grp;
            uint32_t b0 = 0u, b1 = 0u;
            if (nb_ < N) { const uint32_t* wr = (const uint32_t*)(W + (size_t)nb_ * K + kc); b0 = wr[0]; b1 = wr[4]; }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float* Y = P + (size_t)blockIdx.z * T * N;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = n0 + nt * 8 + tig * 2;
        if (va) { if (nc < N) Y[(size_t)ta * N + nc] = acc[nt][0]; if (nc + 1 < N) Y[(size_t)ta * N + nc + 1] = acc[nt][1]; }
        if (vb) { if (nc < N) Y[(size_t)tb * N + nc] = acc[nt][2]; if (nc + 1 < N) Y[(size_t)tb * N + nc + 1] = acc[nt][3]; }
    }
}

extern "C" __global__ void q4_sum_parts(const float* __restrict__ P, float* __restrict__ Y, int n, int parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.0f;
    for (int z = 0; z < parts; ++z) a += P[(size_t)z * n + i];
    Y[i] = a;
}

__device__ __forceinline__ uint32_t q4_pack_h2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// F16 weights x f32 activations (rounded to f16 for the tensor cores): mma.m16n8k16, f32 accumulate
extern "C" __global__ void __launch_bounds__(128) q4_gemm_f16(const float* __restrict__ X, const uint16_t* __restrict__ W,
                                                        float* __restrict__ Y, int T, int N, int K) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tig = lane & 3;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 + warp * 16;
    int ta = m0 + grp, tb = ta + 8;
    bool va = ta < T, vb = tb < T;
    const float* xa = X + (size_t)(va ? ta : 0) * K;
    const float* xb = X + (size_t)(vb ? tb : 0) * K;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 16) {
        int kc = k0 + tig * 2;
        uint32_t a0 = va ? q4_pack_h2(xa[kc], xa[kc + 1]) : 0u;
        uint32_t a1 = vb ? q4_pack_h2(xb[kc], xb[kc + 1]) : 0u;
        uint32_t a2 = va ? q4_pack_h2(xa[kc + 8], xa[kc + 9]) : 0u;
        uint32_t a3 = vb ? q4_pack_h2(xb[kc + 8], xb[kc + 9]) : 0u;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int nb_ = n0 + nt * 8 + grp;
            uint32_t b0 = 0u, b1 = 0u;
            if (nb_ < N) { const uint32_t* wr = (const uint32_t*)(W + (size_t)nb_ * K + kc); b0 = wr[0]; b1 = wr[4]; }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = n0 + nt * 8 + tig * 2;
        if (va) { if (nc < N) Y[(size_t)ta * N + nc] = acc[nt][0]; if (nc + 1 < N) Y[(size_t)ta * N + nc + 1] = acc[nt][1]; }
        if (vb) { if (nc < N) Y[(size_t)tb * N + nc] = acc[nt][2]; if (nc + 1 < N) Y[(size_t)tb * N + nc + 1] = acc[nt][3]; }
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_gemm_q8r_sk(const float* __restrict__ X, const int8_t* __restrict__ Wq, const uint16_t* __restrict__ Wd,
                                                        float* __restrict__ P, int T, int N, int K, int ks) {
    // split K: block z covers K/ks columns and writes its partial to P[z][T][N]
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tig = lane & 3;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 + warp * 16;
    int kper = K / ks, kbeg = blockIdx.z * kper;
    int ta = m0 + grp, tb = ta + 8;
    bool va = ta < T, vb = tb < T;
    const float* xa = X + (size_t)(va ? ta : 0) * K;
    const float* xb = X + (size_t)(vb ? tb : 0) * K;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    for (int k0 = kbeg; k0 < kbeg + kper; k0 += 16) {
        int kc = k0 + tig * 2;
        uint32_t a0 = va ? q4_pack_h2(xa[kc], xa[kc + 1]) : 0u;
        uint32_t a1 = vb ? q4_pack_h2(xb[kc], xb[kc + 1]) : 0u;
        uint32_t a2 = va ? q4_pack_h2(xa[kc + 8], xa[kc + 9]) : 0u;
        uint32_t a3 = vb ? q4_pack_h2(xb[kc + 8], xb[kc + 9]) : 0u;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int nb_ = n0 + nt * 8 + grp;
            uint32_t b0 = 0u, b1 = 0u;
            if (nb_ < N) { const int8_t* wq = Wq + (size_t)nb_ * K + kc; float d = f16_to_f32(Wd[(size_t)nb_ * (K >> 5) + (kc >> 5)]); b0 = q4_pack_h2(d * (float)wq[0], d * (float)wq[1]); b1 = q4_pack_h2(d * (float)wq[8], d * (float)wq[9]); }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float* Y = P + (size_t)blockIdx.z * T * N;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = n0 + nt * 8 + tig * 2;
        if (va) { if (nc < N) Y[(size_t)ta * N + nc] = acc[nt][0]; if (nc + 1 < N) Y[(size_t)ta * N + nc + 1] = acc[nt][1]; }
        if (vb) { if (nc < N) Y[(size_t)tb * N + nc] = acc[nt][2]; if (nc + 1 < N) Y[(size_t)tb * N + nc + 1] = acc[nt][3]; }
    }
}

extern "C" __global__ void __launch_bounds__(128) q4_gemm_q8r(const float* __restrict__ X, const int8_t* __restrict__ Wq, const uint16_t* __restrict__ Wd,
                                                        float* __restrict__ Y, int T, int N, int K) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tig = lane & 3;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 + warp * 16;
    int ta = m0 + grp, tb = ta + 8;
    bool va = ta < T, vb = tb < T;
    const float* xa = X + (size_t)(va ? ta : 0) * K;
    const float* xb = X + (size_t)(vb ? tb : 0) * K;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += 16) {
        int kc = k0 + tig * 2;
        uint32_t a0 = va ? q4_pack_h2(xa[kc], xa[kc + 1]) : 0u;
        uint32_t a1 = vb ? q4_pack_h2(xb[kc], xb[kc + 1]) : 0u;
        uint32_t a2 = va ? q4_pack_h2(xa[kc + 8], xa[kc + 9]) : 0u;
        uint32_t a3 = vb ? q4_pack_h2(xb[kc + 8], xb[kc + 9]) : 0u;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int nb_ = n0 + nt * 8 + grp;
            uint32_t b0 = 0u, b1 = 0u;
            if (nb_ < N) { const int8_t* wq = Wq + (size_t)nb_ * K + kc; float d = f16_to_f32(Wd[(size_t)nb_ * (K >> 5) + (kc >> 5)]); b0 = q4_pack_h2(d * (float)wq[0], d * (float)wq[1]); b1 = q4_pack_h2(d * (float)wq[8], d * (float)wq[9]); }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = n0 + nt * 8 + tig * 2;
        if (va) { if (nc < N) Y[(size_t)ta * N + nc] = acc[nt][0]; if (nc + 1 < N) Y[(size_t)ta * N + nc + 1] = acc[nt][1]; }
        if (vb) { if (nc < N) Y[(size_t)tb * N + nc] = acc[nt][2]; if (nc + 1 < N) Y[(size_t)tb * N + nc + 1] = acc[nt][3]; }
    }
}



// exact int32 -> f32 for |c| < 2^22 (an int8 k = 32 dot product is < 2^20) without the quarter-rate I2F:
// an integer add into the mantissa of 1.5 * 2^23 and one float subtract, both full rate
__device__ __forceinline__ float q4_i2f(int c) { return __int_as_float(c + 0x4B400000) - 12582912.0f; }
// int8 mma accumulators start at this bias, so __int_as_float(c) - 1.5*2^23 is the exact dot (|dot| < 2^22) without an add
#define Q4_I2F_BIAS 0x4B400000
__device__ __forceinline__ float q4_b2f(int c) { return __int_as_float(c) - 12582912.0f; }
// ---- prefill GEMM, Q8R weights x Q8_1 activations on int8 tensor cores: block tile 64 tokens x 128 rows, 8 warps
// (2 x 4, each 32 x 32), one Q8 block (k = 32) a step, double-buffered shared tiles, 16-byte weight loads.
extern "C" __global__ void __launch_bounds__(256) q4_gemm_q8r_i8(const Q81Block* __restrict__ X, const int8_t* __restrict__ Wq,
        const uint16_t* __restrict__ Wd, float* __restrict__ Y, int T, int N, int K) {
    __shared__ int Xs[2][64][9];
    __shared__ int Ws[2][128][9];
    __shared__ float dxs[2][64], dws[2][128];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int t0 = blockIdx.y * 64, n0 = blockIdx.x * 128;
    int nkb = K >> 5;
    int xr = tid >> 2, xc = (tid & 3) * 2;
    int wr = tid >> 1, wc = (tid & 1) * 4;
    bool xv = t0 + xr < T, wv = n0 + wr < N;
    const Q81Block* xrow = X + (size_t)(xv ? t0 + xr : 0) * nkb;
    const int8_t* wrow = Wq + (size_t)(wv ? n0 + wr : 0) * K;
    const uint16_t* wdrow = Wd + (size_t)(wv ? n0 + wr : 0) * nkb;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int2 px; int4 pw; float pdx, pdw;
#define Q8RI8_LOAD(kb) { \
        const int* q = (const int*)xrow[kb].qs; \
        px = xv ? make_int2(q[xc], q[xc + 1]) : make_int2(0, 0); \
        pdx = xv ? f16_to_f32(xrow[kb].d) : 0.0f; \
        pw = wv ? __ldg((const int4*)(wrow + (size_t)(kb) * 32 + wc * 4)) : make_int4(0, 0, 0, 0); \
        pdw = wv ? f16_to_f32(wdrow[kb]) : 0.0f; }
#define Q8RI8_STORE(b) { \
        Xs[b][xr][xc] = px.x; Xs[b][xr][xc + 1] = px.y; if ((tid & 3) == 0) dxs[b][xr] = pdx; \
        Ws[b][wr][wc] = pw.x; Ws[b][wr][wc + 1] = pw.y; Ws[b][wr][wc + 2] = pw.z; Ws[b][wr][wc + 3] = pw.w; \
        if ((tid & 1) == 0) dws[b][wr] = pdw; }
    Q8RI8_LOAD(0);
    Q8RI8_STORE(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        int b = kb & 1;
        if (kb + 1 < nkb) Q8RI8_LOAD(kb + 1);
        int af[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = wm * 32 + mt * 16 + grp;
            af[mt][0] = Xs[b][r0][tig]; af[mt][1] = Xs[b][r0 + 8][tig]; af[mt][2] = Xs[b][r0][tig + 4]; af[mt][3] = Xs[b][r0 + 8][tig + 4];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = wn * 32 + nt * 8;
            int b0 = Ws[b][c0 + grp][tig], b1 = Ws[b][c0 + grp][tig + 4];
            float dB0 = dws[b][c0 + tig * 2], dB1 = dws[b][c0 + tig * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int c_0, c_1, c_2, c_3;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                float dA0 = dxs[b][wm * 32 + mt * 16 + grp], dA1 = dxs[b][wm * 32 + mt * 16 + grp + 8];
                acc[mt][nt][0] += q4_b2f(c_0) * (dA0 * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA0 * dB1);
                acc[mt][nt][2] += q4_b2f(c_2) * (dA1 * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA1 * dB1);
            }
        }
        if (kb + 1 < nkb) Q8RI8_STORE(b ^ 1);
        __syncthreads();
    }
#undef Q8RI8_LOAD
#undef Q8RI8_STORE
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < T) { if (cc < N) Y[(size_t)ra * N + cc] = acc[mt][nt][0]; if (cc + 1 < N) Y[(size_t)ra * N + cc + 1] = acc[mt][nt][1]; }
            if (rb < T) { if (cc < N) Y[(size_t)rb * N + cc] = acc[mt][nt][2]; if (cc + 1 < N) Y[(size_t)rb * N + cc + 1] = acc[mt][nt][3]; }
        }
}

// ---- prefill GEMM, Q8R weights x f32 activations on f16 tensor cores (the HC projections): activations rounded to
// f16 (as a cuBLAS f16 GEMM does), int8 weights exact in f16, the per-32 weight scale applied in f32 after each
// k = 32 step. Block tile 64 tokens x 128 rows, 8 warps (2 x 4, 32 x 32 each), double-buffered shared tiles.
// gridDim.z > 1 splits K; partial sums go to Y + z * T * N (summed by q4_sum_parts).
// HC up-projection with the gated stream mean and the Q8_1 quantize in the epilogue (replaces gemm_q8r_h + hc_mixout_q8)
extern "C" __global__ void __launch_bounds__(256) q4_gemm_q8r_hmix(const float* __restrict__ X, const int8_t* __restrict__ Wq,
        const uint16_t* __restrict__ Wd, const float* __restrict__ xn, float* __restrict__ mixed, Q81Block* __restrict__ mq8, int T, int N, int K,
        const float* __restrict__ rstd, const float* __restrict__ nw) {
    __shared__ uint32_t Xs[2][64][17];
    __shared__ uint32_t Ws[2][128][17];
    __shared__ float dws[2][128];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int t0 = blockIdx.y * 64, n0 = blockIdx.x * 128;
    int nkb_all = K >> 5, ks = gridDim.z;
    int kb0 = (int)blockIdx.z * nkb_all / ks, kb1 = ((int)blockIdx.z + 1) * nkb_all / ks;
    int xr = tid >> 2, xc = (tid & 3) * 8;
    int wr = tid >> 1, wc = (tid & 1) * 16;
    bool xv = t0 + xr < T, wv = n0 + wr < N;
    const float* xrow = X + (size_t)(xv ? t0 + xr : 0) * K;
    const int8_t* wrow = Wq + (size_t)(wv ? n0 + wr : 0) * K;
    const uint16_t* wdrow = Wd + (size_t)(wv ? n0 + wr : 0) * nkb_all;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    float4 px0, px1; int4 pw; float pdw;
#define Q8RH_LOAD(kb) { \
        if (xv) { const float4* q = (const float4*)(xrow + (size_t)(kb) * 32 + xc); px0 = q[0]; px1 = q[1]; } \
        else { px0 = make_float4(0.f, 0.f, 0.f, 0.f); px1 = px0; } \
        pw = wv ? __ldg((const int4*)(wrow + (size_t)(kb) * 32 + wc)) : make_int4(0, 0, 0, 0); \
        pdw = wv ? f16_to_f32(wdrow[kb]) : 0.0f; }
#define Q8RH_W2(v, j) q4_pack_h2((float)(int8_t)(((v) >> (16 * (j))) & 0xFF), (float)(int8_t)(((v) >> (16 * (j) + 8)) & 0xFF))
#define Q8RH_STORE(b) { \
        uint32_t* xs = &Xs[b][xr][xc >> 1]; \
        xs[0] = q4_pack_h2(px0.x, px0.y); xs[1] = q4_pack_h2(px0.z, px0.w); xs[2] = q4_pack_h2(px1.x, px1.y); xs[3] = q4_pack_h2(px1.z, px1.w); \
        uint32_t* ws = &Ws[b][wr][wc >> 1]; \
        ws[0] = Q8RH_W2(pw.x, 0); ws[1] = Q8RH_W2(pw.x, 1); ws[2] = Q8RH_W2(pw.y, 0); ws[3] = Q8RH_W2(pw.y, 1); \
        ws[4] = Q8RH_W2(pw.z, 0); ws[5] = Q8RH_W2(pw.z, 1); ws[6] = Q8RH_W2(pw.w, 0); ws[7] = Q8RH_W2(pw.w, 1); \
        if ((tid & 1) == 0) dws[b][wr] = pdw; }
    if (kb0 < kb1) {
        Q8RH_LOAD(kb0);
        Q8RH_STORE(0);
    }
    __syncthreads();
    for (int kb = kb0; kb < kb1; ++kb) {
        int b = (kb - kb0) & 1;
        if (kb + 1 < kb1) Q8RH_LOAD(kb + 1);
        uint32_t af[2][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = wm * 32 + mt * 16 + grp;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                af[mt][c][0] = Xs[b][r0][c * 8 + tig]; af[mt][c][1] = Xs[b][r0 + 8][c * 8 + tig];
                af[mt][c][2] = Xs[b][r0][c * 8 + tig + 4]; af[mt][c][3] = Xs[b][r0 + 8][c * 8 + tig + 4];
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = wn * 32 + nt * 8;
            uint32_t bf[2][2];
#pragma unroll
            for (int c = 0; c < 2; ++c) { bf[c][0] = Ws[b][c0 + grp][c * 8 + tig]; bf[c][1] = Ws[b][c0 + grp][c * 8 + tig + 4]; }
            float dB0 = dws[b][c0 + tig * 2], dB1 = dws[b][c0 + tig * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float c_0 = 0.f, c_1 = 0.f, c_2 = 0.f, c_3 = 0.f;
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c_0), "+f"(c_1), "+f"(c_2), "+f"(c_3)
                        : "r"(af[mt][c][0]), "r"(af[mt][c][1]), "r"(af[mt][c][2]), "r"(af[mt][c][3]), "r"(bf[c][0]), "r"(bf[c][1]));
                acc[mt][nt][0] += c_0 * dB0; acc[mt][nt][1] += c_1 * dB1;
                acc[mt][nt][2] += c_2 * dB0; acc[mt][nt][3] += c_3 * dB1;
            }
        }
        if (kb + 1 < kb1) Q8RH_STORE(b ^ 1);
        __syncthreads();
    }
#undef Q8RH_LOAD
#undef Q8RH_W2
#undef Q8RH_STORE
    // epilogue: columns are (element i, stream h) interleaved (rows of W permuted at upload), so this tile holds 32
    // elements x 4 streams. Lanes tig = 2m, 2m+1 hold streams (0,1) and (2,3) of one element; the even lane sums
    // ((t0 + t1) + t2) + t3 with t_h = xn * sigmoid(gate), the order of q4_hc_mixout, then / hc.
    const int hc = 4, ne = N / hc, i0 = n0 / hc;
    float* ms = (float*)&Xs[0][0][0];   // [64][32] mixed values of this tile
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                int rl = wm * 32 + mt * 16 + grp + hf * 8, tok = t0 + rl;
                int c = wn * 32 + nt * 8 + tig * 2;       // local column of acc[..][hf*2]
                int il = c >> 2, h = c & 3;              // h is 0 (even tig) or 2 (odd tig)
                float g0 = acc[mt][nt][hf * 2], g1 = acc[mt][nt][hf * 2 + 1];
                float x0 = 0.f, x1 = 0.f, s0 = q4_sigmoid(g0), s1 = q4_sigmoid(g1);
                if (tok < T) {
                    const float* xr = xn + (size_t)tok * hc * ne + i0 + il;
                    x0 = xr[(size_t)h * ne]; x1 = xr[(size_t)(h + 1) * ne];
                    if (rstd != nullptr) {   // xn = (res * inv) * w, as q4_post_norm / q4_hc_norm would have written it
                        const float* w_ = nw + i0 + il;
                        x0 = (x0 * rstd[(size_t)tok * hc + h]) * w_[(size_t)h * ne];
                        x1 = (x1 * rstd[(size_t)tok * hc + h + 1]) * w_[(size_t)(h + 1) * ne];
                    }
                }
                float x2 = __shfl_xor_sync(0xffffffffu, x0, 1), x3 = __shfl_xor_sync(0xffffffffu, x1, 1);
                float s2 = __shfl_xor_sync(0xffffffffu, s0, 1), s3 = __shfl_xor_sync(0xffffffffu, s1, 1);
                if ((tig & 1) == 0) {
                    float sm = fmaf(x0, s0, 0.0f);
                    sm = fmaf(x1, s1, sm); sm = fmaf(x2, s2, sm); sm = fmaf(x3, s3, sm);
                    ms[rl * 32 + il] = sm / (float)hc;
                }
            }
    __syncthreads();
    for (int rl = warp; rl < 64; rl += 8) {
        int tok = t0 + rl;
        if (tok >= T) break;
        float m = ms[rl * 32 + lane];
        mixed[(size_t)tok * ne + i0 + lane] = m;
        q8_1_put_warp(mq8 + (size_t)tok * (ne >> 5), i0 + lane, m);
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_gemm_q8r_h(const float* __restrict__ X, const int8_t* __restrict__ Wq,
        const uint16_t* __restrict__ Wd, float* __restrict__ Y, int T, int N, int K,
        const float* __restrict__ rstd, const float* __restrict__ nw, int nne) {
    __shared__ uint32_t Xs[2][64][17];
    __shared__ uint32_t Ws[2][128][17];
    __shared__ float dws[2][128];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int t0 = blockIdx.y * 64, n0 = blockIdx.x * 128;
    int nkb_all = K >> 5, ks = gridDim.z;
    int kb0 = (int)blockIdx.z * nkb_all / ks, kb1 = ((int)blockIdx.z + 1) * nkb_all / ks;
    Y += (size_t)blockIdx.z * T * N;
    int xr = tid >> 2, xc = (tid & 3) * 8;
    int wr = tid >> 1, wc = (tid & 1) * 16;
    bool xv = t0 + xr < T, wv = n0 + wr < N;
    const float* xrow = X + (size_t)(xv ? t0 + xr : 0) * K;
    const int8_t* wrow = Wq + (size_t)(wv ? n0 + wr : 0) * K;
    const uint16_t* wdrow = Wd + (size_t)(wv ? n0 + wr : 0) * nkb_all;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    float4 px0, px1; int4 pw; float pdw;
#define Q8RH_LOAD(kb) { \
        if (xv) { const float4* q = (const float4*)(xrow + (size_t)(kb) * 32 + xc); px0 = q[0]; px1 = q[1]; \
            if (rstd != nullptr) { int k_ = (kb) * 32 + xc; float iv = rstd[(size_t)(t0 + xr) * (K / nne) + k_ / nne]; const float* w_ = nw + k_; \
                px0.x = (px0.x * iv) * w_[0]; px0.y = (px0.y * iv) * w_[1]; px0.z = (px0.z * iv) * w_[2]; px0.w = (px0.w * iv) * w_[3]; \
                px1.x = (px1.x * iv) * w_[4]; px1.y = (px1.y * iv) * w_[5]; px1.z = (px1.z * iv) * w_[6]; px1.w = (px1.w * iv) * w_[7]; } } \
        else { px0 = make_float4(0.f, 0.f, 0.f, 0.f); px1 = px0; } \
        pw = wv ? __ldg((const int4*)(wrow + (size_t)(kb) * 32 + wc)) : make_int4(0, 0, 0, 0); \
        pdw = wv ? f16_to_f32(wdrow[kb]) : 0.0f; }
#define Q8RH_W2(v, j) q4_pack_h2((float)(int8_t)(((v) >> (16 * (j))) & 0xFF), (float)(int8_t)(((v) >> (16 * (j) + 8)) & 0xFF))
#define Q8RH_STORE(b) { \
        uint32_t* xs = &Xs[b][xr][xc >> 1]; \
        xs[0] = q4_pack_h2(px0.x, px0.y); xs[1] = q4_pack_h2(px0.z, px0.w); xs[2] = q4_pack_h2(px1.x, px1.y); xs[3] = q4_pack_h2(px1.z, px1.w); \
        uint32_t* ws = &Ws[b][wr][wc >> 1]; \
        ws[0] = Q8RH_W2(pw.x, 0); ws[1] = Q8RH_W2(pw.x, 1); ws[2] = Q8RH_W2(pw.y, 0); ws[3] = Q8RH_W2(pw.y, 1); \
        ws[4] = Q8RH_W2(pw.z, 0); ws[5] = Q8RH_W2(pw.z, 1); ws[6] = Q8RH_W2(pw.w, 0); ws[7] = Q8RH_W2(pw.w, 1); \
        if ((tid & 1) == 0) dws[b][wr] = pdw; }
    if (kb0 < kb1) {
        Q8RH_LOAD(kb0);
        Q8RH_STORE(0);
    }
    __syncthreads();
    for (int kb = kb0; kb < kb1; ++kb) {
        int b = (kb - kb0) & 1;
        if (kb + 1 < kb1) Q8RH_LOAD(kb + 1);
        uint32_t af[2][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = wm * 32 + mt * 16 + grp;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                af[mt][c][0] = Xs[b][r0][c * 8 + tig]; af[mt][c][1] = Xs[b][r0 + 8][c * 8 + tig];
                af[mt][c][2] = Xs[b][r0][c * 8 + tig + 4]; af[mt][c][3] = Xs[b][r0 + 8][c * 8 + tig + 4];
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = wn * 32 + nt * 8;
            uint32_t bf[2][2];
#pragma unroll
            for (int c = 0; c < 2; ++c) { bf[c][0] = Ws[b][c0 + grp][c * 8 + tig]; bf[c][1] = Ws[b][c0 + grp][c * 8 + tig + 4]; }
            float dB0 = dws[b][c0 + tig * 2], dB1 = dws[b][c0 + tig * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float c_0 = 0.f, c_1 = 0.f, c_2 = 0.f, c_3 = 0.f;
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c_0), "+f"(c_1), "+f"(c_2), "+f"(c_3)
                        : "r"(af[mt][c][0]), "r"(af[mt][c][1]), "r"(af[mt][c][2]), "r"(af[mt][c][3]), "r"(bf[c][0]), "r"(bf[c][1]));
                acc[mt][nt][0] += c_0 * dB0; acc[mt][nt][1] += c_1 * dB1;
                acc[mt][nt][2] += c_2 * dB0; acc[mt][nt][3] += c_3 * dB1;
            }
        }
        if (kb + 1 < kb1) Q8RH_STORE(b ^ 1);
        __syncthreads();
    }
#undef Q8RH_LOAD
#undef Q8RH_W2
#undef Q8RH_STORE
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < T) { if (cc < N) Y[(size_t)ra * N + cc] = acc[mt][nt][0]; if (cc + 1 < N) Y[(size_t)ra * N + cc + 1] = acc[mt][nt][1]; }
            if (rb < T) { if (cc < N) Y[(size_t)rb * N + cc] = acc[mt][nt][2]; if (cc + 1 < N) Y[(size_t)rb * N + cc + 1] = acc[mt][nt][3]; }
        }
}

// ---- prefill GEMM v2, Q8R weights x Q8_1 activations on int8 tensor cores: block tile 128 tokens x 128 rows,
// 8 warps (4 x 2, each 32 x 64), two Q8 blocks (k = 64) a stage, cp.async double buffering, rows padded to 80 bytes
// (conflict-free fragment reads). Needs an even number of k-blocks.
__device__ __forceinline__ void q4_cpa4(void* s, const void* g, bool v) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(g), "r"(v ? 4 : 0));
}
__device__ __forceinline__ void q4_cpa16(void* s, const void* g, bool v) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(g), "r"(v ? 16 : 0));
}
// The shared rows are 20 packed i32s wide and 16-byte aligned. A
// K32 fragment is two 16-byte chunks along K. ldmatrix.b16 moves the
// same bits as the four/two scalar i32 loads; the MMA still reads int8.
template <int Rows>
__device__ __forceinline__ void q4_ldmatrix_a(const int (&tile)[Rows][20], int row, int col, int lane, int (&a)[4]) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(&tile[row + (lane & 15)][col + 4 * (lane >> 4)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void q4_ldmatrix_b(const int (&tile)[128][20], int row, int col, int lane, int& b0, int& b1) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(&tile[row + (lane & 7)][col + 4 * ((lane >> 3) & 1)]);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(b0), "=r"(b1) : "r"(addr));
}

template <bool MatrixLoads>
__device__ __forceinline__ void q4_gemm_q8r_i8v2_body(const Q81Block* __restrict__ X, const int8_t* __restrict__ Wq,
        const uint16_t* __restrict__ Wd, float* __restrict__ Y, int T, int N, int K) {
    __shared__ __align__(16) int Xs[2][128][20];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ uint32_t Xh[2][2][128];   // (d, s) halves per row and k-block
    __shared__ uint32_t Wh[2][128];      // two f16 scales per row
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int t0 = blockIdx.y * 128, n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    auto load = [&](int st, int buf) {
        int kb = st * 2;
        // X: 128 rows x 2 blocks x 8 ints (+ header)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;              // 0..2047
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < T;
            const Q81Block* xb = X + (size_t)(v ? t0 + row : 0) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < T;
            const Q81Block* xb = X + (size_t)(v ? t0 + row : 0) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        // W: 128 rows x 64 bytes
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;              // 0..511
            int row = idx >> 2, q = idx & 3;
            bool v = n0 + row < N;
            q4_cpa16(&Ws[buf][row][q * 4], Wq + (size_t)(v ? n0 + row : 0) * K + kb * 32 + q * 16, v);
        }
        if (tid < 128) {
            bool v = n0 + tid < N;
            q4_cpa4(&Wh[buf][tid], Wd + (size_t)(v ? n0 + tid : 0) * nkb + kb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(0, 0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { load(st + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = wm * 32 + mt * 16 + grp;
                if (MatrixLoads) {
                    q4_ldmatrix_a(Xs[buf], r0 - grp, j * 8, lane, af[mt]);
                } else {
                    af[mt][0] = Xs[buf][r0][j * 8 + tig]; af[mt][1] = Xs[buf][r0 + 8][j * 8 + tig];
                    af[mt][2] = Xs[buf][r0][j * 8 + tig + 4]; af[mt][3] = Xs[buf][r0 + 8][j * 8 + tig + 4];
                }
                dA[mt][0] = f16_to_f32((uint16_t)(Xh[buf][j][r0] & 0xFFFFu));
                dA[mt][1] = f16_to_f32((uint16_t)(Xh[buf][j][r0 + 8] & 0xFFFFu));
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = wn * 64 + nt * 8;
                int b0, b1;
                if (MatrixLoads) {
                    q4_ldmatrix_b(Ws[buf], c0, j * 8, lane, b0, b1);
                } else {
                    b0 = Ws[buf][c0 + grp][j * 8 + tig];
                    b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                }
                float dB0 = f16_to_f32((uint16_t)(Wh[buf][c0 + tig * 2] >> (16 * j)));
                float dB1 = f16_to_f32((uint16_t)(Wh[buf][c0 + tig * 2 + 1] >> (16 * j)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb = ra + 8;
            int cc = n0 + wn * 64 + nt * 8 + tig * 2;
            if (ra < T) { if (cc < N) Y[(size_t)ra * N + cc] = acc[mt][nt][0]; if (cc + 1 < N) Y[(size_t)ra * N + cc + 1] = acc[mt][nt][1]; }
            if (rb < T) { if (cc < N) Y[(size_t)rb * N + cc] = acc[mt][nt][2]; if (cc + 1 < N) Y[(size_t)rb * N + cc + 1] = acc[mt][nt][3]; }
        }
}

extern "C" __global__ void __launch_bounds__(256) q4_gemm_q8r_i8v2(const Q81Block* __restrict__ X, const int8_t* __restrict__ Wq,
        const uint16_t* __restrict__ Wd, float* __restrict__ Y, int T, int N, int K) {
    q4_gemm_q8r_i8v2_body<false>(X, Wq, Wd, Y, T, N, K);
}
extern "C" __global__ void __launch_bounds__(256) q4_gemm_q8r_i8v2_ldm(const Q81Block* __restrict__ X, const int8_t* __restrict__ Wq,
        const uint16_t* __restrict__ Wd, float* __restrict__ Y, int T, int N, int K) {
    q4_gemm_q8r_i8v2_body<true>(X, Wq, Wd, Y, T, N, K);
}

// ---- exact FP32 GEMM for F32 / BF16 / F16 weights (router, indexer, PLE projections) in prefill: 64x64 tiles,
// 4x4 outputs a thread; weights widened to f32 (no tensor-core rounding: the router decides the experts)
extern "C" __global__ void __launch_bounds__(256) q4_gemm_fp(const float* __restrict__ X, const void* __restrict__ W,
        float* __restrict__ Y, int T, int N, int K, int wty) {
    __shared__ float As[16][68];
    __shared__ float Bs[16][68];
    int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    int n0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    // gridDim.z > 1: split K (16-aligned slices), partial sums to Y + z * T * N
    int ksl = ((K + 15) / 16 + gridDim.z - 1) / gridDim.z * 16;
    int kbeg = blockIdx.z * ksl, kend = min(K, kbeg + ksl);
    Y += (size_t)blockIdx.z * T * N;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f; }
    for (int k0 = kbeg; k0 < kend; k0 += 16) {
        for (int q = threadIdx.x; q < 1024; q += 256) {
            int row = q >> 4, kk = q & 15, k = k0 + kk;
            int t = t0 + row, n = n0 + row;
            As[kk][row] = (t < T && k < kend) ? X[(size_t)t * K + k] : 0.0f;
            float wv = 0.0f;
            if (n < N && k < kend) {
                size_t ix = (size_t)n * K + k;
                if (wty == 0) wv = ((const float*)W)[ix];
                else if (wty == 1) wv = __uint_as_float((uint32_t)((const uint16_t*)W)[ix] << 16);
                else wv = f16_to_f32(((const uint16_t*)W)[ix]);
            }
            Bs[kk][row] = wv;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[kk][ty * 4 + i]; b[i] = Bs[kk][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j2 = 0; j2 < 4; ++j2) acc[i][j2] += a[i] * b[j2];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + ty * 4 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) { int n = n0 + tx * 4 + j2; if (n < N) Y[(size_t)t * N + n] = acc[i][j2]; }
    }
}

// ---- exact FP32 GEMM v2: 64 tokens x 128 outputs a CTA, 4 x 8 outputs a thread (float4 shared reads), next k-tile
// prefetched into registers during the FMAs. Same K slices (gridDim.z) and the same ascending-k FMA chain per output
// as q4_gemm_fp, so results are bit-identical to it.
extern "C" __global__ void __launch_bounds__(256) q4_gemm_fp2(const float* __restrict__ X, const void* __restrict__ W,
        float* __restrict__ Y, int T, int N, int K, int wty, int ksl) {
    __shared__ __align__(16) float As[16][68];
    __shared__ __align__(16) float Bs[16][132];
    int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int n0 = blockIdx.x * 128, t0 = blockIdx.y * 64;
    int kbeg = blockIdx.z * ksl, kend = min(K, kbeg + ksl);
    Y += (size_t)blockIdx.z * T * N;
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    float pa[4], pb[8];
    auto load = [&](int k0) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int q = tid + u * 256, row = q >> 4, kk = q & 15, k = k0 + kk, t = t0 + row;
            pa[u] = (t < T && k < kend) ? X[(size_t)t * K + k] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            int q = tid + u * 256, row = q >> 4, kk = q & 15, k = k0 + kk, n = n0 + row;
            float wv = 0.0f;
            if (n < N && k < kend) {
                size_t ix = (size_t)n * K + k;
                if (wty == 0) wv = ((const float*)W)[ix];
                else if (wty == 1) wv = __uint_as_float((uint32_t)((const uint16_t*)W)[ix] << 16);
                else wv = f16_to_f32(((const uint16_t*)W)[ix]);
            }
            pb[u] = wv;
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int u = 0; u < 4; ++u) { int q = tid + u * 256; As[q & 15][q >> 4] = pa[u]; }
#pragma unroll
        for (int u = 0; u < 8; ++u) { int q = tid + u * 256; Bs[q & 15][q >> 4] = pb[u]; }
    };
    if (kbeg < kend) { load(kbeg); store(); }
    __syncthreads();
    for (int k0 = kbeg; k0 < kend; k0 += 16) {
        bool more = k0 + 16 < kend;
        if (more) load(k0 + 16);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float4 a = *(const float4*)&As[kk][ty * 4];
            float4 b0 = *(const float4*)&Bs[kk][tx * 8], b1 = *(const float4*)&Bs[kk][tx * 8 + 4];
            float av[4] = {a.x, a.y, a.z, a.w}, bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
        if (more) { store(); __syncthreads(); }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + ty * 4 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) { int n = n0 + tx * 8 + j; if (n < N) Y[(size_t)t * N + n] = acc[i][j]; }
    }
}

// ---- f32 GEMM on f16 tensor cores with hi/lo splitting (router, indexer, PLE projections): x = xh + xl and
// w = wh + wl in f16, y = xh.wh + xh.wl + xl.wh accumulated in f32 (the dropped xl.wl term is ~2^-22 relative).
// 64 tokens x 64 outputs a CTA, 4 warps (2 x 2, 32 x 32 each), 32 k a step; gridDim.z splits K as in q4_gemm_fp.
__device__ __forceinline__ void q4_split_h2(float a, float b, uint32_t& hi, uint32_t& lo) {
    uint16_t ha = f32_to_f16(a), hb = f32_to_f16(b);
    uint16_t la = f32_to_f16(a - f16_to_f32(ha)), lb = f32_to_f16(b - f16_to_f32(hb));
    hi = (uint32_t)ha | ((uint32_t)hb << 16);
    lo = (uint32_t)la | ((uint32_t)lb << 16);
}
extern "C" __global__ void __launch_bounds__(128) q4_gemm_fptc(const float* __restrict__ X, const void* __restrict__ W,
        float* __restrict__ Y, int T, int N, int K, int wty, int ksl) {
    __shared__ uint32_t Xh[64][20], Xl[64][20], Wh[64][20], Wl[64][20];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int n0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    int kbeg = blockIdx.z * ksl, kend = min(K, kbeg + ksl);
    Y += (size_t)blockIdx.z * T * N;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    // loader: 64 rows x 32 k for X and W; thread -> row tid >> 1, k half (tid & 1) * 16
    int lr = tid >> 1, lk = (tid & 1) * 16;
    float px[16], pw[16];
    auto load = [&](int k0) {
        int t = t0 + lr, n = n0 + lr;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            int k = k0 + lk + q;
            px[q] = (t < T && k < kend) ? X[(size_t)t * K + k] : 0.0f;
            float wv = 0.0f;
            if (n < N && k < kend) {
                size_t ix = (size_t)n * K + k;
                if (wty == 0) wv = ((const float*)W)[ix];
                else if (wty == 1) wv = __uint_as_float((uint32_t)((const uint16_t*)W)[ix] << 16);
                else wv = f16_to_f32(((const uint16_t*)W)[ix]);
            }
            pw[q] = wv;
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int q = 0; q < 16; q += 2) {
            uint32_t h, l;
            q4_split_h2(px[q], px[q + 1], h, l); Xh[lr][(lk + q) >> 1] = h; Xl[lr][(lk + q) >> 1] = l;
            q4_split_h2(pw[q], pw[q + 1], h, l); Wh[lr][(lk + q) >> 1] = h; Wl[lr][(lk + q) >> 1] = l;
        }
    };
    if (kbeg < kend) { load(kbeg); store(); }
    __syncthreads();
    for (int k0 = kbeg; k0 < kend; k0 += 32) {
        bool more = k0 + 32 < kend;
        if (more) load(k0 + 32);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint32_t ah[2][4], al[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r = wm * 32 + mt * 16 + grp;
                ah[mt][0] = Xh[r][c * 8 + tig]; ah[mt][1] = Xh[r + 8][c * 8 + tig]; ah[mt][2] = Xh[r][c * 8 + tig + 4]; ah[mt][3] = Xh[r + 8][c * 8 + tig + 4];
                al[mt][0] = Xl[r][c * 8 + tig]; al[mt][1] = Xl[r + 8][c * 8 + tig]; al[mt][2] = Xl[r][c * 8 + tig + 4]; al[mt][3] = Xl[r + 8][c * 8 + tig + 4];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int cn = wn * 32 + nt * 8 + grp;
                uint32_t bh0 = Wh[cn][c * 8 + tig], bh1 = Wh[cn][c * 8 + tig + 4];
                uint32_t bl0 = Wl[cn][c * 8 + tig], bl1 = Wl[cn][c * 8 + tig + 4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float* d = acc[mt][nt];
#define Q4_MMA16(A, B0, B1) asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
                        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(A[mt][0]), "r"(A[mt][1]), "r"(A[mt][2]), "r"(A[mt][3]), "r"(B0), "r"(B1))
                    Q4_MMA16(al, bh0, bh1);
                    Q4_MMA16(ah, bl0, bl1);
                    Q4_MMA16(ah, bh0, bh1);
#undef Q4_MMA16
                }
            }
        }
        __syncthreads();
        if (more) { store(); __syncthreads(); }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < T) { if (cc < N) Y[(size_t)ra * N + cc] = acc[mt][nt][0]; if (cc + 1 < N) Y[(size_t)ra * N + cc + 1] = acc[mt][nt][1]; }
            if (rb < T) { if (cc < N) Y[(size_t)rb * N + cc] = acc[mt][nt][2]; if (cc + 1 < N) Y[(size_t)rb * N + cc + 1] = acc[mt][nt][3]; }
        }
}

// ---- exact FP32 GEMM v3: 32 tokens x 256 outputs a CTA (activations read once for the router), 8 warps; warp w owns
// tokens w*4..+4, lane owns outputs lane + 32 j (j < 8: conflict-free 16-byte reads of the weight rows). Activations and
// weight rows arrive by 16-byte cp.async, double-buffered, 32 k a step; 8 consecutive k of each operand are held in
// registers. Same K slices and the same ascending-k FMA chain per output as q4_gemm_fp: bit-identical to it.
// Dynamic shared memory: 2 * (32*32*4 + 256*WS), WS = 32*esz + 16.
extern "C" __global__ void __launch_bounds__(256) q4_gemm_fp3(const float* __restrict__ X, const void* __restrict__ W,
        float* __restrict__ Y, int T, int N, int K, int wty, int ksl) {
    extern __shared__ __align__(16) unsigned char q4_dsm_fp3[];
    const int esz = wty == 0 ? 4 : 2, WS = 32 * esz + 16;
    float* Xs = (float*)q4_dsm_fp3;                              // [2][32][32]
    unsigned char* Ws = q4_dsm_fp3 + 2 * 32 * 32 * 4;            // [2][256][WS]
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int n0 = blockIdx.x * 256, t0 = blockIdx.y * 32;
    int kbeg = blockIdx.z * ksl, kend = min(K, kbeg + ksl);
    Y += (size_t)blockIdx.z * T * N;
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    const unsigned char* Wb = (const unsigned char*)W;
    auto issue = [&](int k0, int b) {
        {   // X: 32 rows x 32 k = 256 chunks of 16 bytes
            int row = tid >> 3, ch = tid & 7, t = t0 + row, k = k0 + ch * 4;
            bool v = t < T && k < kend;
            q4_cpa16(Xs + (b * 32 + row) * 32 + ch * 4, X + (size_t)(v ? t : 0) * K + (v ? k : 0), v);
        }
        int cpr = 2 * esz;   // 16-byte chunks a weight row a step (bf16/f16: 4, f32: 8)
        for (int q = tid; q < 256 * cpr; q += 256) {
            int row = q / cpr, ch = q % cpr, n = n0 + row, k = k0 + ch * (16 / esz);
            bool v = n < N && k < kend;
            q4_cpa16(Ws + ((size_t)b * 256 + row) * WS + ch * 16, Wb + ((size_t)(v ? n : 0) * K + (v ? k : 0)) * esz, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (kbeg < kend) issue(kbeg, 0); else asm volatile("cp.async.commit_group;\n" ::);
    int b = 0;
    for (int k0 = kbeg; k0 < kend; k0 += 32, b ^= 1) {
        if (k0 + 32 < kend) { issue(k0 + 32, b ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int kc = 0; kc < 32; kc += 8) {
            float av[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4* xp = (const float4*)(Xs + (b * 32 + warp * 4 + i) * 32 + kc);
                float4 p = xp[0], q = xp[1];
                av[i][0] = p.x; av[i][1] = p.y; av[i][2] = p.z; av[i][3] = p.w; av[i][4] = q.x; av[i][5] = q.y; av[i][6] = q.z; av[i][7] = q.w;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned char* wr = Ws + ((size_t)b * 256 + lane + 32 * j) * WS + kc * esz;
                float bv[8];
                if (wty == 0) {
                    float4 p = ((const float4*)wr)[0], q = ((const float4*)wr)[1];
                    bv[0] = p.x; bv[1] = p.y; bv[2] = p.z; bv[3] = p.w; bv[4] = q.x; bv[5] = q.y; bv[6] = q.z; bv[7] = q.w;
                } else {
                    uint4 u = *(const uint4*)wr;
                    uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (wty == 1) { bv[2 * e] = __uint_as_float(w4[e] << 16); bv[2 * e + 1] = __uint_as_float(w4[e] & 0xFFFF0000u); }
                        else { bv[2 * e] = f16_to_f32((uint16_t)(w4[e] & 0xFFFFu)); bv[2 * e + 1] = f16_to_f32((uint16_t)(w4[e] >> 16)); }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc[i][j] += av[i][q] * bv[q];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + warp * 4 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) { int n = n0 + lane + 32 * j; if (n < N) Y[(size_t)t * N + n] = acc[i][j]; }
    }
}

// ---- Q8R: Q8_0 weights repacked as int8 rows [N][K] then f16 block scales [N][K/32] (16-byte aligned loads).
// f32 activations: same weights as the file, no activation rounding (HC precision), half the bytes of F16.
extern "C" __global__ void __launch_bounds__(256) q4_mv_q8r(const int8_t* __restrict__ Wq, const uint16_t* __restrict__ Wd,
        const float* __restrict__ X, float* __restrict__ Y, int N, int K, int nc, int tpr) {
    __shared__ float red[8][8];
    int rpb = 256 / tpr, lr = threadIdx.x / tpr, lt = threadIdx.x % tpr;
    int row = blockIdx.x * rpb + lr;
    bool ok = row < N;
    int nch = K >> 4;
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
    if (ok) {
        const int4* wr = (const int4*)(Wq + (size_t)row * K);
        const uint16_t* dr = Wd + (size_t)row * (K >> 5);
        for (int ch = lt; ch < nch; ch += tpr) {
            int4 q = __ldg(wr + ch);
            float d = f16_to_f32(dr[ch >> 1]);
            const int8_t* qb = (const int8_t*)&q;
            float w[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) w[e] = (float)qb[e];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < nc) {
                    const float4* xr = (const float4*)(X + (size_t)c * K + ch * 16);
                    float4 x0 = __ldg(xr), x1 = __ldg(xr + 1), x2 = __ldg(xr + 2), x3 = __ldg(xr + 3);
                    float a = w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w + w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w
                            + w[8] * x2.x + w[9] * x2.y + w[10] * x2.z + w[11] * x2.w + w[12] * x3.x + w[13] * x3.y + w[14] * x3.z + w[15] * x3.w;
                    acc[c] += d * a;
                }
            }
        }
    }
    int width = tpr < 32 ? tpr : 32;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < nc) for (int o = width >> 1; o > 0; o >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
    }
    if (tpr <= 32) {
        if (ok && lt == 0) for (int c = 0; c < nc; ++c) Y[(size_t)c * N + row] = acc[c];
        return;
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) for (int c = 0; c < nc; ++c) red[warp][c] = acc[c];
    __syncthreads();
    int wpr = tpr >> 5;
    if (lt < nc && ok) {
        float a = 0.0f;
        for (int w2 = 0; w2 < wpr; ++w2) a += red[lr * wpr + w2][lt];
        Y[(size_t)lt * N + row] = a;
    }
}

// Q8R x Q8_1 activations (decode, dp4a; the engine mmvq's numerics with aligned 16-byte weight loads)
extern "C" __global__ void __launch_bounds__(256) q4_mv_q8r_q8(const int8_t* __restrict__ Wq, const uint16_t* __restrict__ Wd,
        const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, int nc, int tpr) {
    __shared__ float red[8][8];
    int rpb = 256 / tpr, lr = threadIdx.x / tpr, lt = threadIdx.x % tpr;
    int row = blockIdx.x * rpb + lr;
    bool ok = row < N;
    int nch = K >> 4, nkb = K >> 5;
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
    if (ok) {
        const int4* wr = (const int4*)(Wq + (size_t)row * K);
        const uint16_t* dr = Wd + (size_t)row * nkb;
        for (int ch = lt; ch < nch; ch += tpr) {
            int4 q = __ldg(wr + ch);
            float d = f16_to_f32(dr[ch >> 1]);
            int kb = ch >> 1, hf = (ch & 1) * 4;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < nc) {
                    const Q81Block* xb = X + (size_t)c * nkb + kb;
                    const int* xq = (const int*)xb->qs + hf;
                    int sm = __dp4a(q.x, xq[0], 0);
                    sm = __dp4a(q.y, xq[1], sm);
                    sm = __dp4a(q.z, xq[2], sm);
                    sm = __dp4a(q.w, xq[3], sm);
                    acc[c] += d * f16_to_f32(xb->d) * (float)sm;
                }
            }
        }
    }
    int width = tpr < 32 ? tpr : 32;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < nc) for (int o = width >> 1; o > 0; o >>= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
    }
    if (tpr <= 32) {
        if (ok && lt == 0) for (int c = 0; c < nc; ++c) Y[(size_t)c * N + row] = acc[c];
        return;
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) for (int c = 0; c < nc; ++c) red[warp][c] = acc[c];
    __syncthreads();
    int wpr = tpr >> 5;
    if (lt < nc && ok) {
        float a = 0.0f;
        for (int w2 = 0; w2 < wpr; ++w2) a += red[lr * wpr + w2][lt];
        Y[(size_t)lt * N + row] = a;
    }
}

// q4_hc_up_mix2 with Q8R up weights (rows of 256 int8 + 8 scales)
extern "C" __global__ void __launch_bounds__(512) q4_hc_up_mix2q(const float* __restrict__ lo, int nd, int nlo, const int8_t* __restrict__ Wq,
                                        const float* __restrict__ xn, float* __restrict__ mixed, Q81Block* __restrict__ mq8,
                                        float* __restrict__ inj, int ne, int hc, int T, int perm) {
    __shared__ float xs[8][8][32];
    __shared__ float gs[8][4][32];
    const uint16_t* Wd = (const uint16_t*)(Wq + (size_t)hc * ne * 256);
    int c0 = blockIdx.y * 8, tn = min(8, T - c0), i0 = blockIdx.x * 32;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float s = 1.0f / (float)hc;
    for (int q = tid; q < tn * 256; q += blockDim.x) {
        int c = q >> 8, j = q & 255;
        float v = lo[(size_t)(c0 + c) * nd + j] * s;
        xs[c][j & 7][j >> 3] = v * q4_sigmoid(v);
    }
    if (blockIdx.x == 0 && nd > nlo) for (int q = tid; q < tn * hc; q += blockDim.x) { int c = q / hc, h = q % hc; inj[(c0 + c) * hc + h] = lo[(size_t)(c0 + c) * nd + nlo + h] * s; }
    __syncthreads();
    for (int rr = warp; rr < hc * 32; rr += nw) {
        int h = rr >> 5, li = rr & 31;
        size_t row = perm ? (size_t)(i0 + li) * hc + h : (size_t)(h * ne + i0 + li);
        uint2 wv = ((const uint2*)(Wq + row * 256))[lane];
        float d = f16_to_f32(Wd[row * 8 + (lane >> 2)]);
        const int8_t* qb = (const int8_t*)&wv;
        float wf[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) wf[q] = d * (float)qb[q];
        for (int c = 0; c < tn; ++c) {
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) a += wf[q] * xs[c][q][lane];
            a = warp_sum(a);
            if (lane == 0) gs[c][h][li] = a;
        }
    }
    __syncthreads();
    for (int c = warp; c < tn; c += nw) {
        int i = i0 + lane;
        float m = 0.0f;
        for (int h = 0; h < hc; ++h) m += xn[((size_t)(c0 + c) * hc + h) * ne + i] * q4_sigmoid(gs[c][h][lane]);
        m /= (float)hc;
        mixed[(size_t)(c0 + c) * ne + i] = m;
        q8_1_put_warp(mq8 + (size_t)(c0 + c) * (ne >> 5), i, m);
    }
}

// ---- expert GEMM on int8 tensor cores (prefill). Weight 32-blocks unpacked to int8 in registers:
// Q8_0 / IQ4_XS: value = d_eff * q; Q4_K / Q5_K: value = d_eff * q - m_eff (q unsigned). The min term uses the
// activation block sum stored in Q8_1.s.
__device__ __forceinline__ void kq_frag(int ty, const uint8_t* __restrict__ row, int kb, int tig, int& b0, int& b1) {
    if (ty == 8) { const uint8_t* b = row + (size_t)kb * 34 + 2; b0 = ld_i32_b2(b, tig); b1 = ld_i32_b2(b, tig + 4); return; }
    int sb = kb >> 3, j = kb & 7;
    if (ty == 23) {
        int q = *(const int*)(row + (size_t)sb * 136 + 8 + j * 16 + tig * 4);
        int2 v = table16_lookup(c_kvalues_iq4nl, q);
        b0 = v.x; b1 = v.y; return;
    }
    if (ty == 12) {
        const uint8_t* qs = row + (size_t)sb * 144 + 16 + 32 * (j >> 1);
        int sh = 4 * (j & 1);
        b0 = (*(const int*)(qs + tig * 4) >> sh) & 0x0F0F0F0F;
        b1 = (*(const int*)(qs + 16 + tig * 4) >> sh) & 0x0F0F0F0F;
        return;
    }
    // Q5_K
    const uint8_t* base = row + (size_t)sb * 176;
    const uint8_t* qs = base + 48 + 32 * (j >> 1);
    int sh = 4 * (j & 1);
    int h0 = *(const int*)(base + 16 + tig * 4), h1 = *(const int*)(base + 16 + 16 + tig * 4);
    b0 = ((*(const int*)(qs + tig * 4) >> sh) & 0x0F0F0F0F) | (((h0 >> j) & 0x01010101) << 4);
    b1 = ((*(const int*)(qs + 16 + tig * 4) >> sh) & 0x0F0F0F0F) | (((h1 >> j) & 0x01010101) << 4);
}
__device__ __forceinline__ void kq_dm(int ty, const uint8_t* __restrict__ row, int kb, float& d, float& m) {
    if (ty == 8) { d = f16_to_f32(*(const uint16_t*)(row + (size_t)kb * 34)); m = 0.0f; return; }
    int sb = kb >> 3, j = kb & 7;
    if (ty == 23) {
        const uint8_t* b = row + (size_t)sb * 136;
        int ls = (int)(((b[4 + (j >> 1)] >> (4 * (j & 1))) & 0x0F) | (((*(const uint16_t*)(b + 2) >> (2 * j)) & 3) << 4)) - 32;
        d = f16_to_f32(*(const uint16_t*)b) * (float)ls; m = 0.0f; return;
    }
    const uint8_t* b = row + (size_t)sb * (ty == 12 ? 144 : 176);
    const uint8_t* sc = b + 4;
    int s_, mm;
    if (j < 4) { s_ = sc[j] & 63; mm = sc[j + 4] & 63; }
    else { s_ = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); mm = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    d = f16_to_f32(*(const uint16_t*)b) * (float)s_;
    m = f16_to_f32(*(const uint16_t*)(b + 2)) * (float)mm;
}

// one 32-weight block unpacked to 8 ints (natural k order) with wide loads: IQ4_XS one 16-byte load, Q4_K two
__device__ __forceinline__ void kq_unpack8(int ty, const uint8_t* __restrict__ row, int kb, int* v) {
    int sb = kb >> 3, j = kb & 7;
    if (ty == 23) {
        const int2* qp = (const int2*)(row + (size_t)sb * 136 + 8 + j * 16);   // 8-byte aligned (136-byte blocks)
        int2 q01 = qp[0], q23 = qp[1];
        int4 q = make_int4(q01.x, q01.y, q23.x, q23.y);
        int2 a = table16_lookup(c_kvalues_iq4nl, q.x), b = table16_lookup(c_kvalues_iq4nl, q.y);
        int2 c = table16_lookup(c_kvalues_iq4nl, q.z), d = table16_lookup(c_kvalues_iq4nl, q.w);
        v[0] = a.x; v[4] = a.y; v[1] = b.x; v[5] = b.y; v[2] = c.x; v[6] = c.y; v[3] = d.x; v[7] = d.y;
        return;
    }
    if (ty == 12) {
        const int4* qs = (const int4*)(row + (size_t)sb * 144 + 16 + 32 * (j >> 1));
        int4 lo = qs[0], hi = qs[1];
        int sh = 4 * (j & 1);
        v[0] = (lo.x >> sh) & 0x0F0F0F0F; v[1] = (lo.y >> sh) & 0x0F0F0F0F; v[2] = (lo.z >> sh) & 0x0F0F0F0F; v[3] = (lo.w >> sh) & 0x0F0F0F0F;
        v[4] = (hi.x >> sh) & 0x0F0F0F0F; v[5] = (hi.y >> sh) & 0x0F0F0F0F; v[6] = (hi.z >> sh) & 0x0F0F0F0F; v[7] = (hi.w >> sh) & 0x0F0F0F0F;
        return;
    }
    kq_frag(ty, row, kb, 0, v[0], v[4]); kq_frag(ty, row, kb, 1, v[1], v[5]);
    kq_frag(ty, row, kb, 2, v[2], v[6]); kq_frag(ty, row, kb, 3, v[3], v[7]);
}

// Y[seg rows][N] = X[seg rows] . W_e^T for every expert segment e (blockIdx.z); rows of X/Y are sorted by expert
extern "C" __global__ void __launch_bounds__(128) q4_moe_mma(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K) {
    int e = blockIdx.z, cnt = seg_cnt[e];
    if ((int)blockIdx.y * 64 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, tig = lane & 3;
    int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64 + warp * 16, r0 = seg_start[e];
    int nkb = K >> 5;
    size_t rb = type_row_bytes_dev(ty, K);
    int ta = m0 + grp, tb = ta + 8;
    bool va = ta < cnt, vb = tb < cnt;
    const Q81Block* xa = X + (size_t)(r0 + (va ? ta : 0)) * nkb;
    const Q81Block* xb = X + (size_t)(r0 + (vb ? tb : 0)) * nkb;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f; }
    bool has_min = ty == 12 || ty == 13;
    for (int kb = 0; kb < nkb; ++kb) {
        const int* qa = (const int*)xa[kb].qs;
        const int* qb = (const int*)xb[kb].qs;
        int a0 = va ? qa[tig] : 0, a1 = vb ? qb[tig] : 0, a2 = va ? qa[tig + 4] : 0, a3 = vb ? qb[tig + 4] : 0;
        float da = va ? f16_to_f32(xa[kb].d) : 0.0f, db = vb ? f16_to_f32(xb[kb].d) : 0.0f;
        float sa = va ? f16_to_f32(xa[kb].s) : 0.0f, sbb = vb ? f16_to_f32(xb[kb].s) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int b0, b1;
            kq_frag(ty, W + (size_t)(n0 + nt * 8 + grp) * rb, kb, tig, b0, b1);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            int nc = n0 + nt * 8 + tig * 2;
            float d0, m0_, d1, m1_;
            kq_dm(ty, W + (size_t)nc * rb, kb, d0, m0_);
            kq_dm(ty, W + (size_t)(nc + 1) * rb, kb, d1, m1_);
            acc[nt][0] += (float)c0 * da * d0; acc[nt][1] += (float)c1 * da * d1;
            acc[nt][2] += (float)c2 * db * d0; acc[nt][3] += (float)c3 * db * d1;
            if (has_min) { acc[nt][0] -= sa * m0_; acc[nt][1] -= sa * m1_; acc[nt][2] -= sbb * m0_; acc[nt][3] -= sbb * m1_; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = n0 + nt * 8 + tig * 2;
        if (va) { Y[(size_t)(r0 + ta) * N + nc] = acc[nt][0]; Y[(size_t)(r0 + ta) * N + nc + 1] = acc[nt][1]; }
        if (vb) { Y[(size_t)(r0 + tb) * N + nc] = acc[nt][2]; Y[(size_t)(r0 + tb) * N + nc + 1] = acc[nt][3]; }
    }
}

// tiled expert GEMM (prefill): block = 64 sorted token rows of one expert x 128 output rows, 8 warps (2 x 4, each
// 32 x 32); every weight 32-block is unpacked to int8 once per block into shared memory (not once per warp), with
// its scale and min; double-buffered so the next k-block's global loads overlap this one's MMAs
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma2(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K) {
    __shared__ int Xs[2][64][9];
    __shared__ int Ws[2][128][9];
    __shared__ float dxs[2][64], sxs[2][64], dws[2][128], mws[2][128];
    int e = blockIdx.z, cnt = seg_cnt[e];
    int t0 = blockIdx.y * 64;
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5;
    size_t rb = type_row_bytes_dev(ty, K);
    int xr = tid >> 2, xc = (tid & 3) * 2;
    int wr = tid >> 1, wh = tid & 1;
    bool xv = t0 + xr < cnt, wv = n0 + wr < N;
    const Q81Block* xrow = X + (size_t)(r0 + (xv ? t0 + xr : 0)) * nkb;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int2 px; int w0, w1, w2, w3; float pdx, psx, pdw = 0.0f, pmw = 0.0f;
#define MM2_LOAD(kb) { \
        const int* q = (const int*)xrow[kb].qs; \
        px = xv ? make_int2(q[xc], q[xc + 1]) : make_int2(0, 0); \
        pdx = xv ? f16_to_f32(xrow[kb].d) : 0.0f; psx = xv ? f16_to_f32(xrow[kb].s) : 0.0f; \
        if (wv) { kq_frag(ty, wrow, kb, 2 * wh, w0, w1); kq_frag(ty, wrow, kb, 2 * wh + 1, w2, w3); \
                  if (wh == 0) kq_dm(ty, wrow, kb, pdw, pmw); } \
        else { w0 = w1 = w2 = w3 = 0; pdw = pmw = 0.0f; } }
#define MM2_STORE(b) { \
        Xs[b][xr][xc] = px.x; Xs[b][xr][xc + 1] = px.y; if ((tid & 3) == 0) { dxs[b][xr] = pdx; sxs[b][xr] = psx; } \
        Ws[b][wr][2 * wh] = w0; Ws[b][wr][2 * wh + 4] = w1; Ws[b][wr][2 * wh + 1] = w2; Ws[b][wr][2 * wh + 5] = w3; \
        if (wh == 0) { dws[b][wr] = pdw; mws[b][wr] = pmw; } }
    MM2_LOAD(0);
    MM2_STORE(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        int b = kb & 1;
        if (kb + 1 < nkb) MM2_LOAD(kb + 1);
        int af[2][4];
        float dA[2][2], sA[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int rr = wm * 32 + mt * 16 + grp;
            af[mt][0] = Xs[b][rr][tig]; af[mt][1] = Xs[b][rr + 8][tig]; af[mt][2] = Xs[b][rr][tig + 4]; af[mt][3] = Xs[b][rr + 8][tig + 4];
            dA[mt][0] = dxs[b][rr]; dA[mt][1] = dxs[b][rr + 8];
            sA[mt][0] = sxs[b][rr]; sA[mt][1] = sxs[b][rr + 8];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = wn * 32 + nt * 8;
            int b0 = Ws[b][c0 + grp][tig], b1 = Ws[b][c0 + grp][tig + 4];
            float dB0 = dws[b][c0 + tig * 2], dB1 = dws[b][c0 + tig * 2 + 1];
            float mB0 = mws[b][c0 + tig * 2], mB1 = mws[b][c0 + tig * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int c_0, c_1, c_2, c_3;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                if (has_min) {
                    acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                    acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                }
            }
        }
        if (kb + 1 < nkb) MM2_STORE(b ^ 1);
        __syncthreads();
    }
#undef MM2_LOAD
#undef MM2_STORE
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (cc + 1 < N || cc < N) {
                if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
                if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
            }
        }
}

// ---- top-K of the logits on the GPU (decode): the host gets K (index, logit) pairs instead of the vocab row.
// Stage 1: blockIdx.x takes a slice of row blockIdx.y; K rounds of block argmax (ties to the lower index, NaN as
// -inf), each thread keeping its own best so a round only re-scans the winner's entries.
#define TOPK_K 32
__device__ __forceinline__ bool tk_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__device__ void tk_block(float* sv, int cnt, const int* sidx, int base, float* out_v, int* out_i) {
    __shared__ float wv[32]; __shared__ int wi[32], wt[32];
    int tid = threadIdx.x, nt = blockDim.x;
    float bv = -INFINITY; int bi = 0x7fffffff, bp = -1;
    for (int j = tid; j < cnt; j += nt) { float v = sv[j]; int ix = sidx ? sidx[j] : base + j; if (tk_better(v, ix, bv, bi)) { bv = v; bi = ix; bp = j; } }
    for (int r = 0; r < TOPK_K; ++r) {
        float v = bv; int ix = bi, who = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o); int i2 = __shfl_xor_sync(0xffffffffu, ix, o); int w2 = __shfl_xor_sync(0xffffffffu, who, o);
            if (tk_better(v2, i2, v, ix)) { v = v2; ix = i2; who = w2; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = v; wi[tid >> 5] = ix; wt[tid >> 5] = who; }
        __syncthreads();
        if (tid < 32) {
            int nw = nt >> 5;
            v = tid < nw ? wv[tid] : -INFINITY; ix = tid < nw ? wi[tid] : 0x7fffffff; who = tid < nw ? wt[tid] : -1;
            for (int o = 16; o > 0; o >>= 1) {
                float v2 = __shfl_xor_sync(0xffffffffu, v, o); int i2 = __shfl_xor_sync(0xffffffffu, ix, o); int w2 = __shfl_xor_sync(0xffffffffu, who, o);
                if (tk_better(v2, i2, v, ix)) { v = v2; ix = i2; who = w2; }
            }
            if (tid == 0) { out_v[r] = v; out_i[r] = ix; wt[0] = who; }
        }
        __syncthreads();
        if (tid == wt[0]) {
            if (bp >= 0) sv[bp] = -INFINITY;
            bv = -INFINITY; bi = 0x7fffffff; bp = -1;
            for (int j = tid; j < cnt; j += nt) { float v3 = sv[j]; int i3 = sidx ? sidx[j] : base + j; if (v3 != -INFINITY && tk_better(v3, i3, bv, bi)) { bv = v3; bi = i3; bp = j; } }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_topk1(const float* __restrict__ L, int n, float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ float sv[4096];
    int row = blockIdx.y, G = gridDim.x;
    int per = (n + G - 1) / G, b0 = blockIdx.x * per, cnt = min(per, n - b0);
    if (cnt < 0) cnt = 0;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) { float v = L[(size_t)row * n + b0 + j]; sv[j] = v != v ? -INFINITY : v; }
    __syncthreads();
    tk_block(sv, cnt, nullptr, b0, pv + ((size_t)row * G + blockIdx.x) * TOPK_K, pi + ((size_t)row * G + blockIdx.x) * TOPK_K);
}
extern "C" __global__ void __launch_bounds__(256) q4_topk2(const float* __restrict__ pv, const int* __restrict__ pi, int m, float* __restrict__ out) {
    __shared__ float sv[4096]; __shared__ int si[4096];
    int row = blockIdx.x;
    for (int j = threadIdx.x; j < m; j += blockDim.x) { sv[j] = pv[(size_t)row * m + j]; si[j] = pi[(size_t)row * m + j]; }
    __syncthreads();
    __shared__ float ov[TOPK_K]; __shared__ int oi[TOPK_K];
    tk_block(sv, m, si, 0, ov, oi);
    if (threadIdx.x < TOPK_K) {
        out[(size_t)row * (2 * TOPK_K) + threadIdx.x] = __int_as_float(oi[threadIdx.x]);
        out[(size_t)row * (2 * TOPK_K) + TOPK_K + threadIdx.x] = ov[threadIdx.x];
    }
}

// tiled expert GEMM v3: as v2 but two k-blocks a stage (half the barriers, twice the loads in flight), activations by
// cp.async, weight blocks decoded in registers for the next stage while this one computes; 80-byte padded rows
__device__ __forceinline__ void q4_cpa4(void* s, const void* g, bool v);
template <bool MatrixLoads>
__device__ __forceinline__ void q4_moe_mma3_body(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                if (MatrixLoads) {
                    q4_ldmatrix_a(Xs[buf], rr - grp, j * 8, lane, af[mt]);
                } else {
                    af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                    af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                }
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0, b1;
                if (MatrixLoads) {
                    q4_ldmatrix_b(Ws[buf], c0, j * 8, lane, b0, b1);
                } else {
                    b0 = Ws[buf][c0 + grp][j * 8 + tig];
                    b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                }
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    q4_moe_mma3_body<false>(ty, slots, seg_start, seg_cnt, X, Y, N, K, tiles);
}
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3_ldm(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    q4_moe_mma3_body<true>(ty, slots, seg_start, seg_cnt, X, Y, N, K, tiles);
}

// ---- tiled expert GEMM v6 (prefill): 64 sorted token rows x 128 output rows, 8 warps (2 x 4, each 32 x 32), two
// k-blocks (64 k) a stage. Unlike v3, the raw weight bytes also arrive by cp.async, in a 3-stage ring with the
// activations, so every load is issued two stages before it is used; tensor-core fragments are unpacked straight from
// the raw bytes in shared memory; block scales are decoded one stage ahead by the thread that copied the header.
// One barrier a stage. Raw row layout: header at 0, Q5_K qh at 16, quants at 16 (IQ4_XS, Q4_K) or 48 (Q5_K); row
// strides of 48 / 80 bytes keep fragment reads conflict-free. Types: IQ4_XS, Q4_K, Q5_K. Dynamic shared memory:
// 3*128*WS + 20992 bytes.
__device__ __forceinline__ void q4_cpa8(void* s, const void* g, bool v) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sa), "l"(g), "r"(v ? 8 : 0));
}
template <bool SILU>
__device__ __forceinline__ void q4_moe_mma6_body(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, Q81Block* __restrict__ AQ,
        int NF, int K, const int* __restrict__ tiles) {
    extern __shared__ __align__(16) unsigned char q4_dsm6[];
    const int WS = ty == 13 ? 80 : 48;
    const int N = SILU ? 2 * NF : NF;
    unsigned char* Wr = q4_dsm6;                                         // [3][128][WS]
    int (*Xs)[64][20] = (int (*)[64][20])(q4_dsm6 + 3 * 128 * WS);      // [3][64][20]
    uint32_t (*Xh)[2][64] = (uint32_t (*)[2][64])((unsigned char*)Xs + 3 * 64 * 20 * 4);
    float (*dws)[2][128] = (float (*)[2][128])((unsigned char*)Xh + 3 * 2 * 64 * 4);
    float (*mws)[2][128] = (float (*)[2][128])((unsigned char*)dws + 2 * 2 * 128 * 4);
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = SILU ? blockIdx.x * 64 : blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv; size_t wrow_i;
    if (SILU) { wv = n0 + (wr & 63) < NF; wrow_i = wv ? (wr < 64 ? n0 + wr : NF + n0 + wr - 64) : 0; }
    else { wv = n0 + wr < N; wrow_i = wv ? n0 + wr : 0; }
    const uint8_t* wrow = W + wrow_i * rb;
    const int sbb = ty == 23 ? 136 : ty == 12 ? 144 : 176;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    auto issue = [&](int st) {
        int buf = st % 3, kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        int sb = kb >> 3, bis = kb & 7;
        const uint8_t* sbp = wrow + (size_t)sb * sbb;
        unsigned char* d = Wr + (buf * 128 + wr) * WS;
        if (ty == 23) {
            if (wj == 0) { q4_cpa8(d, sbp, wv); q4_cpa8(d + 16, sbp + 8 + bis * 16, wv); q4_cpa8(d + 24, sbp + 16 + bis * 16, wv); }
            else { q4_cpa8(d + 32, sbp + 24 + bis * 16, wv); q4_cpa8(d + 40, sbp + 32 + bis * 16, wv); }
        } else if (ty == 12) {
            if (wj == 0) { q4_cpa16(d, sbp, wv); q4_cpa16(d + 16, sbp + 16 + 16 * bis, wv); }
            else q4_cpa16(d + 32, sbp + 32 + 16 * bis, wv);
        } else {
            if (wj == 0) { q4_cpa16(d, sbp, wv); q4_cpa16(d + 16, sbp + 16, wv); q4_cpa16(d + 32, sbp + 32, wv); }
            else { q4_cpa16(d + 48, sbp + 48 + 16 * bis, wv); q4_cpa16(d + 64, sbp + 64 + 16 * bis, wv); }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // scales of stage st from the header this thread copied (wj == 0 copies the header; it decodes both blocks)
    auto decode = [&](int st) {
        if (wj != 0) return;
        const unsigned char* d = Wr + ((st % 3) * 128 + wr) * WS;
        int bis = (st * 2) & 7;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float dd, mm;
            kq_dm(ty, d, bis + j, dd, mm);
            dws[st & 1][j][wr] = dd; mws[st & 1][j][wr] = mm;
        }
    };
    issue(0);
    if (nst > 1) issue(1); else asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    decode(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st % 3, db = st & 1;
        __syncthreads();
        if (st + 2 < nst) issue(st + 2); else asm volatile("cp.async.commit_group;\n" ::);
        int sh = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int bis = (st * 2 + j) & 7;
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
            sh = 4 * j;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                const unsigned char* rw = Wr + (buf * 128 + c0 + grp) * WS;
                int b0, b1;
                if (ty == 23) {
                    int2 v = table16_lookup(c_kvalues_iq4nl, *(const int*)(rw + 16 + j * 16 + tig * 4));
                    b0 = v.x; b1 = v.y;
                } else if (ty == 12) {
                    b0 = (*(const int*)(rw + 16 + tig * 4) >> sh) & 0x0F0F0F0F;
                    b1 = (*(const int*)(rw + 32 + tig * 4) >> sh) & 0x0F0F0F0F;
                } else {
                    int h0 = *(const int*)(rw + 16 + tig * 4), h1 = *(const int*)(rw + 32 + tig * 4);
                    b0 = ((*(const int*)(rw + 48 + tig * 4) >> sh) & 0x0F0F0F0F) | (((h0 >> bis) & 0x01010101) << 4);
                    b1 = ((*(const int*)(rw + 64 + tig * 4) >> sh) & 0x0F0F0F0F) | (((h1 >> bis) & 0x01010101) << 4);
                }
                float dB0 = dws[db][j][c0 + tig * 2], dB1 = dws[db][j][c0 + tig * 2 + 1];
                float mB0 = mws[db][j][c0 + tig * 2], mB1 = mws[db][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        asm volatile("cp.async.wait_group 1;\n" ::);
        if (st + 1 < nst) decode(st + 1);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    if (!SILU) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
                int cc = n0 + wn * 32 + nt * 8 + tig * 2;
                if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
                if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
            }
        return;
    }
    // epilogue: silu(gate) * up -> Q8_1 (warps 0-1 hold gate columns, 2-3 the matching up columns), as in mma3s
    const int ff = NF;
    __syncthreads();
    float* ub = (float*)Wr;   // 64 x 64 floats
    if (wn >= 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int row = wm * 32 + mt * 16 + grp + (q >> 1) * 8, c = (wn - 2) * 32 + nt * 8 + tig * 2 + (q & 1);
                    ub[row * 64 + c] = acc[mt][nt][q];
                }
    }
    __syncthreads();
    if (wn < 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                int row = wm * 32 + mt * 16 + grp + hf * 8;
                float hv[8], amax = 0.f, sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        float gv = acc[mt][nt][hf * 2 + q], uv = ub[row * 64 + wn * 32 + nt * 8 + tig * 2 + q];
                        float h = gv * q4_sigmoid(gv) * uv;
                        hv[nt * 2 + q] = h; amax = fmaxf(amax, fabsf(h)); sum += h;
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if (t0 + row < cnt) {
                    float d = q8_1_finite(q8_1_div(amax, 127.0f));
                    Q81Block* blk = AQ + (size_t)(r0 + t0 + row) * (ff >> 5) + (n0 >> 5) + wn;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            int qi = 0;
                            if (amax != 0.0f) { float qf = roundf(q8_1_div(hv[nt * 2 + q], d)); qi = (int)(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf)); }
                            blk->qs[nt * 8 + tig * 2 + q] = (int8_t)qi;
                        }
                    if (tig == 0) { blk->d = f32_to_f16(d); blk->s = f32_to_f16(q8_1_finite(sum)); }
                }
            }
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma6(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    q4_moe_mma6_body<false>(ty, slots, seg_start, seg_cnt, X, Y, nullptr, N, K, tiles);
}
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma6s(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, Q81Block* __restrict__ AQ, int ff, int K, const int* __restrict__ tiles) {
    q4_moe_mma6_body<true>(ty, slots, seg_start, seg_cnt, X, nullptr, AQ, ff, K, tiles);
}

// two-phase inner loop (all MMAs of a k-block, then the scaling); bench variant
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma7(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
            int cc[2][4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(cc[mt][nt][0]), "=r"(cc[mt][nt][1]), "=r"(cc[mt][nt][2]), "=r"(cc[mt][nt][3]) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    acc[mt][nt][0] += q4_b2f(cc[mt][nt][0]) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(cc[mt][nt][1]) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(cc[mt][nt][2]) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(cc[mt][nt][3]) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

// bench-only: x5 = per-256 activation scale, integer sub-scale accumulation (timing only, wrong values)
extern "C" __global__ void __launch_bounds__(256) q4_moe_x5(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int ia[2][4][4] = {};
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(0));
                    int l0 = __float_as_int(dB0) & 63, l1 = __float_as_int(dB1) & 63;
                    ia[mt][nt][0] += c_0 * l0; ia[mt][nt][1] += c_1 * l1; ia[mt][nt][2] += c_2 * l0; ia[mt][nt][3] += c_3 * l1;
                    if (has_min) {
                        int s0 = __float_as_int(sA[mt][0]) & 4095, s1 = __float_as_int(sA[mt][1]) & 4095;
                        int m0 = __float_as_int(mB0) & 63, m1 = __float_as_int(mB1) & 63;
                        ia[mt][nt][0] -= s0 * m0; ia[mt][nt][1] -= s0 * m1; ia[mt][nt][2] -= s1 * m0; ia[mt][nt][3] -= s1 * m1;
                    }
                }
            }
        }
        if ((st & 3) == 3) {   // one float flush per 256 k (per-256 activation scale x super-block weight scale)
            float dA0 = f16_to_f32((uint16_t)(Xh[buf][0][wm * 32 + grp] & 0xFFFFu)), dA1 = f16_to_f32((uint16_t)(Xh[buf][0][wm * 32 + grp + 8] & 0xFFFFu));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float dB = dws[buf][0][wn * 32 + nt * 8 + tig * 2];
#pragma unroll
                    for (int q = 0; q < 4; ++q) { acc[mt][nt][q] += (float)ia[mt][nt][q] * ((q < 2 ? dA0 : dA1) * dB); ia[mt][nt][q] = 0; }
                }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

// ---- bench-only ablations of mma3 (wrong results on purpose): x2 no per-block scaling, x3 also no weight unpack,
// x4 = x2 without any global loads, waits or barriers in the k loop (compute ceiling of this tile shape)
extern "C" __global__ void __launch_bounds__(256) q4_moe_x2(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int ia[2][4][4] = {};
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int& c_0 = ia[mt][nt][0]; int& c_1 = ia[mt][nt][1]; int& c_2 = ia[mt][nt][2]; int& c_3 = ia[mt][nt][3];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c_0), "+r"(c_1), "+r"(c_2), "+r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = (float)ia[mt][nt][q];
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_x4(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int ia[2][4][4] = {};
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st == 0) { asm volatile("cp.async.wait_group 0;\n" ::); __syncthreads(); }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int& c_0 = ia[mt][nt][0]; int& c_1 = ia[mt][nt][1]; int& c_2 = ia[mt][nt][2]; int& c_3 = ia[mt][nt][3];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c_0), "+r"(c_1), "+r"(c_2), "+r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1));
                }
            }
        }

    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = (float)ia[mt][nt][q];
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_x3(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K, const int* __restrict__ tiles) {
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int ia[2][4][4] = {};
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            const int4* rp = (const int4*)(wrow + (size_t)kb * 16); int4 r0_ = rp[0], r1_ = rp[1];
            w8[0] = r0_.x; w8[1] = r0_.y; w8[2] = r0_.z; w8[3] = r0_.w; w8[4] = r1_.x; w8[5] = r1_.y; w8[6] = r1_.z; w8[7] = r1_.w;
            pdw = 1.f; pmw = 0.f;
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int& c_0 = ia[mt][nt][0]; int& c_1 = ia[mt][nt][1]; int& c_2 = ia[mt][nt][2]; int& c_3 = ia[mt][nt][3];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c_0), "+r"(c_1), "+r"(c_2), "+r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = (float)ia[mt][nt][q];
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 32 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_mma5(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K) {
    __shared__ __align__(16) int Xs[2][128][20];
    __shared__ uint32_t Xh[2][2][128];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e = blockIdx.z, cnt = seg_cnt[e];
    int t0 = blockIdx.y * 128;
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + wr < N;
    const uint8_t* wrow = W + (size_t)(wv ? n0 + wr : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;              // 0..2047
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = wn * 64 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 64 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

template <int STATIC_TYPE, bool DIRECT = false, bool MatrixLoads = false>
__device__ __forceinline__ void q4_moe_mma3s_body(int runtime_type, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, Q81Block* __restrict__ AQ, int ff, int K, const int* __restrict__ tiles, const int* __restrict__ perm, int pairs) {
    const int ty = STATIC_TYPE < 0 ? runtime_type : STATIC_TYPE;
    const int N = 2 * ff;
    __shared__ __align__(16) int Xs[2][64][20];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ float dws[2][2][128], mws[2][2][128];
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 64;   // gate rows n0..n0+63 and the matching up rows ff+n0..
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    int wr = tid >> 1, wj = tid & 1;
    bool wv = n0 + (wr & 63) < ff;
    const uint8_t* wrow = W + (size_t)(wv ? (wr < 64 ? n0 + wr : ff + n0 + wr - 64) : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int w8[8]; float pdw = 0.f, pmw = 0.f;
    // A CTA reuses this tile's token IDs through every K stage.
    auto source_row = [&](int row) {
        if (!DIRECT) return r0 + (t0 + row < cnt ? t0 + row : 0);
        if (t0 + row >= cnt) return 0;
        int sorted = r0 + t0 + row;
        return sorted < pairs ? perm[sorted] : sorted - pairs;
    };
    int act_rows[4], header_row;
    if (DIRECT) {
#pragma unroll
        for (int i = 0; i < 4; ++i) act_rows[i] = source_row((tid + i * 256) >> 4);
        if (tid < 128) header_row = source_row(tid >> 1);
    }
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;              // 0..1023
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(DIRECT ? act_rows[i] : r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(DIRECT ? header_row : r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
        int kb = st * 2 + wj;
        if (wv) {
            kq_unpack8(ty, wrow, kb, w8);
            kq_dm(ty, wrow, kb, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
            pdw = pmw = 0.f;
        }
    };
    auto wstore = [&](int buf) {
        int4* d = (int4*)&Ws[buf][wr][wj * 8];
        d[0] = make_int4(w8[0], w8[1], w8[2], w8[3]); d[1] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        dws[buf][wj][wr] = pdw; mws[buf][wj][wr] = pmw;
    };
    xload(0, 0);
    wload(0);
    wstore(0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                if (MatrixLoads) {
                    q4_ldmatrix_a(Xs[buf], rr - grp, j * 8, lane, af[mt]);
                } else {
                    af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                    af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                }
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = wn * 32 + nt * 8;
                int b0, b1;
                if (MatrixLoads) {
                    q4_ldmatrix_b(Ws[buf], c0, j * 8, lane, b0, b1);
                } else {
                    b0 = Ws[buf][c0 + grp][j * 8 + tig];
                    b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                }
                float dB0 = dws[buf][j][c0 + tig * 2], dB1 = dws[buf][j][c0 + tig * 2 + 1];
                float mB0 = mws[buf][j][c0 + tig * 2], mB1 = mws[buf][j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore(buf ^ 1);
    }
    // epilogue: silu(gate) * up -> Q8_1 (warps 0-1 hold gate columns, 2-3 the matching up columns)
    __syncthreads();
    float* ub = (float*)&Ws[0][0][0];   // 64 x 64 floats
    if (wn >= 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int row = wm * 32 + mt * 16 + grp + (q >> 1) * 8, c = (wn - 2) * 32 + nt * 8 + tig * 2 + (q & 1);
                    ub[row * 64 + c] = acc[mt][nt][q];
                }
    }
    __syncthreads();
    if (wn < 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                int row = wm * 32 + mt * 16 + grp + hf * 8;
                float hv[8], amax = 0.f, sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        float gv = acc[mt][nt][hf * 2 + q], uv = ub[row * 64 + wn * 32 + nt * 8 + tig * 2 + q];
                        float h = gv * q4_sigmoid(gv) * uv;
                        hv[nt * 2 + q] = h; amax = fmaxf(amax, fabsf(h)); sum += h;
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if (t0 + row < cnt) {
                    float d = q8_1_finite(q8_1_div(amax, 127.0f));
                    Q81Block* blk = AQ + (size_t)(r0 + t0 + row) * (ff >> 5) + (n0 >> 5) + wn;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            int qi = 0;
                            if (amax != 0.0f) { float qf = roundf(q8_1_div(hv[nt * 2 + q], d)); qi = (int)(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf)); }
                            blk->qs[nt * 8 + tig * 2 + q] = (int8_t)qi;
                        }
                    if (tig == 0) { blk->d = f32_to_f16(d); blk->s = f32_to_f16(q8_1_finite(sum)); }
                }
            }
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3s(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, Q81Block* __restrict__ AQ, int ff, int K, const int* __restrict__ tiles) {
    q4_moe_mma3s_body<-1>(ty, slots, seg_start, seg_cnt, X, AQ, ff, K, tiles, nullptr, 0);
}

// Use the original IQ4_XS weights and arithmetic. Making the type
// constant removes the other unpack paths and the unused min correction.
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3s_iq4xs(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, Q81Block* __restrict__ AQ, int ff, int K, const int* __restrict__ tiles) {
    q4_moe_mma3s_body<23>(ty, slots, seg_start, seg_cnt, X, AQ, ff, K, tiles, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3s_direct(int ty, const uint64_t* __restrict__ slots,
        const int* __restrict__ seg_start, const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X,
        Q81Block* __restrict__ AQ, int ff, int K, const int* __restrict__ tiles, const int* __restrict__ perm, int pairs) {
    q4_moe_mma3s_body<-1, true>(ty, slots, seg_start, seg_cnt, X, AQ, ff, K, tiles, perm, pairs);
}

extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3s_ldm(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, Q81Block* __restrict__ AQ, int ff, int K, const int* __restrict__ tiles) {
    q4_moe_mma3s_body<-1, false, true>(ty, slots, seg_start, seg_cnt, X, AQ, ff, K, tiles, nullptr, 0);
}

// ---- expert GEMM v8, schedule of 6 Dec. The per-output arithmetic and its operation order are those of mma3 / mma3s,
// so the results are bit-identical; only the schedule differs.
#ifdef Q4_KBENCH_TIMING
__device__ unsigned long long q4_tprof[1024][8][8];   // [cta][warp] {wait+barrier, compute, barrier+unpack, issue, total, stages, -, -}
#endif
__device__ __forceinline__ void q4_ldm4(unsigned addr, int (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void q4_lds128(unsigned addr, float& a, float& b, float& c, float& d) {
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "r"(addr));
}
__device__ __forceinline__ void q4_lds128u(unsigned addr, unsigned (&v)[4]) {
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ void q4_h2f(unsigned v, float& lo, float& hi) {
    asm("{ .reg .b16 a, b;\n mov.b32 {a, b}, %2;\n cvt.f32.f16 %0, a;\n cvt.f32.f16 %1, b;\n }" : "=f"(lo), "=f"(hi) : "r"(v));
}
__device__ __forceinline__ float q4_hf(unsigned v) {
    float r;
    asm("{ .reg .b16 a, b;\n mov.b32 {a, b}, %1;\n cvt.f32.f16 %0, a;\n }" : "=f"(r) : "r"(v));
    return r;
}
enum { Q4_NR_QS_23 = 4, Q4_NR_QS_12 = 8, Q4_NR_QS_13 = 16 };
template <int TY> __device__ __forceinline__ void kq_unpack8_r(const int* r, int kb, int* v) {
    const int j = kb & 7;
    if (TY == 23) {
        int4 q = make_int4(r[0], r[1], r[2], r[3]);
        int2 a = table16_lookup(c_kvalues_iq4nl, q.x), b = table16_lookup(c_kvalues_iq4nl, q.y);
        int2 c = table16_lookup(c_kvalues_iq4nl, q.z), d = table16_lookup(c_kvalues_iq4nl, q.w);
        v[0] = a.x; v[4] = a.y; v[1] = b.x; v[5] = b.y; v[2] = c.x; v[6] = c.y; v[3] = d.x; v[7] = d.y;
        return;
    }
    const int sh = 4 * (j & 1);
    if (TY == 12) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (r[i] >> sh) & 0x0F0F0F0F;
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = ((r[i] >> sh) & 0x0F0F0F0F) | (((r[8 + i] >> j) & 0x01010101) << 4);
        v[4 + i] = ((r[4 + i] >> sh) & 0x0F0F0F0F) | (((r[12 + i] >> j) & 0x01010101) << 4);
    }
}
template <int TY> __device__ __forceinline__ void kq_dm_r(const int* h, int kb, float& d, float& m) {
    const int j = kb & 7;
    if (TY == 23) {
        int ls = (int)(((((h[1] >> (8 * (j >> 1))) >> (4 * (j & 1))) & 0x0F) | (((((h[0] >> 16) & 0xFFFF) >> (2 * j)) & 3) << 4))) - 32;
        d = f16_to_f32((uint16_t)(h[0] & 0xFFFFu)) * (float)ls; m = 0.0f; return;
    }
    const int s0 = (h[1 + (j >> 2)] >> (8 * (j & 3))) & 0xFF;
    const int s4 = (h[2 + (j >> 2)] >> (8 * (j & 3))) & 0xFF;
    int s_, mm;
    if (j < 4) { s_ = s0 & 63; mm = s4 & 63; }
    else { s_ = (s4 & 0xF) | ((((h[1] >> (8 * (j & 3))) & 0xFF) >> 6) << 4); mm = (s4 >> 4) | ((s0 >> 6) << 4); }
    d = f16_to_f32((uint16_t)(h[0] & 0xFFFFu)) * (float)s_;
    m = f16_to_f32((uint16_t)((h[0] >> 16) & 0xFFFFu)) * (float)mm;
}
template <int DPS, int HB> struct Q4M8Live {
    __align__(16) int Xs[3][72][16];
    __align__(16) int Ws[2][128][16];
    __align__(16) float dps[2][DPS][4];
    __align__(16) uint8_t rh[2][128][HB];
};
template <int DPS, int HB> union Q4M8Sh { Q4M8Live<DPS, HB> s; __align__(16) float ub[64 * 64]; };
template <int TY, bool SILU, bool DIRECT, bool PX = false, bool PW = false, bool NS = false>
__device__ __forceinline__ void q4_moe_mma8_body(const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, Q81Block* __restrict__ AQ,
        int ff, int N, int K, const int* __restrict__ tiles, const int* __restrict__ perm, int pairs) {
    enum { MIN = TY != 23, G = TY == 23 ? 136 : (TY == 12 ? 144 : 176),
           HB = TY == 23 ? 8 : (TY == 12 ? 16 : 48),
           DPS = MIN ? 128 : 64, XBUF = 72 * 16 };   // the min term applies to Q4_K and Q5_K, as in mma3
    __shared__ __align__(16) Q4M8Sh<DPS, HB> sh;
    auto& Xs = sh.s.Xs; auto& Ws = sh.s.Ws; auto& dps = sh.s.dps; auto& rh = sh.s.rh;
    int e, t0;
    if (tiles != nullptr) { if ((int)blockIdx.y >= tiles[0]) return; e = tiles[2 + 2 * blockIdx.y]; t0 = tiles[3 + 2 * blockIdx.y]; }
    else { e = blockIdx.z; t0 = blockIdx.y * 64; }
    int cnt = seg_cnt[e];
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rowb = type_row_bytes_dev(TY, K);   // one weight row (G bytes per block group of 256 weights)
    int n0 = blockIdx.x * (SILU ? 64 : 128);
    int wr = tid >> 1, wj = tid & 1;            // this thread's weight row, and its k block inside a stage
    bool wv = SILU ? (n0 + (wr & 63) < ff) : (n0 + wr < N);
    const uint8_t* wrow = W + (size_t)(wv ? (SILU ? (wr < 64 ? n0 + wr : ff + n0 + wr - 64) : n0 + wr) : 0) * rowb;
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
#ifdef Q4_KBENCH_TIMING
    unsigned long long tp0 = 0, tp1 = 0, tp2 = 0, tp3 = 0, tp4 = 0, tp5 = 0; int tn = 0;
#endif
    // A CTA reuses this tile's token IDs through every K stage (rows past the segment's end read its first row and
    // are dropped by the zero-fill below).
    auto source_row = [&](int row) {
        if (!DIRECT) return r0 + (t0 + row < cnt ? t0 + row : 0);
        if (t0 + row >= cnt) return 0;
        int sorted = r0 + t0 + row;
        return sorted < pairs ? perm[sorted] : sorted - pairs;
    };
    // X sources: one pointer per copied word (36-byte Q8_1 blocks, advanced two blocks per stage) and the word's place
    // in an X slot. Thread i copies word q = tid & 7 of k block j = (tid >> 3) & 1 of row (tid + 256 * i) >> 4:
    // 16-byte chunk (2 * j + (q >> 2)) of the row, word (q & 3) of the chunk.
    const Q81Block* xp[5]; bool xv[5]; int xoff[5];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = (tid + i * 256) >> 4, j = (tid >> 3) & 1, q = tid & 7;
        xv[i] = t0 + row < cnt;
        xp[i] = X + (size_t)source_row(row) * nkb + j;
        xoff[i] = row * 16 + 4 * ((2 * j + (q >> 2)) ^ ((row >> 1) & 3)) + (q & 3);
    }
    int hrow = tid >> 1;
    xv[4] = tid < 128 && t0 + hrow < cnt;
    xp[4] = X + (size_t)source_row(hrow) * nkb + (tid & 1);
    xoff[4] = 1024 + 32 * (hrow >> 4) + 4 * (hrow & 7) + 2 * ((hrow >> 3) & 1) + (tid & 1);
    int* xdst;                                  // the X slot the next copies go to
    auto xword = [&](int i) { q4_cpa4(xdst + xoff[i], (const int*)xp[i] + 1 + (tid & 7), xv[i]); xp[i] += 2; };
    auto xhead = [&] { if (tid < 128) { q4_cpa4(xdst + xoff[4], xp[4], xv[4]); xp[4] += 2; } };
    auto xload = [&](int* xt) { xdst = xt; xword(0); xword(1); xword(2); xword(3); xhead(); };
    // The 16 bytes this thread unpacks one stage later: block (2 * st + wj) of row wr. IQ4_XS: the block's own 16
    // bytes (8-byte aligned only, so two 8-byte loads); Q4_K / Q5_K: this thread's half of the block pair's 32 bytes.
    // Two registers: `near` holds the bytes of stage st + 1 when stage st starts, `far` those of stage st + 2 (a read
    // is always two stages ahead of its unpack: one stage is not enough for a read that needs about 2500 cycles).
    int4 rn, rf;
    auto wq_load = [&](int st, int4& out) {
        if (wv) {
            const uint8_t* q = wrow + (size_t)(st >> 2) * G;
            if (TY == 23) {
                q += 8 + ((st * 2 + wj) & 7) * 16;
                int2 a = *(const int2*)q, c = *(const int2*)(q + 8);
                out = make_int4(a.x, a.y, c.x, c.y);
            } else {
                out = *(const int4*)(q + (TY == 12 ? 16 : 48) + 32 * (st & 3) + 16 * wj);
            }
        } else {
            out = make_int4(0, 0, 0, 0);
        }
    };
    // The header of block group g (its four stages are 4g .. 4g + 3), read by the unpack of those stages: cp.async
    // into ring slot g & 1, one 8- or 16-byte copy per row by the first thread of the row (Q5_K: three).
    auto wh_fetch = [&](int g) {
        if (wv && wj == 0) {
            const uint8_t* b = wrow + (size_t)g * G;
            uint8_t* h = &rh[g & 1][wr][0];
            if (TY == 23) q4_cpa8(h, b, true); else q4_cpa16(h, b, true);
            if (TY == 13) { q4_cpa16(h + 16, b + 16, true); q4_cpa16(h + 32, b + 32, true); }
        }
    };
    // Unpack the stage whose bytes are in `in` into buffer ss & 1 of the int8 tile and the scale slots.
    auto wstore = [&](int ss, const int4& in) {
        int w8[8], r[16], h[4]; float pdw = 0.f, pmw = 0.f;
        // the other k block of a Q4_K / Q5_K row is in the partner lane's bytes: the even block is the low nibbles of
        // both halves of the pair, the odd block the high nibbles, so both threads need both halves
        int4 oth;
        oth.x = __shfl_xor_sync(0xffffffffu, in.x, 1); oth.y = __shfl_xor_sync(0xffffffffu, in.y, 1);
        oth.z = __shfl_xor_sync(0xffffffffu, in.z, 1); oth.w = __shfl_xor_sync(0xffffffffu, in.w, 1);
        if (wv) {
            const uint8_t* hb = &rh[(ss >> 2) & 1][wr][0];
            if (TY == 23) {
                r[0] = in.x; r[1] = in.y; r[2] = in.z; r[3] = in.w;
                int2 y = *(const int2*)hb; h[0] = y.x; h[1] = y.y;
            } else {
                int4 lo = wj ? oth : in, hi = wj ? in : oth;
                r[0] = lo.x; r[1] = lo.y; r[2] = lo.z; r[3] = lo.w; r[4] = hi.x; r[5] = hi.y; r[6] = hi.z; r[7] = hi.w;
                int4 y = *(const int4*)hb; h[0] = y.x; h[1] = y.y; h[2] = y.z; h[3] = y.w;
                if (TY == 13) {
                    int4 a = *(const int4*)(hb + 16), c = *(const int4*)(hb + 32);
                    r[8] = a.x; r[9] = a.y; r[10] = a.z; r[11] = a.w; r[12] = c.x; r[13] = c.y; r[14] = c.z; r[15] = c.w;
                }
            }
            kq_unpack8_r<TY>(r, ss * 2 + wj, w8); kq_dm_r<TY>(h, ss * 2 + wj, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
        }
        const int swz = (wr >> 1) & 3;           // the row's chunk swizzle
        int* wsr = Ws[ss & 1][wr];
        *(int4*)&wsr[4 * ((2 * wj) ^ swz)] = make_int4(w8[0], w8[1], w8[2], w8[3]);
        *(int4*)&wsr[4 * ((2 * wj + 1) ^ swz)] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        if (MIN) { dps[ss & 1][wr][wj] = pdw; dps[ss & 1][wr][2 + wj] = pmw; }
        else dps[ss & 1][wr >> 1][2 * (wr & 1) + wj] = pdw;
#ifdef Q4_KBENCH_DEBUG
        if (tid < 2 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && ss == 0)
            printf("wstore ss %d kb %d tid %d: r %08x %08x %08x %08x h %08x %08x | w8 %08x %08x %08x %08x %08x %08x %08x %08x d %.6g m %.6g\n",
                   ss, ss * 2 + wj, tid, r[0], r[1], r[2], r[3], h[0], h[1], w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7], pdw, pmw);
#endif
    };
    // Shared addresses of this lane, hoisted. X: its token row (lane & 15) of the warp's 32 rows, the 16-byte chunk of
    // k block 0 and of k block 1 in that row, and the header quad of its token rows grp and grp + 8 (relative to the
    // row address). W: its weight row (8 * (lane >> 4) + (lane & 7)) of the warp's 32 columns and the chunk of k block
    // j in it. Scales: the slot of weight rows (2 * tig, 2 * tig + 1), or of that row pair.
    const unsigned xbase = (unsigned)__cvta_generic_to_shared(&Xs[0][0][0]);
    const unsigned wbase = (unsigned)__cvta_generic_to_shared(&Ws[0][0]);
    const unsigned dbase = (unsigned)__cvta_generic_to_shared(&dps[0][MIN ? (wn * 32 + tig * 2) : ((wn * 32 >> 1) + tig)][0]);
    const int xrow = 2048 * wm + 64 * (lane & 15), xswz = ((lane & 15) >> 1) & 3;   // a warp covers 32 rows
    const int ax0 = 16 * ((lane >> 4) ^ xswz), ax1 = 16 * ((2 + (lane >> 4)) ^ xswz);
    const int xhh = 4096 - 1792 * wm - 64 * (lane & 15) + 16 * grp;               // header quad, relative to xrow
    const int wrowo = 2048 * wn + 64 * (((lane >> 4) << 3) + (lane & 7)), wswz = ((lane & 7) >> 1) & 3;
    const int bx0 = 16 * (((lane >> 3) & 1) ^ wswz), bx1 = 16 * ((2 + ((lane >> 3) & 1)) ^ wswz);
    const int bias = Q4_I2F_BIAS;
    // Prologue, three commit groups (the first block group's header; X(0); X(1)), and the packed bytes of stages 0, 1
    // and 2 read into registers (a read's latency is met here once per block). After the first wait everything stage 0
    // computes with has landed.
    if (!PW) wh_fetch(0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (!PX) xload(&Xs[0][0][0]);
    asm volatile("cp.async.commit_group;\n" ::);
    if (!PX) xload(&Xs[1][0][0]);
    asm volatile("cp.async.commit_group;\n" ::);
    int4 rfirst;
    if (!PW) wq_load(0, rfirst);
    if (!PX || !PW) asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();
    if (!PW) { wstore(0, rfirst); if (nst > 1) wq_load(1, rn); if (nst > 2) wq_load(2, rf); }
    int bi = 0;                                  // X slot of the current stage
    for (int st = 0; st < nst; ++st) {
#ifdef Q4_KBENCH_TIMING
        unsigned long long ta = clock64();
#endif
        // X(st) was copied two stages ago and the block header that the unpack below reads was issued at least two
        // stages ago; the group committed last stage may still be in flight. The barrier releases the X slot that
        // stage st - 1 has finished reading, and publishes the int8 tile of stage st, written before the previous
        // barrier.
        if (!PX || !PW) asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
#ifdef Q4_KBENCH_TIMING
        unsigned long long tb = clock64();
#endif
        // The bytes of stage st + 1 (read two stages ago) go to the tile buffer that stage st - 1 has finished
        // reading. Then the two registers shift: `near` takes the bytes of stage st + 2 it had as `far`, and `far`
        // reads the bytes of stage st + 3 (two stages ahead of their own unpack, with the compute below in between).
        if (!PW && st + 1 < nst) wstore(st + 1, rn);
#ifdef Q4_KBENCH_TIMING
        unsigned long long tu = clock64();
#endif
        if (!PW && st + 2 < nst) rn = rf;
        if (!PW && st + 3 < nst) wq_load(st + 3, rf);
        // the int8 tile and its scales of the current stage's buffer
        const unsigned wb = wbase + (unsigned)(st & 1) * (128 * 16 * 4), db = dbase + (unsigned)(st & 1) * (DPS * 16);
        const unsigned xb = xbase + bi * (XBUF * 4) + xrow;
        unsigned h4[2][4];                       // [mt][2 * hb + j]: the (d, s) header word of token row grp + 8 * hb
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) q4_lds128u(xb + xhh + 128 * mt, h4[mt]);
        int af[2][2][4];                         // A fragments [j][mt]
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) q4_ldm4(xb + 1024 * mt + (j ? ax1 : ax0), af[j][mt]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            int bb[2][4];                        // B fragments [j] of the warp's 8-column group np
#pragma unroll
            for (int j = 0; j < 2; ++j) q4_ldm4(wb + wrowo + 1024 * np + (j ? bx1 : bx0), bb[j]);
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                const int nt = 2 * np + nt2;
                // weight scales of rows 2 * tig (fd 0, 1) and 2 * tig + 1 (fd 2, 3), k blocks 0 and 1
                float fd[4], fm[4];
                if (MIN) {
                    q4_lds128(db + nt * 128, fd[0], fd[1], fm[0], fm[1]);
                    q4_lds128(db + nt * 128 + 16, fd[2], fd[3], fm[2], fm[3]);
                } else {
                    q4_lds128(db + nt * 64, fd[0], fd[1], fd[2], fd[3]);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float dA[2][2], sA[2][2];    // [mt][hb]: activation scale of token row grp + 8 * hb in k block j
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if (MIN) { q4_h2f(h4[mt][j], dA[mt][0], sA[mt][0]); q4_h2f(h4[mt][2 + j], dA[mt][1], sA[mt][1]); }
                        else { dA[mt][0] = q4_hf(h4[mt][j]); dA[mt][1] = q4_hf(h4[mt][2 + j]); }
                    }
                    int c[2][4];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                            : "=r"(c[mt][0]), "=r"(c[mt][1]), "=r"(c[mt][2]), "=r"(c[mt][3])
                            : "r"(af[j][mt][0]), "r"(af[j][mt][1]), "r"(af[j][mt][2]), "r"(af[j][mt][3]),
                              "r"(bb[j][2 * nt2]), "r"(bb[j][2 * nt2 + 1]), "r"(bias));
#ifdef Q4_KBENCH_DEBUG
                    if (tid == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && st == 0)
                        printf("NEW j %d nt %d: c %d %d %d %d | a0 %08x a1 %08x a2 %08x a3 %08x b0 %08x b1 %08x | dB %g %g\n", j, nt,
                               c[0][0], c[0][1], c[0][2], c[0][3], af[j][0][0], af[j][0][1], af[j][0][2], af[j][0][3], bb[j][2 * nt2], bb[j][2 * nt2 + 1],
                               fd[2 * (lane & 1)], fd[1 + 2 * (lane & 1)]);
#endif
                    // the two updates of mma3, in its order of operations: the scale of output row grp + 8 * (q >> 1)
                    // in k block j times the scale of weight row 2 * tig + (q & 1) in k block j
                    if (!NS)
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                acc[mt][nt][q] += q4_b2f(c[mt][q]) * (dA[mt][q >> 1] * fd[2 * (q & 1) + j]);
                                if (MIN) acc[mt][nt][q] -= sA[mt][q >> 1] * fm[2 * (q & 1) + j];
                            }
                }
            }
        }
#ifdef Q4_KBENCH_TIMING
        unsigned long long tc = clock64();
#endif
        // One commit group with the X tile of stage st + 2 (the slot that stage st - 1 has just finished reading)
        // and the block header of the group that starts at stage st + 4 (its slot held the header of the group before
        // the previous one, last read by the unpack of stage st - 1).
        if (!PX && st + 2 < nst) { xdst = &Xs[bi == 0 ? 2 : bi - 1][0][0]; xword(0); xword(1); xword(2); xword(3); xhead(); }
        if (!PW && st + 4 < nst && (st & 3) == 0) wh_fetch((st + 4) >> 2);
        asm volatile("cp.async.commit_group;\n" ::);
        bi = bi == 2 ? 0 : bi + 1;
#ifdef Q4_KBENCH_TIMING
        // wait | unpack | compute | issue (the copies of this stage), all per stage; tp5 is the unpack again
        { unsigned long long td = clock64(); tp0 += tb - ta; tp2 += tu - tb; tp1 += tc - tu; tp4 += td - tc; tp3 += td - ta; tp5 += tu - tb; tn++; }
#endif
    }
    // nothing reads the X slots and the header ring any more, but their copies may still be in flight: let them land before
    // the epilogue reuses the memory
    if (!PX || !PW) asm volatile("cp.async.wait_group 0;\n" ::);
#ifdef Q4_KBENCH_TIMING
    { int cb = (int)(blockIdx.z * gridDim.y * gridDim.x + blockIdx.y * gridDim.x + blockIdx.x); if (cb < 1024) {
        unsigned long long* o = q4_tprof[cb][warp]; o[0] = tp0; o[1] = tp1; o[2] = tp2; o[3] = tp3; o[4] = tp4; o[5] = (unsigned long long)nst; o[6] = tp5; } }
#endif
    if (SILU) {
        // epilogue: silu(gate) * up -> Q8_1 (warps 0-1 hold gate columns, 2-3 the matching up columns)

        __syncthreads();
        float* ub = sh.ub;   // 64 x 64 floats over the arrays of the main loop, all dead now
        if (wn >= 2) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int row = wm * 32 + mt * 16 + grp + (q >> 1) * 8, c = (wn - 2) * 32 + nt * 8 + tig * 2 + (q & 1);
                        ub[row * 64 + c] = acc[mt][nt][q];
                    }
        }
        __syncthreads();
        if (wn < 2) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    int row = wm * 32 + mt * 16 + grp + hf * 8;
                    float hv[8], amax = 0.f, sum = 0.f;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            float gv = acc[mt][nt][hf * 2 + q], uv = ub[row * 64 + wn * 32 + nt * 8 + tig * 2 + q];
                            float h = gv * q4_sigmoid(gv) * uv;
                            hv[nt * 2 + q] = h; amax = fmaxf(amax, fabsf(h)); sum += h;
                        }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                    if (t0 + row < cnt) {
                        float d = q8_1_finite(q8_1_div(amax, 127.0f));
                        Q81Block* blk = AQ + (size_t)(r0 + t0 + row) * (ff >> 5) + (n0 >> 5) + wn;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                            for (int q = 0; q < 2; ++q) {
                                int qi = 0;
                                if (amax != 0.0f) { float qf = roundf(q8_1_div(hv[nt * 2 + q], d)); qi = (int)(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf)); }
                                blk->qs[nt * 8 + tig * 2 + q] = (int8_t)qi;
                            }
                        if (tig == 0) { blk->d = f32_to_f16(d); blk->s = f32_to_f16(q8_1_finite(sum)); }
                    }
                }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int ra = t0 + wm * 32 + mt * 16 + grp, rc = ra + 8;
                int cc = n0 + wn * 32 + nt * 8 + tig * 2;
                if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
                if (rc < cnt) { float* y = Y + (size_t)(r0 + rc) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
            }
    }
}
#define Q4_MMA8_ENTRY6(NAME, TY, SILU, DIRECT, PX, PW, NS) \
extern "C" __global__ void __launch_bounds__(256, 2) NAME(const uint64_t* __restrict__ slots, const int* __restrict__ seg_start, \
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, Q81Block* __restrict__ AQ, \
        int ff, int nn, int K, const int* __restrict__ tiles, const int* __restrict__ perm, int pairs) { \
    q4_moe_mma8_body<TY, SILU, DIRECT, PX, PW, NS>(slots, seg_start, seg_cnt, X, Y, AQ, ff, nn, K, tiles, perm, pairs); }
#define Q4_MMA8_ENTRY(NAME, TY, SILU, DIRECT) Q4_MMA8_ENTRY6(NAME, TY, SILU, DIRECT, false, false, false)
Q4_MMA8_ENTRY(q4_moe_mma8s23, 23, true, false)
Q4_MMA8_ENTRY(q4_moe_mma8s12, 12, true, false)
Q4_MMA8_ENTRY(q4_moe_mma8s13, 13, true, false)
Q4_MMA8_ENTRY(q4_moe_mma8sd23, 23, true, true)
Q4_MMA8_ENTRY(q4_moe_mma8sd12, 12, true, true)
Q4_MMA8_ENTRY(q4_moe_mma8sd13, 13, true, true)
Q4_MMA8_ENTRY(q4_moe_mma8p23, 23, false, false)
Q4_MMA8_ENTRY(q4_moe_mma8p12, 12, false, false)
Q4_MMA8_ENTRY(q4_moe_mma8p13, 13, false, false)


// tiled expert GEMM v4: CTA = 64 sorted token rows x 256 output rows, 8 warps (2 x 4, each 32 x 64: 16 MMAs a warp a
// k-block), two k-blocks a stage. Activations by cp.async (double-buffered); the weight tile is single-buffered: the next
// stage is decoded into registers during this stage's MMAs and stored after a barrier. Odd row strides (17 ints).
extern "C" __global__ void __launch_bounds__(256) q4_moe_mma4(int ty, const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K) {
    __shared__ int Xs[2][64][17];
    __shared__ uint32_t Xh[2][2][64];
    __shared__ int Ws[256][17];
    __shared__ float dws[2][256], mws[2][256];
    int e = blockIdx.z, cnt = seg_cnt[e];
    int t0 = blockIdx.y * 64;
    if (t0 >= cnt) return;
    const uint8_t* W = (const uint8_t*)(uintptr_t)slots[e];
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 2, wn = warp & 3;
    int n0 = blockIdx.x * 256;
    int nkb = K >> 5, nst = nkb >> 1;
    size_t rb = type_row_bytes_dev(ty, K);
    bool wv = n0 + tid < N;   // thread tid decodes weight row tid, both k-blocks of a stage
    const uint8_t* wrow = W + (size_t)(wv ? n0 + tid : 0) * rb;
    bool has_min = ty == 12 || ty == 13;
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    int w16[16]; float pdw[2], pmw[2];
    auto xload = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        if (tid < 128) {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto wload = [&](int st) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int kb = st * 2 + j;
            if (wv) {
                kq_frag(ty, wrow, kb, 0, w16[j * 8 + 0], w16[j * 8 + 4]); kq_frag(ty, wrow, kb, 1, w16[j * 8 + 1], w16[j * 8 + 5]);
                kq_frag(ty, wrow, kb, 2, w16[j * 8 + 2], w16[j * 8 + 6]); kq_frag(ty, wrow, kb, 3, w16[j * 8 + 3], w16[j * 8 + 7]);
                kq_dm(ty, wrow, kb, pdw[j], pmw[j]);
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) w16[j * 8 + q] = 0;
                pdw[j] = pmw[j] = 0.f;
            }
        }
    };
    auto wstore = [&]() {
#pragma unroll
        for (int q = 0; q < 16; ++q) Ws[tid][q] = w16[q];
        dws[0][tid] = pdw[0]; dws[1][tid] = pdw[1]; mws[0][tid] = pmw[0]; mws[1][tid] = pmw[1];
    };
    xload(0, 0);
    wload(0);
    wstore();
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { xload(st + 1, buf ^ 1); wload(st + 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = wn * 64 + nt * 8;
                int b0 = Ws[c0 + grp][j * 8 + tig], b1 = Ws[c0 + grp][j * 8 + tig + 4];
                float dB0 = dws[j][c0 + tig * 2], dB1 = dws[j][c0 + tig * 2 + 1];
                float mB0 = mws[j][c0 + tig * 2], mB1 = mws[j][c0 + tig * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        __syncthreads();
        if (st + 1 < nst) wstore();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 64 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

// ---- prefill experts, unpack-once path: every (row, k-block) of a layer's experts decoded once to int8 (exact) plus f32
// scale and min (d_eff, m_eff), then a cp.async int8 GEMM over the expert-sorted rows (the decode is not repeated for
// every 64-token tile of an expert).
extern "C" __global__ void q4_exp_unpack(int ty, const uint64_t* __restrict__ slots, int N, int K,
        int8_t* __restrict__ Wq, float* __restrict__ Wdm) {
    int e = blockIdx.y, nkb = K >> 5;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= N * nkb) return;
    int row = b / nkb, kb = b % nkb;
    const uint8_t* wrow = (const uint8_t*)(uintptr_t)slots[e] + (size_t)row * type_row_bytes_dev(ty, K);
    int v[8];
    kq_frag(ty, wrow, kb, 0, v[0], v[4]); kq_frag(ty, wrow, kb, 1, v[1], v[5]);
    kq_frag(ty, wrow, kb, 2, v[2], v[6]); kq_frag(ty, wrow, kb, 3, v[3], v[7]);
    float d, m;
    kq_dm(ty, wrow, kb, d, m);
    int4* q = (int4*)(Wq + ((size_t)e * N + row) * K + kb * 32);
    q[0] = make_int4(v[0], v[1], v[2], v[3]); q[1] = make_int4(v[4], v[5], v[6], v[7]);
    float2* dm = (float2*)(Wdm + (((size_t)e * N + row) * nkb + kb) * 2);
    *dm = make_float2(d, m);
}
__device__ __forceinline__ void q4_cpa16(void* s, const void* g, bool v);
extern "C" __global__ void __launch_bounds__(256) q4_moe_gemm8(const int8_t* __restrict__ Wq, const float* __restrict__ Wdm, int has_min,
        const int* __restrict__ seg_start, const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, int N, int K) {
    __shared__ __align__(16) int Xs[2][128][20];
    __shared__ __align__(16) int Ws[2][128][20];
    __shared__ uint32_t Xh[2][2][128];
    __shared__ __align__(16) float Wsc[2][128][4];   // (d0, m0, d1, m1) per row
    int e = blockIdx.z, cnt = seg_cnt[e];
    int t0 = blockIdx.y * 128;
    if (t0 >= cnt) return;
    int r0 = seg_start[e];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, tig = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int n0 = blockIdx.x * 128;
    int nkb = K >> 5, nst = nkb >> 1;
    const int8_t* We = Wq + (size_t)e * N * K;
    const float* De = Wdm + (size_t)e * N * nkb * 2;
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f; }
    auto load = [&](int st, int buf) {
        int kb = st * 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;
            int row = idx >> 4, j = (idx >> 3) & 1, q = idx & 7;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xs[buf][row][j * 8 + q], (const int*)xb->qs + q, v);
        }
        {
            int row = tid >> 1, j = tid & 1;
            bool v = t0 + row < cnt;
            const Q81Block* xb = X + (size_t)(r0 + (v ? t0 + row : 0)) * nkb + kb + j;
            q4_cpa4(&Xh[buf][j][row], xb, v);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int row = idx >> 2, q = idx & 3;
            bool v = n0 + row < N;
            q4_cpa16(&Ws[buf][row][q * 4], We + (size_t)(v ? n0 + row : 0) * K + kb * 32 + q * 16, v);
        }
        if (tid < 128) {
            bool v = n0 + tid < N;
            q4_cpa16(&Wsc[buf][tid][0], De + ((size_t)(v ? n0 + tid : 0) * nkb + kb) * 2, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(0, 0);
    for (int st = 0; st < nst; ++st) {
        int buf = st & 1;
        if (st + 1 < nst) { load(st + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int af[2][4]; float dA[2][2], sA[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int rr = wm * 32 + mt * 16 + grp;
                af[mt][0] = Xs[buf][rr][j * 8 + tig]; af[mt][1] = Xs[buf][rr + 8][j * 8 + tig];
                af[mt][2] = Xs[buf][rr][j * 8 + tig + 4]; af[mt][3] = Xs[buf][rr + 8][j * 8 + tig + 4];
                uint32_t ha = Xh[buf][j][rr], hb = Xh[buf][j][rr + 8];
                dA[mt][0] = f16_to_f32((uint16_t)(ha & 0xFFFFu)); dA[mt][1] = f16_to_f32((uint16_t)(hb & 0xFFFFu));
                sA[mt][0] = f16_to_f32((uint16_t)(ha >> 16)); sA[mt][1] = f16_to_f32((uint16_t)(hb >> 16));
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = wn * 64 + nt * 8;
                int b0 = Ws[buf][c0 + grp][j * 8 + tig], b1 = Ws[buf][c0 + grp][j * 8 + tig + 4];
                float dB0 = Wsc[buf][c0 + tig * 2][2 * j], dB1 = Wsc[buf][c0 + tig * 2 + 1][2 * j];
                float mB0 = Wsc[buf][c0 + tig * 2][2 * j + 1], mB1 = Wsc[buf][c0 + tig * 2 + 1][2 * j + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c_0, c_1, c_2, c_3;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                        : "=r"(c_0), "=r"(c_1), "=r"(c_2), "=r"(c_3) : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1), "r"(Q4_I2F_BIAS));
                    acc[mt][nt][0] += q4_b2f(c_0) * (dA[mt][0] * dB0); acc[mt][nt][1] += q4_b2f(c_1) * (dA[mt][0] * dB1);
                    acc[mt][nt][2] += q4_b2f(c_2) * (dA[mt][1] * dB0); acc[mt][nt][3] += q4_b2f(c_3) * (dA[mt][1] * dB1);
                    if (has_min) {
                        acc[mt][nt][0] -= sA[mt][0] * mB0; acc[mt][nt][1] -= sA[mt][0] * mB1;
                        acc[mt][nt][2] -= sA[mt][1] * mB0; acc[mt][nt][3] -= sA[mt][1] * mB1;
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int ra = t0 + wm * 32 + mt * 16 + grp, rb2 = ra + 8;
            int cc = n0 + wn * 64 + nt * 8 + tig * 2;
            if (ra < cnt) { float* y = Y + (size_t)(r0 + ra) * N + cc; if (cc < N) y[0] = acc[mt][nt][0]; if (cc + 1 < N) y[1] = acc[mt][nt][1]; }
            if (rb2 < cnt) { float* y = Y + (size_t)(r0 + rb2) * N + cc; if (cc < N) y[0] = acc[mt][nt][2]; if (cc + 1 < N) y[1] = acc[mt][nt][3]; }
        }
}

// hybrid decode: routing ids and MoE input straight into host-mapped memory (no copy engine, no queueing
// behind expert DMAs), CPU-computed expert rows back from host-mapped memory, and slot-table entries by value
extern "C" __global__ void q4_export(const int* __restrict__ ids, int np, const float* __restrict__ x, int nx,
                                     int* __restrict__ hid, float* __restrict__ hx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < np) hid[i] = ids[i];
    for (int j = i; j < nx; j += gridDim.x * blockDim.x) hx[j] = x[j];
}
extern "C" __global__ void q4_import_rows(const float* __restrict__ hout, float* __restrict__ ed, unsigned long long mask, int ne) {
    int pr = blockIdx.y;
    if (!((mask >> pr) & 1u)) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ne; i += gridDim.x * blockDim.x)
        ed[(size_t)pr * ne + i] = hout[(size_t)pr * ne + i];
}
// q4_import_rows under the bell: the wait of q4_moe_post_norm_hb, then the mask from the device word
extern "C" __global__ void q4_import_rows_bell(const volatile float* hout, float* __restrict__ ed, const unsigned long long* dmask, int ne,
                                               Q4Bell* bell, const uint32_t* seq) {
    uint32_t s = seq ? seq[1] : 0u;
    if (threadIdx.x == 0 && s != 0u && bell) {
        unsigned long long t0 = q4_globaltimer();
        while (bell->ack != s && !bell->abort_flag && !bell->late) {
            __nanosleep(500);
            __threadfence_system();
            if (q4_globaltimer() - t0 > Q4_BELL_WAIT_NS) { bell->late = 1; __threadfence_system(); break; }
        }
    }
    __syncthreads();
    if (s != 0u) __threadfence_system();
    unsigned long long mask = dmask ? *dmask : 0ull;
    int pr = blockIdx.y;
    if (!((mask >> pr) & 1u)) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ne; i += gridDim.x * blockDim.x)
        ed[(size_t)pr * ne + i] = hout[(size_t)pr * ne + i];
}
// The bell (QWEN4_BELL=1), right after the router: which pairs the slot table does not have, decided on the card from the table
// as this layer's expert kernels read it (stream order). One block of 256. Threads s < pairs read ids[s] and the layer's
// slots[ids[s]]; thread 0 makes the mask (a bit a pair: the order of ids and of hout's rows), the job list in pair order, lowest
// first (e, w, row), and the list of rows with a miss; all threads copy those rows of x to hx. System fence, barrier, then what
// the host reads under the ring: d_mask, layer, n, rows, fence, ring, fence, seq[1] (the Inkling route_rows_ring_kernel,
// src/main.rs:8955). seq: [0] the ring counter, [1] the ring that awaits an answer. No job: no ring; seq[1] = 0 and d_mask = 0.
extern "C" __global__ void __launch_bounds__(256) q4_tab_bell(const int32_t* __restrict__ ids, const float* __restrict__ wts, int pairs,
        int rows, int k, int layer, const uint64_t* __restrict__ slots, const float* __restrict__ x, float* hx, int ne,
        Q4Bell* bell, uint32_t* seq, unsigned long long* dmask) {
    __shared__ int miss[64];
    __shared__ int rowmiss[8];
    __shared__ unsigned long long shmask;
    int tid = threadIdx.x;
    for (int s = tid; s < pairs; s += blockDim.x) miss[s] = slots[ids[s]] == 0;
    __syncthreads();
    if (tid == 0) {
        unsigned long long mask = 0ull;
        int j = 0;
        for (int r = 0; r < rows; ++r) rowmiss[r] = 0;
        for (int s = 0; s < pairs; ++s) {
            if (miss[s]) {
                mask |= 1ull << s;
                bell->e[j] = ids[s];
                bell->w[j] = wts[s];
                bell->row[j] = s;
                ++j;
                rowmiss[s / k] = 1;
            }
        }
        shmask = mask;
    }
    __syncthreads();
    unsigned long long mask = shmask;
    if (mask == 0ull) {
        if (tid == 0) { *dmask = 0ull; seq[1] = 0u; }
        return;
    }
    int total = rows * ne;
    for (int i = tid; i < total; i += blockDim.x) if (rowmiss[i / ne]) hx[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        *dmask = mask;
        bell->layer = layer;
        bell->n = __popc((unsigned)mask) + __popc((unsigned)(mask >> 32));
        bell->rows = rows;
        __threadfence_system();
        uint32_t s = ++seq[0];
        if (s == 0u) s = ++seq[0];   // 0 is "no ring" to the combine: the counter skips it when it wraps (2^32 rings)
        bell->ring = s;
        __threadfence_system();
        seq[1] = s;
    }
}
extern "C" __global__ void q4_tab_set(unsigned long long* tab, int idx, unsigned long long v) { tab[idx] = v; }
extern "C" __global__ void q4_copy_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// softmax over 256 experts, top-8 (ties to the lower id), renormalised; plus the shared-expert gate
extern "C" __global__ void q4_moe_route(const float* __restrict__ logits, int nx, int k,
                                        int* __restrict__ ids, float* __restrict__ wts,
                                        const float* __restrict__ gsh, const float* __restrict__ mixed, int ne,
                                        float* __restrict__ sg) {
    __shared__ float p[512], part[32];
    int c = blockIdx.x, tid = threadIdx.x;
    float m = -INFINITY;
    for (int e = tid; e < nx; e += blockDim.x) m = fmaxf(m, logits[c * nx + e]);
    m = block_max(m, part);
    float s = 0.0f;
    for (int e = tid; e < nx; e += blockDim.x) { float v = expf(logits[c * nx + e] - m); p[e] = v; s += v; }
    s = block_sum(s, part);
    float d = 0.0f;
    for (int i = tid; i < ne; i += blockDim.x) d += gsh[i] * mixed[(size_t)c * ne + i];
    d = block_sum(d, part);
    if (tid == 0) {
        sg[c] = q4_sigmoid(d);
        float tot = 0.0f;
        for (int j = 0; j < k; ++j) {
            int best = 0; float bv = -1.0f;
            for (int e = 0; e < nx; ++e) if (p[e] > bv) { bv = p[e]; best = e; }
            ids[c * k + j] = best;
            wts[c * k + j] = bv / s;
            tot += bv / s;
            p[best] = -2.0f;
        }
        for (int j = 0; j < k; ++j) wts[c * k + j] /= tot;
    }
}

extern "C" __global__ void q4_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float x = g[i]; a[i] = x * q4_sigmoid(x) * u[i]; }
}

extern "C" __global__ void q4_moe_combine(const float* __restrict__ ed, const float* __restrict__ wts, int k,
                                          const float* __restrict__ dsh, const float* __restrict__ sg,
                                          float* __restrict__ out, int ne) {
    int c = blockIdx.x;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) {
        float a = sg[c] * dsh[(size_t)c * ne + i];
        for (int j = 0; j < k; ++j) a += wts[c * k + j] * ed[((size_t)c * k + j) * ne + i];
        out[(size_t)c * ne + i] = a;
    }
}

// PLE: per (token, stream) gate from the grouped-normalised key and residual query
extern "C" __global__ void q4_ple_gate(const float* __restrict__ key, const float* __restrict__ res,
                                       const float* __restrict__ value, const float* __restrict__ nk,
                                       const float* __restrict__ nq, float* __restrict__ pg, float* __restrict__ pmv,
                                       int ne, int hc, float eps) {
    __shared__ float part[32];
    int r = blockIdx.x, c = r / hc, h = r % hc;
    const float* kk = key + (size_t)r * ne;
    const float* qq = res + (size_t)r * ne;
    float sk = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) { sk += kk[i] * kk[i]; sq += qq[i] * qq[i]; }
    float ik = rsqrtf(block_sum(sk, part) / (float)ne + eps);
    float iq = rsqrtf(block_sum(sq, part) / (float)ne + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < ne; i += blockDim.x) dot += kk[i] * ik * nk[h * ne + i] * qq[i] * iq * nq[h * ne + i];
    float s = block_sum(dot, part) / sqrtf((float)ne);
    if (h == 0) {
        float mv = 0.0f;
        for (int i = threadIdx.x; i < ne; i += blockDim.x) { float v = value[(size_t)c * ne + i]; mv += v * v; }
        mv = block_sum(mv, part) / (float)ne;
        if (threadIdx.x == 0) pmv[c] = mv;
    }
    if (threadIdx.x == 0) {
        float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
        pg[r] = q4_sigmoid(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    }
}

// PLE: gated value, grouped norm, dilated depthwise causal conv (kernel K, dilation dil) + silu, into the residual
// snap: nsnap slots of the history, slot c written after row c (a verify window keeps one state a row); nsnap < 0
// (QWEN4_COMMIT): slot 0 alone, the history before the first row, written as the kernel starts
extern "C" __global__ void q4_ple_apply(float* __restrict__ res, const float* __restrict__ value,
                                        const float* __restrict__ pg, const float* __restrict__ pmv,
                                        const float* __restrict__ ncv, const float* __restrict__ w,
                                        float* __restrict__ hist, int ne, int hc, int K, int dil, int T, float eps, float* __restrict__ snap, int nsnap) {
    int chn = blockIdx.x * blockDim.x + threadIdx.x, hcd = ne * hc;
    if (chn >= hcd) return;
    int h = chn / ne, i = chn % ne, H = (K - 1) * dil;
    if (snap != nullptr && nsnap < 0) for (int f = 0; f < H; ++f) snap[(size_t)f * hcd + chn] = hist[(size_t)f * hcd + chn];
    for (int c = 0; c < T; ++c) {
        float g = pg[c * hc + h];
        float gated = value[(size_t)c * ne + i] * g;
        float nrm = gated * rsqrtf(g * g * pmv[c] + eps) * ncv[chn];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            int back = (K - 1 - k) * dil;
            float x = back == 0 ? nrm : hist[(size_t)(H - back) * hcd + chn];
            acc += w[chn * K + k] * x;
        }
        res[(size_t)c * hcd + chn] += gated + acc * q4_sigmoid(acc);
        for (int f = 0; f + 1 < H; ++f) hist[(size_t)f * hcd + chn] = hist[(size_t)(f + 1) * hcd + chn];
        hist[(size_t)(H - 1) * hcd + chn] = nrm;
        if (snap != nullptr && c < nsnap) for (int f = 0; f < H; ++f) snap[((size_t)c * H + f) * hcd + chn] = hist[(size_t)f * hcd + chn];
    }
}
"#;

/// `qwen4_resident` as one source. `enable_resident` and `--warm-ptx` both take it from here: the cache file is
/// named by a hash of this text, so one spelling of the join serves both.
pub fn resident_ptx_source() -> String {
    format!("{}\n{}\n{}", crate::cuda_src::CUDA_KERNEL_COMMON, crate::cuda_src::CUDA_KERNEL_MMVQ, Q4_CU)
}

struct Fns {
    moe_mma8s23: usize, moe_mma8s12: usize, moe_mma8s13: usize, moe_mma8sd23: usize, moe_mma8sd12: usize, moe_mma8sd13: usize, moe_mma8p23: usize, moe_mma8p12: usize, moe_mma8p13: usize,
    hc_norm: usize, hc_act: usize, hc_mixout: usize, hc_mixout_q8: usize, hc_post: usize,
    gdn_conv: usize, gdn_l2: usize, gdn_rec: usize,
    attn_prep: usize, attn: usize, attn2p: usize, idx_prep: usize, idx_pool: usize, idx_score: usize, idx_select: usize,
    moe_route: usize, silu_mul: usize, moe_combine: usize,
    ple_gate: usize, ple_apply: usize,
    post_norm: usize, moe_post_norm: usize, hc_up_mix: usize, route2: usize, silu_q8: usize, gdn_conv_l2: usize,
    hc_up_mix2: usize, moe_combine2: usize, gdn_rec2: usize, gdn_conv_rec: usize, moe_ids4: usize, attn_g: usize, attn_merge: usize, mtp_in: usize, moe_grpc: usize, gather_q8: usize, combine_perm: usize, gemm_q8: usize, gemm_f16: usize, gemm_f16_sk: usize, sum_parts: usize, moe_mma: usize, export: usize, import_rows: usize, tab_set: usize, copy_f32: usize, mv_q8r: usize, hc_up_mix2q: usize, moe_post_norm_h: usize, gdn_conv_par: usize, gdn_conv_state: usize, gemm_fp: usize, gemm_q8r_i8: usize, mv_q8r_q8: usize, attn_tc: usize, gemm_q8r: usize, gemm_q8r_sk: usize, moe_mma2: usize, gemm_q8r_h: usize, gemm_q8r_i8v2: usize, gemm_q8r_i8v2_ldm: usize, attn_tc2: usize, moe_mma3: usize, moe_mma3_ldm: usize, moe_x2: usize, moe_x3: usize, moe_x4: usize, moe_mma6: usize, moe_mma6s: usize, moe_mma7: usize, moe_x5: usize, gemm_q8r_hmix: usize, gdn_ck1: usize, gdn_ck1_tc: usize, gdn_ck2: usize, gdn_ck2_tc: usize, gemm_fp2: usize, gdn_rec6: usize, gemm_fptc: usize, gemm_fp3: usize, combine_res: usize, embed_iq4nl: usize, isel_local: usize, isel_merge: usize, moe_mma4: usize, moe_mma5: usize, moe_mma3s: usize, moe_mma3s_ldm: usize, moe_mma3s_iq4xs: usize, moe_mma3s_direct: usize, exp_unpack: usize, moe_gemm8: usize, gdn_rec3: usize, gdn_rec4: usize, gdn_rec5: usize, gdn_onorm: usize, topk1: usize, topk2: usize, router_fused: usize, moe_gu5: usize, moe_down5: usize, moe_gu5_verify: usize, moe_down5_verify: usize, fill_i32: usize, sort_hist: usize, sort_scan: usize, sort_scatter: usize, hot_count: usize, expand_hc: usize, copy_u4: usize, idx_score_tc: usize, kvc_need: usize, kvc_alloc: usize, kvc_need_alloc: usize, kvc_fill: usize, moe_post_norm_hb: usize, tab_bell: usize, import_rows_bell: usize,
}

impl Fns {
    fn mma8_silu(&self, ty: i32, direct: bool) -> Option<usize> {
        match (ty, direct) {
            (23, false) => Some(self.moe_mma8s23), (12, false) => Some(self.moe_mma8s12), (13, false) => Some(self.moe_mma8s13),
            (23, true) => Some(self.moe_mma8sd23), (12, true) => Some(self.moe_mma8sd12), (13, true) => Some(self.moe_mma8sd13),
            _ => None,
        }
    }
    fn mma8_plain(&self, ty: i32) -> Option<usize> {
        match ty { 23 => Some(self.moe_mma8p23), 12 => Some(self.moe_mma8p12), 13 => Some(self.moe_mma8p13), _ => None }
    }
}

struct GdnConvState {
    primary: GpuAlloc,
    spare: Option<GpuAlloc>,
    use_spare: std::sync::atomic::AtomicBool,
}

impl GdnConvState {
    fn current(&self) -> &GpuAlloc {
        if self.use_spare.load(std::sync::atomic::Ordering::Relaxed) {
            self.spare.as_ref().unwrap()
        } else {
            &self.primary
        }
    }
}

/// cells the page-locked K/V stores hold before they first grow: QWEN4_KV_FIRST_CELLS, else 65536; QWEN4_KV_GROW=0
/// page-locks the whole context at once, as before
fn kv_first_cells() -> usize {
    if envv("QWEN4_KV_GROW").as_deref() == Some("0") {
        return usize::MAX;
    }
    match envv("QWEN4_KV_FIRST_CELLS").and_then(|v| v.parse::<usize>().ok()) {
        Some(n) => n.max(256),
        None => 65536,
    }
}

/// The K (or V) of one attention layer. In VRAM: one allocation. For a long context: page-locked host memory that
/// the kernels read over PCIe, sized for a context that starts small and is replaced by a store twice the size when
/// the context outgrows it (Model::kv_grow). Server mode used to page-lock the whole --ctx up front, 5.98 GB for
/// 500K cells, which a 3.6K conversation never uses and the expert weights need (measured on the 32 GB PC: with
/// those weights dropped from the file cache, decode read 1 to 2.7 GB/s from the SSD and ran at 20 tok/s instead of
/// 43). The kernels get one base pointer per store; it is read on the launch thread between kernels and replaced
/// only there, after a sync.
enum KvStore {
    Vram(GpuAlloc),
    Host { ptr: std::sync::atomic::AtomicU64, bytes: std::sync::atomic::AtomicUsize, pinned: Mutex<usize> },
}
impl KvStore {
    fn ptr(&self) -> u64 {
        match self {
            KvStore::Vram(g) => g.ptr,
            KvStore::Host { ptr, .. } => ptr.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
    fn bytes(&self) -> usize {
        match self {
            KvStore::Vram(g) => g.bytes,
            KvStore::Host { bytes, .. } => bytes.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
    fn is_host(&self) -> bool {
        matches!(self, KvStore::Host { .. })
    }
}

enum GMix {
    Gdn { conv: GpuAlloc, dt: GpuAlloc, a: GpuAlloc, norm: GpuAlloc, st: GdnConvState, s: GpuAlloc },
    Attn { qn: GpuAlloc, kn: GpuAlloc, kc: KvStore, vc: KvStore, iqn: GpuAlloc, ikn: GpuAlloc, rk: GpuAlloc, pk: KvStore, kvc: Option<Kvc> },
}

/// VRAM block cache over host-resident K/V (see q4_kvc_*): `c` slots of one pool block (4 cells) each
struct Kvc {
    kcache: GpuAlloc, vcache: GpuAlloc,
    btab: GpuAlloc,  // [blocks] slot or -1
    bneed: GpuAlloc, // [blocks] epoch of the last call that needed the block
    sown: GpuAlloc,  // [c] block or -1
    mlist: GpuAlloc, mslot: GpuAlloc, // [c] this call's misses and their slots
    ctr: GpuAlloc,   // [8] misses, hand, misses left in host memory, total misses, -, blocks to fill
    c: usize,
    epoch: std::sync::atomic::AtomicI32,
}

struct GLayer {
    snap_st: GpuAlloc, // GDN conv state, one slot a row of a verify window (MTP rollback; issue #120); with QWEN4_COMMIT the state before the window
    snap_s: GpuAlloc,  // GDN recurrent state, same
    hc_attn_norm: GpuAlloc,
    hc_ffn_norm: GpuAlloc,
    gsh: GpuAlloc,
    mix: GMix,
}

/// Device buffers for up to 8 tokens and the per-layer recurrent/KV state of one sequence.
pub struct Resident {
    kv_host: bool,
    /// K/V data bytes in VRAM at setup: the full K/V stores, or (host mode) the block-cache data
    /// buffers. The block-cache tables are not in this count; they land in the workspace remainder.
    kv_vram_bytes: usize,
    /// Cells those VRAM bytes hold: max_ctx in VRAM mode, c * kpool (one block a slot) in host mode.
    kv_vram_cells: usize,
    /// Sparse-indexer buffers in VRAM (the rk ring and the pooled pk, every attention layer).
    indexer_vram_bytes: usize,
    /// Whole-device VRAM in use at the end of enable_resident (cuMemGetInfo total - free, the
    /// "VRAM after setup" line). Workspace bytes = this minus the itemized fields above and the
    /// dense weights and expert cache counted in enable_gpu.
    setup_vram_used: usize,
    kv_over: [std::sync::atomic::AtomicU64; 2], // prefill: this layer's K/V staged in VRAM (0 = none)
    kv_cells: std::sync::atomic::AtomicUsize,      // cells the page-locked K/V stores hold now (0: K/V in VRAM)
    f: Fns,
    layers: Vec<GLayer>,
    head_norm: GpuAlloc,
    max_ctx: usize,
    max_sel: usize,
    hm: GpuAlloc, me: GpuAlloc, mx: GpuAlloc, mxq: GpuAlloc,
    perm_d: GpuAlloc, perm_h: usize, xg: GpuAlloc, // expert-sorted pairs: [perm | inv | geid | gstart | gcnt] ints // MTP: trunk residuals, embeddings, eh input
    m_norms: Option<(GpuAlloc, GpuAlloc, GpuAlloc)>,           // MTP enorm, hnorm, head norm
    /// chained MTP drafts: the block's own head-normed output row, the seed of the next draft (issue #120)
    mtp_seed: GpuAlloc,
    tb: usize,
    grp: GpuAlloc,
    h_grp: usize,
    hpre: usize,                 // pinned staging for next-layer expert prefetch (PRE_BYTES)
    plog: GpuAlloc, pids: GpuAlloc, pwts: GpuAlloc, psg: GpuAlloc, // predicted next-layer routing
    pred: Mutex<Option<(usize, Vec<usize>)>>,
    ev_t0: usize, ev_t1: usize, // (layer, predicted expert ids) waiting for their prefetch
    pub pred_hit: std::sync::atomic::AtomicU64, pub pred_tot: std::sync::atomic::AtomicU64,
    ev_pre: usize,               // CUDA event recorded after a prefetch's DMA on st_swap
    pre_pending: Mutex<Option<usize>>, // layer whose prefetch the main stream has not waited for yet
    iqf: GpuAlloc, ikr: GpuAlloc, iqv: GpuAlloc, isc: GpuAlloc, selc: GpuAlloc, selcnt: GpuAlloc, apart: GpuAlloc,
    /// what the recurrent kernels keep of the state on this call (`snap_mode`): 0 when the pass keeps nothing
    snap_n: std::sync::atomic::AtomicI32,
    /// QWEN4_COMMIT: the projection rows [qkvz | beta alpha] the pass of a verify window read, of every recurrent layer
    /// ([layer][row][keep_nq], up to WINDOW_ROWS_MAX rows): all the replay of the kept rows needs
    keep: GpuAlloc, keep_nq: usize,
    /// a verify window's projection rows go to `keep` (the commit, with the check or without)
    keep_on: bool,
    /// QWEN4_COMMIT_CHECK: the rows' snapshots sit this many slots above slot 0, which holds the state before the window
    /// (copied there by the host ahead of the pass); 0 otherwise
    snap_off: usize,
    res: GpuAlloc, xn: GpuAlloc, lo: GpuAlloc, act: GpuAlloc, inj: GpuAlloc, rstd: GpuAlloc, isel: GpuAlloc, pfsel: GpuAlloc, gate: GpuAlloc,
    mixed: GpuAlloc, mq8: GpuAlloc, out: GpuAlloc,
    qkvz: GpuAlloc, ba: GpuAlloc, co: GpuAlloc, o: GpuAlloc, oq8: GpuAlloc,
    qf: GpuAlloc, kk: GpuAlloc, vv: GpuAlloc, qbuf: GpuAlloc, sc: GpuAlloc,
    logits: GpuAlloc, ids: GpuAlloc, wts: GpuAlloc, sg: GpuAlloc,
    ge: GpuAlloc, ue: GpuAlloc, eact: GpuAlloc, eq8: GpuAlloc, ed: GpuAlloc,
    gs: GpuAlloc, us: GpuAlloc, ash: GpuAlloc, ashq8: GpuAlloc, dsh: GpuAlloc,
    ple: Option<(GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc, GpuAlloc)>,
    // emb, key, value, pg, pmv, norm_key, norm_query, norm_conv, conv_w, hist, emb_host_unused
    out_logits: GpuAlloc,
    h_ids: SPtr, // pinned: ids (as i32 bits) then wts
    h_slots: usize, // pinned u64 [3][n_expert]: gate, up, down device pointers of the resident experts
    d_slots: GpuAlloc,
    h_logits: SPtr,
    h_res: SPtr,
    d_res: u64,   // device address of the mapped h_res
    h_ple: SPtr,  // pinned + mapped: PLE rows of this step
    d_ple: u64,
}

fn q8b(n: usize) -> usize {
    n / 32 * 36
}

impl<'a> Model<'a> {
    /// Total PLE row-cache bytes over the main reader and the extra prefill readers (each reader's
    /// allocation, as opened; 0 with no PLE or with QWEN4_PLE_CACHE_ROWS=0).
    pub fn ple_cache_bytes(&self) -> u64 {
        let Some(p) = self.ple.as_ref() else { return 0 };
        let mut total = p.reader.lock().unwrap().cache_capacity_bytes();
        for r in &p.extra {
            total += r.lock().unwrap().cache_capacity_bytes();
        }
        total as u64
    }

    /// Device bytes of one snapshot row (issue #120): the conv and recurrence state of every recurrent layer, and the
    /// PLE history once. A verify window that drafts D tokens keeps D rows.
    fn snap_row_bytes(&self) -> (usize, usize) {
        let hp = &self.hp;
        let ch = hp.ssm_state * (2 * hp.ssm_groups + hp.ssm_vheads);
        let n = self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).filter(|l| matches!(l.mixer, Mixer::Gdn { .. })).count();
        (n * (3 * ch * 4 + hp.ssm_vheads * hp.ssm_state * hp.ssm_state * 4),
         hp.ple_conv.saturating_sub(1) * hp.ple_ngram * HC * hp.n_embd * 4)
    }

    /// The projection width [qkvz | beta alpha] of the trunk's recurrent layers (the widest: this model's share one).
    fn gdn_nq(&self) -> usize {
        self.layers.iter().filter_map(|l| match &l.mixer { Mixer::Gdn { qkvz, ba, .. } => Some(qkvz.n_out + ba.n_out), _ => None }).max().unwrap_or(0)
    }

    /// The new VRAM of the rows a verify window keeps for the replay of a commit (`keep_bytes`), with the projection
    /// width and the number of recurrent layers they belong to.
    fn keep_bytes(&self) -> (usize, usize, usize) {
        let n_gdn = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Gdn { .. })).count();
        let nq = self.gdn_nq();
        (keep_bytes(n_gdn, nq), nq, n_gdn)
    }

    /// The projection rows of trunk layer `il` in `Resident::keep`, row 0 first: one set of `WINDOW_ROWS_MAX` rows a
    /// recurrent layer before it, each `keep_nq` floats wide. The pass writes them and the replay reads them, both here.
    fn keep_ptr(&self, r: &Resident, il: usize) -> u64 {
        let gdn = self.hp.recr[..il.min(self.hp.recr.len())].iter().filter(|&&r| r).count();
        r.keep.ptr + (gdn * WINDOW_ROWS_MAX * r.keep_nq * 4) as u64
    }

    pub fn enable_resident(&mut self, max_ctx: usize, tb: usize, kv_host: bool) -> Result<(), String> {
        let plan = self.vram_plan.clone();
        let tb = plan.as_ref().map(|p| p.tb).unwrap_or(tb);
        let pk_in_host = plan.as_ref().map(|p| p.pk_in_host).unwrap_or(kv_host && envv("QWEN4_PK_HOST").as_deref() == Some("1"));
        let auto_commit = plan.as_ref().map(|p| p.auto_commit).unwrap_or(false);
        let plan_kvc = plan.as_ref().map(|p| p.kvc_blocks);
        let isc_budget = plan.as_ref().map(|p| p.isc_bytes).unwrap_or(64usize << 20);
        let g = self.gpu.as_ref().ok_or("--fast needs the GPU")?;
        let cu = &g.cu;
        let src = resident_ptx_source();
        let arch = crate::cu::arch_name(cu.sm_major, cu.sm_minor);
        let ptx = cu.api.compile_or_load_ptx(&src, &arch, "qwen4_resident")?.bytes;
        let mut module: crate::cu::CuModule = std::ptr::null_mut();
        unsafe { cu.api.ck((cu.api.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void), "qwen4 module")? };
        {
            // per-module constant tables used by the dot kernels (as CudaKernels::compile sets them)
            let set = |sym: &str, bytes: &[u8]| -> Result<(), String> {
                let cn = std::ffi::CString::new(sym).unwrap();
                let (mut dp, mut sz) = (0u64, 0usize);
                unsafe { cu.api.ck((cu.api.cu_module_get_global)(&mut dp, &mut sz, module, cn.as_ptr()), sym)? };
                if sz < bytes.len() { return Err(format!("{} too small", sym)); }
                cu.htod(dp, bytes)
            };
            set("c_kvalues_iq4nl", unsafe { std::slice::from_raw_parts(quant::KVALUES_IQ4NL.as_ptr() as *const u8, 16) })?;
            set("d_iq3s_grid", unsafe { std::slice::from_raw_parts(quant::IQ3S_GRID.as_ptr() as *const u8, quant::IQ3S_GRID.len() * 4) })?;
        }
        let get = |n: &str| -> Result<usize, String> {
            let cn = std::ffi::CString::new(n).unwrap();
            let mut f: crate::cu::CuFunction = std::ptr::null_mut();
            unsafe { cu.api.ck((cu.api.cu_module_get_function)(&mut f, module, cn.as_ptr()), n)? };
            Ok(f as usize)
        };
        let f = Fns {
            hc_norm: get("q4_hc_norm")?, hc_act: get("q4_hc_act")?, hc_mixout: get("q4_hc_mixout")?, hc_mixout_q8: get("q4_hc_mixout_q8")?, hc_post: get("q4_hc_post")?,
            gdn_conv: get("q4_gdn_conv")?, gdn_l2: get("q4_gdn_l2")?, gdn_rec: get("q4_gdn_rec")?,
            attn_prep: get("q4_attn_prep")?, attn: get("q4_attn")?, attn2p: get("q4_attn2p")?,
            idx_prep: get("q4_idx_prep")?, idx_pool: get("q4_idx_pool")?, idx_score: get("q4_idx_score")?, idx_select: get("q4_idx_select")?,
            moe_route: get("q4_moe_route")?, silu_mul: get("q4_silu_mul")?, moe_combine: get("q4_moe_combine")?,
            ple_gate: get("q4_ple_gate")?, ple_apply: get("q4_ple_apply")?,
            post_norm: get("q4_post_norm")?, moe_post_norm: get("q4_moe_post_norm")?, hc_up_mix: get("q4_hc_up_mix")?,
            route2: get("q4_route2")?, silu_q8: get("q4_silu_q8")?, gdn_conv_l2: get("q4_gdn_conv_l2")?,
            hc_up_mix2: get("q4_hc_up_mix2")?, moe_mma8s23: get("q4_moe_mma8s23")?, moe_mma8s12: get("q4_moe_mma8s12")?, moe_mma8s13: get("q4_moe_mma8s13")?, moe_mma8sd23: get("q4_moe_mma8sd23")?, moe_mma8sd12: get("q4_moe_mma8sd12")?, moe_mma8sd13: get("q4_moe_mma8sd13")?, moe_mma8p23: get("q4_moe_mma8p23")?, moe_mma8p12: get("q4_moe_mma8p12")?, moe_mma8p13: get("q4_moe_mma8p13")?, moe_combine2: get("q4_moe_combine2")?, gdn_rec2: get("q4_gdn_rec2")?, gdn_conv_rec: get("q4_gdn_conv_rec")?, moe_ids4: get("q4_moe_ids4")?, attn_g: get("q4_attn_g")?, attn_merge: get("q4_attn_merge")?, mtp_in: get("q4_mtp_in")?, moe_grpc: get("q4_moe_grpc")?, gather_q8: get("q4_gather_q8")?, combine_perm: get("q4_moe_combine_perm")?, gemm_q8: get("q4_gemm_q8")?, gemm_f16: get("q4_gemm_f16")?, gemm_f16_sk: get("q4_gemm_f16_sk")?, sum_parts: get("q4_sum_parts")?, moe_mma: get("q4_moe_mma")?, export: get("q4_export")?, import_rows: get("q4_import_rows")?, tab_set: get("q4_tab_set")?, copy_f32: get("q4_copy_f32")?, mv_q8r: get("q4_mv_q8r")?, hc_up_mix2q: get("q4_hc_up_mix2q")?, moe_post_norm_h: get("q4_moe_post_norm_h")?, gdn_conv_par: get("q4_gdn_conv_l2_par")?, gdn_conv_state: get("q4_gdn_conv_state")?, gemm_fp: get("q4_gemm_fp")?, gemm_q8r_i8: get("q4_gemm_q8r_i8")?, mv_q8r_q8: get("q4_mv_q8r_q8")?, attn_tc: get("q4_attn_tc")?, gemm_q8r: get("q4_gemm_q8r")?, gemm_q8r_sk: get("q4_gemm_q8r_sk")?, moe_mma2: get("q4_moe_mma2")?, gemm_q8r_h: get("q4_gemm_q8r_h")?, gemm_q8r_i8v2: get("q4_gemm_q8r_i8v2")?, gemm_q8r_i8v2_ldm: get("q4_gemm_q8r_i8v2_ldm")?, attn_tc2: get("q4_attn_tc2")?, moe_mma3: get("q4_moe_mma3")?, moe_mma3_ldm: get("q4_moe_mma3_ldm")?, moe_x2: get("q4_moe_x2")?, moe_x3: get("q4_moe_x3")?, moe_x4: get("q4_moe_x4")?, moe_mma6: get("q4_moe_mma6")?, moe_mma6s: get("q4_moe_mma6s")?, moe_mma7: get("q4_moe_mma7")?, moe_x5: get("q4_moe_x5")?, gemm_q8r_hmix: get("q4_gemm_q8r_hmix")?, gdn_ck1: get("q4_gdn_ck1")?, gdn_ck1_tc: get("q4_gdn_ck1_tc")?, gdn_ck2: get("q4_gdn_ck2")?, gdn_ck2_tc: get("q4_gdn_ck2_tc")?, gemm_fp2: get("q4_gemm_fp2")?, gdn_rec6: get("q4_gdn_rec6")?, gemm_fptc: get("q4_gemm_fptc")?, gemm_fp3: get("q4_gemm_fp3")?, combine_res: get("q4_moe_combine_res")?, embed_iq4nl: get("q4_embed_iq4nl_hc")?, isel_local: get("q4_isel_local")?, isel_merge: get("q4_isel_merge")?, moe_mma4: get("q4_moe_mma4")?, moe_mma5: get("q4_moe_mma5")?, moe_mma3s: get("q4_moe_mma3s")?, moe_mma3s_ldm: get("q4_moe_mma3s_ldm")?, moe_mma3s_iq4xs: get("q4_moe_mma3s_iq4xs")?, moe_mma3s_direct: get("q4_moe_mma3s_direct")?, exp_unpack: get("q4_exp_unpack")?, moe_gemm8: get("q4_moe_gemm8")?, gdn_rec3: get("q4_gdn_rec3")?, gdn_rec4: get("q4_gdn_rec4")?, gdn_rec5: get("q4_gdn_rec5")?, gdn_onorm: get("q4_gdn_onorm")?, topk1: get("q4_topk1")?, topk2: get("q4_topk2")?, router_fused: get("q4_router_fused")?, moe_gu5: get("q4_moe_gu5")?, moe_down5: get("q4_moe_down5")?, moe_gu5_verify: get("q4_moe_gu5_verify")?, moe_down5_verify: get("q4_moe_down5_verify")?, fill_i32: get("q4_fill_i32")?, sort_hist: get("q4_sort_hist")?, sort_scan: get("q4_sort_scan")?, sort_scatter: get("q4_sort_scatter")?, hot_count: get("q4_hot_count")?, expand_hc: get("q4_expand_hc")?, copy_u4: get("q4_copy_u4")?, idx_score_tc: get("q4_idx_score_tc")?, kvc_need: get("q4_kvc_need")?, kvc_alloc: get("q4_kvc_alloc")?, kvc_need_alloc: get("q4_kvc_need_alloc")?, kvc_fill: get("q4_kvc_fill")?, moe_post_norm_hb: get("q4_moe_post_norm_hb")?, tab_bell: get("q4_tab_bell")?, import_rows_bell: get("q4_import_rows_bell")?,
        };
        // v8 expert GEMMs hold up to 47.6 KB of static shared memory per block: ask for the whole shared-memory carveout
        // so two blocks fit on an SM. QWEN4_NO_CARVEOUT leaves the driver default (bench switch).
        {
            let co = |fh: usize| unsafe { (cu.api.cu_func_set_attribute)(fh as crate::cu::CuFunction, 9, 100) };
            for fh in [f.moe_mma8s23, f.moe_mma8s12, f.moe_mma8s13, f.moe_mma8sd23, f.moe_mma8sd12, f.moe_mma8sd13, f.moe_mma8p23, f.moe_mma8p12, f.moe_mma8p13] {
                if envv("QWEN4_NO_CARVEOUT").is_none() { let _ = co(fh); }
            }
            if envv("QWEN4_CARVEOUT_OLD").is_some() {
                for fh in [f.moe_mma3, f.moe_mma3_ldm, f.moe_mma3s, f.moe_mma3s_ldm, f.gemm_q8r_i8v2, f.gemm_q8r_i8v2_ldm] { let _ = co(fh); }
            }
        }
        let hp = &self.hp;
        let up = |v: &[f32]| GpuAlloc::from_bytes(cu, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) });
        let z = |n: usize| GpuAlloc::zero(cu, n);
        let ne = hp.n_embd;
        let hcd = HC * ne;
        let d = hp.ssm_state;
        let ch = d * (2 * hp.ssm_groups + hp.ssm_vheads);
        if hp.ssm_conv != 4 || d != 128 || hp.head_dim != 256 || hp.n_expert != 256 || hp.idx_dim != 128 || hp.kpool < 2
            || (self.head.up.dev_ty != GgmlType::F16 && self.head.up.dev_ty != Q8R) || self.head.up.n_in > 256 || self.layers[0].cat_sh.dev == 0 {
            return Err("--fast needs F16 or Q8R HC mixers (no --hc-q8), fused uploads and this model's shapes".into());
        }
        if hp.ssm_conv != 4 || d != 128 || hp.head_dim != 256 || hp.n_expert > 512 || hp.idx_dim != 128 || hp.kpool < 2 {
            return Err("--fast kernels assume conv 4, state 128, head 256, <=512 experts".into());
        }
        let mut layers = Vec::new();
        let mut kv_bytes = 0usize;
        let mut kv_data_bytes = 0usize; // K/V data in VRAM (see Resident::kv_vram_bytes)
        let mut indexer_bytes = 0usize; // rk + pk, every attention layer
        let mut kv_vram_cells = 0usize;
        let mut host_bytes = 0usize;
        let mut host_kv_bytes = 0usize;
        let mut host_pk_bytes = 0usize;
        let mut full_host_bytes = 0usize;        // the K/V of the whole context, for the log
        let mut host_kv: Vec<(usize, usize)> = Vec::new();
        let mut kv_first = 0usize;                // cells the page-locked K/V stores hold at first (0: K/V in VRAM)
        let use_mtp = self.mtp.is_some();
        // QWEN4_COMMIT: the window keeps the state before its first row, a rejected draft is undone by replaying the kept
        // rows, and the rows the replay reads are the pass's own projection rows
        let roll = if use_mtp {
            if auto_commit && envv("QWEN4_COMMIT").is_none() && envv("QWEN4_COMMIT_CHECK").is_none() { Roll::Commit } else { roll_mode() }
        } else {
            Roll::Snap
        };
        let commit = roll.commit();
        // snapshot slots: one a row of a verify window (issue #120). 1 without MTP and on the one-draft path, which is
        // the allocation this engine always had; a longer draft takes one row a draft, or with the commit the one row of
        // the state before the window, and the rows of the replay (`keep`) instead of the rest; the check keeps both.
        let snap_n = if use_mtp { snap_rows_alloc(mtp_drafts_n(), roll) } else { 1 };
        if use_mtp && (snap_n >= 2 || commit) {
            let (row, ple) = self.snap_row_bytes();
            eprintln!("[qwen4] MTP: {} drafts a step; verify snapshots {} rows of {:.2} MB (recurrent) + {:.3} MB (PLE)",
                mtp_drafts_n(), snap_n, snap_n as f64 * row as f64 / 1e6, snap_n as f64 * ple as f64 / 1e6);
        }
        let (keep_b, keep_nq, n_gdn) = if commit { self.keep_bytes() } else { (16, 0, 0) };
        // the switch is read once here, in the arm's log: without MTP there is no verify window, and it does nothing
        match (use_mtp, roll) {
            (false, Roll::Commit) => eprintln!("[qwen4] QWEN4_COMMIT=1: read; idle, the model runs without the MTP layer and has no verify window"),
            (false, Roll::CommitChecked) => eprintln!("[qwen4] QWEN4_COMMIT_CHECK=1: read; idle, the model runs without the MTP layer and has no verify window"),
            (true, Roll::CommitChecked) => eprintln!("[qwen4] QWEN4_COMMIT_CHECK: the window also keeps a snapshot a row (slots 1..={}), and every commit compares the state it replayed with the snapshot of the row it kept, bit for bit", mtp_drafts_n()),
            _ => {}
        }
        if commit {
            let (per, ple_in) = commit_row_bytes(n_gdn, keep_nq, hp.n_embd);
            eprintln!("[qwen4] QWEN4_COMMIT: a verify window keeps the state before its first row; a rejected draft is undone by replaying the kept rows. Replay inputs: {} rows x {} layers x {} floats = {:.2} MB, and {:.2} KB a row of PLE inputs in the pass's own buffers",
                WINDOW_ROWS_MAX, n_gdn, keep_nq, keep_b as f64 / 1e6, ple_in as f64 / 1e3);
        }
        let all: Vec<&Layer> = self.layers.iter().chain(self.mtp.as_ref().map(|m| &m.layer)).collect();
        for (il, l) in all.iter().enumerate() {
            let mix = match &l.mixer {
                Mixer::Gdn { conv, dt, a, norm, .. } => GMix::Gdn {
                    conv: up(conv)?, dt: up(dt)?, a: up(a)?, norm: up(norm)?,
                    st: GdnConvState {
                        primary: z(3 * ch * 4)?,
                        spare: if envv("QWEN4_GDN_FUSE").as_deref() != Some("0") { Some(z(3 * ch * 4)?) } else { None },
                        use_spare: std::sync::atomic::AtomicBool::new(false),
                    },
                    s: z(hp.ssm_vheads * d * d * 4)?,
                },
                Mixer::Attn { qn, kn, iqn, ikn, .. } => {
                    let hb = |f: i32| match f { 0 => hp.head_dim * 2, 1 => hp.head_dim, 2 => hp.head_dim / 32 * 34, 4 => hp.head_dim / 16 * 10, _ => hp.head_dim / 32 * 18 };
                    let (kcells, vcells) = (max_ctx * hp.n_head_kv * hb(self.kv_fmt.0), max_ctx * hp.n_head_kv * hb(self.kv_fmt.1));
                    let cells = kcells.max(vcells);
                    let rkb = 4096 * hp.idx_dim * 4;               // ring of raw indexer keys
                    let pkb = (max_ctx / hp.kpool.max(1) + 1) * hp.idx_dim * 2; // pooled keys, f16
                    let _ = cells;
                    let (kc, vc) = if kv_host {
                        // K/V in pinned host RAM, read by the kernels over PCIe (QSA touches ~2K cells a token)
                        // page-locked for kv_first_cells() cells now, replaced by larger stores as the context grows
                        // (Model::kv_grow); the full store of a 500K --ctx is 5.98 GB of host RAM the expert pages need
                        let first = kv_first_cells().min(max_ctx);
                        full_host_bytes += kcells + vcells;
                        let (kb, vb) = (kcells / max_ctx * first, vcells / max_ctx * first);
                        let (hk, dk) = cu.alloc_pinned(kb)?;
                        let (hv, dv) = cu.alloc_pinned(vb)?;
                        host_bytes += kb + vb;
                        host_kv_bytes += kb + vb;
                        kv_first = first;
                        (KvStore::Host { ptr: std::sync::atomic::AtomicU64::new(dk), bytes: std::sync::atomic::AtomicUsize::new(kb), pinned: Mutex::new(hk as usize) },
                         KvStore::Host { ptr: std::sync::atomic::AtomicU64::new(dv), bytes: std::sync::atomic::AtomicUsize::new(vb), pinned: Mutex::new(hv as usize) })
                    } else {
                        kv_bytes += kcells + vcells;
                        kv_data_bytes += kcells + vcells;
                        kv_vram_cells = max_ctx;
                        (KvStore::Vram(z(kcells)?), KvStore::Vram(z(vcells)?))
                    };
                    let pk = if pk_in_host && kv_host {
                        let first = kv_first_cells().min(max_ctx);
                        let pk_first_b = ((first / hp.kpool.max(1)) + 1) * hp.idx_dim * 2;
                        let (hpk, dpk) = cu.alloc_pinned(pk_first_b)?;
                        host_bytes += pk_first_b;
                        host_pk_bytes += pk_first_b;
                        kv_bytes += rkb;
                        indexer_bytes += rkb;
                        KvStore::Host { ptr: std::sync::atomic::AtomicU64::new(dpk), bytes: std::sync::atomic::AtomicUsize::new(pk_first_b), pinned: Mutex::new(hpk as usize) }
                    } else {
                        kv_bytes += rkb + pkb;
                        indexer_bytes += rkb + pkb;
                        KvStore::Vram(z(pkb)?)
                    };
                    let kvc = if kv_host && envv("QWEN4_KVC").map(|v| v != "0").unwrap_or(true) {
                        let c = plan_kvc.unwrap_or_else(|| envv("QWEN4_KVC").and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(4096));
                        if c == 0 { None } else {
                        let blocks = max_ctx / hp.kpool.max(1) + 2;
                        let kblk = hp.kpool * hp.n_head_kv * hb(self.kv_fmt.0);
                        let vblk = hp.kpool * hp.n_head_kv * hb(self.kv_fmt.1);
                        let kv = Kvc { kcache: z(c * kblk)?, vcache: z(c * vblk)?, btab: z(blocks * 4)?, bneed: z(blocks * 4)?, sown: z(c * 4)?,
                            mlist: z(c * 4)?, mslot: z(c * 4)?, ctr: z(64)?, c, epoch: std::sync::atomic::AtomicI32::new(0) };
                        let neg = vec![0xFFu8; blocks.max(c) * 4];
                        cu.htod(kv.btab.ptr, &neg[..blocks * 4])?;
                        cu.htod(kv.sown.ptr, &neg[..c * 4])?;
                        kv_bytes += c * (kblk + vblk) + blocks * 8 + c * 12;
                        kv_data_bytes += c * (kblk + vblk);
                        kv_vram_cells = c * hp.kpool;
                        Some(kv)
                        }
                    } else { None };
                    GMix::Attn { qn: up(qn)?, kn: up(kn)?, kc, vc, iqn: up(iqn)?, ikn: up(ikn)?, rk: z(rkb)?, pk, kvc }
                }
            };
            let _ = il;
            let gdn = matches!(l.mixer, Mixer::Gdn { .. });
            let (snap_st, snap_s) = if use_mtp && gdn { (z(snap_n * 3 * ch * 4)?, z(snap_n * hp.ssm_vheads * d * d * 4)?) } else { (z(16)?, z(16)?) };
            layers.push(GLayer { snap_st, snap_s, hc_attn_norm: up(&l.hc_attn.norm)?, hc_ffn_norm: up(&l.hc_ffn.norm)?, gsh: up(&l.gate_inp_sh)?, mix });
        }
        let t = tb.max(8);
        let pairs = t * hp.n_used;
        let ff = hp.n_ff_exp;
        let ple = match &self.ple {
            Some(p) => {
                let nh = p.hash.head_count();
                let hist = (hp.ple_conv - 1) * hp.ple_ngram;
                Some((z(t * nh * hp.ple_dim * 4)?, z(t * hcd * 4)?, z(t * ne * 4)?, z(t * HC * 4)?, z(t * 4)?,
                      up(&p.norm_key)?, up(&p.norm_query)?, up(&p.norm_conv)?, up(&p.conv)?, z(hist * hcd * 4)?, z(snap_n * hist * hcd * 4)?))
            }
            None => None,
        };
        let (hids, _) = cu.alloc_pinned(pairs * 8 + 8 * 16 * 4)?;
        let (hsl, _) = cu.alloc_pinned(3 * hp.n_expert * 8)?;
        let (hlog, _) = cu.alloc_pinned(4 * self.output.n_out * 4)?;
        let (hres, dres) = cu.alloc_pinned(t * hcd * 4)?;
        let (hple, dple) = cu.alloc_pinned(4 << 20)?;
        let mut r = Resident {
            perm_d: z(5 * t * hp.n_used * 4 + 64)?, perm_h: { let (h, _) = cu.alloc_pinned(5 * t * hp.n_used * 4 + 64)?; h as usize },
            xg: z(t * hp.n_used * q8b(ne))?,
            hm: z(t * hcd * 4)?, me: z(t * ne * 4)?, mx: z(if use_mtp { t * HC * 2 * ne * 4 } else { 16 })?, mxq: z(if use_mtp { t * HC * q8b(2 * ne) } else { 16 })?,
            m_norms: match self.mtp.as_ref() { Some(m) => Some((up(&m.enorm)?, up(&m.hnorm)?, up(&m.head.norm)?)), None => None },
            mtp_seed: z(if use_mtp && mtp_drafts_n() >= 2 { hcd * 4 } else { 16 })?, // a chained draft's seed row: the draft count, not the snapshots
            kv_host, kv_vram_bytes: kv_data_bytes, kv_vram_cells, indexer_vram_bytes: indexer_bytes, setup_vram_used: 0,
            kv_cells: std::sync::atomic::AtomicUsize::new(kv_first), kv_over: [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)],
            f, layers, head_norm: up(&self.head.norm)?, max_ctx,
            max_sel: hp.idx_topk + hp.kpool,
            iqf: z(t * (hp.idx_heads + 1) * hp.idx_dim * 4)?, ikr: z(t * hp.idx_dim * 4)?, iqv: z(t * hp.idx_heads * hp.idx_dim * 4)?,
            snap_n: std::sync::atomic::AtomicI32::new(0),
            keep: z(keep_b)?, keep_nq, keep_on: commit, snap_off: usize::from(roll == Roll::CommitChecked),
            isc: z((isc_budget / ((max_ctx / hp.kpool.max(1) + 1) * 4)).clamp(16, t.max(16)) * (max_ctx / hp.kpool.max(1) + 1) * 4)?,
            apart: z(2 * t.max(64) * hp.n_head * (hp.head_dim + 2) * 4)?, selc: z(t * (hp.idx_topk + hp.kpool) * 4)?, selcnt: z(t * 4)?,
            res: z(t * hcd * 4)?, xn: z(t * hcd * 4)?, lo: z(t * 512 * 4)?, act: z(t * 512 * 4)?, inj: z(t * HC * 4)?, rstd: z(t * HC * 4)?, isel: z(ISEL_TN * ISEL_STRIDE * 8)?, pfsel: z(2 * (PF_TOP * 4 + 8) * 4 + 64)?,
            gate: z(t * hcd * 4)?, mixed: z(t * ne * 4)?, mq8: z(t * q8b(ne))?, out: z(t * ne * 4)?,
            qkvz: z(t * 16384 * 4)?, ba: z(t * 128 * 4)?, co: z(t * ch * 4)?, o: z(t * 8192 * 4)?, oq8: z(t * q8b(8192))?,
            qf: z(t * (2 * hp.n_head + 2 * hp.n_head_kv) * hp.head_dim * 4)?, kk: z(t * 1024 * 4)?, vv: z(t * 1024 * 4)?,
            qbuf: z(t * hp.n_head * hp.head_dim * 4)?, sc: z(if envv("QWEN4_ATTN2P").is_some() || envv("QWEN4_SCBIG").is_some() { 8 * hp.n_head * max_ctx * 4 } else { 16 })?, tb: t,
            grp: z(GRP_BYTES * MAX_GRP)?, h_grp: { let (h, _) = cu.alloc_pinned(GRP_BYTES * MAX_GRP)?; h as usize },
            hpre: if tb > 8 && envv("QWEN4_PREFETCH").is_some() { let (h, _) = cu.alloc_pinned(PRE_BYTES)?; h as usize } else { 0 },
            ev_pre: {
                let mut ev: crate::cu::CuEvent = std::ptr::null_mut();
                unsafe { cu.api.ck((cu.api.cu_event_create)(&mut ev, 0), "prefetch event")? };
                ev as usize
            },
            pre_pending: Mutex::new(None),
            plog: z(8 * hp.n_expert * 4)?, pids: z(8 * 16 * 4)?, pwts: z(8 * 16 * 4)?, psg: z(8 * 4)?,
            pred: Mutex::new(None),
            ev_t0: { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (cu.api.cu_event_create)(&mut e, 0) }; e as usize },
            ev_t1: { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (cu.api.cu_event_create)(&mut e, 0) }; e as usize }, pred_hit: std::sync::atomic::AtomicU64::new(0), pred_tot: std::sync::atomic::AtomicU64::new(0),
            logits: z(t * hp.n_expert * 4 + 256)?, ids: z(pairs * 4)?, wts: z(pairs * 4)?, sg: z(t * 4)?,
            ge: z((pairs + t) * 2 * ff * 4)?, ue: z(16)?, eact: z(16)?, eq8: z((pairs + t) * q8b(ff))?, ed: z(pairs * ne * 4)?,
            gs: z(t * ff * 4)?, us: z(t * ff * 4)?, ash: z(t * ff * 4)?, ashq8: z(t * q8b(ff))?, dsh: z(t * ne * 4)?,
            ple,
            out_logits: z(4 * self.output.n_out * 4 + 4 * 128 * 32 * 8 + 4 * 64 * 4 + 1024)?,
            h_ids: SPtr(hids as *mut f32), h_slots: hsl as usize, d_slots: z(3 * hp.n_expert * 8)?, h_logits: SPtr(hlog as *mut f32), h_res: SPtr(hres as *mut f32), d_res: dres as u64, h_ple: SPtr(hple as *mut f32), d_ple: dple as u64,
        };
        let fname = |f: i32| ["f16", "fp8", "q8_0", "q4_0", "nvfp4c"][f as usize];
        eprintln!("[qwen4] --fast: GPU-resident forward, {} KV cells, K {} / V {} ({:.2} GB VRAM for KV + indexer, {:.2} GB K/V page-locked in host RAM{})",
            max_ctx, fname(self.kv_fmt.0), fname(self.kv_fmt.1), kv_bytes as f64 / 1e9, host_bytes as f64 / 1e9,
            if kv_first > 0 && kv_first < max_ctx { format!(" for {} cells now, growing to {:.2} GB with the context", kv_first, full_host_bytes as f64 / 1e9) } else { String::new() });
        let _ = host_kv;
        {
            let (mut fr, mut tot) = (0usize, 0usize);
            unsafe { (g.cu.api.cu_mem_get_info)(&mut fr, &mut tot) };
            r.setup_vram_used = tot.saturating_sub(fr);
            eprintln!("[qwen4] VRAM after setup: {:.2} GB free of {:.2} GB", fr as f64 / 1e9, tot as f64 / 1e9);
        }
        // Track fixed pinned RAM so dynamic KV growth and idle wake respect the RAM ceiling.
        let gpu_pinned = GPU_X_FLOATS * 4 + GPU_Y_FLOATS * 4 + STAGE_BYTES;
        let cpu_pinned = if g.cpu.is_some() {
            let slot_b = g.experts.as_ref().map(|c| c.lock().unwrap().slot_bytes).unwrap_or(0);
            HYB_ROWS * ne * 4 + HYB_PAIRS * ne * 4 + HYB_PAIRS * 4 + RING * slot_b + TAB_N * 8
        } else { 0 };
        let res_pinned = pairs * 8 + 8 * 16 * 4 + 3 * hp.n_expert * 8 + 4 * self.output.n_out * 4
            + t * hcd * 4 + (4 << 20) + (5 * t * hp.n_used * 4 + 64) + GRP_BYTES * MAX_GRP
            + if r.hpre != 0 { PRE_BYTES } else { 0 };
        g.fixed_ram_bytes.store(gpu_pinned + cpu_pinned + res_pinned + (256 << 20), std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_KV_BYTES.store(host_kv_bytes as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_PK_BYTES.store(host_pk_bytes as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_KV_CELLS.store(kv_first as u64, std::sync::atomic::Ordering::Relaxed);
        self.res_gpu = Some(r);
        if let Some(pl) = &plan {
            let t_slots = g.experts.as_ref().map(|c| c.lock().unwrap().n_slots).unwrap_or(0);
            eprintln!("[qwen4] VRAM plan: est {:.2} GB (pk_host={}, tb={}, kvc={}, trunk_slots={}, mtp_slots={})",
                pl.est_total_vram as f64 / 1e9, pl.pk_in_host, pl.tb, pl.kvc_blocks, t_slots, pl.mtp_slots);
        }
        self.lock_experts_budgeted();
        Ok(())
    }

    /// Lock routed experts in RAM up to the remaining RAM budget (after fixed pinned, staging, PLE cache, and host KV/pk),
    /// prioritizing MTP experts and globally hottest / round-robin balanced experts across layers.
    pub fn lock_experts_budgeted(&mut self) {
        let ple_c = self.ple_cache_bytes() as usize;
        let n_expert = self.hp.n_expert;
        let Some(g) = self.gpu.as_mut() else { return };
        if g.expert_mem_spans.is_empty() && g.all_expert_spans.is_empty() { return; }
        let tot: usize = g.all_expert_spans.iter().map(|x| x.1).sum();
        let tl = Instant::now();
        let budget = if g.ram_limit_bytes > 0 {
            let fixed = g.fixed_ram_bytes.load(std::sync::atomic::Ordering::Relaxed);
            let pf_st = PF_STAGE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
            let hkv = LIVE_HOST_KV_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize;
            let hpk = LIVE_HOST_PK_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize;
            ram_expert_lock_budget(g.ram_limit_bytes, fixed, pf_st, ple_c, hkv, hpk)
        } else {
            let keep = envv("QWEN4_LOCK_FREE_GB").and_then(|v| v.parse::<f64>().ok()).unwrap_or(10.0);
            ((crate::win::total_ram_bytes() as f64 / 1e9 - keep).max(0.0) * 1e9) as usize
        };
        let ranked_indices = if !g.expert_mem_spans.is_empty() {
            rank_experts_for_budget(&g.expert_mem_spans, &[], n_expert, budget)
        } else {
            Vec::new()
        };
        let ordered_spans: Vec<(usize, usize)> = if !ranked_indices.is_empty() {
            ranked_indices.iter().flat_map(|&idx| g.expert_mem_spans[idx].spans).collect()
        } else {
            g.all_expert_spans.clone()
        };
        let (done, locked, refused, err) = crate::win::lock_in_ram_budgeted(
            &ordered_spans, budget, g.ram_keep_free_bytes, g.ram_limit_bytes,
        );
        let nt = locked.len();
        g.locked_bytes = done;
        g.locked_bytes_live.store(done, std::sync::atomic::Ordering::Relaxed);
        *g.locked_expert_indices.lock().unwrap() = ranked_indices.into_iter().take(nt / 3).collect();
        *g.locked_spans.lock().unwrap() = locked;
        LIVE_LOCKED_EXPERT_BYTES.store(done as u64, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[qwen4] locked {:.1} GB of routed experts in RAM: {} of {} tensors (budget {:.1} GB){}, in {:.1}s",
            done as f64 / 1e9, nt, g.all_expert_spans.len(), budget as f64 / 1e9,
            if refused { format!(", stopped where the system refused (error {})", err) } else if done < tot { ", the rest does not fit the budget".to_string() } else { String::new() },
            tl.elapsed().as_secs_f64());
    }

    /// Ensure locked experts + live fixed/staging/KV/pk stay inside `ram_limit_bytes` (e.g. after `pf_stage` allocates).
    fn enforce_ram_budget_live(&self) {
        let Some(g) = self.gpu.as_ref() else { return; };
        if g.ram_limit_bytes == 0 { return; }
        let non_expert = g.fixed_ram_bytes.load(std::sync::atomic::Ordering::Relaxed)
            .saturating_add(PF_STAGE_BYTES.load(std::sync::atomic::Ordering::Relaxed))
            .saturating_add(self.ple_cache_bytes() as usize)
            .saturating_add(LIVE_HOST_KV_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize)
            .saturating_add(LIVE_HOST_PK_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize);
        let max_locked = g.ram_limit_bytes.saturating_sub(non_expert);
        let cur_locked = g.locked_bytes_live.load(std::sync::atomic::Ordering::Relaxed);
        if cur_locked <= max_locked { return; }
        let mut spans = g.locked_spans.lock().unwrap();
        let mut cur_b = cur_locked;
        let mut to_unlock = Vec::new();
        while cur_b > max_locked {
            let Some(sp) = spans.pop() else { break };
            cur_b = cur_b.saturating_sub(sp.1);
            to_unlock.push(sp);
        }
        let rem_len = spans.len();
        drop(spans);
        if !to_unlock.is_empty() {
            let freed = crate::win::unlock_in_ram(&to_unlock);
            crate::win::trim_working_set();
            let rem = cur_locked.saturating_sub(freed);
            g.locked_bytes_live.store(rem, std::sync::atomic::Ordering::Relaxed);
            LIVE_LOCKED_EXPERT_BYTES.store(rem as u64, std::sync::atomic::Ordering::Relaxed);
            let mut idxs = g.locked_expert_indices.lock().unwrap();
            idxs.truncate(rem_len / 3);
            eprintln!("[qwen4] RAM budget: unlocked {:.2} GB cold experts to fit staging ({:.2} GB locked left)",
                freed as f64 / 1e9, rem as f64 / 1e9);
        }
    }

    /// Rebalance RAM expert locks toward the globally hottest experts from `last_hot` when
    /// running under `--ram-limit-gb` (unlocking cold experts first, then locking hot ones).
    fn rebalance_hot_expert_locks(&self) {
        let Some(g) = self.gpu.as_ref() else { return; };
        if g.ram_limit_bytes == 0 || g.expert_mem_spans.is_empty() { return; }
        let Some(hot) = self.last_hot.lock().unwrap().clone() else { return; };
        let tot: usize = g.expert_mem_spans.iter().map(|s| s.bytes).sum();
        let fixed = g.fixed_ram_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let pf_st = PF_STAGE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        let ple_c = self.ple_cache_bytes() as usize;
        let hkv = LIVE_HOST_KV_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize;
        let hpk = LIVE_HOST_PK_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize;
        let budget = ram_expert_lock_budget(g.ram_limit_bytes, fixed, pf_st, ple_c, hkv, hpk);
        if budget >= tot { return; }

        let target = rank_experts_for_budget(&g.expert_mem_spans, &hot, self.hp.n_expert, budget);
        let target_set: std::collections::HashSet<usize> = target.iter().copied().collect();
        let cur_indices = g.locked_expert_indices.lock().unwrap().clone();
        let cur_set: std::collections::HashSet<usize> = cur_indices.iter().copied().collect();
        let newly_hot: Vec<usize> = target.iter().copied().filter(|idx| !cur_set.contains(idx)).collect();
        if newly_hot.len() < (cur_indices.len() / 10).max(64) {
            return;
        }
        let cold_spans: Vec<(usize, usize)> = cur_indices.iter()
            .filter(|idx| !target_set.contains(idx))
            .flat_map(|&idx| g.expert_mem_spans[idx].spans)
            .collect();
        let freed = if cold_spans.is_empty() { 0 } else { crate::win::unlock_in_ram(&cold_spans) };
        let prev_locked = g.locked_bytes_live.load(std::sync::atomic::Ordering::Relaxed);
        let kept_bytes = prev_locked.saturating_sub(freed);

        let add_spans: Vec<(usize, usize)> = newly_hot.iter()
            .flat_map(|&idx| g.expert_mem_spans[idx].spans)
            .collect();
        let add_budget = budget.saturating_sub(kept_bytes);
        let (added_bytes, added_locked, _, _) = crate::win::lock_in_ram_budgeted(
            &add_spans, add_budget, g.ram_keep_free_bytes, g.ram_limit_bytes,
        );
        let added_count = added_locked.len() / 3;
        let mut final_indices = Vec::with_capacity(target.len());
        let mut final_spans = Vec::with_capacity(target.len() * 3);
        let mut added_used = 0usize;
        for idx in target {
            if cur_set.contains(&idx) {
                final_indices.push(idx);
                final_spans.extend_from_slice(&g.expert_mem_spans[idx].spans);
            } else if added_used < added_count {
                final_indices.push(idx);
                final_spans.extend_from_slice(&g.expert_mem_spans[idx].spans);
                added_used += 1;
            }
        }
        let total_now = kept_bytes + added_bytes;
        g.locked_bytes_live.store(total_now, std::sync::atomic::Ordering::Relaxed);
        LIVE_LOCKED_EXPERT_BYTES.store(total_now as u64, std::sync::atomic::Ordering::Relaxed);
        *g.locked_expert_indices.lock().unwrap() = final_indices;
        *g.locked_spans.lock().unwrap() = final_spans;
        eprintln!("[qwen4] hot-expert RAM rebalance: unlocked {:.2} GB cold, locked {:.2} GB hot ({:.2} GB total locked)",
            freed as f64 / 1e9, added_bytes as f64 / 1e9, total_now as f64 / 1e9);
    }

    /// launch with dynamic shared memory (opts the function in above 48 KB when needed)
    fn rl_sm(&self, f: usize, grid: (u32, u32, u32), block: u32, smem: u32, params: &mut [*mut c_void]) {
        let g = self.gpu.as_ref().unwrap();
        if smem > 48 * 1024 {
            unsafe { (g.cu.api.cu_func_set_attribute)(f as crate::cu::CuFunction, 8, smem as i32) };
        }
        if let Err(e) = g.k.launch(&g.cu, f as crate::cu::CuFunction, grid, (block, 1, 1), smem, g.cu.st_main, params) {
            panic!("launch failed: {e} grid {grid:?} block {block} smem {smem} nparams {}", params.len());
        }
    }

    fn rl(&self, f: usize, grid: (u32, u32, u32), block: u32, params: &mut [*mut c_void]) {
        let g = self.gpu.as_ref().unwrap();
        if let Err(e) = g.k.launch(&g.cu, f as crate::cu::CuFunction, grid, (block, 1, 1), 0, g.cu.st_main, params) {
            panic!("launch failed: {e} grid {grid:?} block {block} nparams {}", params.len());
        }
    }

    /// y[nc][n_out] = W x for nc columns; x is f32 (float weights) or Q8_1 (quantized weights).
    fn rmv(&self, w: &Mat, x_f32: u64, x_q8: u64, y: u64, nc: usize) {
        let g = self.gpu.as_ref().unwrap();
        assert!(w.dev != 0 && nc >= 1);
        if w.dev_ty == Q8R {
            let r = self.res_gpu.as_ref().expect("Q8R needs the resident path");
            let wd = w.dev + (w.n_out * w.n_in) as u64;
            if nc >= 16 && x_q8 != 0 && envv("QWEN4_NO_GEMM").is_none() && envv("QWEN4_NO_Q8RI8").is_none() {
                let (mut xp, mut wq, mut wdp, mut yp, mut t, mut n, mut kk) = (x_q8, w.dev, wd, y, nc as i32, w.n_out as i32, w.n_in as i32);
                if (w.n_in / 32) % 2 == 0 && envv("QWEN4_I8V1").is_none() {
                    let matrix_loads = envv("QWEN4_PREFILL_LDMATRIX").and_then(|v| v.parse::<u8>().ok()).unwrap_or(0);
                    let f = if matrix_loads & 1 != 0 { r.f.gemm_q8r_i8v2_ldm } else { r.f.gemm_q8r_i8v2 };
                    self.rl(f, (((w.n_out + 127) / 128) as u32, ((nc + 127) / 128) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk)]);
                    return;
                }
                self.rl(r.f.gemm_q8r_i8, (((w.n_out + 127) / 128) as u32, ((nc + 63) / 64) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk)]);
                return;
            }
            assert!(x_f32 != 0, "Q8R matrices take f32 activations");
            if nc >= 16 && w.n_in % 32 == 0 && envv("QWEN4_NO_GEMM").is_none() && envv("QWEN4_NO_Q8RH").is_none() {
                // f16 tensor cores; split K when the output is narrow (HC down-projection: 8192 -> 260)
                let nblk = ((w.n_out + 127) / 128) * ((nc + 63) / 64);
                let mut ks = 1usize;
                while nblk * ks < 184 && ks < 16 && w.n_in / 32 >= ks * 2 * 4 && (ks * 2) * nc * w.n_out * 4 <= r.gate.bytes { ks *= 2; }
                let yp0 = if ks > 1 { r.gate.ptr } else { y };
                let (mut xp, mut wq, mut wdp, mut yp, mut t, mut n, mut kk) = (x_f32, w.dev, wd, yp0, nc as i32, w.n_out as i32, w.n_in as i32);
                self.rl(r.f.gemm_q8r_h, (((w.n_out + 127) / 128) as u32, ((nc + 63) / 64) as u32, ks as u32), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut 0u64), cp(&mut 0u64), cp(&mut 0i32)]);
                if ks > 1 {
                    let tot = nc * w.n_out;
                    let (mut q0, mut q1, mut q2, mut q3) = (r.gate.ptr, y, tot as i32, ks as i32);
                    self.rl(r.f.sum_parts, (((tot + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                }
                return;
            }
            if nc >= 16 && envv("QWEN4_NO_GEMM").is_none() {
                let nblk = ((w.n_out + 63) / 64) * ((nc + 63) / 64);
                if nblk < 128 && w.n_in >= 2048 {
                    let mut ks = 8usize;
                    while ks > 1 && (w.n_in % (ks * 16) != 0 || ks * nc * w.n_out * 4 > r.gate.bytes) { ks /= 2; }
                    let (mut xp, mut wq, mut wdp, mut pp, mut t, mut n, mut kk, mut kz) = (x_f32, w.dev, wd, r.gate.ptr, nc as i32, w.n_out as i32, w.n_in as i32, ks as i32);
                    self.rl(r.f.gemm_q8r_sk, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, ks as u32), 128, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut pp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut kz)]);
                    let tot = nc * w.n_out;
                    let (mut q0, mut q1, mut q2, mut q3) = (r.gate.ptr, y, tot as i32, ks as i32);
                    self.rl(r.f.sum_parts, (((tot + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                } else {
                    let (mut xp, mut wq, mut wdp, mut yp, mut t, mut n, mut kk) = (x_f32, w.dev, wd, y, nc as i32, w.n_out as i32, w.n_in as i32);
                    self.rl(r.f.gemm_q8r, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, 1), 128, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk)]);
                }
                return;
            }
            // GEMV: threads per row so each thread has ~4 16-byte loads in flight
            let mut tpr = 4usize;
            while tpr < 256 && tpr * 4 * 16 < w.n_in { tpr *= 2; }
            let rpb = 256 / tpr;
            if x_q8 != 0 && envv("QWEN4_Q8R_F32").is_none() {
                // Q8_1 activations: 1 byte of activation per weight byte instead of 4 (the big mixer matrices)
                let mut c0 = 0;
                while c0 < nc {
                    let n = (nc - c0).min(8);
                    let (mut wq, mut wdp, mut xp, mut yp) = (w.dev, wd, x_q8 + (c0 * q8b(w.n_in)) as u64, y + (c0 * w.n_out * 4) as u64);
                    let (mut nn, mut kk, mut ncc, mut tp) = (w.n_out as i32, w.n_in as i32, n as i32, tpr as i32);
                    self.rl(r.f.mv_q8r_q8, (((w.n_out + rpb - 1) / rpb) as u32, 1, 1), 256, &mut [cp(&mut wq), cp(&mut wdp), cp(&mut xp), cp(&mut yp), cp(&mut nn), cp(&mut kk), cp(&mut ncc), cp(&mut tp)]);
                    c0 += n;
                }
                return;
            }
            let mut c0 = 0;
            while c0 < nc {
                let n = (nc - c0).min(8);
                let (mut wq, mut wdp, mut xp, mut yp) = (w.dev, wd, x_f32 + (c0 * w.n_in * 4) as u64, y + (c0 * w.n_out * 4) as u64);
                let (mut nn, mut kk, mut ncc, mut tp) = (w.n_out as i32, w.n_in as i32, n as i32, tpr as i32);
                self.rl(r.f.mv_q8r, (((w.n_out + rpb - 1) / rpb) as u32, 1, 1), 256, &mut [cp(&mut wq), cp(&mut wdp), cp(&mut xp), cp(&mut yp), cp(&mut nn), cp(&mut kk), cp(&mut ncc), cp(&mut tp)]);
                c0 += n;
            }
            return;
        }
        if nc >= 16 && envv("QWEN4_NO_GEMM").is_none() {
            if let Some(r) = self.res_gpu.as_ref() {
                let f = match w.dev_ty { GgmlType::Q8_0 if x_q8 != 0 => Some((r.f.gemm_q8, x_q8)), GgmlType::F16 if x_f32 != 0 => Some((r.f.gemm_f16, x_f32)), _ => None };
                let nblk = ((w.n_out + 63) / 64) * ((nc + 63) / 64);
                if matches!(w.dev_ty, GgmlType::F16) && x_f32 != 0 && nblk < 128 && w.n_in >= 2048 {
                    let mut ks = 8usize;
                    while ks > 1 && (w.n_in % (ks * 16) != 0 || ks * nc * w.n_out * 4 > r.gate.bytes) { ks /= 2; }
                    let (mut xp, mut wp, mut pp, mut t, mut n, mut kk, mut kz) = (x_f32, w.dev, r.gate.ptr, nc as i32, w.n_out as i32, w.n_in as i32, ks as i32);
                    self.rl(r.f.gemm_f16_sk, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, ks as u32), 128, &mut [cp(&mut xp), cp(&mut wp), cp(&mut pp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut kz)]);
                    let tot = nc * w.n_out;
                    let (mut q0, mut q1, mut q2, mut q3) = (r.gate.ptr, y, tot as i32, ks as i32);
                    self.rl(r.f.sum_parts, (((tot + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                    return;
                }
                if matches!(w.dev_ty, GgmlType::F32 | GgmlType::BF16) && x_f32 != 0 && envv("QWEN4_NO_GEMMFP").is_none() {
                    let wty = if w.dev_ty == GgmlType::F32 { 0i32 } else { 1i32 };
                    let (mut xp, mut wp, mut yp, mut t, mut n, mut kk, mut wt) = (x_f32, w.dev, y, nc as i32, w.n_out as i32, w.n_in as i32, wty);
                    let nblk = ((w.n_out + 63) / 64) * ((nc + 63) / 64);
                    let mut ks = 1usize;
                    while nblk * ks < 184 && ks < 8 && w.n_in >= ks * 2 * 256 && (ks * 2) * nc * w.n_out * 4 <= r.gate.bytes && envv("QWEN4_FP_NOSPLIT").is_none() { ks *= 2; }
                    if ks > 1 { yp = r.gate.ptr; }
                    let use_tc = envv("QWEN4_FPTC").is_some() && w.n_in % 32 == 0;
                    let fp_check = use_tc && envv("QWEN4_FPTC_CHECK").is_some() && FPTC_PRINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6;
                    if fp_check {
                        // exact kernel into y first (via the split path's buffer), keep a copy, then the tensor-core one
                        let g = self.gpu.as_ref().unwrap();
                        self.rl(r.f.gemm_fp, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, ks as u32), 256, &mut [cp(&mut xp), cp(&mut wp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut wt)]);
                        if ks > 1 {
                            let tot = nc * w.n_out;
                            let (mut q0, mut q1, mut q2, mut q3) = (r.gate.ptr, y, tot as i32, ks as i32);
                            self.rl(r.f.sum_parts, (((tot + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                        }
                        g.cu.sync().unwrap();
                        let mut ex = vec![0u8; nc * w.n_out * 4]; g.cu.dtoh(&mut ex, y).unwrap();
                        FPTC_REF.with(|c| *c.borrow_mut() = Some((ex, nc, w.n_out)));
                    }
                    let ksl3 = ((w.n_in + 15) / 16 + ks - 1) / ks * 16;
                    // v3 wins where the width fills 256-wide tiles (router 75 vs 84.5 ms, 8192: 44 vs 52, 2048: 11.5 vs 15 per 9K prompt); bit-identical
                    let use3 = !use_tc && envv("QWEN4_NO_FP3").is_none() && w.n_out % 256 == 0 && ksl3 % 32 == 0 && w.n_in % 4 == 0;
                    if use3 {
                        let esz = if wty == 0 { 4usize } else { 2 };
                        let sm = (2 * (32 * 32 * 4 + 256 * (32 * esz + 16))) as u32;
                        let mut ksl = ksl3 as i32;
                        self.rl_sm(r.f.gemm_fp3, (((w.n_out + 255) / 256) as u32, ((nc + 31) / 32) as u32, ks as u32), 256, sm, &mut [cp(&mut xp), cp(&mut wp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut wt), cp(&mut ksl)]);
                    } else if use_tc {
                        let mut ksl = (((w.n_in + 31) / 32 + ks - 1) / ks * 32) as i32;
                        self.rl(r.f.gemm_fptc, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, ks as u32), 128, &mut [cp(&mut xp), cp(&mut wp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut wt), cp(&mut ksl)]);
                    } else if envv("QWEN4_FP2").is_some() {
                        // same K slices as q4_gemm_fp (bit-identical), bigger tiles; slower here (half the CTAs: worse wave balance on 46 SMs)
                        let mut ksl = (((w.n_in + 15) / 16 + ks - 1) / ks * 16) as i32;
                        self.rl(r.f.gemm_fp2, (((w.n_out + 127) / 128) as u32, ((nc + 63) / 64) as u32, ks as u32), 256, &mut [cp(&mut xp), cp(&mut wp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut wt), cp(&mut ksl)]);
                    } else {
                        self.rl(r.f.gemm_fp, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, ks as u32), 256, &mut [cp(&mut xp), cp(&mut wp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk), cp(&mut wt)]);
                    }
                    if ks > 1 {
                        let tot = nc * w.n_out;
                        let (mut q0, mut q1, mut q2, mut q3) = (r.gate.ptr, y, tot as i32, ks as i32);
                        self.rl(r.f.sum_parts, (((tot + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                    }
                    if let Some((ex, rows, cols)) = FPTC_REF.with(|c| c.borrow_mut().take()) {
                        let g = self.gpu.as_ref().unwrap();
                        g.cu.sync().unwrap();
                        let mut tc = vec![0u8; rows * cols * 4]; g.cu.dtoh(&mut tc, y).unwrap();
                        let f = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
                        let (a, b) = (f(&tc), f(&ex));
                        let (mut dmax, mut bmax) = (0f32, 0f32);
                        for i in 0..a.len() { dmax = dmax.max((a[i] - b[i]).abs()); bmax = bmax.max(b[i].abs()); }
                        // router: does the top-8 of each row change?
                        let mut flips = 0usize;
                        if cols == 256 {
                            for rr in 0..rows {
                                let top = |v: &[f32]| { let mut ix: Vec<usize> = (0..256).collect(); ix.sort_by(|&p, &q| v[q].partial_cmp(&v[p]).unwrap()); let mut s8 = ix[..8].to_vec(); s8.sort(); s8 };
                                if top(&a[rr * 256..rr * 256 + 256]) != top(&b[rr * 256..rr * 256 + 256]) { flips += 1; }
                            }
                        }
                        eprintln!("[check] f32 GEMM on tensor cores {}x{}: max rel err {:.2e}, rows with a different top-8 {}", rows, cols, dmax / bmax.max(1e-30), flips);
                    }
                    return;
                }
                if let Some((f, x)) = f {
                    let (mut xp, mut wp, mut yp, mut t, mut n, mut kk) = (x, w.dev, y, nc as i32, w.n_out as i32, w.n_in as i32);
                    self.rl(f, (((w.n_out + 63) / 64) as u32, ((nc + 63) / 64) as u32, 1), 128, &mut [cp(&mut xp), cp(&mut wp), cp(&mut yp), cp(&mut t), cp(&mut n), cp(&mut kk)]);
                    return;
                }
            }
        }
        let float_in = matches!(w.dev_ty, GgmlType::F32 | GgmlType::BF16 | GgmlType::F16);
        let xs = if float_in { (w.n_in * 4) as u64 } else { q8b(w.n_in) as u64 };
        let mut c0 = 0;
        while c0 < nc {
            let n = (nc - c0).min(8);
            let (mut ty, mut wp) = (w.dev_ty as i32, w.dev);
            let mut xp = (if float_in { x_f32 } else { x_q8 }) + c0 as u64 * xs;
            let mut yp = y + (c0 * w.n_out * 4) as u64;
            let (mut ni, mut no, mut ncc) = (w.n_in as i32, w.n_out as i32, n as i32);
            g.k.launch(&g.cu, g.k.mmvq, (((w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, g.cu.st_main,
                &mut [cp(&mut ty), cp(&mut wp), cp(&mut xp), cp(&mut yp), cp(&mut ni), cp(&mut no), cp(&mut ncc)]).unwrap();
            c0 += n;
        }
    }

    fn rq8(&self, x: u64, q: u64, n_in: usize, rows: usize) {
        let g = self.gpu.as_ref().unwrap();
        let (mut px, mut pq, mut ni, mut nr) = (x, q, n_in as i32, rows as i32);
        g.k.launch(&g.cu, g.k.quantize_q8_1, (rows as u32, 1, 1), (256, 1, 1), 0, g.cu.st_main,
            &mut [cp(&mut px), cp(&mut pq), cp(&mut ni), cp(&mut nr)]).unwrap();
    }

    /// One event of layer `il` (QWEN4_GPUTIME=1): nothing while the switch is off or no step is open.
    fn gt_layer(&self, il: usize, k: usize) {
        if GT_OPEN.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(s) = GT_EV.get() { gt_rec(&self.gpu.as_ref().unwrap().cu, s.layer(il, k)); }
        }
    }

    /// head_logits has queued its last kernel: the end of the step, or of a draft call, is recorded here before
    /// its sync.
    fn gt_head_end(&self) {
        let k = match GT_END.load(std::sync::atomic::Ordering::Relaxed) { 1 => GT_S1, 2 => GT_D1, _ => return };
        if let Some(s) = GT_EV.get() { gt_rec(&self.gpu.as_ref().unwrap().cu, s.step(k)); }
    }

    /// The last sync of the step of `rows` rows has passed (head_logits, or the end of step_fast2): read its events.
    fn gt_step_read(&self, rows: usize, t0: Instant) {
        let g = self.gpu.as_ref().unwrap();
        gt_read(&g.cu, &self.hp, rows, t0);
    }

    fn head_logits(&self, r: &Resident, nl: usize) -> Result<Option<Vec<f32>>, String> {
        self.head_logits_n(r, nl, self.output.n_out)
    }

    /// Logits over the first `nv` vocabulary rows only (MTP drafts: the verify pass scores the full vocabulary, so a
    /// draft restricted to frequent ids changes the acceptance rate, never the output)
    fn head_logits_n(&self, r: &Resident, nl: usize, nv: usize) -> Result<Option<Vec<f32>>, String> {
        let g = self.gpu.as_ref().unwrap();
        let o = &self.output;
        let nv = if o.dev_ty == Q8R { o.n_out } else { nv.clamp(1, o.n_out) };
        let n = nv;
        assert!(nl <= 4);
        let w = Mat { dev: o.dev, dev_ty: o.dev_ty, ty: o.ty, data: o.data, n_in: o.n_in, n_out: nv, rb: o.rb };
        self.rmv(&w, r.mixed.ptr, r.mq8.ptr, r.out_logits.ptr, nl);
        let hl = r.h_logits.get();
        // the compact row is enough unless the whole vocabulary was asked for and this request needs it (`FULL_ROW`, set
        // by serve_generate for a penalty or a top_k above TOPK); MTP draft rows (nv < n_out) keep it, they are argmaxed
        if envv("QWEN4_FULL_LOGITS").is_none() && !(full_row() && n == o.n_out) {
            // top-K on the GPU; the host gets [tag, (idx, logit) x K] per row (see `cands`)
            const G: usize = 120;
            let pv = r.out_logits.ptr + ((4 * n * 4 + 255) / 256 * 256) as u64;
            let pi = pv + (4 * 128 * 32 * 4) as u64;
            let po = pi + (4 * 128 * 32 * 4) as u64;
            let (mut a0, mut a1, mut a2, mut a3) = (r.out_logits.ptr, n as i32, pv, pi);
            self.rl(r.f.topk1, (G as u32, nl as u32, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3)]);
            let (mut b0, mut b1, mut b2, mut b3) = (pv, pi, (G * TOPK) as i32, po);
            self.rl(r.f.topk2, (nl as u32, 1, 1), 256, &mut [cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3)]);
            self.gt_head_end();
            g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(hl as *mut u8, nl * 2 * TOPK * 4) }, po, g.cu.st_main)?;
            let tw = Instant::now();
            g.cu.sync()?;
            prof_add(2, tw);
            let mut v = Vec::with_capacity(nl * (1 + 2 * TOPK));
            for row in 0..nl {
                v.push(f32::from_bits(TOPK_TAG));
                for j in 0..2 * TOPK { v.push(unsafe { *hl.add(row * 2 * TOPK + j) }); }
            }
            return Ok(Some(v));
        }
        self.gt_head_end();
        g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(hl as *mut u8, nl * n * 4) }, r.out_logits.ptr, g.cu.st_main)?;
        let tw = Instant::now();
        g.cu.sync()?;
        prof_add(2, tw);
        let mut v = vec![0.0f32; nl * n];
        unsafe { std::ptr::copy_nonoverlapping(hl, v.as_mut_ptr(), nl * n) };
        Ok(Some(v))
    }

    fn r_decode_embed_raw(&self, r: &Resident, tokens: &[i32], streams: usize, out: u64) -> bool {
        let (ne, t) = (self.hp.n_embd, tokens.len());
        if t > 2 || self.tok_embd.ty != GgmlType::IQ4_NL || ne % 32 != 0
            || envv("QWEN4_EMBED_DECODE_GPU").as_deref() == Some("0")
        {
            return false;
        }
        let rb = self.tok_embd.rb;
        let h = r.h_res.get() as *mut u8;
        for (i, &token) in tokens.iter().enumerate() {
            let start = token as usize * rb;
            let row = &self.tok_embd.data[start..start + rb];
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), h.add(i * rb), rb) };
        }
        let (mut src, mut dst, mut ne_i, mut hc_i, mut t_i) = (r.d_res, out, ne as i32, streams as i32, t as i32);
        self.rl(r.f.embed_iq4nl, (((ne * t + 255) / 256) as u32, 1, 1), 256,
            &mut [cp(&mut src), cp(&mut dst), cp(&mut ne_i), cp(&mut hc_i), cp(&mut t_i)]);
        true
    }

    /// Drafts a speculative step: `--mtp-drafts N` with `QWEN4_MTP_DRAFTS` overriding it, 1 to 7, 1 by default (issue #120).
    /// The ceiling of a request's `spec.drafts` on the server, which can only lower it.
    pub fn mtp_drafts(&self) -> usize {
        mtp_drafts_n()
    }

    /// Whether the MTP block is loaded: without it no step drafts, whatever `--mtp-drafts` says.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// MTP head: for i in 0..t, inputs (trunk residual h at hm row `h_row0 + i`, embedding of next[i]) at MTP cell pos0+i.
    /// Returns the logits of the last row when `want`.
    pub fn mtp_forward(&self, st: &mut State, next: &[i32], h_row0: usize, pos0: usize, want: bool) -> Result<Option<Vec<f32>>, String> {
        self.mtp_forward_seed(st, next, h_row0, pos0, want, false)
    }

    /// `mtp_forward` with the chained draft of issue #120: `h_row0 == MTP_SEED_ROW` takes the seed row from the block's
    /// own output buffer, and `chain` keeps this call's head-normed output row there as the next draft's seed.
    fn mtp_forward_seed(&self, st: &mut State, next: &[i32], h_row0: usize, pos0: usize, want: bool, chain: bool) -> Result<Option<Vec<f32>>, String> {
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let mt = self.mtp.as_ref().ok_or("model has no MTP layer")?;
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        let (ne, hcd, t) = (hp.n_embd, HC * hp.n_embd, next.len());
        let (en, hn, headn) = r.m_norms.as_ref().unwrap();
        let gl = &r.layers[hp.n_layer];
        let chained = h_row0 == MTP_SEED_ROW || chain;
        if chained && r.mtp_seed.bytes < hcd * 4 {
            return Err("a chained MTP draft needs --mtp-drafts of 2 or more".into());
        }
        let gt = if want && t <= HYB_ROWS { gt_draft_begin(&g.cu, hp) } else { None }; // a draft of a decode window
        if !self.r_decode_embed_raw(r, next, 1, r.me.ptr) {
            let hres = r.h_res.get();
            let mut emb = vec![0.0; ne];
            for (c, &tk) in next.iter().enumerate() {
                self.tok_embd.row(tk as usize, &mut emb);
                unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), hres.add(c * ne), ne) };
            }
            g.cu.htod_async(r.me.ptr, unsafe { std::slice::from_raw_parts(hres as *const u8, t * ne * 4) }, g.cu.st_main)?;
        }
        let hrows = if h_row0 == MTP_SEED_ROW { r.mtp_seed.ptr } else { r.hm.ptr + (h_row0 * hcd * 4) as u64 };
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
            (r.me.ptr, hrows, en.ptr, hn.ptr, r.mx.ptr, r.mxq.ptr, ne as i32, HC as i32, hp.eps);
        self.rl(r.f.mtp_in, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
        self.rmv(&mt.eh, r.mx.ptr, r.mxq.ptr, r.res.ptr, t * HC); // per stream: eh_proj([e ; h_s]) -> the MTP residual
        let l = &mt.layer;
        self.r_norm(r, r.res.ptr, gl.hc_attn_norm.ptr, t);
        self.r_hc_mix(r, &l.hc_attn, t);
        self.r_attn(r, l, gl, pos0, t)?;
        self.r_post_norm(r, gl.hc_ffn_norm.ptr, t);
        self.r_hc_mix(r, &l.hc_ffn, t);
        self.r_moe(r, hp.n_layer, l, gl, t, pos0);
        self.r_moe_post_norm(r, 0, t);
        st.mtp_pos = pos0 + t;
        if !want {
            g.cu.sync()?;
            return Ok(None);
        }
        self.r_norm(r, r.res.ptr + ((t - 1) * hcd * 4) as u64, headn.ptr, 1);
        if chain {
            // the seed of the next chained draft: this row after its head norm, which the next call's hnorm takes again
            // (the reference's forward_mtp does the same with its seeds)
            g.cu.dtod_async(r.mtp_seed.ptr, r.xn.ptr, hcd * 4, g.cu.st_main)?;
        }
        self.r_hc_mix(r, &mt.head, 1);
        // drafts score the first 32768 ids (QWEN4_DRAFT_VOCAB, 0 = all): draft 3.2 -> 2.2 ms, same output
        let nv: usize = match envv("QWEN4_DRAFT_VOCAB").and_then(|v| v.parse().ok()).unwrap_or(32768usize) { 0 => self.output.n_out, v => v };
        let out = self.head_logits_n(r, 1, nv);
        if let Some(t0) = gt { gt_draft_end(&g.cu, t, t0); }
        out
    }

    /// Prefill side of the MTP head: MTP KV cells pos0..pos0+t from trunk residuals at device address `h` (t rows)
    /// and the next tokens. The prompt's MTP outputs are not used, so its MoE and head are skipped.
    pub fn mtp_fill(&self, st: &mut State, next: &[i32], h: u64, pos0: usize) -> Result<(), String> {
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let mt = self.mtp.as_ref().ok_or("model has no MTP layer")?;
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        let (ne, t) = (hp.n_embd, next.len());
        if t == 0 { return Ok(()); }
        let (en, hn, _) = r.m_norms.as_ref().unwrap();
        let gl = &r.layers[hp.n_layer];
        g.cu.sync()?; // the pinned staging buffer is reused
        let hres = r.h_res.get();
        if self.tok_embd.ty == GgmlType::IQ4_NL && ne % 32 == 0 {
            let rb = self.tok_embd.rb;
            for (c, &tk) in next.iter().enumerate() {
                let row = &self.tok_embd.data[tk as usize * rb..(tk as usize + 1) * rb];
                unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), (hres as *mut u8).add(c * rb), rb) };
            }
            g.cu.htod_async(r.gate.ptr, unsafe { std::slice::from_raw_parts(hres as *const u8, t * rb) }, g.cu.st_main)?;
            let (mut x0, mut x1, mut x2, mut x3, mut x4) = (r.gate.ptr, r.me.ptr, ne as i32, 1i32, t as i32);
            self.rl(r.f.embed_iq4nl, (((t * ne + 255) / 256).min(4096) as u32, 1, 1), 256, &mut [cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4)]);
        } else {
            let mut emb = vec![0.0; ne];
            for (c, &tk) in next.iter().enumerate() {
                self.tok_embd.row(tk as usize, &mut emb);
                unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), hres.add(c * ne), ne) };
            }
            g.cu.htod_async(r.me.ptr, unsafe { std::slice::from_raw_parts(hres as *const u8, t * ne * 4) }, g.cu.st_main)?;
        }
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
            (r.me.ptr, h, en.ptr, hn.ptr, r.mx.ptr, r.mxq.ptr, ne as i32, HC as i32, hp.eps);
        self.rl(r.f.mtp_in, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
        self.rmv(&mt.eh, r.mx.ptr, r.mxq.ptr, r.res.ptr, t * HC);
        let l = &mt.layer;
        self.r_norm(r, r.res.ptr, gl.hc_attn_norm.ptr, t);
        self.r_hc_mix(r, &l.hc_attn, t);
        self.r_attn(r, l, gl, pos0, t)?;
        st.mtp_pos = pos0 + t;
        Ok(())
    }

    /// Forget the previous conversation (server mode): recurrent and convolution states, PLE history, indexer
    /// working buffers and the VRAM block-cache tables. K/V cells are overwritten from position 0 by the next prefill.
    pub fn reset_state(&self) -> Result<(), String> {
        self.clear_live_session();
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().unwrap();
        let api = &g.cu.api;
        let fill = |p: u64, n: usize, v: u8| -> Result<(), String> {
            if n > 0 { unsafe { api.ck((api.cu_memset_d8_async)(p, v, n, g.cu.st_main), "reset")? } }
            Ok(())
        };
        for gl in &r.layers {
            match &gl.mix {
                GMix::Gdn { st, s, .. } => {
                    fill(st.primary.ptr, st.primary.bytes, 0)?;
                    if let Some(sp) = st.spare.as_ref() { fill(sp.ptr, sp.bytes, 0)?; }
                    st.use_spare.store(false, std::sync::atomic::Ordering::Relaxed);
                    fill(s.ptr, s.bytes, 0)?;
                }
                GMix::Attn { rk, pk, kvc, .. } => {
                    fill(rk.ptr, rk.bytes, 0)?;
                    if let KvStore::Vram(g) = pk {
                        fill(g.ptr, g.bytes, 0)?;
                    }
                    if let Some(kv) = kvc {
                        fill(kv.btab.ptr, kv.btab.bytes, 0xFF)?;
                        fill(kv.sown.ptr, kv.sown.bytes, 0xFF)?;
                    }
                }
            }
        }
        if let Some(t) = r.ple.as_ref() {
            fill(t.9.ptr, t.9.bytes, 0)?;
            fill(t.10.ptr, t.10.bytes, 0)?;
        }
        g.cu.sync()?;
        let base_cells = kv_first_cells().min(r.max_ctx);
        let shrunk = if r.kv_host && r.kv_cells.load(std::sync::atomic::Ordering::Relaxed) > base_cells {
            self.kv_shrink_to(base_cells)?;
            true
        } else {
            false
        };
        if !shrunk {
            for gl in &r.layers {
                if let GMix::Attn { pk: KvStore::Host { bytes, pinned, .. }, .. } = &gl.mix {
                    let nb = bytes.load(std::sync::atomic::Ordering::Relaxed);
                    let p = *pinned.lock().unwrap();
                    unsafe { std::ptr::write_bytes(p as *mut u8, 0, nb); }
                }
            }
        }
        Ok(())
    }

    /// One speculative step with chained drafts (issue #120, the shape of the reference's `spec_step`): `x` is the
    /// certain token at `st.pos`, `d1` the draft of the step before, and the block drafts d2..k one after another from
    /// its own head-normed output row. The window [x, d1..dk] goes through the main model once, k + 1 rows; row i's
    /// logits check draft i, the first rejection ends the acceptance, and the state returns to the row the window keeps:
    /// from its snapshots, or with QWEN4_COMMIT by running the kept rows again (`commit_rows`). `budget` is how many
    /// tokens may still be generated.
    fn mtp_step(&self, st: &mut State, x: i32, d1: i32, dmax: usize, budget: usize, p_min: f32, sp: &Sampling,
                cnt: &mut Option<Counts>, rng: &mut Rng, stats: &mut MtpStats) -> Result<MtpStep, String> {
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let hp = &self.hp;
        let hcd = HC * hp.n_embd;
        let p0 = st.pos; // the main position of x: the window is x at p0, d1..dk at p0 + 1..=p0 + k
        // k: the setting, the tokens still allowed (x is one of them) and the cells the context has room for
        let k0 = dmax.min(budget.saturating_sub(1)).min(r.max_ctx.saturating_sub(p0 + 1)).min(SNAP_ROWS_MAX);
        if k0 == 0 {
            return Ok(MtpStep { emit: vec![x], next_x: x, next_d: d1, stop: true });
        }
        // drafts 2..: the block over the draft before, seeded by its own output at the row before, one cell further on
        // (the first draft's call put x at cell p0 - 1, so draft 2 goes to p0 and the chain keeps counting)
        let mut drafts = Vec::with_capacity(k0);
        drafts.push(d1);
        let td = Instant::now();
        while drafts.len() < k0 {
            let i = drafts.len();
            let dl = self.mtp_forward_seed(st, &[drafts[i - 1]], MTP_SEED_ROW, p0 + i - 1, true, true)?.ok_or("a chained MTP draft gave no logits")?;
            if p_min > 0.0 && top1_prob(&dl) < p_min {
                break; // too uncertain a draft: the chain ends before it (llama.cpp's p_min)
            }
            drafts.push(cands(&dl, 1).0[0] as i32);
        }
        stats.t_draft += td.elapsed().as_secs_f64();
        let k = drafts.len();
        // the window through the main model once, every row's logits, the recurrent state kept a row
        let tv = Instant::now();
        let mut window = Vec::with_capacity(k + 1);
        window.push(x);
        window.extend_from_slice(&drafts);
        st.snap_rows = k;
        self.step_fast2(st, &window, false, false, true)?;
        // the head projection reads r.mixed, whose buffer holds four rows: walk the window four rows at a time
        let mut lg: Vec<f32> = Vec::new();
        let mut w = 0usize;
        let mut row0 = 0usize;
        while row0 <= k {
            let nl = (k + 1 - row0).min(4);
            self.r_norm(r, r.res.ptr + (row0 * hcd * 4) as u64, r.head_norm.ptr, nl);
            self.r_hc_mix(r, &self.head, nl);
            let part = self.head_logits(r, nl)?.ok_or("the verify pass gave no logits")?;
            if w == 0 {
                w = part.len() / nl;
            }
            lg.extend_from_slice(&part);
            row0 += nl;
        }
        self.gt_step_read(k + 1, tv);
        stats.t_verify += tv.elapsed().as_secs_f64();
        stats.steps += 1;
        // acceptance position by position, the penalties' context ending at each row's own token
        let (a, y) = window_accept(&lg, w, &drafts, sp, &st.tokens, cnt, rng);
        stats.accepted += a;
        stats.drafted += if a < k { a + 1 } else { k };
        for i in 0..=a.min(k - 1) {
            stats.by_pos[i].0 += 1;
            if i < a {
                stats.by_pos[i].1 += 1;
            }
        }
        let next_x = match y {
            Some(y) => y,
            None => sample(&lg[k * w..(k + 1) * w], sp, &st.tokens, cnt, rng),
        };
        // a rejected draft is undone: the snapshot of the row the window keeps, or with QWEN4_COMMIT the kept rows run
        // again from the state before the window. Every draft after the rejection was sampled for nothing.
        let tr = Instant::now();
        if a < k {
            self.rollback_rows(st, k - a)?;
            stats.commits += 1;
            stats.commit_rows += a + 1;
        }
        stats.t_rollback += tr.elapsed().as_secs_f64();
        // the next step's first draft: the block over the accepted drafts and the next certain token, seeded by the
        // window's own trunk residuals, which also gives the chain's next seed row
        let td = Instant::now();
        let mut tail = Vec::with_capacity(a + 1);
        tail.extend_from_slice(&drafts[..a]);
        tail.push(next_x);
        let dl = self.mtp_forward_seed(st, &tail, 0, p0, true, true)?.ok_or("the next MTP draft gave no logits")?;
        stats.t_draft += td.elapsed().as_secs_f64();
        let mut emit = Vec::with_capacity(a + 1);
        emit.push(x);
        emit.extend_from_slice(&drafts[..a]);
        Ok(MtpStep { emit, next_x, next_d: cands(&dl, 1).0[0] as i32, stop: false })
    }

    /// The generation loop of a chained draft (issue #120, `--mtp-drafts` 2 to 7), shared by the server and the command
    /// line: `on_tok` gets every committed token in order and returns false to stop (client gone), `n_gen` caps the
    /// count, `dmax` the drafts a step may chain (the process's `--mtp-drafts`, or a request's lower `spec.drafts` on
    /// the server). Returns the tokens `on_tok` saw and the counters, and prints the `MTP:` line of the run.
    fn mtp_chain_generate(&self, st: &mut State, logits: &[f32], last_len: usize, n_prompt: usize, n_gen: usize,
                          stop: &[i32], p_min: f32, dmax: usize, sp: &Sampling, cnt: &mut Option<Counts>, rng: &mut Rng,
                          on_tok: &mut dyn FnMut(i32) -> bool) -> Result<(usize, MtpStats, usize), String> {
        // a request can only lower the count: the snapshot rows of a step are allocated at load for the process value
        // (`--mtp-drafts`), and a longer draft would write past them. The server refuses more; this holds for every caller.
        let dmax = dmax.min(mtp_drafts_n());
        let mut stats = MtpStats::new(dmax);
        let mut x = sample(logits, sp, &st.tokens, cnt, rng);
        // the first draft as the one-draft path makes it: the block over x, seeded by the trunk residual below it
        let dl = self.mtp_forward_seed(st, &[x], last_len - 1, n_prompt - 1, true, true)?.ok_or("the first MTP draft gave no logits")?;
        let mut d = cands(&dl, 1).0[0] as i32;
        let mut n = 0usize;
        let mut last_hm_row = last_len.saturating_sub(1);
        while n < n_gen {
            if stop.contains(&x) {
                break;
            }
            if n + 1 >= n_gen {
                // no room for a draft: this is the last token of the run
                n += 1;
                on_tok(x);
                break;
            }
            let step = self.mtp_step(st, x, d, dmax, n_gen - n, p_min, sp, cnt, rng, &mut stats)?;
            let mut emitted_in_step = 0usize;
            let mut done = false;
            for &t in &step.emit {
                if stop.contains(&t) {
                    done = true;
                    break;
                }
                n += 1;
                emitted_in_step += 1;
                if !on_tok(t) || n >= n_gen {
                    done = true;
                    break;
                }
            }
            if emitted_in_step > 0 {
                last_hm_row = emitted_in_step - 1;
            }
            if done || step.stop {
                break;
            }
            x = step.next_x;
            d = step.next_d;
        }
        eprintln!("[qwen4] MTP: {} of {} drafts accepted ({:.1}%); verify {:.1} ms/step, draft {:.1} ms/step; drafts a step {}; by position: {}; rollback {:.1} ms/step{}{}",
            stats.accepted, stats.drafted, 100.0 * stats.accepted as f64 / stats.drafted.max(1) as f64,
            1e3 * stats.t_verify / stats.steps.max(1) as f64, 1e3 * stats.t_draft / stats.steps.max(1) as f64,
            dmax, mtp_pos_line(&stats.by_pos), 1e3 * stats.t_rollback / stats.steps.max(1) as f64,
            if p_min > 0.0 { format!("; early stop p_min {:.2}", p_min) } else { String::new() }, mtp_commit_line(commit_on(), &stats));
        Ok((n, stats, last_hm_row))
    }

    /// One server request: fresh state, prefill `ids`, then up to `n_gen` tokens (MTP speculative decoding when
    /// `use_mtp`). `sp` carries the sampling controls of the request; the penalties read the context from `st.tokens`.
    /// `drafts` is what a step of this request may chain: the process's `--mtp-drafts`, or the request's lower
    /// `"spec": {"drafts": N}` (issue #120; from 2 on it is the chained loop, 1 the one-draft path).
    /// `on_tok` gets each token and returns false to stop (client gone). Returns (prompt tokens,
    /// generated, prefill s, decode s, drafts accepted, drafts).
    pub fn serve_generate(&self, ids: &[i32], n_gen: usize, sp: &Sampling, seed: u64, use_mtp: bool, drafts: usize, chunk: usize,
                          kv_restore: Option<(State, usize, Option<Vec<f32>>)>, on_prompt_end: &mut dyn FnMut(&State, Option<&Vec<f32>>),
                          stop: &[i32], on_tok: &mut dyn FnMut(i32) -> bool) -> Result<(usize, usize, f32, f32, usize, usize), String> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        PREFILL_TOTAL.store(ids.len(), std::sync::atomic::Ordering::Relaxed);
        PREFILL_POS.store(0, std::sync::atomic::Ordering::Relaxed);
        PREFILL_TOK_S_X10.store(0, std::sync::atomic::Ordering::Relaxed);
        PREFILL_RESTORED.store(0, std::sync::atomic::Ordering::Relaxed);
        // the routing trace (QWEN4_TRACE) is this request, prompt chunks (`p`) and decode steps (`d`)
        if let Some(tr) = crate::qwen4_trace::get() { tr.begin(ids.len()); }
        // a penalty reaches tokens the compact top-K row does not carry, and a top_k above TOPK needs more candidates
        // than it holds: this request gets the whole row (the guard clears the flag on every return path)
        let _full = FullRow::set(sp.penalises() || sp.top_k > TOPK);
        gt_decode(false); // this request's prefill is not decode, and a step the last request left open is closed
        let use_mtp = use_mtp && self.mtp.is_some();
        let tp = Instant::now();
        let mut logits = None;
        let mut last_len = 0usize;
        // Disk-cache resume precedence: the caller's whole-state manifest restore first (it carries
        // saved logits, so it can resume a whole prompt), then during-prefill chunk checkpoints
        // (env off by default; chunk loads run against the prompt minus its last token so a full
        // restore still leaves a tail to prefill for the logits).
        let kv_dir = kv_disk_dir();
        let mut restored = 0usize;
        let mut restored_logits: Option<Vec<f32>> = None;
        let disk_restored = kv_restore.as_ref().map(|(_, n, _)| *n).unwrap_or(0);
        let live_hit = self.try_live_prefix_resume(ids, disk_restored)?;
        let mut st = if let Some((rst, nrest, tier)) = live_hit {
            restored = nrest;
            LIVE_PREFIX_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            LIVE_PREFIX_TOKENS_SAVED.fetch_add(nrest as u64, std::sync::atomic::Ordering::Relaxed);
            eprintln!("[qwen4] {} prefix hit: reused {} of {} prompt tokens (prefill {} new)", tier, nrest, ids.len(), ids.len() - nrest);
            rst
        } else {
            match kv_restore {
                Some((rst, nrest, rlog)) if nrest > 0 && nrest <= ids.len() && (nrest < ids.len() || rlog.is_some()) => {
                    restored = nrest;
                    restored_logits = rlog;
                    rst
                }
                _ => {
                    self.reset_state()?;
                    let mut fresh = State::new(self);
                    if let Some(dir) = &kv_dir {
                        // load against the prompt minus its last token: chunks carry no logits, so a
                        // whole-prompt restore must leave a tail to prefill (discarding a full restore
                        // re-prefills everything — minutes of identical chunk rewrites on a 400K prompt)
                        let upto = if ids.len() > 1 { ids.len() - 1 } else { ids.len() };
                        restored = self.prompt_cache_load_chunks(&mut fresh, dir, &ids[..upto]);
                        if restored == ids.len() && restored > 0 {
                            fresh = State::new(self);
                            restored = 0;
                        }
                    }
                    fresh
                }
            }
        };
        let rest: &[i32] = &ids[restored..];
        PREFILL_RESTORED.store(restored, std::sync::atomic::Ordering::Relaxed);
        PREFILL_POS.store(restored, std::sync::atomic::Ordering::Relaxed);
        if use_mtp && restored > 0 && !rest.is_empty() {
            // Fill the single seam MTP cell (h_{restored - 1}, ids[restored]) before prefilling the suffix.
            self.mtp_forward(&mut st, &[rest[0]], 0, restored - 1, false)?;
        }
        // layer-major from 256 tokens (QWEN4_SERVE_LM): the chunked path copies missed experts synchronously
        let lm_min: usize = envv("QWEN4_SERVE_LM").and_then(|v| v.parse().ok()).unwrap_or(256);
        let use_lm = if rest.len() >= lm_min && envv("QWEN4_NO_LM").is_none() {
            match self.can_prefill_lm(rest.len()) {
                None => true,
                Some((have, need)) => {
                    eprintln!("[qwen4] expert cache ({:.2} GB) too small for layer-major prefill (needs >= {:.2} GB); falling back to chunked prefill", have as f64 / 1e9, need as f64 / 1e9);
                    false
                }
            }
        } else {
            false
        };
        if use_lm {
            logits = self.prefill_lm2(&mut st, rest, true, use_mtp)?;
            last_len = 1;
        } else {
            let chunks: Vec<&[i32]> = rest.chunks(chunk.max(1)).collect();
            let mut c0 = restored;
            let mut ckpt_last = restored;
            let mut ckpt_logged = false;
            for (k, ch) in chunks.iter().enumerate() {
                logits = self.step_fast(&mut st, ch, k + 1 == chunks.len())?;
                if use_mtp {
                    let next: Vec<i32> = ids[c0 + 1..(c0 + ch.len() + 1).min(ids.len())].to_vec();
                    if !next.is_empty() { self.mtp_forward(&mut st, &next, 0, c0, false)?; }
                }
                c0 += ch.len();
                PREFILL_POS.store(c0, std::sync::atomic::Ordering::Relaxed);
                let done_new = c0.saturating_sub(restored);
                let dt_s = tp.elapsed().as_secs_f64();
                if dt_s >= 0.05 && done_new > 0 {
                    PREFILL_TOK_S_X10.store(((done_new as f64 / dt_s) * 10.0) as u64, std::sync::atomic::Ordering::Relaxed);
                }
                last_len = ch.len();
                // same boundary rule as the layer-major loop; never fails the prefill
                if let Some(dir) = &kv_dir {
                    if kvck_due(st.pos, ckpt_last) {
                        match self.prompt_cache_append_chunk(&st, dir, ckpt_last, st.pos) {
                            Ok(()) => ckpt_last = st.pos,
                            Err(e) => {
                                if !ckpt_logged {
                                    ckpt_logged = true;
                                    eprintln!("[qwen4] kv chunk checkpoint failed (prefill continues): {}", e);
                                }
                            }
                        }
                    }
                }
            }
        }
        if rest.is_empty() { last_len = 1; }
        let mut logits = logits.or(restored_logits.take()).ok_or("prefill gave no logits")?;
        let prefill_s = tp.elapsed().as_secs_f32();
        if last_len > 1 && self.mtp.is_some() {
            self.copy_hm_row_to0(last_len - 1)?;
            last_len = 1;
        }
        let prompt_snap = if st.pos >= 256 && self.gpu.as_ref().map(|g| g.ram_limit_bytes == 0 || g.ram_limit_bytes >= 8_000_000_000).unwrap_or(false) {
            self.capture_prompt_snap(&st).ok()
        } else {
            None
        };
        if restored < ids.len() {
            on_prompt_end(&st, Some(&logits));
        }
        gt_decode(true); // from here the steps are decode
        let td = Instant::now();
        let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1);
        let argmax = |v: &[f32]| cands(v, 1).0[0] as i32;
        // the request's penalty counts; built on the first penalised token, so nothing is allocated at the defaults
        let mut cnt: Option<Counts> = None;
        let (mut n, mut accepted, mut drafted) = (0usize, 0usize, 0usize);
        let mut last_hm_row = 0usize;
        if use_mtp && drafts >= 2 {
            // issue #120: chained drafts, the same method the command line calls; one step is `mtp_step`
            let (nn, stt, lhm) = self.mtp_chain_generate(&mut st, &logits, last_len, ids.len(), n_gen, stop, mtp_pmin(), drafts, sp, &mut cnt, &mut rng, on_tok)?;
            n = nn;
            accepted = stt.accepted;
            drafted = stt.drafted;
            last_hm_row = lhm;
        } else if use_mtp {
            let mut x = sample(&logits, sp, &st.tokens, &mut cnt, &mut rng);
            let dl = self.mtp_forward(&mut st, &[x], last_len - 1, ids.len() - 1, true)?.unwrap();
            let mut d = argmax(&dl);
            while n < n_gen && !stop.contains(&x) {
                n += 1;
                if !on_tok(x) || n >= n_gen { break; }
                let lg = self.step_fast2(&mut st, &[x, d], true, true, true)?.unwrap();
                let nv = lg.len() / 2;
                let (l0, l1) = lg.split_at(nv);
                // the prefix that produced l0 ends at x: the draft d is in st.tokens but not in that prefix
                let (ok, y) = spec_accept(l0, d, sp, &st.tokens[..st.tokens.len() - 1], &mut cnt, &mut rng);
                drafted += 1;
                if ok {
                    last_hm_row = 1;
                    accepted += 1;
                    if stop.contains(&d) { break; }
                    n += 1;
                    if !on_tok(d) || n >= n_gen { break; }
                    let x2 = sample(l1, sp, &st.tokens, &mut cnt, &mut rng);
                    let p2 = st.pos - 2;
                    let dl = self.mtp_forward(&mut st, &[d, x2], 0, p2, true)?.unwrap();
                    x = x2;
                    d = argmax(&dl);
                } else {
                    last_hm_row = 0;
                    self.rollback1(&mut st)?;
                    let p1 = st.pos - 1;
                    let dl = self.mtp_forward(&mut st, &[y], 0, p1, true)?.unwrap();
                    x = y;
                    d = argmax(&dl);
                }
            }
        } else {
            while n < n_gen {
                let id = sample(&logits, sp, &st.tokens, &mut cnt, &mut rng);
                if stop.contains(&id) { break; }
                n += 1;
                if !on_tok(id) || n >= n_gen { break; }
                logits = self.step_fast(&mut st, &[id], true)?.unwrap();
                last_hm_row = 0;
            }
        }
        if st.pos > 0 {
            if last_hm_row > 0 && self.mtp.is_some() {
                let _ = self.copy_hm_row_to0(last_hm_row);
            }
            let hm_last = self.read_hm_row(0).unwrap_or_default();
            *self.live_session.lock().unwrap() = Some(LiveSession {
                tokens: st.tokens.clone(),
                pos: st.pos,
                mtp_pos: st.mtp_pos,
                hm_last,
                prompt_snap,
                flushed_to_disk: false,
            });
        }
        gt_report();
        let dt = td.elapsed().as_secs_f32();
        if let Some(tr) = crate::qwen4_trace::get() { tr.flush(); } // the end of the request
        Ok((ids.len(), n, prefill_s, dt, accepted, drafted))
    }

    /// Undo the last token of a 2-token verify pass: recurrent state from the snapshots, one position back. With
    /// QWEN4_COMMIT that is the commit of the window's first row (`commit_rows`).
    pub fn rollback1(&self, st: &mut State) -> Result<(), String> {
        if commit_on() {
            return self.commit_rows(st, 1, 2);
        }
        self.rollback_to(st, 0, 1)
    }

    /// Undo `r` tokens of a verify window of `State::snap_rows` drafts: the recurrent state of the window's row
    /// `snap_rows - r` (the last row the window keeps) back into the live state, and `r` positions off the state.
    /// One snapshot a row means no replay through the model; `rollback1` is the one-row case (issue #120). With
    /// QWEN4_COMMIT the window kept its state before its first row: the k + 1 - r rows that stay are a commit.
    pub fn rollback_rows(&self, st: &mut State, r: usize) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let k = st.snap_rows.clamp(1, SNAP_ROWS_MAX);
        if r > k {
            return Err(format!("rollback {} rows of a {}-row verify window", r, k));
        }
        if commit_on() {
            return self.commit_rows(st, k + 1 - r, k + 1);
        }
        self.rollback_to(st, k - r, r)
    }

    /// The commit of a verify window (`QWEN4_COMMIT`, the reference's `commit(n_keep)`): the window ran `rows` rows on
    /// the live state and kept the state before its first row in snapshot slot 0. `keep` rows stay. All of them: the
    /// live state is already theirs. Fewer: slot 0 goes back into the live state and `rows - keep` positions off it,
    /// then the conv and the recurrence run again over rows 0..keep of every recurrent layer, and the PLE history over
    /// the same rows, from the rows the pass kept (`Resident::keep`, the PLE's own buffers): the pass's kernels on the
    /// pass's inputs, so the state is the pass's own after row keep - 1, bit for bit. All of it is queued behind the
    /// pass on the main stream, and the next draft call queues behind it.
    fn commit_rows(&self, st: &mut State, keep: usize, rows: usize) -> Result<(), String> {
        let Some((_, n)) = commit_replay(rows, keep) else { return Ok(()) };
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let hp = &self.hp;
        self.rollback_to(st, 0, rows - keep)?;
        for il in 0..hp.n_layer {
            if !hp.recr[il] {
                continue;
            }
            let (conv, dt, a, norm, cs, s) = match &r.layers[il].mix { GMix::Gdn { conv, dt, a, norm, st, s } => (conv, dt, a, norm, st, s), _ => unreachable!() };
            let nq = self.layers[il].cat_mix.n_out;
            let qk = self.keep_ptr(r, il);
            self.rl_gdn_conv(qk, nq, conv, cs.current().ptr, n, 0, 0);
            self.rl_gdn_rec(qk, nq, dt, a, norm, s.ptr, n, 0, 0);
        }
        if let Some((_, _, value, pg, pmv, _, _, ncw, convw, hist, _)) = r.ple.as_ref() {
            // the history over the same rows; the kernel's add to the residual lands in scratch (the pass's rows are spent)
            let (ne, hcd) = (hp.n_embd, HC * hp.n_embd);
            let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (r.gate.ptr, value.ptr, pg.ptr, pmv.ptr, ncw.ptr, convw.ptr, hist.ptr);
            let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7) = (ne as i32, HC as i32, hp.ple_conv as i32, hp.ple_ngram as i32, n as i32, hp.eps, 0u64, 0);
            self.rl(r.f.ple_apply, (((hcd + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6),
                cp(&mut c0), cp(&mut c1), cp(&mut c2), cp(&mut c3), cp(&mut c4), cp(&mut c5), cp(&mut c6), cp(&mut c7)]);
        }
        if let Some(slot) = check_slot(roll_mode(), keep) {
            self.commit_check(slot)?;
        }
        Ok(())
    }

    /// The check's reference (`QWEN4_COMMIT_CHECK`): the live state as it is now, the state before the window, copied
    /// into snapshot slot 0 of every recurrent layer and of the PLE history. Queued ahead of the pass's layers on the
    /// main stream; without the check the kernels write slot 0 themselves as they start.
    fn snap_pre_pass(&self) -> Result<(), String> {
        let r = self.res_gpu.as_ref().unwrap();
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        let (d, nv) = (hp.ssm_state, hp.ssm_vheads);
        let ch = d * (2 * hp.ssm_groups + nv);
        for il in 0..hp.n_layer {
            if let GMix::Gdn { st: cs, s, .. } = &r.layers[il].mix {
                g.cu.dtod_async(r.layers[il].snap_st.ptr, cs.current().ptr, 3 * ch * 4, g.cu.st_main)?;
                g.cu.dtod_async(r.layers[il].snap_s.ptr, s.ptr, nv * d * d * 4, g.cu.st_main)?;
            }
        }
        if let Some((.., hist, hsnap)) = r.ple.as_ref() {
            g.cu.dtod_async(hsnap.ptr, hist.ptr, hist.bytes.min(hsnap.bytes), g.cu.st_main)?;
        }
        Ok(())
    }

    /// The check of a commit (`QWEN4_COMMIT_CHECK`): the live state the replay left against snapshot `slot`, the state
    /// the pass wrote after the last kept row, word for word, on the host. The first differing commits are printed as
    /// they happen; the run's line has the counts.
    fn commit_check(&self, slot: usize) -> Result<(), String> {
        let r = self.res_gpu.as_ref().unwrap();
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        let (d, nv) = (hp.ssm_state, hp.ssm_vheads);
        let ch = d * (2 * hp.ssm_groups + nv);
        let mut parts: Vec<(String, u64, u64, usize)> = Vec::new();
        for il in 0..hp.n_layer {
            if let GMix::Gdn { st: cs, s, .. } = &r.layers[il].mix {
                parts.push((format!("layer {il}, conv history"), cs.current().ptr, r.layers[il].snap_st.ptr + (slot * 3 * ch * 4) as u64, 3 * ch * 4));
                parts.push((format!("layer {il}, recurrent state"), s.ptr, r.layers[il].snap_s.ptr + (slot * nv * d * d * 4) as u64, nv * d * d * 4));
            }
        }
        if let Some((.., hist, hsnap)) = r.ple.as_ref() {
            let row = hist.bytes.min(hsnap.bytes);
            parts.push(("PLE history".to_string(), hist.ptr, hsnap.ptr + (slot * row) as u64, row));
        }
        let (mut words, mut differing, mut first) = (0usize, 0usize, None::<String>);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (name, live, snap, bytes) in parts {
            a.resize(bytes, 0);
            b.resize(bytes, 0);
            g.cu.dtoh(&mut a, live)?;
            g.cu.dtoh(&mut b, snap)?;
            for (i, (x, y)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
                words += 1;
                if x != y {
                    differing += 1;
                    if first.is_none() {
                        let f = |v: &[u8]| f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                        first = Some(format!("{name}, word {i} of {}: {:.9e} replayed against {:.9e} in the snapshot", bytes / 4, f(x), f(y)));
                    }
                }
            }
        }
        CHECK_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if differing > 0 {
            CHECK_DIFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if CHECK_PRINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                eprintln!("[qwen4] QWEN4_COMMIT_CHECK: a commit differs from its snapshot: {} of {words} words, the first: {}",
                    differing, first.unwrap_or_default());
            }
        }
        Ok(())
    }

    /// Copy snapshot `slot` back into the live recurrent state and take `drop` rows off the position and the tokens.
    fn rollback_to(&self, st: &mut State, slot: usize, drop: usize) -> Result<(), String> {
        let r = self.res_gpu.as_ref().unwrap();
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        let d = hp.ssm_state;
        let ch = d * (2 * hp.ssm_groups + hp.ssm_vheads);
        let (st_row, s_row) = (3 * ch * 4, hp.ssm_vheads * d * d * 4);
        for il in 0..hp.n_layer {
            if let GMix::Gdn { st: cs, s, .. } = &r.layers[il].mix {
                g.cu.dtod_async(cs.current().ptr, r.layers[il].snap_st.ptr + (slot * st_row) as u64, st_row, g.cu.st_main)?;
                g.cu.dtod_async(s.ptr, r.layers[il].snap_s.ptr + (slot * s_row) as u64, s_row, g.cu.st_main)?;
            }
        }
        if let Some((_, _, _, _, _, _, _, _, _, hist, hsnap)) = r.ple.as_ref() {
            let row = hist.bytes.min(hsnap.bytes); // one history row-set: `hist` itself
            g.cu.dtod_async(hist.ptr, hsnap.ptr + (slot * row) as u64, row, g.cu.st_main)?;
        }
        st.pos -= drop;
        st.tokens.truncate(st.tokens.len().saturating_sub(drop));
        Ok(())
    }

    fn r_norm(&self, r: &Resident, res: u64, norm: u64, t: usize) {
        let ne = self.hp.n_embd;
        let (mut pres, mut pw, mut pxn, mut ine, mut ihc, mut eps) = (res, norm, r.xn.ptr, ne as i32, HC as i32, self.hp.eps);
        self.rl(r.f.hc_norm, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut pres), cp(&mut pw), cp(&mut pxn), cp(&mut ine), cp(&mut ihc), cp(&mut eps), cp(&mut 0u64)]);
    }

    /// Lazy xn (prefill): the norm kernels store 1/rms per (token, stream) in r.rstd instead of writing xn, and the
    /// HC down-projection's loader and the up/mix epilogue form xn = (res * inv) * w themselves (bit-identical).
    fn xn_lazy(&self, w: &HcW, t: usize) -> bool {
        t >= 32 && HC == 4 && hc_perm() && w.down.dev_ty == Q8R && w.up.dev_ty == Q8R && w.down.n_in % 32 == 0
            && (HC * self.hp.n_embd) % 128 == 0 && envv("QWEN4_XN_EAGER").is_none() && envv("QWEN4_NO_GEMM").is_none() && envv("QWEN4_NO_Q8RH").is_none()
    }
    fn r_norm_lazy(&self, r: &Resident, res: u64, norm: u64, t: usize) {
        let ne = self.hp.n_embd;
        let (mut pres, mut pw, mut pxn, mut ine, mut ihc, mut eps, mut prs) = (res, norm, 0u64, ne as i32, HC as i32, self.hp.eps, r.rstd.ptr);
        self.rl(r.f.hc_norm, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut pres), cp(&mut pw), cp(&mut pxn), cp(&mut ine), cp(&mut ihc), cp(&mut eps), cp(&mut prs)]);
    }
    fn r_post_norm_lazy(&self, r: &Resident, norm: u64, t: usize) {
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
            (r.res.ptr, r.out.ptr, r.inj.ptr, norm, 0u64, self.hp.n_embd as i32, HC as i32, self.hp.eps, r.rstd.ptr);
        self.rl(r.f.post_norm, ((t * HC) as u32, 1, 1), 1024, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
    }
    fn r_hc_mix_lazy(&self, r: &Resident, w: &HcW, norm: u64, t: usize) {
        let ne = self.hp.n_embd;
        let dw = &w.down;
        // down-projection exactly as rmv routes it (split K into r.gate when the output is narrow), xn formed on load
        let nblk = ((dw.n_out + 127) / 128) * ((t + 63) / 64);
        let mut ks = 1usize;
        while nblk * ks < 184 && ks < 16 && dw.n_in / 32 >= ks * 2 * 4 && (ks * 2) * t * dw.n_out * 4 <= r.gate.bytes { ks *= 2; }
        let yp0 = if ks > 1 { r.gate.ptr } else { r.lo.ptr };
        let (mut xp, mut wq, mut wdp, mut yp, mut tt, mut n, mut kk, mut prs, mut pnw, mut nne) =
            (r.res.ptr, dw.dev, dw.dev + (dw.n_out * dw.n_in) as u64, yp0, t as i32, dw.n_out as i32, dw.n_in as i32, r.rstd.ptr, norm, ne as i32);
        self.rl(r.f.gemm_q8r_h, (((dw.n_out + 127) / 128) as u32, ((t + 63) / 64) as u32, ks as u32), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut tt), cp(&mut n), cp(&mut kk),
            cp(&mut prs), cp(&mut pnw), cp(&mut nne)]);
        if ks > 1 {
            let tot = t * dw.n_out;
            let (mut q0, mut q1, mut q2, mut q3) = (r.gate.ptr, r.lo.ptr, tot as i32, ks as i32);
            self.rl(r.f.sum_parts, (((tot + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
        }
        let (mut plo, mut pact, mut pinj, mut nd, mut nlo, mut ihc2) = (r.lo.ptr, r.act.ptr, r.inj.ptr, w.down.n_out as i32, w.up.n_in as i32, HC as i32);
        self.rl(r.f.hc_act, (t as u32, 1, 1), 256, &mut [cp(&mut plo), cp(&mut pact), cp(&mut pinj), cp(&mut nd), cp(&mut nlo), cp(&mut ihc2)]);
        let (n, kk) = (w.up.n_out, w.up.n_in);
        let (mut xp, mut wq, mut wdp, mut px, mut pm, mut pq, mut tt, mut nn, mut ki, mut prs, mut pnw) =
            (r.act.ptr, w.up.dev, w.up.dev + (n * kk) as u64, r.res.ptr, r.mixed.ptr, r.mq8.ptr, t as i32, n as i32, kk as i32, r.rstd.ptr, norm);
        self.rl(r.f.gemm_q8r_hmix, (((n + 127) / 128) as u32, ((t + 63) / 64) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut px), cp(&mut pm), cp(&mut pq), cp(&mut tt), cp(&mut nn), cp(&mut ki),
            cp(&mut prs), cp(&mut pnw)]);
    }

    /// HC mixer from r.xn (already normalised): F16 down-projection, then the fused up/mix/quantize kernel.
    fn r_hc_mix(&self, r: &Resident, w: &HcW, t: usize) {
        let ne = self.hp.n_embd;
        self.rmv(&w.down, r.xn.ptr, 0, r.lo.ptr, t);
        if t >= 32 && (matches!(w.up.dev_ty, GgmlType::F16) || w.up.dev_ty == Q8R) && envv("QWEN4_NO_GEMM").is_none() {
            // prefill: silu(lo/hc) -> tensor-core up-projection -> gated mean over streams -> Q8_1
            let (mut plo, mut pact, mut pinj, mut nd, mut nlo, mut ihc2) = (r.lo.ptr, r.act.ptr, r.inj.ptr, w.down.n_out as i32, w.up.n_in as i32, HC as i32);
            self.rl(r.f.hc_act, (t as u32, 1, 1), 256, &mut [cp(&mut plo), cp(&mut pact), cp(&mut pinj), cp(&mut nd), cp(&mut nlo), cp(&mut ihc2)]);
            if w.up.dev_ty == Q8R && hc_perm() && HC == 4 && (HC * ne) % 128 == 0 && w.up.n_in % 32 == 0 {
                // up-projection, gated mean over the streams and Q8_1 in one tensor-core kernel
                let (n, kk) = (w.up.n_out, w.up.n_in);
                let (mut xp, mut wq, mut wdp, mut px, mut pm, mut pq, mut tt, mut nn, mut ki) = (r.act.ptr, w.up.dev, w.up.dev + (n * kk) as u64, r.xn.ptr, r.mixed.ptr, r.mq8.ptr, t as i32, n as i32, kk as i32);
                self.rl(r.f.gemm_q8r_hmix, (((n + 127) / 128) as u32, ((t + 63) / 64) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut px), cp(&mut pm), cp(&mut pq), cp(&mut tt), cp(&mut nn), cp(&mut ki), cp(&mut 0u64), cp(&mut 0u64)]);
                return;
            }
            self.rmv(&w.up, r.act.ptr, 0, r.gate.ptr, t);
            let (mut pxn2, mut pg, mut pm, mut ine2, mut ihc3) = (r.xn.ptr, r.gate.ptr, r.mixed.ptr, ne as i32, HC as i32);
            if ne % 256 == 0 && envv("QWEN4_NO_MIXQ8").is_none() {
                let mut pq = r.mq8.ptr;
                self.rl(r.f.hc_mixout_q8, (t as u32, 1, 1), 256, &mut [cp(&mut pxn2), cp(&mut pg), cp(&mut pm), cp(&mut pq), cp(&mut ine2), cp(&mut ihc3)]);
            } else {
                self.rl(r.f.hc_mixout, (t as u32, 1, 1), 256, &mut [cp(&mut pxn2), cp(&mut pg), cp(&mut pm), cp(&mut ine2), cp(&mut ihc3)]);
                self.rq8(r.mixed.ptr, r.mq8.ptr, ne, t);
            }
            return;
        }
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
            (r.lo.ptr, w.down.n_out as i32, w.up.n_in as i32, w.up.dev, r.xn.ptr, r.mixed.ptr, r.mq8.ptr, r.inj.ptr);
        let (mut b0, mut b1, mut b2, mut b3) = (ne as i32, HC as i32, t as i32, (w.up.dev_ty == Q8R && hc_perm()) as i32);
        let v1 = (envv("QWEN4_V1").is_some() || envv("QWEN4_V1MIX").is_some() || w.up.n_in != 256) && w.up.dev_ty != Q8R;
        assert!(w.up.dev_ty != Q8R || w.up.n_in == 256);
        self.rl(if w.up.dev_ty == Q8R { r.f.hc_up_mix2q } else if v1 { r.f.hc_up_mix } else { r.f.hc_up_mix2 }, ((ne / 32) as u32, ((t + 7) / 8) as u32, 1), if v1 { 256 } else { 512 }, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7),
            cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3)]);
    }

    /// res += out * 2 sigmoid(inject); xn = grouped RMSNorm(res) with `norm` (0 = no norm)
    fn r_post_norm(&self, r: &Resident, norm: u64, t: usize) {
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
            (r.res.ptr, r.out.ptr, r.inj.ptr, norm, r.xn.ptr, self.hp.n_embd as i32, HC as i32, self.hp.eps);
        self.rl(r.f.post_norm, ((t * HC) as u32, 1, 1), 1024, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut 0u64)]);
    }

    fn r_moe_post_norm(&self, r: &Resident, norm: u64, t: usize) {
        if hybrid_fused(t, self.hp.n_used) {
            // CPU-computed pairs are read from host-mapped memory here: no import kernel, no separate combine
            let g = self.gpu.as_ref().unwrap();
            let bell = g.cpu.as_ref().and_then(|cm| cm.bell.as_ref()).filter(|b| b.combine.swap(false, std::sync::atomic::Ordering::Relaxed));
            if let Some(b) = bell {
                // QWEN4_BELL=1: the card rang for this layer. This combine waits in the kernel for the bell thread's ack and
                // takes the mask from the device word. The expert kernels and this one were queued after the bell's flush: a
                // second one hands them to the card now, not with the next layer's ring.
                let cm = g.cpu.as_ref().unwrap();
                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9, mut a10) =
                    (r.res.ptr, r.ed.ptr, cm.dout, b.mask.ptr, r.wts.ptr, self.hp.n_used as i32, r.dsh.ptr, r.sg.ptr, r.inj.ptr, norm, r.xn.ptr);
                let (mut b0, mut b1, mut b2, mut b3, mut b4) = (self.hp.n_embd as i32, HC as i32, self.hp.eps, b.dev, b.seq.ptr);
                self.rl(r.f.moe_post_norm_hb, ((t * HC) as u32, 1, 1), 1024, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut a9), cp(&mut a10),
                    cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4)]);
                g.cu.kick();
                return;
            }
            let (hout, mask) = match g.cpu.as_ref() { Some(cm) => (cm.dout, cm.mask.swap(0, std::sync::atomic::Ordering::Relaxed)), None => (0u64, 0u64) };
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9, mut a10) =
                (r.res.ptr, r.ed.ptr, if hout == 0 { r.ed.ptr } else { hout }, mask, r.wts.ptr, self.hp.n_used as i32, r.dsh.ptr, r.sg.ptr, r.inj.ptr, norm, r.xn.ptr);
            let (mut b0, mut b1, mut b2) = (self.hp.n_embd as i32, HC as i32, self.hp.eps);
            self.rl(r.f.moe_post_norm_h, ((t * HC) as u32, 1, 1), 1024, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut a9), cp(&mut a10),
                cp(&mut b0), cp(&mut b1), cp(&mut b2)]);
            return;
        }
        if envv("QWEN4_V1").is_none() && envv("QWEN4_V1COMB").is_none() {
            let ne = self.hp.n_embd;
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) = (r.ed.ptr, r.wts.ptr, self.hp.n_used as i32, r.dsh.ptr, r.sg.ptr, r.out.ptr, ne as i32);
            self.rl(r.f.moe_combine2, (((ne + 255) / 256) as u32, t as u32, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6)]);
            return self.r_post_norm(r, norm, t);
        }
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
            (r.res.ptr, r.ed.ptr, r.wts.ptr, self.hp.n_used as i32, r.dsh.ptr, r.sg.ptr, r.inj.ptr, norm, r.xn.ptr);
        let (mut b0, mut b1, mut b2) = (self.hp.n_embd as i32, HC as i32, self.hp.eps);
        self.rl(r.f.moe_post_norm, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8),
            cp(&mut b0), cp(&mut b1), cp(&mut b2)]);
    }

    /// `q4_gdn_conv_l2`: the conv state in place through `t` rows of `qk` ([qkvz | beta alpha], `nq` floats a row), silu,
    /// and the L2 norm of the q and k heads, into `r.co`. `snap_st` with `nsnap >= 0`: a slot a row, the state after it;
    /// `nsnap < 0`: slot 0 alone, the state before the first row (`snap_mode`).
    fn rl_gdn_conv(&self, qk: u64, nq: usize, conv_w: &GpuAlloc, conv_state: u64, t: usize, snap_st: u64, nsnap: i32) {
        let hp = &self.hp;
        let r = self.res_gpu.as_ref().unwrap();
        let (nk, nv, d) = (hp.ssm_groups, hp.ssm_vheads, hp.ssm_state);
        let ch = d * (2 * nk + nv);
        let (mut pq, mut inq, mut pst, mut pw, mut pco, mut ich, mut it, mut nl2, mut eps, mut psn, mut nsn) =
            (qk, nq as i32, conv_state, conv_w.ptr, r.co.ptr, ch as i32, t as i32, (2 * nk) as i32, hp.eps, snap_st, nsnap);
        self.rl(r.f.gdn_conv_l2, ((ch / d) as u32, 1, 1), d as u32, &mut [cp(&mut pq), cp(&mut inq), cp(&mut pst), cp(&mut pw), cp(&mut pco), cp(&mut ich), cp(&mut it), cp(&mut nl2), cp(&mut eps), cp(&mut psn), cp(&mut nsn)]);
    }

    /// `q4_gdn_rec2`: the gated delta rule from the recurrent state `s` in place over the `t` rows of `qk`, their conv
    /// output in `r.co`, into `r.o` and `r.oq8`. `snap_s` and `nsnap` as in `rl_gdn_conv`.
    fn rl_gdn_rec(&self, qk: u64, nq: usize, dt: &GpuAlloc, a: &GpuAlloc, norm: &GpuAlloc, s: u64, t: usize, snap_s: u64, nsnap: i32) {
        let hp = &self.hp;
        let r = self.res_gpu.as_ref().unwrap();
        let (nk, nv, d) = (hp.ssm_groups, hp.ssm_vheads, hp.ssm_state);
        let ch = d * (2 * nk + nv);
        let ba_off = (nq - 2 * nv) as u64 * 4;
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9) =
            (r.co.ptr, qk, nq as i32, qk + ba_off, nq as i32, dt.ptr, a.ptr, norm.ptr, s, r.o.ptr);
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6, mut b7, mut b8) = (t as i32, nk as i32, nv as i32, d as i32, ch as i32, hp.eps, r.oq8.ptr, snap_s, nsnap);
        self.rl(r.f.gdn_rec2, (nv as u32, 1, 1), 4 * d as u32, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut a9),
            cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6), cp(&mut b7), cp(&mut b8)]);
    }

    /// One recurrent trunk layer `il` over `t` rows. `snap`: a verify window, the kernels keep what `Resident::snap_n`
    /// says of the state.
    fn r_gdn(&self, r: &Resident, il: usize, l: &Layer, gl: &GLayer, t: usize, snap: bool) {
        let hp = &self.hp;
        let outw = match &l.mixer { Mixer::Gdn { out, .. } => out, _ => unreachable!() };
        let (conv, dt, a, norm, st, s) = match &gl.mix { GMix::Gdn { conv, dt, a, norm, st, s } => (conv, dt, a, norm, st, s), _ => unreachable!() };
        let d = hp.ssm_state;
        let (nk, nv) = (hp.ssm_groups, hp.ssm_vheads);
        let ch = d * (2 * nk + nv);
        let cat = &l.cat_mix; // [qkvz | beta alpha] per token
        let nq = cat.n_out;
        let nsnap = if snap { r.snap_n.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
        // a commit window (with the check or without) writes its projection rows to this layer's rows of `keep` instead
        // of the buffer every layer shares: the pass reads them there, and they are all the replay of the kept rows
        // needs (r.co is computed again)
        let qk = if snap && r.keep_on { self.keep_ptr(r, il) } else { r.qkvz.ptr };
        self.rmv(cat, r.mixed.ptr, r.mq8.ptr, qk, t);
        let active = st.current();
        if t == 1 && !snap {
            if let Some(spare) = st.spare.as_ref() {
                use std::sync::atomic::Ordering::Relaxed;
                let next = if st.use_spare.load(Relaxed) { &st.primary } else { spare };
                let (mut qkvz, mut width, mut src, mut weights, mut dst) =
                    (qk, nq as i32, active.ptr, conv.ptr, next.ptr);
                let (mut dt, mut a, mut norm, mut state, mut out, mut quant) =
                    (dt.ptr, a.ptr, norm.ptr, s.ptr, r.o.ptr, r.oq8.ptr);
                let (mut nk, mut nv_i, mut d_i, mut ch, mut eps) = (nk as i32, nv as i32, d as i32, ch as i32, hp.eps);
                self.rl(r.f.gdn_conv_rec, (nv as u32, 1, 1), 4 * d as u32, &mut [
                    cp(&mut qkvz), cp(&mut width), cp(&mut src), cp(&mut weights), cp(&mut dst),
                    cp(&mut dt), cp(&mut a), cp(&mut norm), cp(&mut state), cp(&mut out),
                    cp(&mut nk), cp(&mut nv_i), cp(&mut d_i), cp(&mut ch), cp(&mut eps), cp(&mut quant),
                ]);
                // Future reads of the new state are queued on this same stream.
                st.use_spare.fetch_xor(true, Relaxed);
                self.rmv(outw, r.o.ptr, r.oq8.ptr, r.out.ptr, t);
                return;
            }
        }
        let (mut pq, mut inq, mut pst, mut pw, mut pco, mut ich, mut it, mut nl2, mut eps) =
            (qk, nq as i32, active.ptr, conv.ptr, r.co.ptr, ch as i32, t as i32, (2 * nk) as i32, hp.eps);
        if t > 8 && !snap && envv("QWEN4_CONV_SEQ").is_none() {
            self.rl(r.f.gdn_conv_par, ((ch / d) as u32, t as u32, 1), d as u32, &mut [cp(&mut pq), cp(&mut inq), cp(&mut pst), cp(&mut pw), cp(&mut pco), cp(&mut ich), cp(&mut it), cp(&mut nl2), cp(&mut eps)]);
            self.rl(r.f.gdn_conv_state, (((ch + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut pq), cp(&mut inq), cp(&mut pst), cp(&mut ich), cp(&mut it)]);
        } else {
            self.rl_gdn_conv(qk, nq, conv, active.ptr, t, if snap { gl.snap_st.ptr + (r.snap_off * 3 * ch * 4) as u64 } else { 0u64 }, nsnap);
        }
        let ba_off = (nq - 2 * nv) as u64 * 4;
        if t > 2 && !snap && d == 128 && envv("QWEN4_GDN2").is_none() {
            // prefill: warp-per-32-columns recurrence (state in registers, no per-token barriers), then the norm
            let (mut c0_, mut c1_, mut c2_, mut c3_, mut c4_, mut c5_, mut c6_) = (r.co.ptr, qk + ba_off, nq as i32, dt.ptr, a.ptr, s.ptr, r.o.ptr);
            let (mut c7_, mut c8_, mut c9_, mut c10_) = (t as i32, nk as i32, nv as i32, ch as i32);
            let g4 = envv("QWEN4_GDN5").is_none();
            const CK: usize = 32;
            let nch = (t + CK - 1) / CK;
            let (wb, pb) = (nch * nv * CK * d * 4, nch * nv * (CK * CK + CK) * 4);
            // opt-in: correct (rel err ~1.6e-5 vs the token loop) but slower in f32 on CUDA cores (1.5x the FMAs); needs tensor cores
            let chunked_tc = envv("QWEN4_GDN_CK_TC").as_deref() == Some("1");
            let chunked_tc1 = envv("QWEN4_GDN_CK_TC1").as_deref() == Some("1");
            let chunked = (chunked_tc || chunked_tc1 || envv("QWEN4_GDN_CK").is_some()) && 2 * wb <= r.gate.bytes && pb <= r.qf.bytes;
            let check = chunked && envv("QWEN4_GDN_CHECK").is_some() && GDN_CK_PRINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4;
            let g = self.gpu.as_ref().unwrap();
            let s_save = if check { g.cu.sync().unwrap(); let mut b = vec![0u8; nv * d * d * 4]; g.cu.dtoh(&mut b, s.ptr).unwrap(); Some(b) } else { None };
            if chunked {
                let (wg, ug, pg, lgg) = (r.gate.ptr, r.gate.ptr + wb as u64, r.qf.ptr, r.qf.ptr + (nch * nv * CK * CK * 4) as u64);
                let (mut e0, mut e1, mut e2, mut e3, mut e4, mut e5, mut e6, mut e7, mut e8, mut e9, mut e10, mut e11, mut e12) =
                    (r.co.ptr, qk + ba_off, nq as i32, dt.ptr, a.ptr, wg, ug, pg, lgg, t as i32, nk as i32, nv as i32, ch as i32);
                let (phase1, phase1_threads) = if chunked_tc1 { (r.f.gdn_ck1_tc, 128) } else { (r.f.gdn_ck1, 256) };
                self.rl(phase1, (nch as u32, nv as u32, 1), phase1_threads, &mut [cp(&mut e0), cp(&mut e1), cp(&mut e2), cp(&mut e3), cp(&mut e4), cp(&mut e5), cp(&mut e6), cp(&mut e7), cp(&mut e8),
                    cp(&mut e9), cp(&mut e10), cp(&mut e11), cp(&mut e12)]);
                let (mut f0, mut f1, mut f2, mut f3, mut f4, mut f5, mut f6, mut f7, mut f8, mut f9, mut f10) =
                    (r.co.ptr, wg, ug, pg, lgg, s.ptr, r.o.ptr, t as i32, nk as i32, nv as i32, ch as i32);
                let phase2 = if chunked_tc { r.f.gdn_ck2_tc } else { r.f.gdn_ck2 };
                self.rl(phase2, (nv as u32, (d / 32) as u32, 1), 128, &mut [cp(&mut f0), cp(&mut f1), cp(&mut f2), cp(&mut f3), cp(&mut f4), cp(&mut f5), cp(&mut f6), cp(&mut f7), cp(&mut f8),
                    cp(&mut f9), cp(&mut f10)]);
            }
            let ck_out = if let Some(sv) = s_save.as_ref() {
                g.cu.sync().unwrap();
                let mut oc = vec![0u8; t * nv * d * 4]; g.cu.dtoh(&mut oc, r.o.ptr).unwrap();
                let mut sc = vec![0u8; nv * d * d * 4]; g.cu.dtoh(&mut sc, s.ptr).unwrap();
                g.cu.htod(s.ptr, sv).unwrap();
                Some((oc, sc))
            } else { None };
            if !chunked || check {
                // v6 (no per-token barriers) measures the same as v4 here (409 vs 404 ms per 9K prompt): opt-in QWEN4_GDN6
                let g6 = envv("QWEN4_GDN6").is_some() && g4;
                if envv("QWEN4_GDN6_CHECK").is_some() && g4 && GDN_CK_PRINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    // v6 against v4 on the same state and inputs
                    g.cu.sync().unwrap();
                    let mut s0 = vec![0u8; nv * d * d * 4]; g.cu.dtoh(&mut s0, s.ptr).unwrap();
                    let mut args = [c0_, c1_, c2_ as u64, c3_, c4_, c5_, c6_];
                    let _ = &mut args;
                    self.rl(r.f.gdn_rec4, (nv as u32, (d / 32) as u32, 1), 128, &mut [cp(&mut c0_), cp(&mut c1_), cp(&mut c2_), cp(&mut c3_), cp(&mut c4_), cp(&mut c5_), cp(&mut c6_),
                        cp(&mut c7_), cp(&mut c8_), cp(&mut c9_), cp(&mut c10_)]);
                    g.cu.sync().unwrap();
                    let mut o4 = vec![0u8; t * nv * d * 4]; g.cu.dtoh(&mut o4, r.o.ptr).unwrap();
                    let mut s4 = vec![0u8; nv * d * d * 4]; g.cu.dtoh(&mut s4, s.ptr).unwrap();
                    g.cu.htod(s.ptr, &s0).unwrap();
                    self.rl(r.f.gdn_rec6, (nv as u32, (d / 32) as u32, 1), 32, &mut [cp(&mut c0_), cp(&mut c1_), cp(&mut c2_), cp(&mut c3_), cp(&mut c4_), cp(&mut c5_), cp(&mut c6_),
                        cp(&mut c7_), cp(&mut c8_), cp(&mut c9_), cp(&mut c10_)]);
                    g.cu.sync().unwrap();
                    let mut o6 = vec![0u8; t * nv * d * 4]; g.cu.dtoh(&mut o6, r.o.ptr).unwrap();
                    let mut s6 = vec![0u8; nv * d * d * 4]; g.cu.dtoh(&mut s6, s.ptr).unwrap();
                    let cmp = |a: &[u8], b: &[u8]| -> (usize, f64) {
                        let (mut nd, mut dmax, mut bmax) = (0usize, 0f64, 0f64);
                        for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                            if x != y { nd += 1; }
                            let (x, y) = (f32::from_le_bytes([x[0], x[1], x[2], x[3]]) as f64, f32::from_le_bytes([y[0], y[1], y[2], y[3]]) as f64);
                            dmax = dmax.max((x - y).abs()); bmax = bmax.max(y.abs());
                        }
                        (nd, dmax / bmax.max(1e-30))
                    };
                    let (a, b) = (cmp(&o6, &o4), cmp(&s6, &s4));
                    eprintln!("[check] GDN v6 vs v4, {} tokens: output {} values differ (rel {:.2e}), state {} differ (rel {:.2e})", t, a.0, a.1, b.0, b.1);
                    g.cu.htod(s.ptr, &s0).unwrap();
                }
                self.rl(if g6 { r.f.gdn_rec6 } else if g4 { r.f.gdn_rec4 } else { r.f.gdn_rec5 }, (nv as u32, (d / 32) as u32, 1), if g6 { 32 } else if g4 { 128 } else { 256 }, &mut [cp(&mut c0_), cp(&mut c1_), cp(&mut c2_), cp(&mut c3_), cp(&mut c4_), cp(&mut c5_), cp(&mut c6_),
                    cp(&mut c7_), cp(&mut c8_), cp(&mut c9_), cp(&mut c10_)]);
            }
            if let Some((oc, sc)) = ck_out {
                g.cu.sync().unwrap();
                let mut orf = vec![0u8; t * nv * d * 4]; g.cu.dtoh(&mut orf, r.o.ptr).unwrap();
                let mut srf = vec![0u8; nv * d * d * 4]; g.cu.dtoh(&mut srf, s.ptr).unwrap();
                let rel = |a: &[u8], b: &[u8]| -> f64 {
                    let (mut dmax, mut bmax) = (0f64, 0f64);
                    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                        let (x, y) = (f32::from_le_bytes([x[0], x[1], x[2], x[3]]) as f64, f32::from_le_bytes([y[0], y[1], y[2], y[3]]) as f64);
                        dmax = dmax.max((x - y).abs()); bmax = bmax.max(y.abs());
                    }
                    dmax / bmax.max(1e-30)
                };
                eprintln!("[check] GDN chunked vs token loop, {} tokens: output rel err {:.2e}, state rel err {:.2e}", t, rel(&oc, &orf), rel(&sc, &srf));
            }
            let (mut n0_, mut n1_, mut n2_, mut n3_, mut n4_, mut n5_, mut n6_, mut n7_) = (r.o.ptr, qk, nq as i32, ch as i32, norm.ptr, nv as i32, hp.eps, r.oq8.ptr);
            self.rl(r.f.gdn_onorm, ((t * nv) as u32, 1, 1), 128, &mut [cp(&mut n0_), cp(&mut n1_), cp(&mut n2_), cp(&mut n3_), cp(&mut n4_), cp(&mut n5_), cp(&mut n6_), cp(&mut n7_)]);
        } else {
            self.rl_gdn_rec(qk, nq, dt, a, norm, s.ptr, t, if snap { gl.snap_s.ptr + (r.snap_off * hp.ssm_vheads * d * d * 4) as u64 } else { 0u64 }, nsnap);
        }
        self.rmv(outw, r.o.ptr, r.oq8.ptr, r.out.ptr, t);
    }

    /// Give the page-locked K/V stores room for `cells` cells (see KvStore): every store is replaced by one twice
    /// the size, at most max_ctx cells, its content copied over. K/V in VRAM never grows.
    fn kv_grow(&self, cells: usize) -> Result<(), String> {
        let r = self.res_gpu.as_ref().unwrap();
        let cur = r.kv_cells.load(std::sync::atomic::Ordering::Relaxed);
        if !r.kv_host || cells <= cur {
            return Ok(());
        }
        let new = kv_next_cells(cur, cells, r.max_ctx);
        if new <= cur {
            return Ok(());
        }
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        // Compute exact new host KV and host pk sizes before touching allocations.
        let (mut new_kv_bytes, mut new_pk_bytes) = (0usize, 0usize);
        for gl in &r.layers {
            if let GMix::Attn { kc, vc, pk, .. } = &gl.mix {
                for s in [kc, vc] {
                    if let KvStore::Host { bytes: b, .. } = s {
                        let ob = b.load(std::sync::atomic::Ordering::Relaxed);
                        new_kv_bytes += (ob / cur.max(1)) * new;
                    }
                }
                if pk.is_host() {
                    new_pk_bytes += ((new / hp.kpool.max(1)) + 1) * hp.idx_dim * 2;
                }
            }
        }
        if g.ram_limit_bytes > 0 {
            let non_expert = g.fixed_ram_bytes.load(std::sync::atomic::Ordering::Relaxed)
                .saturating_add(PF_STAGE_BYTES.load(std::sync::atomic::Ordering::Relaxed))
                .saturating_add(self.ple_cache_bytes() as usize)
                .saturating_add(new_kv_bytes)
                .saturating_add(new_pk_bytes);
            if non_expert > g.ram_limit_bytes {
                return Err(format!(
                    "RAM budget ({:.2} GB) cannot fit {} cells of KV+indexer in RAM (needs {:.2} GB); raise --ram-limit-gb or use nvfp4c",
                    g.ram_limit_bytes as f64 / 1e9, new, non_expert as f64 / 1e9
                ));
            }
            let max_locked = g.ram_limit_bytes - non_expert;
            let cur_locked = g.locked_bytes_live.load(std::sync::atomic::Ordering::Relaxed);
            if cur_locked > max_locked {
                let mut spans = g.locked_spans.lock().unwrap();
                let mut cur_b = cur_locked;
                let mut to_unlock = Vec::new();
                while cur_b > max_locked {
                    let Some(sp) = spans.pop() else { break };
                    cur_b = cur_b.saturating_sub(sp.1);
                    to_unlock.push(sp);
                }
                let rem_len = spans.len();
                drop(spans);
                if !to_unlock.is_empty() {
                    let freed = crate::win::unlock_in_ram(&to_unlock);
                    crate::win::trim_working_set();
                    let rem = cur_locked.saturating_sub(freed);
                    g.locked_bytes_live.store(rem, std::sync::atomic::Ordering::Relaxed);
                    LIVE_LOCKED_EXPERT_BYTES.store(rem as u64, std::sync::atomic::Ordering::Relaxed);
                    g.locked_expert_indices.lock().unwrap().truncate(rem_len / 3);
                    eprintln!("[qwen4] RAM budget: unlocked {:.2} GB of experts to fit {} KV cells ({:.2} GB locked left)",
                        freed as f64 / 1e9, new, rem as f64 / 1e9);
                }
            }
        }
        g.cu.sync()?;                           // nothing in flight reads or writes the old stores
        let t0 = Instant::now();
        let mut kv_bytes_tot = 0usize;
        let mut pk_bytes_tot = 0usize;
        for gl in &r.layers {
            if let GMix::Attn { kc, vc, pk, .. } = &gl.mix {
                for s in [kc, vc] {
                    if let KvStore::Host { ptr, bytes: b, pinned } = s {
                        let ob = b.load(std::sync::atomic::Ordering::Relaxed);
                        let per = ob / cur.max(1);
                        let nb = per * new;
                        let (h, d) = g.cu.alloc_pinned(nb)?;
                        let old = *pinned.lock().unwrap();
                        unsafe {
                            std::ptr::copy_nonoverlapping(old as *const u8, h as *mut u8, ob.min(nb));
                            if nb > ob { std::ptr::write_bytes((h as *mut u8).add(ob), 0, nb - ob); }
                        }
                        ptr.store(d, std::sync::atomic::Ordering::Relaxed);
                        b.store(nb, std::sync::atomic::Ordering::Relaxed);
                        *pinned.lock().unwrap() = h as usize;
                        g.cu.free_pinned(old as *mut c_void);
                        kv_bytes_tot += nb;
                    }
                }
                if let KvStore::Host { ptr, bytes: b, pinned } = pk {
                    let ob = b.load(std::sync::atomic::Ordering::Relaxed);
                    let nb = ((new / hp.kpool.max(1)) + 1) * hp.idx_dim * 2;
                    let (h, d) = g.cu.alloc_pinned(nb)?;
                    let old = *pinned.lock().unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(old as *const u8, h as *mut u8, ob.min(nb));
                        if nb > ob { std::ptr::write_bytes((h as *mut u8).add(ob), 0, nb - ob); }
                    }
                    ptr.store(d, std::sync::atomic::Ordering::Relaxed);
                    b.store(nb, std::sync::atomic::Ordering::Relaxed);
                    *pinned.lock().unwrap() = h as usize;
                    g.cu.free_pinned(old as *mut c_void);
                    pk_bytes_tot += nb;
                }
            }
        }
        r.kv_cells.store(new, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_KV_BYTES.store(kv_bytes_tot as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_PK_BYTES.store(pk_bytes_tot as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_KV_CELLS.store(new as u64, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[qwen4] host K/V stores grown to {} cells: {:.2} GB KV + {:.2} GB pk page-locked now, in {:.2} s",
            new, kv_bytes_tot as f64 / 1e9, pk_bytes_tot as f64 / 1e9, t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Shrink host KV and host pooled-key stores down to `target_cells` and release the freed pinned RAM.
    fn kv_shrink_to(&self, target_cells: usize) -> Result<(), String> {
        let Some(r) = self.res_gpu.as_ref() else { return Ok(()); };
        if !r.kv_host { return Ok(()); }
        let cur = r.kv_cells.load(std::sync::atomic::Ordering::Relaxed);
        let target = target_cells.min(r.max_ctx).max(256);
        if cur <= target { return Ok(()); }
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        g.cu.sync()?;
        let mut kv_bytes_tot = 0usize;
        let mut pk_bytes_tot = 0usize;
        for gl in &r.layers {
            if let GMix::Attn { kc, vc, pk, .. } = &gl.mix {
                for s in [kc, vc] {
                    if let KvStore::Host { ptr, bytes: b, pinned } = s {
                        let ob = b.load(std::sync::atomic::Ordering::Relaxed);
                        let per = ob / cur.max(1);
                        let nb = per * target;
                        let (h, d) = g.cu.alloc_pinned(nb)?;
                        let old = *pinned.lock().unwrap();
                        unsafe { std::ptr::write_bytes(h as *mut u8, 0, nb); }
                        ptr.store(d, std::sync::atomic::Ordering::Relaxed);
                        b.store(nb, std::sync::atomic::Ordering::Relaxed);
                        *pinned.lock().unwrap() = h as usize;
                        g.cu.free_pinned(old as *mut c_void);
                        kv_bytes_tot += nb;
                    }
                }
                if let KvStore::Host { ptr, bytes: b, pinned } = pk {
                    let nb = ((target / hp.kpool.max(1)) + 1) * hp.idx_dim * 2;
                    let (h, d) = g.cu.alloc_pinned(nb)?;
                    let old = *pinned.lock().unwrap();
                    unsafe { std::ptr::write_bytes(h as *mut u8, 0, nb); }
                    ptr.store(d, std::sync::atomic::Ordering::Relaxed);
                    b.store(nb, std::sync::atomic::Ordering::Relaxed);
                    *pinned.lock().unwrap() = h as usize;
                    g.cu.free_pinned(old as *mut c_void);
                    pk_bytes_tot += nb;
                }
            }
        }
        r.kv_cells.store(target, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_KV_BYTES.store(kv_bytes_tot as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_PK_BYTES.store(pk_bytes_tot as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_HOST_KV_CELLS.store(target as u64, std::sync::atomic::Ordering::Relaxed);
        crate::win::trim_working_set();
        Ok(())
    }

    /// Level 1 soft idle release: unlock routed experts and shrink host KV/pk down to 4096 cells so Windows
    /// can reclaim RAM for other apps while the engine stays resident in VRAM.
    pub fn idle_release_ram(&self) -> Result<(), String> {
        self.clear_live_session();
        let Some(g) = self.gpu.as_ref() else { return Ok(()); };
        let to_unlock = {
            let mut spans = g.locked_spans.lock().unwrap();
            std::mem::take(&mut *spans)
        };
        g.locked_expert_indices.lock().unwrap().clear();
        let freed = if to_unlock.is_empty() { 0 } else { crate::win::unlock_in_ram(&to_unlock) };
        g.locked_bytes_live.store(0, std::sync::atomic::Ordering::Relaxed);
        LIVE_LOCKED_EXPERT_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
        if let Some(r) = self.res_gpu.as_ref() {
            let min_cells = 4096usize.min(r.max_ctx);
            self.kv_shrink_to(min_cells)?;
        }
        crate::win::trim_working_set();
        LIVE_IDLE_SLEEPING.store(true, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[qwen4] idle RAM release: unlocked {:.2} GB experts, shrunk host KV/pk to 4096 cells", freed as f64 / 1e9);
        Ok(())
    }

    /// Reclaim expert RAM locks on wake, yielding cleanly if system free RAM is near `ram_keep_free_bytes`.
    pub fn wake_reclaim_ram(&self) {
        LIVE_IDLE_SLEEPING.store(false, std::sync::atomic::Ordering::Relaxed);
        let Some(g) = self.gpu.as_ref() else { return };
        if g.all_expert_spans.is_empty() { return; }
        let ple_c = self.ple_cache_bytes() as usize;
        let budget = if g.ram_limit_bytes > 0 {
            let fixed = g.fixed_ram_bytes.load(std::sync::atomic::Ordering::Relaxed);
            let pf_st = PF_STAGE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
            let hkv = LIVE_HOST_KV_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize;
            let hpk = LIVE_HOST_PK_BYTES.load(std::sync::atomic::Ordering::Relaxed) as usize;
            ram_expert_lock_budget(g.ram_limit_bytes, fixed, pf_st, ple_c, hkv, hpk)
        } else {
            let keep = envv("QWEN4_LOCK_FREE_GB").and_then(|v| v.parse::<f64>().ok()).unwrap_or(10.0);
            ((crate::win::total_ram_bytes() as f64 / 1e9 - keep).max(0.0) * 1e9) as usize
        };
        let hot = self.last_hot.lock().unwrap().clone().unwrap_or_default();
        let ranked_indices = if !g.expert_mem_spans.is_empty() {
            rank_experts_for_budget(&g.expert_mem_spans, &hot, self.hp.n_expert, budget)
        } else {
            Vec::new()
        };
        let ordered_spans: Vec<(usize, usize)> = if !ranked_indices.is_empty() {
            ranked_indices.iter().flat_map(|&idx| g.expert_mem_spans[idx].spans).collect()
        } else {
            g.all_expert_spans.clone()
        };
        let (done, locked, _refused, _err) = crate::win::lock_in_ram_budgeted(
            &ordered_spans, budget, g.ram_keep_free_bytes, g.ram_limit_bytes,
        );
        let nt = locked.len();
        g.locked_bytes_live.store(done, std::sync::atomic::Ordering::Relaxed);
        *g.locked_expert_indices.lock().unwrap() = ranked_indices.into_iter().take(nt / 3).collect();
        *g.locked_spans.lock().unwrap() = locked;
        LIVE_LOCKED_EXPERT_BYTES.store(done as u64, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[qwen4] wake: gracefully locked {:.2} GB / {:.2} GB budget (avail RAM {:.2} GB)",
            done as f64 / 1e9, budget as f64 / 1e9, crate::win::available_ram_bytes() as f64 / 1e9);
    }

    fn r_attn(&self, r: &Resident, l: &Layer, gl: &GLayer, pos0: usize, t: usize) -> Result<(), String> {
        let hp = &self.hp;
        if r.kv_host {
            self.kv_grow(pos0 + t + 64)?;       // before this call reads and writes K/V that far
        }
        let ow = match &l.mixer { Mixer::Attn { o, .. } => o, _ => unreachable!() };
        let (qn, kn, kc0, vc0, iqn, ikn, rk, pk, kvc) = match &gl.mix { GMix::Attn { qn, kn, kc, vc, iqn, ikn, rk, pk, kvc } => (qn, kn, kc, vc, iqn, ikn, rk, pk, kvc), _ => unreachable!() };
        // prefill with host K/V: the layer's K/V staged in VRAM (no block cache needed)
        struct P { ptr: u64 }
        let ov = r.kv_over[0].load(std::sync::atomic::Ordering::Relaxed);
        let (kc, vc, kvc) = if ov != 0 { (P { ptr: ov }, P { ptr: r.kv_over[1].load(std::sync::atomic::Ordering::Relaxed) }, &None) } else { (P { ptr: kc0.ptr() }, P { ptr: vc0.ptr() }, kvc) };
        if pos0 + t > r.max_ctx {
            return Err(format!("context {} exceeds --ctx {}", pos0 + t, r.max_ctx));
        }
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qs = l.cat_mix.n_out; // [q|gate per head | k | v] per token
        self.rmv(&l.cat_mix, r.mixed.ptr, r.mq8.ptr, r.qf.ptr, t);
        let koff = (2 * nh * hd * 4) as u64;
        let voff = koff + (nkv * hd * 4) as u64;
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (r.qf.ptr, r.qf.ptr + koff, r.qf.ptr + voff, qn.ptr, kn.ptr, r.qbuf.ptr, kc.ptr, vc.ptr);
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (pos0 as i32, nh as i32, nkv as i32, hd as i32, hp.n_rot as i32, hp.rope_base, hp.eps);
        let (mut s0q, mut s1q, mut s2q, mut kf, mut vf) = (qs as i32, qs as i32, qs as i32, self.kv_fmt.0, self.kv_fmt.1);
        self.rl(r.f.attn_prep, ((t * (nh + nkv)) as u32, 1, 1), hd as u32, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7),
            cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6), cp(&mut s0q), cp(&mut s1q), cp(&mut s2q), cp(&mut kf), cp(&mut vf)]);
        // QSA indexer: always maintained (pooled keys must exist once the context passes top_k), selection only past it
        let (idh, idd, kp) = (hp.idx_heads, hp.idx_dim, hp.kpool);
        let iqs = l.cat_idx.n_out;
        self.rmv(&l.cat_idx, r.mixed.ptr, 0, r.iqf.ptr, t);
        let (mut e0, mut e1, mut e2, mut e3, mut e4) = (r.iqf.ptr, r.iqf.ptr + (idh * idd * 4) as u64, iqn.ptr, rk.ptr, r.iqv.ptr);
        let (mut e5, mut e6, mut e7, mut e8, mut e9, mut e10, mut e11, mut e12) = (pos0 as i32, idh as i32, idd as i32, hp.n_rot as i32, hp.rope_base, hp.eps, iqs as i32, iqs as i32);
        self.rl(r.f.idx_prep, ((t * (idh + 1)) as u32, 1, 1), idd as u32, &mut [cp(&mut e0), cp(&mut e1), cp(&mut e2), cp(&mut e3), cp(&mut e4),
            cp(&mut e5), cp(&mut e6), cp(&mut e7), cp(&mut e8), cp(&mut e9), cp(&mut e10), cp(&mut e11), cp(&mut e12)]);
        let (mut f0, mut f1, mut f2, mut f3, mut f4, mut f5, mut f6, mut f7, mut f8, mut f9) =
            (rk.ptr, ikn.ptr, pk.ptr(), pos0 as i32, t as i32, kp as i32, idd as i32, hp.n_rot as i32, hp.rope_base, hp.eps);
        self.rl(r.f.idx_pool, (t as u32, 1, 1), idd as u32, &mut [cp(&mut f0), cp(&mut f1), cp(&mut f2), cp(&mut f3), cp(&mut f4), cp(&mut f5), cp(&mut f6), cp(&mut f7), cp(&mut f8), cp(&mut f9)]);
        let ntop = hp.idx_topk / kp;
        let max_pools = r.max_ctx / kp + 1;
        let nv_max = (pos0 + t) / kp;
        let use_sel = nv_max > ntop && !self.dense_attn;
        if use_sel {
            // scores need a [tokens][pools] buffer: work in sub-batches of 16 tokens so it stays small at 1M
            let mut c0 = 0;
            while c0 < t {
                let tn = (t - c0).min((r.isc.bytes / (max_pools * 4)).max(16));
                // the look-ahead below reads r.isc on the side stream: wait until it has
                if t <= 2 { if let Some(&e) = KVC_PF_EV.get().map(|v| &v[0]) { let g = self.gpu.as_ref().unwrap(); unsafe { let _ = (g.cu.api.cu_stream_wait_event)(g.cu.st_main, e as crate::cu::CuEvent, 0); } } }
                let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) =
                    (r.iqv.ptr + (c0 * idh * idd * 4) as u64, pk.ptr(), r.isc.ptr, max_pools as i32, (pos0 + c0) as i32, kp as i32, idh as i32, idd as i32);
                let nvb = (pos0 + c0 + tn) / kp;
                if idh == 4 && idd == 128 && envv("QWEN4_NO_IDXTC").is_none() {
                    let (mut z0, mut z1, mut z2, mut z3, mut z4, mut z5, mut z6) = (s0, s1, s2, s3, s4, s5, tn as i32);
                    self.rl(r.f.idx_score_tc, (((nvb + 127) / 128) as u32, ((tn + 15) / 16) as u32, 1), 256, &mut [cp(&mut z0), cp(&mut z1), cp(&mut z2), cp(&mut z3), cp(&mut z4), cp(&mut z5), cp(&mut z6)]);
                    if envv("QWEN4_IDX_CHECK").is_some() && pos0 > 16384 && c0 == 0 {
                        let g = self.gpu.as_ref().unwrap();
                        let n = tn * max_pools;
                        let mut a1 = vec![0u8; n * 4];
                        g.cu.dtoh(&mut a1, s2).unwrap();
                        self.rl(r.f.idx_score, (((nvb * 32 + 255) / 256) as u32, tn as u32, 1), 256, &mut [cp(&mut s0), cp(&mut s1), cp(&mut s2), cp(&mut s3), cp(&mut s4), cp(&mut s5), cp(&mut s6), cp(&mut s7)]);
                        let mut a2 = vec![0u8; n * 4];
                        g.cu.dtoh(&mut a2, s2).unwrap();
                        let f = |v: &[u8]| -> Vec<f32> { v.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
                        let (v1, v2) = (f(&a1), f(&a2));
                        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
                        for c in 0..tn { for w in 0..(pos0 + c + 1) / kp { let (x, y) = (v1[c * max_pools + w], v2[c * max_pools + w]);
                            num += ((x - y) as f64).powi(2); den += (y as f64).powi(2); mx = mx.max((x - y).abs() / y.abs().max(1e-3)); } }
                        eprintln!("[check] idx_score_tc pos {}: rel err {:.2e}, max rel {:.2e}", pos0, (num / den).sqrt(), mx);
                    }
                } else {
                self.rl(r.f.idx_score, (((nvb * 32 + 255) / 256) as u32, tn as u32, 1), 256, &mut [cp(&mut s0), cp(&mut s1), cp(&mut s2), cp(&mut s3), cp(&mut s4), cp(&mut s5), cp(&mut s6), cp(&mut s7)]);
                }
                let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5, mut u6, mut u7) =
                    (r.isc.ptr, max_pools as i32, r.selc.ptr + (c0 * r.max_sel * 4) as u64, r.max_sel as i32, r.selcnt.ptr + (c0 * 4) as u64, (pos0 + c0) as i32, kp as i32, ntop as i32);
                let nv_max = (pos0 + c0 + tn) / kp;
                // equal to the one-block kernel at 58K (24 us each); it scales with the chunk count, so it takes over from 128K on
                if tn <= ISEL_TN && nv_max > 32768 && envv("QWEN4_ISEL1").is_none() {
                    // long context, decode: chunked local top-k, then the exact merge (same cells as idx_select)
                    let nchunk = ((nv_max + 2047) / 2048).clamp(2, ISEL_STRIDE / ntop);
                    let (cv, ci) = (r.isel.ptr, r.isel.ptr + (ISEL_TN * ISEL_STRIDE * 4) as u64);
                    let (mut l0, mut l1, mut l2, mut l3, mut l4, mut l5, mut l6, mut l7, mut l8) =
                        (r.isc.ptr, max_pools as i32, cv, ci, ISEL_STRIDE as i32, (pos0 + c0) as i32, kp as i32, ntop as i32, nchunk as i32);
                    self.rl(r.f.isel_local, (nchunk as u32, tn as u32, 1), 1024, &mut [cp(&mut l0), cp(&mut l1), cp(&mut l2), cp(&mut l3), cp(&mut l4), cp(&mut l5), cp(&mut l6), cp(&mut l7), cp(&mut l8)]);
                    let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5, mut m6, mut m7, mut m8, mut m9) =
                        (cv, ci, ISEL_STRIDE as i32, nchunk as i32, u2, u3, u4, u5, u6, u7);
                    self.rl(r.f.isel_merge, (tn as u32, 1, 1), 1024, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7), cp(&mut m8), cp(&mut m9)]);
                    if envv("QWEN4_ISEL_CHECK").is_some() && ISEL_PRINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                        let g = self.gpu.as_ref().unwrap();
                        g.cu.sync().unwrap();
                        let nb = tn * r.max_sel * 4;
                        let mut a1 = vec![0u8; nb]; g.cu.dtoh(&mut a1, u2).unwrap();
                        let mut n1 = vec![0u8; tn * 4]; g.cu.dtoh(&mut n1, u4).unwrap();
                        self.rl(r.f.idx_select, (tn as u32, 1, 1), 1024, &mut [cp(&mut u0), cp(&mut u1), cp(&mut u2), cp(&mut u3), cp(&mut u4), cp(&mut u5), cp(&mut u6), cp(&mut u7)]);
                        g.cu.sync().unwrap();
                        let mut a2 = vec![0u8; nb]; g.cu.dtoh(&mut a2, u2).unwrap();
                        let mut n2 = vec![0u8; tn * 4]; g.cu.dtoh(&mut n2, u4).unwrap();
                        let cn = i32::from_le_bytes([n2[0], n2[1], n2[2], n2[3]]).max(0) as usize;
                        eprintln!("[check] QSA select two-step vs one-block at pos {} ({} blocks, {} chunks): counts {} / {}, cells identical {}",
                            pos0 + c0, nv_max, nchunk, i32::from_le_bytes([n1[0], n1[1], n1[2], n1[3]]), cn as i32, n1 == n2 && a1[..cn * 4] == a2[..cn * 4]);
                    }
                } else {
                    self.rl(r.f.idx_select, (tn as u32, 1, 1), 1024, &mut [cp(&mut u0), cp(&mut u1), cp(&mut u2), cp(&mut u3), cp(&mut u4), cp(&mut u5), cp(&mut u6), cp(&mut u7)]);
                }
                c0 += tn;
            }
        }
        // VRAM block cache over host K/V: stamp this call's blocks, slot the uncached ones, copy them over PCIe
        let (kv_tab, kv_k, kv_v) = match kvc {
            Some(kv) => {
                // opt-in: lossless (same decode text) but no measurable gain at 58K: copies per layer rose ~3x (the extra blocks
                // evict ones that get reused), decode 37-38 vs 35-40 tok/s
                let pf_on = t <= 2 && use_sel && envv("QWEN4_KVC_PF").map(|v| v == "1").unwrap_or(false);
                let g = self.gpu.as_ref().unwrap();
                let api = &g.cu.api;
                let evs = KVC_PF_EV.get_or_init(|| (0..2 + 64).map(|_| { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e as usize }).collect());
                let lev = evs[2 + (gl_idx_of(&r.layers, kv) % 64)] as crate::cu::CuEvent;
                // this layer's look-ahead from the previous token must have finished with the cache tables
                unsafe { api.ck((api.cu_stream_wait_event)(g.cu.st_main, lev, 0), "kvc pf wait").unwrap(); }
                let ep = kv.epoch.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let (mut n0, mut n1, mut n2, mut n3, mut n4) = (r.selc.ptr, r.max_sel as i32, if use_sel { r.selcnt.ptr } else { 0u64 }, pos0 as i32, hp.kpool as i32);
                let (mut n5, mut n6, mut n7, mut n8, mut n9, mut n10) = (kv.bneed.ptr, kv.btab.ptr, ep, kv.mlist.ptr, kv.ctr.ptr, kv.c as i32);
                if t <= 2 && envv("QWEN4_KVC_FUSE").as_deref() == Some("1") {
                    let (mut slots, mut owners, mut rows) = (kv.mslot.ptr, kv.sown.ptr, t as i32);
                    self.rl(r.f.kvc_need_alloc, (1, 1, 1), 1024, &mut [
                        cp(&mut n0), cp(&mut n1), cp(&mut n2), cp(&mut n3), cp(&mut n4), cp(&mut n5), cp(&mut n6),
                        cp(&mut n7), cp(&mut n8), cp(&mut n9), cp(&mut n10), cp(&mut slots), cp(&mut owners), cp(&mut rows),
                    ]);
                } else {
                    self.rl(r.f.kvc_need, (t as u32, 1, 1), 256, &mut [cp(&mut n0), cp(&mut n1), cp(&mut n2), cp(&mut n3), cp(&mut n4), cp(&mut n5), cp(&mut n6), cp(&mut n7), cp(&mut n8), cp(&mut n9), cp(&mut n10)]);
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (kv.mlist.ptr, kv.mslot.ptr, kv.ctr.ptr, kv.c as i32, kv.sown.ptr, kv.btab.ptr, kv.bneed.ptr, ep, kv.c as i32);
                    self.rl(r.f.kvc_alloc, (1, 1, 1), 1024, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                }
                let hb = |f: i32| match f { 0 => hd * 2, 1 => hd, 2 => hd / 32 * 34, 4 => hd / 16 * 10, _ => hd / 32 * 18 };
                let (kblk, vblk) = (hp.kpool * nkv * hb(self.kv_fmt.0), hp.kpool * nkv * hb(self.kv_fmt.1));
                let (mut f0, mut f1, mut f2, mut f3, mut f4, mut f5, mut f6, mut f7, mut f8) = (kv.mlist.ptr, kv.mslot.ptr, kv.ctr.ptr, kc.ptr, vc.ptr, kv.kcache.ptr, kv.vcache.ptr, kblk as i32, vblk as i32);
                let fg = if t <= 2 { 128 } else { 1024 };
                self.rl(r.f.kvc_fill, (fg, 1, 1), 256, &mut [cp(&mut f0), cp(&mut f1), cp(&mut f2), cp(&mut f3), cp(&mut f4), cp(&mut f5), cp(&mut f6), cp(&mut f7), cp(&mut f8)]);
                if pf_on {
                    // look-ahead (lossless: the cache only decides where a block is read from): on the side stream, this
                    // token's top PF_TOP blocks; the uncached ones among them are slotted (same epoch: nothing this token
                    // needs is evicted) and copied while the main stream runs attention and the next layers
                    let st2 = g.cu.st_swap;
                    let e1 = evs[1] as crate::cu::CuEvent;
                    unsafe { api.ck((api.cu_event_record)(e1, g.cu.st_main), "kvc pf rec").unwrap(); api.ck((api.cu_stream_wait_event)(st2, e1, 0), "kvc pf join").unwrap(); }
                    let msel2 = PF_TOP * hp.kpool + hp.kpool;
                    let (cells2, cnt2) = (r.pfsel.ptr, r.pfsel.ptr + (t * msel2 * 4) as u64);
                    let launch = |f: usize, grid: (u32, u32, u32), block: u32, params: &mut [*mut c_void]| {
                        g.k.launch(&g.cu, f as crate::cu::CuFunction, grid, (block, 1, 1), 0, st2, params).unwrap();
                    };
                    let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5, mut u6, mut u7) =
                        (r.isc.ptr, max_pools as i32, cells2, msel2 as i32, cnt2, pos0 as i32, hp.kpool as i32, (PF_TOP / hp.kpool.max(1)).max(1) as i32);
                    // ntop in blocks: PF_TOP cells / kpool
                    launch(r.f.idx_select, (t as u32, 1, 1), 1024, &mut [cp(&mut u0), cp(&mut u1), cp(&mut u2), cp(&mut u3), cp(&mut u4), cp(&mut u5), cp(&mut u6), cp(&mut u7)]);
                    unsafe { api.ck((api.cu_event_record)(evs[0] as crate::cu::CuEvent, st2), "isc free").unwrap(); }
                    let (mut n0, mut n1, mut n2, mut n3, mut n4) = (cells2, msel2 as i32, cnt2, pos0 as i32, hp.kpool as i32);
                    let (mut n5, mut n6, mut n7, mut n8, mut n9, mut n10) = (kv.bneed.ptr, kv.btab.ptr, ep, kv.mlist.ptr, kv.ctr.ptr, kv.c as i32);
                    launch(r.f.kvc_need, (t as u32, 1, 1), 256, &mut [cp(&mut n0), cp(&mut n1), cp(&mut n2), cp(&mut n3), cp(&mut n4), cp(&mut n5), cp(&mut n6), cp(&mut n7), cp(&mut n8), cp(&mut n9), cp(&mut n10)]);
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (kv.mlist.ptr, kv.mslot.ptr, kv.ctr.ptr, kv.c as i32, kv.sown.ptr, kv.btab.ptr, kv.bneed.ptr, ep, kv.c as i32);
                    launch(r.f.kvc_alloc, (1, 1, 1), 1024, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                    let (mut f0, mut f1, mut f2, mut f3, mut f4, mut f5, mut f6, mut f7, mut f8) = (kv.mlist.ptr, kv.mslot.ptr, kv.ctr.ptr, kc.ptr, vc.ptr, kv.kcache.ptr, kv.vcache.ptr, kblk as i32, vblk as i32);
                    launch(r.f.kvc_fill, (128, 1, 1), 256, &mut [cp(&mut f0), cp(&mut f1), cp(&mut f2), cp(&mut f3), cp(&mut f4), cp(&mut f5), cp(&mut f6), cp(&mut f7), cp(&mut f8)]);
                    unsafe { api.ck((api.cu_event_record)(lev, st2), "kvc pf done").unwrap(); }
                }
                (kv.btab.ptr, kv.kcache.ptr, kv.vcache.ptr)
            }
            None => (0u64, 0u64, 0u64),
        };
        let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6) = (r.qbuf.ptr, r.qf.ptr, kc.ptr, vc.ptr, r.sc.ptr, r.max_ctx as i32, r.o.ptr);
        let (mut d0, mut d1, mut d2, mut d3, mut d4) = (pos0 as i32, nh as i32, nkv as i32, hd as i32, 1.0f32 / (hd as f32).sqrt());
        let (mut x0, mut x1, mut x2, mut x3, mut x4) = (r.selc.ptr, r.max_sel as i32, if use_sel { r.selcnt.ptr } else { 0u64 }, qs as i32, r.oq8.ptr);
        let (mut kf2, mut vf2) = (self.kv_fmt.0, self.kv_fmt.1);
        if nh / nkv == 8 && envv("QWEN4_ATTN_HEAD").is_none() {
            // grouped attention: one K/V read serves the 8 query heads; split the cells over blocks when tokens are few
            let n_cells = if use_sel { r.max_sel } else { pos0 + t };
            // decode: ~32 cells a split so both K/V groups fill the SMs (2 blocks of 256 cells left 44 SMs idle)
            let per = envv("QWEN4_ATTN_PER").and_then(|v| v.parse().ok()).unwrap_or(32usize);
            let mut ns = ((n_cells + per - 1) / per).min(64).max(1);
            while t * ns > 64 && ns > 1 { ns /= 2; }
            while t * nkv * ns * nh / nkv * (hd + 2) * 4 > r.apart.bytes && ns > 1 { ns /= 2; }
            let (mut g0, mut g1, mut g2, mut g3) = (r.qbuf.ptr, kc.ptr, vc.ptr, r.apart.ptr);
            let (mut g4, mut g5, mut g6, mut g7, mut g8) = (pos0 as i32, nh as i32, nkv as i32, hd as i32, 1.0f32 / (hd as f32).sqrt());
            let (mut g9, mut g10, mut g11, mut g12, mut g13, mut g14) = (r.selc.ptr, r.max_sel as i32, if use_sel { r.selcnt.ptr } else { 0u64 }, kf2, vf2, ns as i32);
            let gc = 512; // at most this many tokens a launch (the partial buffer holds them)
            let mut c0 = 0;
            while c0 < t {
                let tn = (t - c0).min(gc);
                let (mut q0, mut p0) = (g0 + (c0 * nh * hd * 4) as u64, g3);
                let mut pp = (pos0 + c0) as i32;
                let (mut s9, mut s11) = (g9 + (c0 * r.max_sel * 4) as u64, if use_sel { g11 + (c0 * 4) as u64 } else { 0u64 });
                let tc = tn >= 16 && hd == 256 && hp.kpool == 4 && envv("QWEN4_NO_ATTN_TC").is_none();
                let mut win = envv("QWEN4_ATC_WIN").and_then(|v| v.parse::<i32>().ok()).unwrap_or(10240);
                let (mut kt0, mut kk0, mut kv0) = (kv_tab, kv_k, kv_v);
                if tc {
                    // tensor-core tiles of 16 tokens sharing one pass over the union of their selected cells
                    let (mut x0, mut x1, mut x2, mut x3, mut x4, mut x5, mut x6, mut x7) = (q0, g1, g2, p0, pp, tn as i32, g5, g6);
                    let (mut x8, mut x9, mut x10) = (s9, g10, s11);
                    let mut tns = envv("QWEN4_ATC_NS").and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).max(1);
                    while tns > 1 && tn * nh * tns * (hd + 2) * 4 > r.apart.bytes { tns /= 2; }
                    let atc = if kf2 == 0 && vf2 == 0 && envv("QWEN4_ATC1").is_none() { r.f.attn_tc2 } else { r.f.attn_tc };
                    self.rl(atc, (nkv as u32, ((tn + 15) / 16) as u32, tns as u32), 256, &mut [cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4), cp(&mut x5), cp(&mut x6), cp(&mut x7),
                        cp(&mut x8), cp(&mut x9), cp(&mut x10), cp(&mut win), cp(&mut kt0), cp(&mut kk0), cp(&mut kv0), cp(&mut kf2), cp(&mut vf2)]);
                    let (mut m0, mut m1, mut m2, mut m3, mut m4) = (p0, r.qf.ptr + (c0 * qs * 4) as u64, qs as i32, r.o.ptr + (c0 * nh * hd * 4) as u64, r.oq8.ptr + (c0 * q8b(nh * hd)) as u64);
                    let (mut m5, mut m6, mut m7, mut m8) = (nh as i32, nkv as i32, hd as i32, tns as i32);
                    self.rl(r.f.attn_merge, (nh as u32, tn as u32, 1), hd as u32, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7), cp(&mut m8)]);
                    if tns > 1 && envv("QWEN4_ATC_CHECK").is_some() && pos0 > 8192 {
                        // the same tile with one split: relative error of the attention output
                        let g = self.gpu.as_ref().unwrap();
                        let n_o = tn * nh * hd;
                        let mut a2 = vec![0u8; n_o * 4];
                        g.cu.dtoh(&mut a2, m3).unwrap();
                        let mut one = 1u32;
                        self.rl(r.f.attn_tc, (nkv as u32, ((tn + 15) / 16) as u32, one), 256, &mut [cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4), cp(&mut x5), cp(&mut x6), cp(&mut x7),
                            cp(&mut x8), cp(&mut x9), cp(&mut x10), cp(&mut win), cp(&mut kt0), cp(&mut kk0), cp(&mut kv0), cp(&mut kf2), cp(&mut vf2)]);
                        let mut m8b = 1i32;
                        self.rl(r.f.attn_merge, (nh as u32, tn as u32, 1), hd as u32, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7), cp(&mut m8b)]);
                        let mut a1 = vec![0u8; n_o * 4];
                        g.cu.dtoh(&mut a1, m3).unwrap();
                        let f = |v: &[u8]| -> Vec<f32> { v.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
                        let (v1, v2) = (f(&a1), f(&a2));
                        let num: f64 = v1.iter().zip(&v2).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                        let den: f64 = v1.iter().map(|a| (*a as f64).powi(2)).sum();
                        let mx = v1.iter().zip(&v2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        eprintln!("[check] attn_tc pos {} {} splits vs 1: rel err {:.2e}, max abs {:.2e}", pos0 + c0, tns, (num / den).sqrt(), mx);
                        let _ = one; one = 0; let _ = one;
                    }
                    c0 += tn;
                    continue;
                }
                self.rl(r.f.attn_g, (nkv as u32, tn as u32, ns as u32), 256, &mut [cp(&mut q0), cp(&mut g1), cp(&mut g2), cp(&mut p0), cp(&mut pp), cp(&mut g5), cp(&mut g6), cp(&mut g7), cp(&mut g8),
                    cp(&mut s9), cp(&mut g10), cp(&mut s11), cp(&mut g12), cp(&mut g13), cp(&mut g14), cp(&mut kt0), cp(&mut kk0), cp(&mut kv0)]);
                let (mut m0, mut m1, mut m2, mut m3, mut m4) = (p0, r.qf.ptr + (c0 * qs * 4) as u64, qs as i32, r.o.ptr + (c0 * nh * hd * 4) as u64, r.oq8.ptr + (c0 * q8b(nh * hd)) as u64);
                let (mut m5, mut m6, mut m7, mut m8) = (nh as i32, nkv as i32, hd as i32, ns as i32);
                self.rl(r.f.attn_merge, (nh as u32, tn as u32, 1), hd as u32, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7), cp(&mut m8)]);
                c0 += tn;
            }
            let _ = (&mut c0, &mut c1, &mut c2, &mut c3, &mut c4, &mut c5, &mut c6, &mut d0, &mut d1, &mut d2, &mut d3, &mut d4, &mut x0, &mut x1, &mut x2, &mut x3, &mut x4);
            self.rmv(ow, r.o.ptr, r.oq8.ptr, r.out.ptr, t);
            return Ok(());
        }
        self.rl(r.f.attn, (nh as u32, t as u32, 1), hd as u32, &mut [cp(&mut c0), cp(&mut c1), cp(&mut c2), cp(&mut c3), cp(&mut c4), cp(&mut c5), cp(&mut c6),
            cp(&mut d0), cp(&mut d1), cp(&mut d2), cp(&mut d3), cp(&mut d4), cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4), cp(&mut kf2), cp(&mut vf2)]);
        self.rmv(ow, r.o.ptr, r.oq8.ptr, r.out.ptr, t);
        Ok(())
    }

    /// The MoE of one layer for `t` rows: a decode step's window, or a chunk of the prompt. `pos` is the pass's
    /// `State.pos`, the position of its first token: it tells a routing-trace line (`QWEN4_TRACE`, src/qwen4_trace.rs)
    /// where the pass was, and whether it is a prompt chunk. `r_moe_tab` is this for the hybrid path of at most 2 rows.
    fn r_moe(&self, r: &Resident, il: usize, l: &Layer, gl: &GLayer, t: usize, pos: usize) {
        let hp = &self.hp;
        let g = self.gpu.as_ref().unwrap();
        if hybrid_ok(t, hp.n_used) && il < hp.n_layer && g.cpu.is_some() && envv("QWEN4_TAB").map(|v| v != "0").unwrap_or(true)
            && [l.gate_exps.ty, l.up_exps.ty, l.down_exps.ty].iter().all(|&ty| crate::qwen4_cpu::supported(ty))
            && l.gate_exps.ty == l.up_exps.ty {
            return self.r_moe_tab(r, il, l, gl, t, pos);
        }
        let (ne, ff, k) = (hp.n_embd, hp.n_ff_exp, hp.n_used);
        let pairs = t * k;
        // experts predicted for this layer by the previous one: stream them in while this layer's pre-MoE work runs
        let pred_now = r.pred.lock().unwrap().take();
        if let Some((pl, list)) = pred_now.as_ref() {
            if *pl == il {
                let tp = Instant::now();
                self.r_prefetch_list(r, il, list);
                prof_add(4, tp);
            }
        }
        let npred = if t <= 8 && il + 1 < hp.n_layer { envv("QWEN4_PRED").and_then(|v| v.parse().ok()).unwrap_or(0usize).min(16) } else { 0 };
        self.rmv(&l.gate_inp, r.mixed.ptr, r.mq8.ptr, r.logits.ptr, t);
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
            (r.logits.ptr, hp.n_expert as i32, k as i32, r.ids.ptr, r.wts.ptr, gl.gsh.ptr, r.mixed.ptr, ne as i32, r.sg.ptr);
        self.rl(r.f.route2, (t as u32, 1, 1), hp.n_expert as u32, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
        self.gt_layer(il, GT_L2);
        // shared expert gate|up (one matrix) runs while the host waits for the routing; rows follow the routed pairs
        let sh_gu = r.ge.ptr + (pairs * 2 * ff * 4) as u64;
        self.rmv(&l.cat_sh, r.mixed.ptr, r.mq8.ptr, sh_gu, t);
        if npred > 0 {
            // next layer's router on this layer's MoE input: a guess at which experts it will want
            let nl = &self.layers[il + 1];
            self.rmv(&nl.gate_inp, r.mixed.ptr, r.mq8.ptr, r.plog.ptr, t);
            let ngl = &r.layers[il + 1];
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
                (r.plog.ptr, hp.n_expert as i32, npred as i32, r.pids.ptr, r.pwts.ptr, ngl.gsh.ptr, r.mixed.ptr, ne as i32, r.psg.ptr);
            self.rl(r.f.route2, (t as u32, 1, 1), hp.n_expert as u32, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
        }
        // the MTP layer (il == n_layer, its own expert cache) too: missed experts on the CPU instead of a synchronous
        // copy into VRAM (opt-in QWEN4_MTP_CPU=1: faster with promotion off, slower with it on, as the cache never fills)
        let mtp_cpu = il >= hp.n_layer && g.mtp_experts.is_some() && envv("QWEN4_MTP_CPU").as_deref() == Some("1");
        let hybrid = hybrid_ok(t, k) && (il < hp.n_layer || mtp_cpu) && g.cpu.is_some() && envv("QWEN4_IDS1").is_none()
            && [l.gate_exps.ty, l.up_exps.ty, l.down_exps.ty].iter().all(|&ty| crate::qwen4_cpu::supported(ty));
        if hybrid {
            let cm = g.cpu.as_ref().unwrap();
            // QWEN4_BELL=1: after a ring the host answered late, the sync above returns while the bell thread may still
            // compute with the same thread pool, and a second user of that pool can wait forever (with QWEN4_MTP_CPU=1).
            // The engine is going then: fail here, as `r_moe_tab` does, before the pool is touched (review of 7 Dec).
            if let Some(m) = cm.bell_failure() {
                panic!("the bell thread did not answer a ring: {m}");
            }
            g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(cm.hx as *mut u8, t * ne * 4) }, r.mixed.ptr, g.cu.st_main).unwrap();
        }
        let hid = r.h_ids.get() as *mut u8;
        g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(hid, pairs * 4) }, r.ids.ptr, g.cu.st_main).unwrap();
        if npred > 0 {
            g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(hid.add(pairs * 4), t * npred * 4) }, r.pids.ptr, g.cu.st_main).unwrap();
        }
        g.cu.sync().unwrap();
        // QWEN4_BELL=1: `late` can be set during the sync above (the combine the step was still waiting on). A CPU job
        // started after it would use the thread pool while the bell thread may still be answering it. Checked here too,
        // after the sync, for the same reason as before it (review of 9 Dec).
        if hybrid {
            let cm = g.cpu.as_ref().unwrap();
            if let Some(m) = cm.bell_failure() {
                panic!("the bell thread did not answer a ring: {m}");
            }
        }
        let ids: Vec<usize> = (0..pairs).map(|i| unsafe { *(hid as *const i32).add(i) } as usize).collect();
        // routing trace (QWEN4_TRACE, issue #81): a pass of a trunk layer keeps whether each pair's expert was in the
        // store when this pass looked it up. The MTP layer has its own store and no window rows: not traced. A prompt
        // chunk is as wide as --chunk, so the flags are a buffer of the pass's size, allocated only for a traced pass.
        let tr = crate::qwen4_trace::get().filter(|tr| il < hp.n_layer && tr.traces());
        let mut hit: Vec<bool> = tr.as_ref().map(|_| vec![true; pairs]).unwrap_or_default();
        if let Some((pl, list)) = pred_now.as_ref() {
            if *pl == il {
                let hit = ids.iter().filter(|e| list.contains(e)).count();
                r.pred_hit.fetch_add(hit as u64, std::sync::atomic::Ordering::Relaxed);
                r.pred_tot.fetch_add(ids.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if npred > 0 {
            let p: Vec<usize> = (0..t * npred).map(|i| unsafe { *(hid as *const i32).add(pairs + i) } as usize).collect();
            *r.pred.lock().unwrap() = Some((il + 1, p));
        }
        {
            let mut pend = r.pre_pending.lock().unwrap();
            if *pend == Some(il) {
                let api = &g.cu.api;
                unsafe { api.ck((api.cu_stream_wait_event)(g.cu.st_main, r.ev_pre as crate::cu::CuEvent, 0), "prefetch join").unwrap() };
                *pend = None;
            }
        }
        // expert device pointers via the VRAM cache (missing ones staged in parallel, then DMA)
        let tu = Instant::now();
        let mut ex: Vec<(Mat, Mat, Mat)> = ids.iter().map(|&e| (l.gate_exps.expert(e, ff), l.up_exps.expert(e, ff), l.down_exps.expert(e, ne))).collect();
        let mut cpu_pairs: Vec<usize> = Vec::new();
        if hybrid {
            // cached experts run on the GPU; the others on the CPU from RAM, and get queued for promotion
            let cm = g.cpu.as_ref().unwrap();
            let main_layer = il < hp.n_layer;
            let mut c = if main_layer { g.experts.as_ref().unwrap() } else { g.mtp_experts.as_ref().unwrap() }.lock().unwrap();
            if main_layer { cm.poll(g, &mut c); }
            let mut missed: Vec<usize> = Vec::new();
            for (s, &e) in ids.iter().enumerate() {
                let mut p = c.peek(il, e);
                if tr.is_some() { hit[s] = p.is_some(); } // the store's answer, taken before QWEN4_FAKE_HIT
                if p.is_none() && envv("QWEN4_FAKE_HIT").is_some() {
                    p = Some(c.base); // timing only: pretend everything is in VRAM (wrong weights)
                }
                let (gm, um, dm) = &mut ex[s];
                match p {
                    Some(p) => {
                        gm.dev = p;
                        um.dev = p + gm.data.len() as u64;
                        dm.dev = p + (gm.data.len() + um.data.len()) as u64;
                    }
                    None => {
                        gm.dev = 0;
                        um.dev = 0;
                        dm.dev = 0;
                        cpu_pairs.push(s);
                        if !missed.contains(&e) {
                            missed.push(e);
                        }
                    }
                }
            }
            if main_layer && envv("QWEN4_NO_PROMOTE").is_none() {
                for &e in missed.iter().filter(|&&e| cm.admit(il, e)) {
                    cm.request(g, &mut c, (il as u16, e as u16), [l.gate_exps.expert(e, ff).data, l.up_exps.expert(e, ff).data, l.down_exps.expert(e, ne).data]);
                }
            }
        } else {
            if let Some(cm) = g.cpu.as_ref() {
                cm.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let cache = if il >= hp.n_layer { g.mtp_experts.as_ref().unwrap() } else { g.experts.as_ref().unwrap() };
            let mut c = cache.lock().unwrap();
            let mut miss: Vec<(usize, u64)> = Vec::new();
            let mut done: Vec<(usize, u64)> = Vec::new();
            for (s, &e) in ids.iter().enumerate() {
                let p = if let Some(&(_, p)) = done.iter().find(|(ee, _)| *ee == e) {
                    p
                } else {
                    let (p, fill) = c.slot(il, e);
                    if fill {
                        miss.push((s, p));
                    }
                    done.push((e, p));
                    p
                };
                let (gm, um, dm) = &mut ex[s];
                gm.dev = p;
                um.dev = p + gm.data.len() as u64;
                dm.dev = p + (gm.data.len() + um.data.len()) as u64;
            }
            drop(c);
            if tr.is_some() {
                // a pair whose expert took a slot now was not in the store. The pairs are looked up one by one here, so
                // a later row of this pass that routes to the same expert finds it: a hit, as the store answered it.
                for &(ms, _) in &miss { hit[ms] = false; }
            }
            let sz = |s: usize| ex[s].0.data.len() + ex[s].1.data.len() + ex[s].2.data.len();
            if let Some(ht) = g.host_tier.as_ref() {
                // host tier: fill tier slots that are missing from the file (parallel pieces), then one DMA per expert
                let mut ht = ht.lock().unwrap();
                let mut fills: Vec<(usize, usize)> = Vec::new(); // (index into ex, host slot)
                let mut dma: Vec<(usize, u64, usize)> = Vec::new(); // (host slot, device slot, bytes)
                for &(s, p) in &miss {
                    let (hsl, fill) = ht.slot(il, ids[s]);
                    if fill {
                        fills.push((s, hsl));
                    }
                    dma.push((hsl, p, sz(s)));
                }
                drop(ht);
                let tm = Instant::now();
                if !fills.is_empty() {
                    const PIECE: usize = 64 << 10;
                    let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
                    for &(s, hsl) in &fills {
                        let mut o = hsl;
                        for part in [ex[s].0.data, ex[s].1.data, ex[s].2.data] {
                            let mut a = 0;
                            while a < part.len() {
                                let n = PIECE.min(part.len() - a);
                                pieces.push((part.as_ptr() as usize + a, o + a, n));
                                a += n;
                            }
                            o += part.len();
                        }
                    }
                    let nt = n_threads();
                    let pr = &pieces;
                    par(&|tid| {
                        let mut i = tid;
                        while i < pr.len() {
                            let (src, dst, n) = pr[i];
                            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
                            i += nt;
                        }
                    });
                }
                prof_add(9, tm);
                let td = Instant::now();
                for &(hsl, p, n) in &dma {
                    g.cu.htod_async(p, unsafe { std::slice::from_raw_parts(hsl as *const u8, n) }, g.cu.st_main).unwrap();
                }
                prof_add(10, td);
                miss.clear();
            }
            let half = STAGE_BYTES / 2;
            let mut i0 = 0;
            let mut hb = 0usize; // staging half in use
            while i0 < miss.len() {
            let mut i1 = i0;
            let mut tot = 0;
            while i1 < miss.len() && tot + sz(miss[i1].0) <= half {
                tot += sz(miss[i1].0);
                i1 += 1;
            }
            assert!(i1 > i0, "expert larger than half the staging buffer");
            let batch: Vec<(usize, u64)> = miss[i0..i1].to_vec();
            let mut offs = Vec::with_capacity(batch.len());
            let mut o = hb * half;
            for &(s, _) in &batch {
                offs.push(o);
                o += sz(s);
            }
            if i0 > 0 && hb == 0 {
                g.cu.sync().unwrap(); // the DMA two batches back read this half
            }
            let hs = SPtr(g.hstage as *mut f32);
            let nt = n_threads();
            let ex_ref = &ex;
            let miss_ref = &batch;
            let offs_ref = &offs;
            let miss = &batch;
            {
                let tm = Instant::now();
                // split every missing expert into 256 KB pieces so all threads copy, even for one miss
                const PIECE: usize = 64 << 10;
                let mut pieces: Vec<(usize, usize, usize)> = Vec::new(); // (src addr, dst offset, len)
                for (kk, &(s, _)) in miss_ref.iter().enumerate() {
                    let mut o = offs_ref[kk];
                    for part in [ex_ref[s].0.data, ex_ref[s].1.data, ex_ref[s].2.data] {
                        let mut a = 0;
                        while a < part.len() {
                            let n = PIECE.min(part.len() - a);
                            pieces.push((part.as_ptr() as usize + a, o + a, n));
                            a += n;
                        }
                        o += part.len();
                    }
                }
                let pieces_ref = &pieces;
                par(&|tid| {
                    if g.files.is_empty() {
                        let mut i = tid;
                        while i < pieces_ref.len() {
                            let (src, dst, n) = pieces_ref[i];
                            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, (hs.get() as *mut u8).add(dst), n) };
                            i += nt;
                        }
                        return;
                    }
                    let mut kk = tid;
                    while kk < miss_ref.len() {
                        let s = miss_ref[kk].0;
                        let mut dst = unsafe { (hs.get() as *mut u8).add(offs_ref[kk]) };
                        for part in [ex_ref[s].0.data, ex_ref[s].1.data, ex_ref[s].2.data] {
                            unsafe {
                                {
                                    use std::os::windows::fs::FileExt;
                                    let off = (part.as_ptr() as usize - g.map_base) as u64;
                                    let buf = std::slice::from_raw_parts_mut(dst, part.len());
                                    let mut done = 0;
                                    while done < buf.len() {
                                        let n = g.files[tid].seek_read(&mut buf[done..], off + done as u64).expect("expert read");
                                        assert!(n > 0, "short expert read");
                                        done += n;
                                    }
                                }
                                dst = dst.add(part.len());
                            }
                        }
                        kk += nt;
                    }
                });
                prof_add(9, tm);
                let td = Instant::now();
                for (kk, &(s, p)) in miss.iter().enumerate() {
                    let src = unsafe { std::slice::from_raw_parts((g.hstage as *const u8).add(offs[kk]), sz(s)) };
                    g.cu.htod_async(p, src, g.cu.st_main).unwrap();
                }
                if envv("QWEN4_PROF").is_some() {
                    g.cu.sync().unwrap();
                }
                prof_add(10, td);
            }
            if hb == 1 && i1 < miss.len() { /* next batch reuses half 0: synced at its start */ }
            hb ^= 1;
            i0 = i1;
            }
        }
        if let Some(tr) = tr { tr.rows(pos, il, k, &ids, &hit[..pairs]); }
        prof_add(4, tu);
        self.gt_layer(il, GT_LX); // this path synced above: from here its expert kernels run
        // routed experts: one grouped launch each for gate, up and down (engine moe_ids_mmvq over the pair ids)
        let nx = hp.n_expert;
        let hs = r.h_slots as *mut u64;
        for (p, &e) in ids.iter().enumerate() {
            unsafe {
                *hs.add(e) = ex[p].0.dev;
                *hs.add(nx + e) = ex[p].1.dev;
                *hs.add(2 * nx + e) = ex[p].2.dev;
            }
        }
        g.cu.htod_async(r.d_slots.ptr, unsafe { std::slice::from_raw_parts(hs as *const u8, 3 * nx * 8) }, g.cu.st_main).unwrap();
        let ids4 = envv("QWEN4_IDS1").is_none();
        let grouped = |which: usize, w: &Mat, x: u64, y: u64, every: usize| {
            if ids4 && w.n_out % 16 == 0 {
                let (mut ty, mut sl, mut idp, mut xp, mut yp) = (w.dev_ty as i32, r.d_slots.ptr + (which * nx * 8) as u64, r.ids.ptr, x, y);
                let (mut xe, mut ni, mut no) = (every as i32, w.n_in as i32, w.n_out as i32);
                self.rl(r.f.moe_ids4, ((w.n_out / 16) as u32, pairs as u32, 1), 128, &mut [cp(&mut ty), cp(&mut sl), cp(&mut idp), cp(&mut xp), cp(&mut yp), cp(&mut xe), cp(&mut ni), cp(&mut no), cp(&mut 0i64)]);
                return;
            }
            let (mut ty, mut sl, mut idp, mut xp, mut yp) = (w.dev_ty as i32, r.d_slots.ptr + (which * nx * 8) as u64, r.ids.ptr, x, y);
            let (mut xe, mut cnt, mut ni, mut no, mut nxx, mut zm) = (every as i32, pairs as i32, w.n_in as i32, w.n_out as i32, nx as i32, 0i32);
            g.k.launch(&g.cu, g.k.moe_ids_mmvq, (((w.n_out + 3) / 4) as u32, pairs as u32, 1), (128, 1, 1), 0, g.cu.st_main,
                &mut [cp(&mut ty), cp(&mut sl), cp(&mut idp), cp(&mut xp), cp(&mut yp), cp(&mut xe), cp(&mut cnt), cp(&mut ni), cp(&mut no), cp(&mut nxx), cp(&mut zm)]).unwrap();
        };
        // big chunks: groups of up to 8 pairs per expert, weights read once per group
        let ngroups_launch = if t > 8 { self.r_groups(r, &ids, k) } else { 0 };
        let grouped_big = |which: usize, w: &Mat, x: u64, y: u64, is_down: bool| {
            for gi in 0..ngroups_launch {
                let (mut ty, mut sl, mut gp, mut xp, mut yp) = (w.dev_ty as i32, r.d_slots.ptr + (which * nx * 8) as u64, r.grp.ptr + (gi * GRP_BYTES) as u64, x, y);
                let (mut ni, mut no, mut dn) = (w.n_in as i32, w.n_out as i32, is_down as i32);
                g.k.launch(&g.cu, g.k.moe_grouped_mmvq, (((w.n_out + 3) / 4) as u32, 256, 1), (128, 1, 1), 0, g.cu.st_main,
                    &mut [cp(&mut ty), cp(&mut sl), cp(&mut gp), cp(&mut xp), cp(&mut yp), cp(&mut ni), cp(&mut no), cp(&mut dn)]).unwrap();
            }
        };
        // gate and up rows sit back to back in a cache slot: one [2ff] matrix per expert
        let mut gu = ex[0].0;
        gu.n_out = 2 * ff;
        if t > 8 {
            grouped_big(0, &gu, r.mq8.ptr, r.ge.ptr, false);
        } else {
            grouped(0, &gu, r.mq8.ptr, r.ge.ptr, k);
        }
        let (mut g0, mut g1, mut g2) = (r.ge.ptr, ff as i32, r.eq8.ptr);
        self.rl(r.f.silu_q8, ((ff / 256) as u32, (pairs + t) as u32, 1), 256, &mut [cp(&mut g0), cp(&mut g1), cp(&mut g2)]);
        if t > 8 {
            grouped_big(2, &ex[0].2, r.eq8.ptr, r.ed.ptr, true);
        } else {
            let timed = envv("QWEN4_TIMEDOWN").is_some();
            if timed { unsafe { (g.cu.api.cu_event_record)(r.ev_t0 as crate::cu::CuEvent, g.cu.st_main) }; }
            grouped(2, &ex[0].2, r.eq8.ptr, r.ed.ptr, 1);
            if timed {
                unsafe { (g.cu.api.cu_event_record)(r.ev_t1 as crate::cu::CuEvent, g.cu.st_main) };
                g.cu.sync().unwrap();
                let mut ms = 0f32;
                unsafe { (g.cu.api.cu_event_elapsed_time)(&mut ms, r.ev_t0 as crate::cu::CuEvent, r.ev_t1 as crate::cu::CuEvent) };
                DOWN_US.fetch_add((ms * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
                DOWN_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if envv("QWEN4_DOWN2").is_some() {
                grouped(2, &ex[0].2, r.eq8.ptr, r.ed.ptr, 1);
            }
        }
        self.rmv(&l.down_sh, 0, r.eq8.ptr + (pairs * q8b(ff)) as u64, r.dsh.ptr, t);
        if !cpu_pairs.is_empty() {
            // the GPU skips these pairs (null slot); their rows of `ed` come from the CPU before the combine
            let tc = Instant::now();
            let cm = g.cpu.as_ref().unwrap();
            let x = unsafe { std::slice::from_raw_parts(cm.hx as *const f32, t * ne) };
            let list: Vec<crate::qwen4_cpu::CpuExpert> = cpu_pairs.iter().map(|&s| crate::qwen4_cpu::CpuExpert {
                gate: ex[s].0.data, up: ex[s].1.data, down: ex[s].2.data, tg: ex[s].0.ty, tu: ex[s].1.ty, td: ex[s].2.ty,
                x: s / k, out: (cm.hout + s * ne * 4) as *mut f32,
            }).collect();
            {
                let mut sc = cm.scratch.lock().unwrap();
                let t0 = Instant::now();
                let nu = crate::qwen4_cpu::moe(&cm.pool, &mut sc, x, ne, ff, &list);
                cm.cpu_distinct.fetch_add(nu as u64, std::sync::atomic::Ordering::Relaxed);
                let m = list.len().min(HYB_PAIRS);
                CPU_HIST[m].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                CPU_HISTN[m].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if pairs <= HYB_PAIRS && envv("QWEN4_ROWS_HTOD").is_none() {
                // read from mapped memory by a kernel: small H2D copies queue behind promotion DMAs on the copy engine
                let mask = pair_mask(&cpu_pairs);
                let (mut i0, mut i1, mut i2, mut i3) = (cm.dout, r.ed.ptr, mask, ne as i32);
                self.rl(r.f.import_rows, (2, pairs as u32, 1), 256, &mut [cp(&mut i0), cp(&mut i1), cp(&mut i2), cp(&mut i3)]);
            } else {
                for &s in &cpu_pairs {
                    let src = unsafe { std::slice::from_raw_parts((cm.hout + s * ne * 4) as *const u8, ne * 4) };
                    g.cu.htod_async(r.ed.ptr + (s * ne * 4) as u64, src, g.cu.st_main).unwrap();
                }
            }
            cm.cpu_experts.fetch_add(cpu_pairs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            prof_add(9, tc);
        }
        if t >= 64 && r.hpre != 0 && envv("QWEN4_PREFETCH").is_some() {
            let tp = Instant::now();
            self.r_prefetch(r, (il + 1) % self.hp.n_layer);
            prof_add(4, tp);
        }
    }

    /// Hybrid decode MoE without a host round trip on the GPU path: the cached experts are found through the
    /// device slot table right after routing; the host learns the ids from an async copy, computes the
    /// uncached experts on the CPU while the GPU runs the cached ones, and uploads their rows before the combine.
    /// `pos` is the pass's `State.pos`: where a routing-trace line says the pass was (`QWEN4_TRACE`).
    fn r_moe_tab(&self, r: &Resident, il: usize, l: &Layer, gl: &GLayer, t: usize, pos: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let hp = &self.hp;
        let g = self.gpu.as_ref().unwrap();
        let cm = g.cpu.as_ref().unwrap();
        let api = &g.cu.api;
        let (ne, ff, k, nx) = (hp.n_embd, hp.n_ff_exp, hp.n_used, hp.n_expert);
        let pairs = t * k;
        cm.tabk.store(r.f.tab_set, Relaxed);
        if cm.dirty.swap(false, Relaxed) {
            // promotions in flight point at slots the rebuild may no longer know about: let them land first
            let mut c = g.experts.as_ref().unwrap().lock().unwrap();
            cm.drain(g, &mut c);
            cm.tab_rebuild(g, &c);
        }
        // the table as this layer's kernels will see it (bookkeeping below may change the mirror meanwhile)
        let mut snap = [0u64; 256];
        unsafe { std::ptr::copy_nonoverlapping((cm.htab as *const u64).add(il * 256), snap.as_mut_ptr(), 256) };
        let fuse2 = envv("QWEN4_NO_FUSE2").is_none() && l.gate_inp.dev_ty == GgmlType::F32 && ne % 4 == 0 && nx <= 512 && ff <= 1024 && ff % 32 == 0;
        let hid = cm.hids as *mut u8;
        if fuse2 {
            // router GEMV + softmax/top-k + shared gate + export in one launch (last-block-done)
            let cnt = r.logits.ptr + (r.logits.bytes - 256) as u64; // ticket counter past the logits rows (zeroed, reset by its last block)
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = (l.gate_inp.dev, r.mixed.ptr, ne as i32, nx as i32, k as i32, t as i32, r.logits.ptr, cnt);
            let (mut a8, mut a9, mut a10, mut a11, mut a12, mut a13) = (r.ids.ptr, r.wts.ptr, gl.gsh.ptr, r.sg.ptr, cm.dids, cm.dx);
            self.rl(r.f.router_fused, (((nx + 3) / 4) as u32, 1, 1), 128, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7),
                cp(&mut a8), cp(&mut a9), cp(&mut a10), cp(&mut a11), cp(&mut a12), cp(&mut a13)]);
        } else {
        self.rmv(&l.gate_inp, r.mixed.ptr, r.mq8.ptr, r.logits.ptr, t);
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
            (r.logits.ptr, nx as i32, k as i32, r.ids.ptr, r.wts.ptr, gl.gsh.ptr, r.mixed.ptr, ne as i32, r.sg.ptr);
        self.rl(r.f.route2, (t as u32, 1, 1), nx as u32, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
        {
            let (mut e0, mut e1, mut e2, mut e3, mut e4, mut e5) = (r.ids.ptr, pairs as i32, r.mixed.ptr, (t * ne) as i32, cm.dids, cm.dx);
            self.rl(r.f.export, (4, 1, 1), 256, &mut [cp(&mut e0), cp(&mut e1), cp(&mut e2), cp(&mut e3), cp(&mut e4), cp(&mut e5)]);
        }
        }
        self.gt_layer(il, GT_L2);
        // QWEN4_BELL=1: the card decides the misses from the device table, as this layer's expert kernels read it, and rings.
        // A host thread computes them while this thread queues the rest of the layer: no wait below, no CPU job here.
        let bell = cm.bell.as_ref();
        if let Some(b) = bell {
            if let Some(m) = cm.bell_failure() {
                panic!("the bell thread did not answer a ring: {m}");
            }
            if hybrid_fused(t, k) {
                b.combine.store(true, Relaxed);
            }
            let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5) = (r.ids.ptr, r.wts.ptr, pairs as i32, t as i32, k as i32, il as i32);
            let (mut b6, mut b7, mut b8, mut b9) = (cm.dtab.ptr + (il * 256 * 8) as u64, r.mixed.ptr, cm.dx, ne as i32);
            let (mut b10, mut b11, mut b12) = (b.dev, b.seq.ptr, b.mask.ptr);
            self.rl(r.f.tab_bell, (1, 1, 1), 256, &mut [cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6),
                cp(&mut b7), cp(&mut b8), cp(&mut b9), cp(&mut b10), cp(&mut b11), cp(&mut b12)]);
            // the ring is the host thread's start signal: this query is what hands WDDM the launches (src/main.rs:22388)
            g.cu.kick();
        }
        unsafe { api.ck((api.cu_event_record)(cm.ev_ids as crate::cu::CuEvent, g.cu.st_main), "ids rec").unwrap() };
        // GPU: shared expert and every cached routed expert, no host decision needed
        let sh_gu = r.ge.ptr + (pairs * 2 * ff * 4) as u64;
        let tab = cm.dtab.ptr + (il * 256 * 8) as u64;
        let ty_gu = l.gate_exps.ty as i32;
        let ty_d = l.down_exps.ty as i32;
        let down_off = (ff * (l.gate_exps.rb + l.up_exps.rb)) as i64;
        if fuse2 {
            // gate|up of routed + shared experts in one launch; silu*up -> Q8_1 inside the down launch (also shared)
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9, mut a10) =
                (ty_gu, tab, r.ids.ptr, r.mq8.ptr, r.ge.ptr, k as i32, ne as i32, (2 * ff) as i32, pairs as i32, l.cat_sh.dev_ty as i32, l.cat_sh.dev);
            let grouped_verify = t == 2 && envv("QWEN4_VERIFY_SHARE_EXPERTS").as_deref() == Some("1");
            let gu = if grouped_verify { r.f.moe_gu5_verify } else { r.f.moe_gu5 };
            let down = if grouped_verify { r.f.moe_down5_verify } else { r.f.moe_down5 };
            self.rl(gu, ((2 * ff / 16) as u32, (pairs + t) as u32, 1), 128, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut a9), cp(&mut a10)]);
            let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6, mut b7, mut b8, mut b9, mut b10, mut b11) =
                (ty_d, tab, r.ids.ptr, r.ge.ptr, r.ed.ptr, ff as i32, ne as i32, pairs as i32, down_off, l.down_sh.dev_ty as i32, l.down_sh.dev, r.dsh.ptr);
            self.rl(down, ((ne / 32) as u32, (pairs + t) as u32, 1), 256, &mut [cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6), cp(&mut b7), cp(&mut b8), cp(&mut b9), cp(&mut b10), cp(&mut b11)]);
        } else {
        self.rmv(&l.cat_sh, r.mixed.ptr, r.mq8.ptr, sh_gu, t);
        let ids4 = |ty: i32, x: u64, y: u64, every: usize, n_in: usize, n_out: usize, woff: i64| {
            let (mut a0, mut a1, mut a2, mut a3, mut a4) = (ty, tab, r.ids.ptr, x, y);
            let (mut a5, mut a6, mut a7, mut a8) = (every as i32, n_in as i32, n_out as i32, woff);
            self.rl(r.f.moe_ids4, ((n_out / 16) as u32, pairs as u32, 1), 128, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
        };
        ids4(ty_gu, r.mq8.ptr, r.ge.ptr, k, ne, 2 * ff, 0);
        let (mut g0, mut g1, mut g2) = (r.ge.ptr, ff as i32, r.eq8.ptr);
        self.rl(r.f.silu_q8, ((ff / 256) as u32, (pairs + t) as u32, 1), 256, &mut [cp(&mut g0), cp(&mut g1), cp(&mut g2)]);
        ids4(ty_d, r.eq8.ptr, r.ed.ptr, 1, ff, ne, down_off);
        self.rmv(&l.down_sh, 0, r.eq8.ptr + (pairs * q8b(ff)) as u64, r.dsh.ptr, t);
        }
        self.gt_layer(il, GT_LX);
        // promotion bookkeeping while the GPU works: finished DMAs become table entries, queued misses get slots
        {
            let mut c = g.experts.as_ref().unwrap().lock().unwrap();
            cm.poll(g, &mut c);
            if let Some(b) = bell {
                // the layers and ids the bell thread has seen since the last layer, in ring order: the LRU stamps and the hit
                // count of the decision this thread made itself before, made here because the cache is this thread's
                for (pl, ids) in b.shared.touched.lock().unwrap().drain(..) {
                    for e in ids {
                        let _ = c.peek(pl, e);
                    }
                }
            }
            let pend: Vec<(usize, usize)> = std::mem::take(&mut *cm.pending.lock().unwrap());
            for (pl, e) in pend {
                let lp = &self.layers[pl];
                cm.request(g, &mut c, (pl as u16, e as u16), [lp.gate_exps.expert(e, ff).data, lp.up_exps.expert(e, ff).data, lp.down_exps.expert(e, ne).data]);
            }
        }
        if let Some(b) = bell {
            // QWEN4_BELL=1 ends the layer here for this thread: the bell thread answers the ring (the CPU rows, the promotions)
            // and the combine waits for its ack. The unfused combine imports the CPU rows first: that kernel waits itself.
            if !hybrid_fused(t, k) {
                let (mut i0, mut i1, mut i2, mut i3, mut i4, mut i5) = (cm.dout, r.ed.ptr, b.mask.ptr, ne as i32, b.dev, b.seq.ptr);
                self.rl(r.f.import_rows_bell, (2, pairs as u32, 1), 256, &mut [cp(&mut i0), cp(&mut i1), cp(&mut i2), cp(&mut i3), cp(&mut i4), cp(&mut i5)]);
            }
            return;
        }
        // host: which pairs the table did not have (the GPU skipped them)
        let tu = Instant::now();
        unsafe { api.ck((api.cu_event_sync)(cm.ev_ids as crate::cu::CuEvent), "ids wait").unwrap() };
        let ids: Vec<usize> = (0..pairs).map(|i| unsafe { *(hid as *const i32).add(i) } as usize).collect();
        if let Some(tr) = crate::qwen4_trace::get().filter(|tr| tr.traces() && pairs <= crate::qwen4_trace::PAIRS_MAX) {
            // the table this layer's kernels read is the store as they saw it: 1 = the pair ran from VRAM
            let mut hit = [false; crate::qwen4_trace::PAIRS_MAX];
            for s in 0..pairs { hit[s] = snap[ids[s]] != 0; }
            tr.rows(pos, il, k, &ids, &hit[..pairs]);
        }
        let mut cpu_pairs: Vec<usize> = Vec::new();
        let mut missed: Vec<usize> = Vec::new();
        {
            let mut c = g.experts.as_ref().unwrap().lock().unwrap();
            for (s, &e) in ids.iter().enumerate() {
                let _ = c.peek(il, e); // LRU stamp and hit statistics
                if snap[e] == 0 {
                    cpu_pairs.push(s);
                    if !missed.contains(&e) {
                        missed.push(e);
                    }
                }
            }
        }
        prof_add(4, tu);
        if !cpu_pairs.is_empty() {
            let tc = Instant::now();
            let x = unsafe { std::slice::from_raw_parts(cm.hx as *const f32, t * ne) };
            let list: Vec<crate::qwen4_cpu::CpuExpert> = cpu_pairs.iter().map(|&s| cpu_expert(&l.gate_exps, &l.up_exps, &l.down_exps, ids[s], s, k, ff, ne, cm.hout)).collect();
            {
                let mut sc = cm.scratch.lock().unwrap();
                let t0 = Instant::now();
                let nu = crate::qwen4_cpu::moe(&cm.pool, &mut sc, x, ne, ff, &list);
                cm.cpu_distinct.fetch_add(nu as u64, Relaxed);
                let m = list.len().min(HYB_PAIRS);
                CPU_HIST[m].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                CPU_HISTN[m].fetch_add(1, Relaxed);
            }
            let mask = pair_mask(&cpu_pairs);
            if hybrid_fused(t, k) {
                cm.mask.store(mask, Relaxed); // read by the fused combine (r_moe_post_norm)
            } else {
                let (mut i0, mut i1, mut i2, mut i3) = (cm.dout, r.ed.ptr, mask, ne as i32);
                self.rl(r.f.import_rows, (2, pairs as u32, 1), 256, &mut [cp(&mut i0), cp(&mut i1), cp(&mut i2), cp(&mut i3)]);
            }
            cm.cpu_experts.fetch_add(cpu_pairs.len() as u64, Relaxed);
            prof_add(9, tc);
            if envv("QWEN4_NO_PROMOTE").is_none() {
                // queued: the slot reservation and its table write happen at the next layer, off the critical path
                let mut pend = cm.pending.lock().unwrap();
                for &e in missed.iter().filter(|&&e| cm.admit(il, e)) {
                    pend.push((il, e));
                }
            }
        }
    }

    /// Stream every routed expert of layer `il` that is not cached into VRAM on the copy stream (prefill).
    fn r_prefetch(&self, r: &Resident, il: usize) {
        let g = self.gpu.as_ref().unwrap();
        let api = &g.cu.api;
        // the previous prefetch must be done with the staging buffer
        unsafe { api.ck((api.cu_event_sync)(r.ev_pre as crate::cu::CuEvent), "prefetch wait").unwrap() };
        let l = &self.layers[il];
        let (ff, ne) = (self.hp.n_ff_exp, self.hp.n_embd);
        let mut todo: Vec<(usize, u64, [&[u8]; 3])> = Vec::new(); // (staging offset, slot, parts)
        let mut off = 0usize;
        {
            let mut c = g.experts.as_ref().unwrap().lock().unwrap();
            for e in 0..self.hp.n_expert {
                let parts = [l.gate_exps.expert(e, ff).data, l.up_exps.expert(e, ff).data, l.down_exps.expert(e, ne).data];
                let sz: usize = parts.iter().map(|p| p.len()).sum();
                if off + sz > PRE_BYTES {
                    break;
                }
                let (p, fill) = c.slot(il, e);
                if fill {
                    todo.push((off, p, parts));
                    off += sz;
                }
            }
        }
        if todo.is_empty() {
            return;
        }
        const PIECE: usize = 64 << 10;
        let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
        for (o, _, parts) in &todo {
            let mut d = *o;
            for part in parts {
                let mut a = 0;
                while a < part.len() {
                    let n = PIECE.min(part.len() - a);
                    pieces.push((part.as_ptr() as usize + a, d + a, n));
                    a += n;
                }
                d += part.len();
            }
        }
        let base = r.hpre;
        let nt = n_threads();
        let pr = &pieces;
        par(&|tid| {
            let mut i = tid;
            while i < pr.len() {
                let (src, dst, n) = pr[i];
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, (base as *mut u8).add(dst), n) };
                i += nt;
            }
        });
        for (o, p, parts) in &todo {
            let sz: usize = parts.iter().map(|q| q.len()).sum();
            let src = unsafe { std::slice::from_raw_parts((base as *const u8).add(*o), sz) };
            g.cu.htod_async(*p, src, g.cu.st_swap).unwrap();
        }
        unsafe { api.ck((api.cu_event_record)(r.ev_pre as crate::cu::CuEvent, g.cu.st_swap), "prefetch record").unwrap() };
        *r.pre_pending.lock().unwrap() = Some(il);
    }

    /// Bring the listed experts of layer `il` into VRAM on the copy stream (through the pinned tier).
    fn r_prefetch_list(&self, r: &Resident, il: usize, list: &[usize]) {
        let g = self.gpu.as_ref().unwrap();
        let ht = match g.host_tier.as_ref() { Some(h) => h, None => return };
        let l = &self.layers[il];
        let (ff, ne) = (self.hp.n_ff_exp, self.hp.n_embd);
        let mut todo: Vec<(usize, u64, usize)> = Vec::new(); // (expert, device slot, host slot)
        let mut fills: Vec<(usize, usize)> = Vec::new();
        {
            let mut c = g.experts.as_ref().unwrap().lock().unwrap();
            let mut h = ht.lock().unwrap();
            for &e in list {
                if todo.iter().any(|t| t.0 == e) { continue; }
                let (p, fill) = c.slot(il, e);
                if !fill { continue; }
                let (hs, hfill) = h.slot(il, e);
                if hfill { fills.push((e, hs)); }
                todo.push((e, p, hs));
            }
        }
        if todo.is_empty() { return; }
        if !fills.is_empty() {
            const PIECE: usize = 64 << 10;
            let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
            for &(e, hs) in &fills {
                let mut o = hs;
                for part in [l.gate_exps.expert(e, ff).data, l.up_exps.expert(e, ff).data, l.down_exps.expert(e, ne).data] {
                    let mut a = 0;
                    while a < part.len() {
                        let n = PIECE.min(part.len() - a);
                        pieces.push((part.as_ptr() as usize + a, o + a, n));
                        a += n;
                    }
                    o += part.len();
                }
            }
            let nt = n_threads();
            let pr = &pieces;
            par(&|tid| {
                let mut i = tid;
                while i < pr.len() {
                    let (src, dst, n) = pr[i];
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
                    i += nt;
                }
            });
        }
        for &(e, p, hs) in &todo {
            let n = l.gate_exps.expert(e, ff).data.len() + l.up_exps.expert(e, ff).data.len() + l.down_exps.expert(e, ne).data.len();
            g.cu.htod_async(p, unsafe { std::slice::from_raw_parts(hs as *const u8, n) }, g.cu.st_swap).unwrap();
        }
        let api = &g.cu.api;
        unsafe { api.ck((api.cu_event_record)(r.ev_pre as crate::cu::CuEvent, g.cu.st_swap), "pred record").unwrap() };
        *r.pre_pending.lock().unwrap() = Some(il);
    }

    /// Re-launch the last layer's routed down projection on its real inputs (timing probe).
    pub fn bench_last_down(&self) -> Result<(), String> {
        let r = self.res_gpu.as_ref().ok_or("no resident")?;
        let g = self.gpu.as_ref().unwrap();
        let api = &g.cu.api;
        let l = &self.layers[self.hp.n_layer - 1];
        let (ff, ne) = (self.hp.n_ff_exp, self.hp.n_embd);
        let w = l.down_exps.expert(0, ne);
        let mut e0: crate::cu::CuEvent = std::ptr::null_mut();
        let mut e1: crate::cu::CuEvent = std::ptr::null_mut();
        unsafe { (api.cu_event_create)(&mut e0, 0); (api.cu_event_create)(&mut e1, 0); }
        for (name, x) in [("real x", r.eq8.ptr), ("zero x", r.ed.ptr + (64 << 20))] {
            let run = || {
                let (mut ty, mut sl, mut idp, mut xp, mut yp) = (w.ty as i32, r.d_slots.ptr + (2 * self.hp.n_expert * 8) as u64, r.ids.ptr, x, r.ed.ptr);
                let (mut xe, mut ni, mut no) = (1i32, ff as i32, ne as i32);
                self.rl(r.f.moe_ids4, ((ne / 16) as u32, 8, 1), 128, &mut [cp(&mut ty), cp(&mut sl), cp(&mut idp), cp(&mut xp), cp(&mut yp), cp(&mut xe), cp(&mut ni), cp(&mut no), cp(&mut 0i64)]);
            };
            let _ = name;
            run();
            unsafe { (api.cu_event_record)(e0, g.cu.st_main) };
            for _ in 0..50 { run(); }
            unsafe { (api.cu_event_record)(e1, g.cu.st_main) };
            g.cu.sync()?;
            let mut ms = 0f32;
            unsafe { (api.cu_event_elapsed_time)(&mut ms, e0, e1) };
            eprintln!("[bench] last-layer down, {}: {:.1} us", name, ms * 1000.0 / 50.0);
        }
        Ok(())
    }


    /// Layer-major prefill of a long prompt: super-chunks of PRE_S tokens; every layer loads each expert once per
    /// super-chunk (double-buffered in the VRAM expert-cache region, filled by a helper thread + the copy stream).
    /// Warm start: the experts the last prompt tokens used most go back into VRAM (background when the hybrid CPU MoE
    /// is on). `h` = use counts per (layer, expert). Called after a layer-major prefill and after a prompt-cache restore.
    fn warm_experts(&self, h: Vec<u32>, n_toks: usize, tw: Instant) -> Result<(), String> {
        const WARM_W: usize = 1024;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        let api = &g.cu.api;
        let hp = &self.hp;
        let (ne, ff, nx) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
        let toks_len = n_toks;
        let (pft, t_pf) = (envv("QWEN4_PFT").is_some(), tw);
        let mut c = g.experts.as_ref().ok_or("no expert cache")?.lock().unwrap();
        let lay_bytes = nx * c.slot_bytes;
        if g.ram_limit_bytes > 0 && PF_STAGE.get().is_none() && (2 * lay_bytes > g.ram_limit_bytes / 4) {
            return Ok(());
        }
        let hst = pf_stage(g, lay_bytes).0;
        let parts = |il: usize, e: usize| -> [&[u8]; 3] {
            let l = &self.layers[il];
            [l.gate_exps.expert(e, ff).data, l.up_exps.expert(e, ff).data, l.down_exps.expert(e, ne).data]
        };
        static WEV: OnceLock<[usize; 2]> = OnceLock::new();
        let wev = *WEV.get_or_init(|| { let ev = || { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e as usize }; [ev(), ev()] });
        let ev_dma = [wev[0] as crate::cu::CuEvent, wev[1] as crate::cu::CuEvent];
        let _ = pft; let _ = t_pf;
            let mut cand: Vec<(u32, usize, usize)> = (0..hp.n_layer * nx).filter(|&i| h[i] > 0).map(|i| (h[i], i / nx, i % nx)).collect();
            cand.sort_by(|a, b| b.0.cmp(&a.0));
            cand.truncate(c.n_slots);
            let mut by_layer: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
            if g.cpu.is_some() && envv("QWEN4_SYNC_WARM").is_none() {
                // background: reserve the slots now (invisible until published), stage on a CPU thread, DMA + publish
                // from the decode thread's poll; 64 slots stay free for promotions
                cand.truncate(c.n_slots.saturating_sub(64));
                for &(_, il, e) in &cand { by_layer[il].push(e); }
                let cm = g.cpu.as_ref().unwrap();
                let mut jobs: Vec<WarmJob> = Vec::new();
                let mut warm_next = 0usize;
                let mut pieces_all: Vec<Vec<(usize, usize, usize)>> = Vec::new();
                for il in 0..hp.n_layer {
                    if by_layer[il].is_empty() { continue; }
                    let half = jobs.len() % 2;
                    let mut pieces = Vec::new();
                    let mut dsts = Vec::new();
                    let mut o = 0usize;
                    for &e in &by_layer[il] {
                        // the cache was just cleared (every slot free, stamp 0): reserve() would return the lowest free
                        // index, so take slots in order instead of its O(slots) scan per expert
                        let sl = warm_next; warm_next += 1; c.resv[sl] = true;
                        let pr = parts(il, e);
                        let mut d = o;
                        for part in pr {
                            let mut a = 0;
                            while a < part.len() {
                                let m = (256usize << 10).min(part.len() - a);
                                pieces.push((part.as_ptr() as usize + a, half * lay_bytes + d + a, m));
                                a += m;
                            }
                            d += part.len();
                        }
                        dsts.push((c.base + (sl * c.slot_bytes) as u64, o, d - o, (il as u16, e as u16), sl));
                        o = d;
                    }
                    let ev = { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e as usize };
                    jobs.push(WarmJob { dsts, half, ev, st: 0 });
                    pieces_all.push(pieces);
                }
                if pft { eprintln!("[pft] {:7.1} ms: warm jobs built", t_pf.elapsed().as_secs_f64() * 1e3); }
                let nj = jobs.len();
                let staged = std::sync::Arc::new((0..nj).map(|_| std::sync::atomic::AtomicBool::new(false)).collect::<Vec<_>>());
                let free = std::sync::Arc::new((0..nj).map(|i| std::sync::atomic::AtomicBool::new(i < 2)).collect::<Vec<_>>());
                let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                // the staging halves must not be overwritten while this prefill's last DMAs may still read them
                for e in ev_dma { unsafe { api.ck((api.cu_event_sync)(e), "stage idle")? }; }
                let (st2, fr2, sp2, base) = (staged.clone(), free.clone(), stop.clone(), hst);
                let thread = std::thread::spawn(move || {
                    use std::sync::atomic::Ordering;
                    for (i, pieces) in pieces_all.into_iter().enumerate() {
                        while !fr2[i].load(Ordering::Acquire) {
                            if sp2.load(Ordering::Relaxed) { return; }
                            std::thread::sleep(std::time::Duration::from_micros(200));
                        }
                        if sp2.load(Ordering::Relaxed) { return; }
                        // 6 copy threads (the decode thread and its CPU-expert pool keep the other cores)
                        let pr = &pieces;
                        std::thread::scope(|ws| {
                            for w in 0..6usize {
                                ws.spawn(move || {
                                    let mut q = w;
                                    while q < pr.len() {
                                        let (src, dst, m) = pr[q];
                                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, (base + dst) as *mut u8, m) };
                                        q += 6;
                                    }
                                });
                            }
                        });
                        st2[i].store(true, Ordering::Release);
                    }
                });
                c.hits = 0;
                c.misses = 0;
                *cm.warm.lock().unwrap() = Some(Warm { jobs, staged, free, stop, thread: Some(thread), stage: hst, half_bytes: lay_bytes, t0: Instant::now(), bytes: 0 });
                eprintln!("[qwen4] warm start: {} experts used by the last {} prompt tokens stream into VRAM in the background", cand.len(), WARM_W.min(toks_len));
            } else {
            for &(_, il, e) in &cand { by_layer[il].push(e); }
            let mut half = 0usize;
            let mut bytes = 0usize;
            for il in 0..hp.n_layer {
                if by_layer[il].is_empty() { continue; }
                let base = hst + half * lay_bytes;
                unsafe { api.ck((api.cu_event_sync)(ev_dma[half]), "warm half")? };
                let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
                let mut dsts: Vec<(u64, usize, usize)> = Vec::new(); // (cache slot, staging offset, bytes)
                let mut o = 0usize;
                for &e in &by_layer[il] {
                    let (p, _) = c.slot(il, e);
                    let pr = parts(il, e);
                    let mut d = o;
                    for part in pr {
                        let mut a = 0;
                        while a < part.len() {
                            let m = (256usize << 10).min(part.len() - a);
                            pieces.push((part.as_ptr() as usize + a, base + d + a, m));
                            a += m;
                        }
                        d += part.len();
                    }
                    dsts.push((p, o, d - o));
                    o = d;
                }
                let nt = n_threads();
                let pr = &pieces;
                par(&|tid| {
                    let mut i = tid;
                    while i < pr.len() {
                        let (src, dst, m) = pr[i];
                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, m) };
                        i += nt;
                    }
                });
                for &(p, so, m) in &dsts {
                    g.cu.htod_async(p, unsafe { std::slice::from_raw_parts((base + so) as *const u8, m) }, g.cu.st_swap)?;
                    bytes += m;
                }
                unsafe { api.ck((api.cu_event_record)(ev_dma[half], g.cu.st_swap), "warm rec")? };
                half ^= 1;
            }
            for e in ev_dma { unsafe { api.ck((api.cu_event_sync)(e), "warm done")? }; }
            c.hits = 0;
            c.misses = 0;
            eprintln!("[qwen4] warm start: {} experts ({:.2} GB) used by the last {} prompt tokens back in VRAM in {:.2}s",
                cand.len(), bytes as f64 / 1e9, WARM_W.min(toks_len), tw.elapsed().as_secs_f64());
            }
        Ok(())
    }

    /// per attention layer: VRAM block-cache misses so far and how many of them stayed in host memory
    pub fn kvc_stats(&self) {
        let (Some(g), Some(r)) = (self.gpu.as_ref(), self.res_gpu.as_ref()) else { return };
        let _ = g.cu.sync();
        for (il, gl) in r.layers.iter().enumerate() {
            if let GMix::Attn { kvc: Some(kv), .. } = &gl.mix {
                let mut b = vec![0u8; 16];
                if g.cu.dtoh(&mut b, kv.ctr.ptr).is_err() { continue; }
                let v = |i: usize| i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                eprintln!("[qwen4] block cache layer {}: {} misses, {} left in host memory (epoch {})", il, v(3), v(2), kv.epoch.load(std::sync::atomic::Ordering::Relaxed));
            }
        }
    }

    /// Prompt cache (BasinKV-style reuse of a prefix): the GPU-resident state after a prefill, as host buffers in a
    /// fixed order. GDN conv + recurrent state and the PLE history whole; per attention layer the first `pos` K/V
    /// cells, the raw-key ring and the pooled keys of the filled blocks. Restoring it is lossless: the decode/prefill
    /// that follows sees exactly the state the original prefill left.
    fn state_buffers(&self, pos: usize) -> Vec<(u64, usize)> {
        let hp = &self.hp;
        let r = self.res_gpu.as_ref().unwrap();
        let hb = |f: i32| match f { 0 => hp.head_dim * 2, 1 => hp.head_dim, 2 => hp.head_dim / 32 * 34, 4 => hp.head_dim / 16 * 10, _ => hp.head_dim / 32 * 18 };
        let (krow, vrow) = (hp.n_head_kv * hb(self.kv_fmt.0), hp.n_head_kv * hb(self.kv_fmt.1));
        let mut v = Vec::new();
        for gl in &r.layers {
            match &gl.mix {
                GMix::Gdn { st, s, .. } => {
                    let conv = st.current();
                    v.push((conv.ptr, conv.bytes));
                    v.push((s.ptr, s.bytes));
                }
                GMix::Attn { kc, vc, rk, pk, .. } => {
                    v.push((kc.ptr(), pos * krow));
                    v.push((vc.ptr(), pos * vrow));
                    v.push((rk.ptr, rk.bytes));
                    v.push((pk.ptr(), ((pos / hp.kpool.max(1) + 1) * hp.idx_dim * 2).min(pk.bytes())));
                }
            }
        }
        if let Some(t) = r.ple.as_ref() { v.push((t.9.ptr, t.9.bytes)); }
        v
    }

    fn read_hm_row(&self, row: usize) -> Result<Vec<u8>, String> {
        if self.mtp.is_none() {
            return Ok(Vec::new());
        }
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        let row_bytes = HC * self.hp.n_embd * 4;
        if r.hm.bytes < (row + 1) * row_bytes {
            return Ok(Vec::new());
        }
        g.cu.sync()?;
        let mut buf = vec![0u8; row_bytes];
        g.cu.dtoh(&mut buf, r.hm.ptr + (row * row_bytes) as u64)?;
        Ok(buf)
    }

    fn write_hm_row0(&self, bytes: &[u8]) -> Result<(), String> {
        if self.mtp.is_none() || bytes.is_empty() {
            return Ok(());
        }
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        let row_bytes = HC * self.hp.n_embd * 4;
        if bytes.len() != row_bytes || r.hm.bytes < row_bytes {
            return Ok(());
        }
        g.cu.htod(r.hm.ptr, bytes)
    }

    fn copy_hm_row_to0(&self, row: usize) -> Result<(), String> {
        if row == 0 || self.mtp.is_none() {
            return Ok(());
        }
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        let row_bytes = HC * self.hp.n_embd * 4;
        if r.hm.bytes < (row + 1) * row_bytes {
            return Ok(());
        }
        g.cu.dtod_async(r.hm.ptr, r.hm.ptr + (row * row_bytes) as u64, row_bytes, g.cu.st_main)
    }

    pub fn clear_live_session(&self) {
        *self.live_session.lock().unwrap() = None;
    }

    /// Captures the non-KV recurrent/ring state (~86 MB) at prompt end so Tier 1 RAM resume
    /// can rewind past generated tokens without re-prefilling the prompt.
    fn capture_fixed_state(&self) -> Result<Vec<Vec<u8>>, String> {
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        g.cu.sync()?;
        let mut out = Vec::new();
        for gl in &r.layers {
            match &gl.mix {
                GMix::Gdn { st, s, .. } => {
                    let conv = st.current();
                    let mut b0 = vec![0u8; conv.bytes];
                    g.cu.dtoh(&mut b0, conv.ptr)?;
                    out.push(b0);
                    let mut b1 = vec![0u8; s.bytes];
                    g.cu.dtoh(&mut b1, s.ptr)?;
                    out.push(b1);
                }
                GMix::Attn { rk, .. } => {
                    let mut b = vec![0u8; rk.bytes];
                    g.cu.dtoh(&mut b, rk.ptr)?;
                    out.push(b);
                }
            }
        }
        if let Some(t) = r.ple.as_ref() {
            let mut b = vec![0u8; t.9.bytes];
            g.cu.dtoh(&mut b, t.9.ptr)?;
            out.push(b);
        }
        Ok(out)
    }

    fn restore_fixed_state(&self, bufs: &[Vec<u8>], snap_pos: usize) -> Result<(), String> {
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        g.cu.sync()?;
        let mut idx = 0usize;
        let hp = &self.hp;
        for gl in &r.layers {
            match &gl.mix {
                GMix::Gdn { st, s, .. } => {
                    let conv = st.current();
                    let b0 = bufs.get(idx).ok_or("snapshot missing GDN conv")?;
                    if b0.len() != conv.bytes { return Err("snapshot GDN conv size mismatch".into()); }
                    g.cu.htod(conv.ptr, b0)?;
                    idx += 1;
                    let b1 = bufs.get(idx).ok_or("snapshot missing GDN state")?;
                    if b1.len() != s.bytes { return Err("snapshot GDN state size mismatch".into()); }
                    g.cu.htod(s.ptr, b1)?;
                    idx += 1;
                }
                GMix::Attn { rk, pk, kvc, .. } => {
                    let b = bufs.get(idx).ok_or("snapshot missing rk")?;
                    if b.len() != rk.bytes { return Err("snapshot rk size mismatch".into()); }
                    g.cu.htod(rk.ptr, b)?;
                    idx += 1;
                    // Zero pooled-key blocks past snap_pos so old turn's generated tail cannot bleed into attention.
                    let keep_pk = ((snap_pos / hp.kpool.max(1)) + 1) * hp.idx_dim * 2;
                    match pk {
                        KvStore::Vram(gv) if gv.bytes > keep_pk => {
                            let api = &g.cu.api;
                            unsafe { api.ck((api.cu_memset_d8_async)(gv.ptr + keep_pk as u64, 0, gv.bytes - keep_pk, g.cu.st_main), "zero pk tail")? };
                        }
                        KvStore::Host { bytes, pinned, .. } => {
                            let nb = bytes.load(std::sync::atomic::Ordering::Relaxed);
                            if nb > keep_pk {
                                let p = *pinned.lock().unwrap();
                                unsafe { std::ptr::write_bytes((p as *mut u8).add(keep_pk), 0, nb - keep_pk); }
                            }
                        }
                        _ => {}
                    }
                    if let Some(kv) = kvc {
                        let neg = vec![0xFFu8; kv.btab.bytes.max(kv.sown.bytes)];
                        g.cu.htod(kv.btab.ptr, &neg[..kv.btab.bytes])?;
                        g.cu.htod(kv.sown.ptr, &neg[..kv.sown.bytes])?;
                        g.cu.htod(kv.ctr.ptr, &vec![0u8; kv.ctr.bytes])?;
                    }
                }
            }
        }
        if let Some(t) = r.ple.as_ref() {
            let b = bufs.get(idx).ok_or("snapshot missing PLE hist")?;
            if b.len() != t.9.bytes { return Err("snapshot PLE size mismatch".into()); }
            g.cu.htod(t.9.ptr, b)?;
        }
        g.cu.sync()?;
        Ok(())
    }

    fn capture_prompt_snap(&self, st: &State) -> Result<PromptEndSnap, String> {
        let fixed_bufs = self.capture_fixed_state()?;
        let hm_last = self.read_hm_row(0)?;
        Ok(PromptEndSnap {
            tokens: st.tokens.clone(),
            pos: st.pos,
            mtp_pos: st.mtp_pos,
            hm_last,
            fixed_bufs,
        })
    }

    fn try_live_prefix_resume(&self, ids: &[i32], min_restored: usize) -> Result<Option<(State, usize, &'static str)>, String> {
        let mut guard = self.live_session.lock().unwrap();
        let Some(live) = guard.as_ref() else { return Ok(None); };
        let tier0_ok = live.pos > 0
            && live.pos < ids.len()
            && live.pos >= min_restored
            && live.tokens.len() >= live.pos
            && ids[..live.pos] == live.tokens[..live.pos];
        let tier1_ok = !tier0_ok
            && live.prompt_snap.as_ref().map(|s| {
                s.pos > 0 && s.pos < ids.len() && s.pos >= min_restored && s.tokens.len() >= s.pos && ids[..s.pos] == s.tokens[..s.pos]
            }).unwrap_or(false);
        if !tier0_ok && !tier1_ok {
            return Ok(None);
        }
        let live = guard.take().unwrap();
        drop(guard);
        if tier0_ok {
            let mut st = State::new(self);
            st.tokens = live.tokens[..live.pos].to_vec();
            st.pos = live.pos;
            st.mtp_pos = live.mtp_pos;
            self.write_hm_row0(&live.hm_last)?;
            return Ok(Some((st, live.pos, "live-ram")));
        }
        let snap = live.prompt_snap.unwrap();
        self.restore_fixed_state(&snap.fixed_bufs, snap.pos)?;
        let mut st = State::new(self);
        st.tokens = snap.tokens[..snap.pos].to_vec();
        st.pos = snap.pos;
        st.mtp_pos = snap.mtp_pos;
        self.write_hm_row0(&snap.hm_last)?;
        Ok(Some((st, snap.pos, "ram-snap")))
    }

    /// Flush the current live session to SSD if it hasn't been persisted yet (called at end of turn
    /// and before Level 2 idle sleep). Returns `true` if a new SSD entry was written.
    pub fn flush_live_session_to_disk(&self, store: &crate::kvstore::Store, min_tokens: usize, now_unix: u64) -> Result<bool, String> {
        let (tokens, pos, mtp_pos, hm_last) = {
            let guard = self.live_session.lock().unwrap();
            let Some(live) = guard.as_ref() else { return Ok(false); };
            if live.flushed_to_disk || live.pos < min_tokens || live.tokens.len() < live.pos {
                return Ok(false);
            }
            (live.tokens[..live.pos].to_vec(), live.pos, live.mtp_pos, live.hm_last.clone())
        };
        let ids_u32: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let blocks = crate::kvstore::chain_hashes(&ids_u32);
        let full = pos / crate::kvstore::BLOCK_TOKENS;
        let last = if pos % crate::kvstore::BLOCK_TOKENS == 0 && full > 0 {
            blocks[full - 1]
        } else {
            let prev = if full == 0 { [0u8; 32] } else { blocks[full - 1] };
            crate::kvstore::partial_hash(&prev, &ids_u32[full * crate::kvstore::BLOCK_TOKENS..])
        };
        let name = crate::kvstore::manifest_name(&last);
        let stem = name.strip_suffix(".kvmanifest").unwrap_or(&name);
        let data_name = format!("{}.kvdata", stem);
        std::fs::create_dir_all(&store.dir).map_err(|e| format!("disk cache mkdir: {}", e))?;
        let final_path = store.dir.join(&data_name);
        if final_path.exists() {
            let bytes = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
            let m = crate::kvstore::Manifest { blocks, file: data_name, tokens: pos, bytes, created_unix: now_unix, last_used_unix: now_unix };
            let _ = store.touch(&m, now_unix);
            if let Some(live) = self.live_session.lock().unwrap().as_mut() {
                if live.pos == pos { live.flushed_to_disk = true; }
            }
            return Ok(false);
        }
        let tmp_path = store.dir.join(format!("{}.tmp", data_name));
        let mut st = State::new(self);
        st.tokens = tokens;
        st.pos = pos;
        st.mtp_pos = mtp_pos;
        if !hm_last.is_empty() {
            let _ = self.write_hm_row0(&hm_last);
        }
        self.prompt_cache_save(&st, &tmp_path.to_string_lossy(), None)?;
        if let Ok(f) = std::fs::OpenOptions::new().read(true).write(true).open(&tmp_path) {
            let _ = f.sync_all();
        }
        std::fs::rename(&tmp_path, &final_path).map_err(|e| format!("disk cache rename: {}", e))?;
        let bytes = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
        let manifest = crate::kvstore::Manifest {
            blocks,
            file: data_name,
            tokens: pos,
            bytes,
            created_unix: now_unix,
            last_used_unix: now_unix,
        };
        store.record(&manifest).map_err(|e| format!("disk cache manifest: {}", e))?;
        let freed = store.enforce_budget().map_err(|e| format!("disk cache budget: {}", e))?;
        if let Some(live) = self.live_session.lock().unwrap().as_mut() {
            if live.pos == pos { live.flushed_to_disk = true; }
        }
        eprintln!("[qwen4] disk cache: flushed turn ({} tokens, {:.1} MB) to {}, LRU freed {} bytes", pos, bytes as f64 / 1e6, final_path.display(), freed);
        Ok(true)
    }

    pub fn prompt_cache_save(&self, st: &State, path: &str, logits: Option<&Vec<f32>>) -> Result<(), String> {
        use std::io::Write;
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        g.cu.sync()?;
        let t0 = Instant::now();
        let bufs = self.state_buffers(st.pos);
        let tmp = format!("{}.tmp", path);
        let f = std::fs::File::create(&tmp).map_err(|e| format!("prompt cache write: {}", e))?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        let we = |e: std::io::Error| format!("prompt cache write: {}", e);
        let mut hdr: Vec<u8> = Vec::new();
        hdr.extend_from_slice(b"Q4PC1\0\0\0");
        for x in [st.pos as u64, st.tokens.len() as u64, bufs.len() as u64, self.hp.n_layer as u64, self.hp.n_embd as u64, self.kv_fmt.0 as u64, self.kv_fmt.1 as u64] {
            hdr.extend_from_slice(&x.to_le_bytes());
        }
        for t in &st.tokens { hdr.extend_from_slice(&t.to_le_bytes()); }
        w.write_all(&hdr).map_err(we)?;
        // device buffers stream through a pinned bounce buffer (no whole-file allocation)
        let (bb, bn) = pc_bounce(g);
        let mut total = hdr.len();
        for &(p, n) in &bufs {
            w.write_all(&(n as u64).to_le_bytes()).map_err(we)?;
            let mut o = 0;
            while o < n {
                let m = (n - o).min(bn);
                let dst = unsafe { std::slice::from_raw_parts_mut(bb as *mut u8, m) };
                g.cu.dtoh(dst, p + o as u64)?;
                w.write_all(dst).map_err(we)?;
                o += m;
            }
            total += 8 + n;
        }
        let lg: &[f32] = logits.map(|l| l.as_slice()).unwrap_or(&[]);
        let mut tail: Vec<u8> = Vec::new();
        tail.extend_from_slice(&(lg.len() as u64).to_le_bytes());
        for f in lg { tail.extend_from_slice(&f.to_le_bytes()); }
        // expert use of the last prompt tokens (warm start after a restore)
        let hot = self.last_hot.lock().unwrap().clone().unwrap_or_default();
        tail.extend_from_slice(&(hot.len() as u64).to_le_bytes());
        for x in &hot { tail.extend_from_slice(&x.to_le_bytes()); }
        // MTP seed residual row 0 so whole-state SSD restore works seamlessly with --mtp ON
        let hm_last = self.read_hm_row(0).unwrap_or_default();
        tail.extend_from_slice(&(hm_last.len() as u64).to_le_bytes());
        tail.extend_from_slice(&hm_last);
        w.write_all(&tail).map_err(we)?;
        w.flush().map_err(we)?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(|e| format!("prompt cache rename: {}", e))?;
        eprintln!("[qwen4] prompt cache: saved {} tokens ({:.1} MB) to {} in {:.2}s", st.tokens.len(), (total + tail.len()) as f64 / 1e6, path, t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Restore a saved prefix if its tokens start `ids`; returns (tokens restored, logits if the whole prompt matched).
    pub fn prompt_cache_load(&self, st: &mut State, path: &str, ids: &[i32]) -> Result<Option<(usize, Option<Vec<f32>>)>, String> {
        use std::io::Read;
        let t0 = Instant::now();
        let Ok(f) = std::fs::File::open(path) else { return Ok(None) };
        let mut rd = std::io::BufReader::with_capacity(8 << 20, f);
        let re = |e: std::io::Error| format!("prompt cache {}: {}", path, e);
        let mut h = [0u8; 64];
        if rd.read_exact(&mut h).is_err() || &h[..8] != b"Q4PC1\0\0\0" { return Ok(None); }
        let u = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
        let (pos, nt, nb) = (u(&h, 8), u(&h, 16), u(&h, 24));
        if u(&h, 32) != self.hp.n_layer || u(&h, 40) != self.hp.n_embd || u(&h, 48) as i32 != self.kv_fmt.0 || u(&h, 56) as i32 != self.kv_fmt.1 { return Ok(None); }
        if nt == 0 || nt > ids.len() || pos != nt { return Ok(None); }
        let mut tb = vec![0u8; 4 * nt];
        rd.read_exact(&mut tb).map_err(re)?;
        let toks: Vec<i32> = tb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if toks[..] != ids[..nt] { return Ok(None); }
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        if pos > r.max_ctx { return Ok(None); }
        self.kv_grow(pos + 64)?;
        let bufs = self.state_buffers(pos);
        if bufs.len() != nb { return Ok(None); }
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        g.cu.sync()?;
        let (bb, bn) = pc_bounce(g);
        let mut l8 = [0u8; 8];
        for &(p, n) in &bufs {
            rd.read_exact(&mut l8).map_err(re)?;
            let m = u64::from_le_bytes(l8) as usize;
            if m != n { return Err(format!("prompt cache {}: buffer size {} != {}", path, m, n)); }
            let mut o = 0;
            while o < n {
                let k = (n - o).min(bn);
                let dst = unsafe { std::slice::from_raw_parts_mut(bb as *mut u8, k) };
                rd.read_exact(dst).map_err(re)?;
                g.cu.htod(p + o as u64, dst)?;
                o += k;
            }
        }
        let mut rest = Vec::new();
        rd.read_to_end(&mut rest).map_err(re)?;
        let b = rest;
        let mut o = 0;
        // the VRAM block cache over host K/V holds no valid blocks now
        for gl in &r.layers {
            if let GMix::Attn { kvc: Some(kv), .. } = &gl.mix {
                let neg = vec![0xFFu8; kv.btab.bytes.max(kv.sown.bytes)];
                g.cu.htod(kv.btab.ptr, &neg[..kv.btab.bytes])?;
                g.cu.htod(kv.sown.ptr, &neg[..kv.sown.bytes])?;
                g.cu.htod(kv.ctr.ptr, &vec![0u8; kv.ctr.bytes])?;
            }
        }
        let nl = if o + 8 <= b.len() { u(&b, o) } else { 0 }; o += 8;
        if o + 4 * nl > b.len() { return Err(format!("prompt cache {}: truncated logits", path)); }
        let lg: Vec<f32> = (0..nl).map(|i| f32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap())).collect();
        o += 4 * nl;
        let hot: Vec<u32> = if o + 8 <= b.len() {
            let nh = u(&b, o); o += 8;
            if o + 4 * nh <= b.len() {
                let v = (0..nh).map(|i| u32::from_le_bytes(b[o + 4 * i..o + 4 * i + 4].try_into().unwrap())).collect();
                o += 4 * nh;
                v
            } else { Vec::new() }
        } else { Vec::new() };
        if o + 8 <= b.len() {
            let nhm = u(&b, o); o += 8;
            if nhm > 0 && o + nhm <= b.len() && self.mtp.is_some() {
                self.write_hm_row0(&b[o..o + nhm])?;
            }
        }
        st.tokens = toks;
        st.pos = pos;
        if self.mtp.is_some() {
            st.mtp_pos = pos.saturating_sub(1);
        }
        if hot.len() == self.hp.n_layer * self.hp.n_expert && envv("QWEN4_NO_WARM").is_none() {
            // the same warm start a prefill would have done: clear the cache, stream the hot experts back
            {
                let mut c = g.experts.as_ref().unwrap().lock().unwrap();
                if let Some(cm) = g.cpu.as_ref() { cm.warm_cancel(g, &mut c); cm.drain(g, &mut c); }
                c.map.clear();
                c.owner.iter_mut().for_each(|o| *o = None);
                c.stamp.iter_mut().for_each(|x| *x = 0);
                c.resv.iter_mut().for_each(|x| *x = false);
                if let Some(cm) = g.cpu.as_ref() { cm.dirty.store(true, std::sync::atomic::Ordering::Relaxed); }
            }
            *self.last_hot.lock().unwrap() = Some(hot.clone());
            self.warm_experts(hot, nt, Instant::now())?;
        }
        eprintln!("[qwen4] prompt cache: restored {} of {} prompt tokens from {} in {:.2}s", nt, ids.len(), path, t0.elapsed().as_secs_f64());
        Ok(Some((nt, if nt == ids.len() && nl > 0 { Some(lg) } else { None })))
    }

    /// `state_buffers` with names (`l<il>.conv/.rec` for GDN layers, `l<il>.kc/.vc/.rk/.pk` for
    /// attention layers, `ple` for the PLE history), in exactly the same order: chunk slicing is
    /// decided by these names (`chunk_slices`).
    fn state_buffers_named(&self, pos: usize) -> Vec<(String, u64, usize)> {
        let hp = &self.hp;
        let r = self.res_gpu.as_ref().unwrap();
        let hb = |f: i32| match f { 0 => hp.head_dim * 2, 1 => hp.head_dim, 2 => hp.head_dim / 32 * 34, 4 => hp.head_dim / 16 * 10, _ => hp.head_dim / 32 * 18 };
        let (krow, vrow) = (hp.n_head_kv * hb(self.kv_fmt.0), hp.n_head_kv * hb(self.kv_fmt.1));
        let mut v = Vec::new();
        for (il, gl) in r.layers.iter().enumerate() {
            match &gl.mix {
                GMix::Gdn { st, s, .. } => {
                    let conv = st.current();
                    v.push((format!("l{il}.conv"), conv.ptr, conv.bytes));
                    v.push((format!("l{il}.rec"), s.ptr, s.bytes));
                }
                GMix::Attn { kc, vc, rk, pk, .. } => {
                    v.push((format!("l{il}.kc"), kc.ptr(), pos * krow));
                    v.push((format!("l{il}.vc"), vc.ptr(), pos * vrow));
                    v.push((format!("l{il}.rk"), rk.ptr, rk.bytes));
                    v.push((format!("l{il}.pk"), pk.ptr(), ((pos / hp.kpool.max(1) + 1) * hp.idx_dim * 2).min(pk.bytes())));
                }
            }
        }
        if let Some(t) = r.ple.as_ref() { v.push(("ple".to_string(), t.9.ptr, t.9.bytes)); }
        v
    }

    /// The slices one chunk `[prev_pos, end_pos]` stores, as (name, device ptr, offset, len,
    /// position-scaled) in `state_buffers` order. Starts from the pure proportional rule
    /// (`chunk_slices`, exact for `kc`/`vc`) and refines each `pk` seam to the exact pooled-block
    /// size at `prev_pos` under that layer's allocation cap.
    fn chunk_plan(&self, prev_pos: usize, end_pos: usize) -> Vec<(String, u64, usize, usize, bool)> {
        let named = self.state_buffers_named(end_pos);
        let refs: Vec<(&str, usize)> = named.iter().map(|(n, _, s)| (n.as_str(), *s)).collect();
        let mut slices = chunk_slices(&refs, prev_pos, end_pos);
        let hp = &self.hp;
        let r = self.res_gpu.as_ref().unwrap();
        for ((name, _, _), sl) in named.iter().zip(slices.iter_mut()) {
            if name.ends_with(".pk") {
                let il: usize = name[1..name.find('.').unwrap()].parse().unwrap_or(0);
                let cap = match &r.layers[il].mix { GMix::Attn { pk, .. } => pk.bytes(), _ => 0 };
                let endb = sl.1 + sl.2;
                let off = kvck_pk_seam(prev_pos, hp.kpool, hp.idx_dim, cap, endb);
                sl.1 = off;
                sl.2 = endb - off;
            }
        }
        slices.into_iter().zip(named.iter()).map(|((n, off, len), (_, ptr, _))| {
            let scaled = n.ends_with(".kc") || n.ends_with(".vc") || n.ends_with(".pk");
            (n, *ptr, off, len, scaled)
        }).collect()
    }

    /// Append the checkpoint chunk covering absolute positions `[prev_pos, pos]` (the state after
    /// prefilling up to `pos`, `st.tokens` holding every token up to there): write
    /// `dir/chunk-<prev_pos>-<pos>.kvchunk` atomically (tmp + rename). Only the FNV-1a chain values
    /// over the token ids are stored, never the tokens themselves; the previous chain value is
    /// recomputed from `st.tokens[..prev_pos]` so a stale file from another prompt can never be
    /// chained onto by accident (the loader's hash check rejects it). Synchronous v1 (see the
    /// async follow-up note at the helpers); callers log a failure once and never fail the prefill.
    pub fn prompt_cache_append_chunk(&self, st: &State, dir: &Path, prev_pos: usize, pos: usize) -> Result<(), String> {
        use std::io::Write;
        if pos <= prev_pos || pos > st.tokens.len() {
            return Err(format!("kv chunk range {}..{} outside {} saved tokens", prev_pos, pos, st.tokens.len()));
        }
        let g = self.gpu.as_ref().ok_or("no GPU")?;
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        if pos > r.max_ctx { return Err(format!("kv chunk end {} past max context {}", pos, r.max_ctx)); }
        let t0 = Instant::now();
        let prev_fnv = kvck_fnv_update(KVCK_FNV_OFFSET, &st.tokens[..prev_pos]);
        let chunk_fnv = kvck_fnv_update(prev_fnv, &st.tokens[prev_pos..pos]);
        std::fs::create_dir_all(dir).map_err(|e| format!("kv chunk mkdir {}: {}", dir.display(), e))?;
        let plan = self.chunk_plan(prev_pos, pos);
        let hdr = KvChunkHeader {
            token_start: prev_pos as u32, token_end: pos as u32, prev_fnv, chunk_fnv,
            n_buffers: plan.len() as u64, n_layer: self.hp.n_layer as u64, n_embd: self.hp.n_embd as u64,
            kv_fmt0: self.kv_fmt.0, kv_fmt1: self.kv_fmt.1,
        };
        g.cu.sync()?;
        let tmp = dir.join(format!("chunk-{}-{}.kvchunk.tmp", prev_pos, pos));
        let fin = dir.join(format!("chunk-{}-{}.kvchunk", prev_pos, pos));
        let we = |e: std::io::Error| format!("kv chunk write {}: {}", fin.display(), e);
        let write = (|| -> Result<u64, String> {
            let f = std::fs::File::create(&tmp).map_err(|e| format!("kv chunk create {}: {}", tmp.display(), e))?;
            let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
            w.write_all(&kvck_header_encode(&hdr)).map_err(we)?;
            let (bb, bn) = pc_bounce(g);
            let mut total = KVCK_HDR_LEN as u64;
            for (_, ptr, off, len, _) in &plan {
                w.write_all(&(*len as u64).to_le_bytes()).map_err(we)?;
                let mut o = 0usize;
                while o < *len {
                    let m = (*len - o).min(bn);
                    let dst = unsafe { std::slice::from_raw_parts_mut(bb as *mut u8, m) };
                    g.cu.dtoh(dst, ptr + (off + o) as u64)?;
                    w.write_all(dst).map_err(we)?;
                    o += m;
                }
                total += 8 + *len as u64;
            }
            w.flush().map_err(we)?;
            Ok(total)
        })();
        let total = match write {
            Ok(t) => t,
            Err(e) => { let _ = std::fs::remove_file(&tmp); return Err(e); }
        };
        std::fs::rename(&tmp, &fin).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("kv chunk rename {}: {}", fin.display(), e)
        })?;
        eprintln!("[qwen4] kv chunk checkpoint: tokens {}..{} ({:.1} MB) to {} in {:.2}s", prev_pos, pos, total as f64 / 1e6, fin.display(), t0.elapsed().as_secs_f64());
        Ok(())
    }

    /// Restore the longest contiguous run of chunk checkpoints from token 0 whose FNV-1a chain
    /// matches `ids` (0 when the first chunk is missing, stale or for another prompt — `st` is then
    /// untouched and the caller runs the full prefill). Position-scaled slices land at their offsets
    /// in the current buffers; fixed-size buffers are copied whole from the last chunk only (the
    /// earlier copies in each file are skipped). Finishes exactly like `prompt_cache_load`: the
    /// VRAM block cache over host K/V is invalidated and `st.tokens`/`st.pos` become the restored
    /// prefix (chunk files carry no logits, so a restore of the whole prompt cannot decode at
    /// once — callers load against the prompt minus its last token, leaving a tail to prefill).
    /// With MTP on, the restored prefix has no MTP-layer
    /// KV (state_buffers holds none, as for the prompt cache): drafts may be poor until the MTP KV
    /// fills again, but every emitted token is still decided by the trunk verify.
    pub fn prompt_cache_load_chunks(&self, st: &mut State, dir: &Path, ids: &[i32]) -> usize {
        use std::io::{Read, Seek, SeekFrom};
        let run = |st: &mut State| -> Result<usize, String> {
            let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
            let g = self.gpu.as_ref().ok_or("no GPU")?;
            let t0 = Instant::now();
            // index the chunk files by their starting token
            let mut by_start: std::collections::HashMap<u32, (u32, PathBuf)> = std::collections::HashMap::new();
            let rd = match std::fs::read_dir(dir) {
                Ok(rd) => rd,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
                Err(e) => return Err(format!("kv chunk dir {}: {}", dir.display(), e)),
            };
            for ent in rd.flatten() {
                let name = ent.file_name();
                let Some(name) = name.to_str() else { continue };
                let Some(mid) = name.strip_prefix("chunk-").and_then(|s| s.strip_suffix(".kvchunk")) else { continue };
                let mut it = mid.split('-');
                if let (Some(a), Some(b), None) = (it.next(), it.next(), it.next()) {
                    if let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) {
                        by_start.insert(a, (b, ent.path()));
                    }
                }
            }
            // validate the chain from token 0 (a bad or unreadable header ends the run, keeping
            // the chunks validated so far)
            let mut chain: Vec<(u32, u32, PathBuf)> = Vec::new();
            let (mut expect, mut prev_fnv) = (0u32, KVCK_FNV_OFFSET);
            while let Some((end, path)) = by_start.get(&expect).cloned() {
                if end <= expect || end as usize > ids.len() { break; }
                let hdr = std::fs::File::open(&path).and_then(|mut f| {
                    let mut hb = [0u8; KVCK_HDR_LEN];
                    f.read_exact(&mut hb)?;
                    Ok(kvck_header_decode(&hb).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad Q4KC1 header"))?)
                });
                let Ok(h) = hdr else { break };
                if h.token_start != expect || h.token_end != end || h.prev_fnv != prev_fnv { break; }
                if h.n_layer as usize != self.hp.n_layer || h.n_embd as usize != self.hp.n_embd
                    || h.kv_fmt0 != self.kv_fmt.0 || h.kv_fmt1 != self.kv_fmt.1 { break; }
                if h.chunk_fnv != kvck_fnv_update(prev_fnv, &ids[expect as usize..end as usize]) { break; }
                prev_fnv = h.chunk_fnv;
                expect = end;
                chain.push((h.token_start, end, path));
            }
            if chain.is_empty() { return Ok(0); }
            let final_pos = chain.last().unwrap().1 as usize;
            if final_pos > r.max_ctx { return Ok(0); }
            self.kv_grow(final_pos + 64)?;
            let named_final = self.state_buffers_named(final_pos);
            g.cu.sync()?;
            // the VRAM block cache over host K/V holds no valid blocks now (as in prompt_cache_load)
            for gl in &r.layers {
                if let GMix::Attn { kvc: Some(kv), .. } = &gl.mix {
                    let neg = vec![0xFFu8; kv.btab.bytes.max(kv.sown.bytes)];
                    g.cu.htod(kv.btab.ptr, &neg[..kv.btab.bytes])?;
                    g.cu.htod(kv.sown.ptr, &neg[..kv.sown.bytes])?;
                    g.cu.htod(kv.ctr.ptr, &vec![0u8; kv.ctr.bytes])?;
                }
            }
            let (bb, bn) = pc_bounce(g);
            let re = |e: std::io::Error| format!("kv chunk read: {}", e);
            for (ci, (cs, ce, path)) in chain.iter().enumerate() {
                let last = ci + 1 == chain.len();
                let plan = self.chunk_plan(*cs as usize, *ce as usize);
                if plan.len() != named_final.len() { return Err(format!("kv chunk {}: {} buffers, model has {}", path.display(), plan.len(), named_final.len())); }
                let f = std::fs::File::open(path).map_err(|e| format!("kv chunk open {}: {}", path.display(), e))?;
                let mut rd = std::io::BufReader::with_capacity(8 << 20, f);
                rd.seek(SeekFrom::Current(KVCK_HDR_LEN as i64)).map_err(re)?;
                let mut l8 = [0u8; 8];
                for (i, (_, _, off, len, scaled)) in plan.iter().enumerate() {
                    rd.read_exact(&mut l8).map_err(re)?;
                    let m = u64::from_le_bytes(l8) as usize;
                    if m != *len { return Err(format!("kv chunk {} buffer {}: stored {} bytes, plan {}", path.display(), i, m, len)); }
                    if *scaled || last {
                        let dst_ptr = named_final[i].1 + *off as u64;
                        let mut o = 0usize;
                        while o < *len {
                            let k = (*len - o).min(bn);
                            let src = unsafe { std::slice::from_raw_parts_mut(bb as *mut u8, k) };
                            rd.read_exact(src).map_err(re)?;
                            g.cu.htod(dst_ptr + o as u64, src)?;
                            o += k;
                        }
                    } else {
                        rd.seek(SeekFrom::Current(*len as i64)).map_err(re)?;
                    }
                }
            }
            st.tokens = ids[..final_pos].to_vec();
            st.pos = final_pos;
            eprintln!("[qwen4] kv chunk checkpoint: restored {} of {} prompt tokens from {} chunk(s) in {} in {:.2}s", final_pos, ids.len(), chain.len(), dir.display(), t0.elapsed().as_secs_f64());
            Ok(final_pos)
        };
        match run(st) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("[qwen4] kv chunk restore failed (full prefill instead): {}", e);
                0
            }
        }
    }

    /// allocate the prefill's pinned staging now (load time) instead of on the first long prompt
    pub fn prefill_prealloc(&self) {
        let Some(g) = self.gpu.as_ref() else { return };
        let Some(ex) = g.experts.as_ref() else { return };
        let lay_bytes = self.hp.n_expert * ex.lock().unwrap().slot_bytes;
        PF_TABH.get_or_init(|| { let (h, _) = g.cu.alloc_pinned(4096 + (2 * PF_PRE_MAX * 8 + 1024) * 4).unwrap(); h as usize });
        pf_stage(g, lay_bytes);
    }

    pub fn prefill_lm(&self, st: &mut State, toks: &[i32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        self.prefill_lm2(st, toks, want_logits, false)
    }

    /// Active `(direct_x, routed_x_bytes, gate_up_bytes)` flags & scratch sizes for layer-major prefill.
    fn lm_buffer_flags(ne: usize, ff: usize) -> (bool, usize, usize) {
        let moe_sorted = envv("QWEN4_MOE_SUB").is_none();
        let fuse_silu = ne % 64 == 0 && ff % 64 == 0 && envv("QWEN4_NO_SILUFUSE").is_none();
        let check_silu = envv("QWEN4_SILU_CHECK").is_some();
        let direct_x = moe_sorted && fuse_silu && !check_silu
            && envv("QWEN4_MMA6").is_none() && envv("QWEN4_MOE_IQ4XS").is_none()
            && envv("QWEN4_PREFILL_DIRECT_X").as_deref() == Some("1");
        let compact = envv("QWEN4_PREFILL_COMPACT").is_some();
        let gate_up_bytes = if compact && (!moe_sorted || (fuse_silu && !check_silu)) { 0 } else { 2 * ff * 4 };
        let routed_x_bytes = if direct_x && compact { 0 } else { q8b(ne) };
        (direct_x, routed_x_bytes, gate_up_bytes)
    }

    /// Total expert-cache bytes required by `prefill_lm2` for a super-chunk of `pre_s` tokens
    /// with `n_lay_bufs` (1 or 2) GPU layer buffers (without optional KV staging).
    fn lm_required_cache_bytes_nbufs(
        n_layer: usize, n_expert: usize, slot_bytes: usize,
        n_embd: usize, n_ff_exp: usize, n_used: usize,
        pre_s: usize, routed_x_bytes: usize, gate_up_bytes: usize,
        n_lay_bufs: usize,
    ) -> usize {
        let align256 = |n: usize| (n + 255) / 256 * 256;
        let hcd = HC * n_embd;
        let pmax = pre_s * n_used;
        let ntile_max = (pmax + 63) / 64 + n_expert + 1;
        n_lay_bufs * n_expert * slot_bytes
            + align256(pre_s * hcd * 4)
            + align256(pre_s * q8b(n_embd))
            + align256(pre_s * HC * 4)
            + align256(pre_s * n_used * 4)
            + align256(pre_s * n_used * 4)
            + align256(pre_s * 4)
            + align256((pmax + pre_s) * routed_x_bytes)
            + align256((pmax + pre_s) * gate_up_bytes)
            + align256((pmax + pre_s) * q8b(n_ff_exp))
            + align256((pmax + pre_s) * n_embd * 4)
            + align256(pre_s * n_embd * 4)
            + align256(4096 + (2 * pmax + 1024) * 4)
            + align256((512 + 2 + 2 * ntile_max) * 4)
            + align256(n_layer * n_expert * 4)
            + align256(n_layer * 3 * n_expert * 8)
            + align256(n_layer * 16)
    }

    /// Total expert-cache bytes required by `prefill_lm2` for 2 layer buffers (kept for tests/compat).
    fn lm_required_cache_bytes(
        n_layer: usize, n_expert: usize, slot_bytes: usize,
        n_embd: usize, n_ff_exp: usize, n_used: usize,
        pre_s: usize, routed_x_bytes: usize, gate_up_bytes: usize,
    ) -> usize {
        Self::lm_required_cache_bytes_nbufs(
            n_layer, n_expert, slot_bytes, n_embd, n_ff_exp, n_used,
            pre_s, routed_x_bytes, gate_up_bytes, 2,
        )
    }

    /// Returns `None` if the GPU expert cache is large enough for `prefill_lm2` on `n_tok` tokens
    /// (2 layer buffers when large, or 1 layer buffer under a 4 GB VRAM budget),
    /// or `Some((have_bytes, need_bytes))` if layer-major prefill must fall back to chunked prefill.
    pub fn can_prefill_lm(&self, n_tok: usize) -> Option<(usize, usize)> {
        let Some(g) = self.gpu.as_ref() else { return Some((0, 0)); };
        let (cbytes, slot) = match g.experts.as_ref() {
            Some(c) => {
                let c = c.lock().unwrap();
                (c.slot_bytes * c.n_slots, c.slot_bytes)
            }
            None => return Some((0, 0)),
        };
        let hp = &self.hp;
        let (_, routed_x_bytes, gate_up_bytes) = Self::lm_buffer_flags(hp.n_embd, hp.n_ff_exp);
        let pre_s = n_tok.min(256).max(1);
        let need = Self::lm_required_cache_bytes_nbufs(
            hp.n_layer, hp.n_expert, slot,
            hp.n_embd, hp.n_ff_exp, hp.n_used,
            pre_s, routed_x_bytes, gate_up_bytes, 1,
        );
        if cbytes < need { Some((cbytes, need)) } else { None }
    }

    /// mtp: also fill the MTP layer's KV over the prompt (cell i from (h_i, token i+1)) and leave the last token's
    /// trunk residual in hm row 0 for the first draft
    pub fn prefill_lm2(&self, st: &mut State, toks: &[i32], want_logits: bool, mtp: bool) -> Result<Option<Vec<f32>>, String> {
        const PRE_MAX: usize = 32768;
        let t_pf = Instant::now();
        let start_pos = st.pos;
        let pft = envv("QWEN4_PFT").is_some();
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        // QWEN4_PPT times this prefill and nothing else: every caller runs it on the prompt, before the first
        // decode step, so nothing here is on the path of a decode step
        let ppt = ppt_begin("layer-major prefill (prefill_lm2)",
            "moe_miss_cpu / moe_upload = this prefill's own expert staging (the wait for the host gather of a layer's experts, and the H2D of them to VRAM); r_moe is not called on this path, so the decode profile's counters 9 and 10 stay 0",
            toks.len(), hp.n_layer, hp.recr.iter().filter(|&&r| r).count()) > 0;
        let (ne, ff, k, nx) = (hp.n_embd, hp.n_ff_exp, hp.n_used, hp.n_expert);
        let hcd = HC * ne;
        if let Some(cm) = g.cpu.as_ref() {
            // promotions write into the cache memory, which this prefill uses as scratch
            let mut c = g.experts.as_ref().unwrap().lock().unwrap();
            cm.warm_cancel(g, &mut c);
            cm.drain(g, &mut c);
        }
        let sub = r.tb.min(envv("QWEN4_SUBMAX").and_then(|v| v.parse().ok()).unwrap_or(512));
        let api = &g.cu.api;
        // carve the VRAM expert cache: [layer buffer 0][layer buffer 1][res][mq8][inj][ids][wts][sg]
        let (cbase, slot, cbytes) = {
            let c = g.experts.as_ref().unwrap().lock().unwrap();
            (c.base, c.slot_bytes, c.slot_bytes * c.n_slots)
        };
        let lay_bytes = nx * slot;
        // super-chunk size: 2 GPU layer buffers when VRAM allows, else 1 GPU layer buffer (4 GB budget mode).
        let moe_sorted = envv("QWEN4_MOE_SUB").is_none();
        let fuse_silu = ne % 64 == 0 && ff % 64 == 0 && envv("QWEN4_NO_SILUFUSE").is_none();
        let mma8_on = envv("QWEN4_MMA8").is_some();   // v8 expert GEMM (bit-identical schedule change, opt-in)
        let check_silu = envv("QWEN4_SILU_CHECK").is_some();
        let (direct_x, routed_x_bytes, gate_up_bytes) = Self::lm_buffer_flags(ne, ff);
        let min_s = toks.len().min(256).max(1);
        let n_lay_bufs = if Self::lm_required_cache_bytes_nbufs(hp.n_layer, nx, slot, ne, ff, k, min_s, routed_x_bytes, gate_up_bytes, 2) <= cbytes { 2 } else { 1 };
        let overlap_experts = match envv("QWEN4_PREFILL_DMA_OVERLAP").as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => n_lay_bufs == 1,
        };
        let per_tok = hcd * 4 + q8b(ne) + HC * 4 + 2 * k * 4 + 4
            + (k + 1) * (routed_x_bytes + gate_up_bytes + q8b(ff) + ne * 4) + ne * 4 + 2 * k * 4;
        // host K/V: room for one layer's whole K/V (the layer-major prefill needs one layer at a time)
        let hbf = |f: i32| match f { 0 => hp.head_dim * 2, 1 => hp.head_dim, 2 => hp.head_dim / 32 * 34, 4 => hp.head_dim / 16 * 10, _ => hp.head_dim / 32 * 18 };
        let (krow, vrow) = (hp.n_head_kv * hbf(self.kv_fmt.0), hp.n_head_kv * hbf(self.kv_fmt.1));
        let cells_end = st.pos + toks.len();
        self.kv_grow(cells_end + 64)?;           // before the host K/V is staged and written
        let stage_kv = r.kv_host && envv("QWEN4_NO_KVSTAGE").is_none() && {
            let need = cells_end * (krow + vrow) + 4096;
            cbytes.saturating_sub(n_lay_bufs * lay_bytes + 16 * 256 + 8192) >= need + 4096 * per_tok
        };
        let kv_stage_bytes = if stage_kv { (cells_end * krow + 255) / 256 * 256 + (cells_end * vrow + 255) / 256 * 256 } else { 0 };
        let avail = cbytes.saturating_sub(n_lay_bufs * lay_bytes + 16 * 256 + 8192 + kv_stage_bytes);
        let raw_cap = ((avail / per_tok) / 256 * 256).min(PRE_MAX);
        let s_cap = if raw_cap >= min_s { raw_cap } else { min_s };
        let mut s_cap = envv("QWEN4_PRE_S").and_then(|v| v.parse::<usize>().ok()).map(|v| v.min(s_cap)).unwrap_or(s_cap);
        while s_cap > min_s && Self::lm_required_cache_bytes_nbufs(hp.n_layer, nx, slot, ne, ff, k, s_cap, routed_x_bytes, gate_up_bytes, n_lay_bufs) + kv_stage_bytes > cbytes {
            s_cap = s_cap.saturating_sub(256).max(min_s);
        }
        let nch = (toks.len() + s_cap - 1) / s_cap;
        let PRE_S = ((toks.len() + nch.max(1) - 1) / nch.max(1)).max(1);
        if envv("QWEN4_PROGRESS").is_some() {
            eprintln!("[qwen4] layer-major prefill: {} tokens in {} super-chunk(s) of <= {} (cap {}, {} GPU layer buf)", toks.len(), nch, PRE_S, s_cap, n_lay_bufs);
        }
        ppt_tiles(nch, PRE_S);
        let mut off = n_lay_bufs * lay_bytes;
        let mut carve = |n: usize| { let p = cbase + off as u64; off += (n + 255) / 256 * 256; p };
        let res_all = carve(PRE_S * hcd * 4);
        let mq8_all = carve(PRE_S * q8b(ne));
        let inj_all = carve(PRE_S * HC * 4);
        let ids_all = carve(PRE_S * k * 4);
        let wts_all = carve(PRE_S * k * 4);
        let sg_all = carve(PRE_S * 4);
        let pmax = PRE_S * k;
        let xg_all = carve((pmax + PRE_S) * routed_x_bytes);
        let gu_all = carve((pmax + PRE_S) * gate_up_bytes);
        let aq_all = carve((pmax + PRE_S) * q8b(ff));
        let ed_all = carve((pmax + PRE_S) * ne * 4);
        let out_all = carve(PRE_S * ne * 4);
        let tab = carve(4096 + (2 * pmax + 1024) * 4);
        let ntile_max = (pmax + 63) / 64 + nx + 1;
        let srt = carve((512 + 2 + 2 * ntile_max) * 4);          // [fill 256 | pad][tiles: n, -, (e, t0)...]
        let hot_d = carve(hp.n_layer * nx * 4);
        let dslots2 = carve(hp.n_layer * 3 * nx * 8);             // slot tables per layer (its buffer, its expert sizes)
        let shp = carve(hp.n_layer * 16);                          // per layer: shared gate|up, shared down
        let gpu_sort = envv("QWEN4_HOST_SORT").is_none();
        let (kst, vst) = if stage_kv { (carve(cells_end * krow), carve(cells_end * vrow)) } else { (0u64, 0u64) }; // [u64 shared gate|up, u64 shared down][seg_start 256][seg_cnt 256][sh start, sh cnt][perm][inv]
        if off > cbytes {
            return Err("expert cache too small for layer-major prefill".into());
        }
        // pinned staging for one layer of experts, two halves
        let tabh = *PF_TABH.get_or_init(|| { let (h, _) = g.cu.alloc_pinned(4096 + (2 * PRE_MAX * 8 + 1024) * 4).unwrap(); h as usize });
        let (hst, _) = pf_stage(g, lay_bytes);
        self.enforce_ram_budget_live();
        let parts = |il: usize, e: usize| -> [&[u8]; 3] {
            let l = &self.layers[il];
            [l.gate_exps.expert(e, ff).data, l.up_exps.expert(e, ff).data, l.down_exps.expert(e, ne).data]
        };
        let ev = |_: ()| -> crate::cu::CuEvent { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e };
        let ev_dma = [ev(()), ev(())];
        let ev_used = [ev(()), ev(())];
        if gpu_sort {
            let mut t2 = vec![0u64; hp.n_layer * 3 * nx];
            for il in 0..hp.n_layer {
                let vb = cbase + ((il % n_lay_bufs) * lay_bytes) as u64;
                for e in 0..nx {
                    let pr = parts(il, e);
                    t2[il * 3 * nx + e] = vb + (e * slot) as u64;
                    t2[il * 3 * nx + 2 * nx + e] = vb + (e * slot + pr[0].len() + pr[1].len()) as u64;
                }
            }
            g.cu.htod(dslots2, unsafe { std::slice::from_raw_parts(t2.as_ptr() as *const u8, t2.len() * 8) })?;
            let sh: Vec<u64> = (0..hp.n_layer).flat_map(|il| [self.layers[il].cat_sh.dev, self.layers[il].down_sh.dev]).collect();
            g.cu.htod(shp, unsafe { std::slice::from_raw_parts(sh.as_ptr() as *const u8, sh.len() * 8) })?;
            let (mut z0, mut z1, mut z2) = (hot_d, (hp.n_layer * nx) as i32, 0i32);
            self.rl(r.f.fill_i32, (64, 1, 1), 256, &mut [cp(&mut z0), cp(&mut z1), cp(&mut z2)]);
        }
        let mut logits = None;
        // routed-expert use of the last prompt tokens, per (layer, expert): the warm set for decode
        const WARM_W: usize = 1024;
        let hot = Mutex::new(vec![0u32; hp.n_layer * nx]);
        // the super-chunk loop as a whole (its own work outside the parts is the line `other`); the final GPU sync is
        // inside it, so the loop's last queued work is drained before the span ends
        let t_loop = if ppt { Some(Instant::now()) } else { None };
        // during-prefill chunk checkpoints (env off by default): absolute pos of the last chunk written
        // (entry pos: a restored prefix is never re-chunked, and the first chunk still waits for the
        // next snapshot boundary, so no partial first chunk is ever written)
        let ckpt_dir = kv_disk_dir();
        std::thread::scope(|sc| -> Result<(), String> {
            // helper: copy every expert of a requested layer into the staging half (layer % 2)
            let (req_tx, req_rx) = mpsc::channel::<usize>();
            let (done_tx, done_rx) = mpsc::channel::<usize>();
            let parts_ref = &parts;
            sc.spawn(move || {
                while let Ok(il) = req_rx.recv() {
                    let base = hst + (il % 2) * lay_bytes;
                    const PIECE: usize = 256 << 10;
                    let mut pieces: Vec<(usize, usize, usize)> = Vec::new();
                    for e in 0..nx {
                        let mut o = base + e * slot;
                        for part in parts_ref(il, e) {
                            let mut a = 0;
                            while a < part.len() {
                                let n = PIECE.min(part.len() - a);
                                pieces.push((part.as_ptr() as usize + a, o + a, n));
                                a += n;
                            }
                            o += part.len();
                        }
                    }
                    let nt = n_threads();
                    let pr = &pieces;
                    par(&|tid| {
                        let mut i = tid;
                        while i < pr.len() {
                            let (src, dst, n) = pr[i];
                            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
                            i += nt;
                        }
                    });
                    if done_tx.send(il).is_err() { break; }
                }
            });
            let mut ckpt_last = st.pos;
            let mut ckpt_logged = false;
            let mut c_start = 0;
            while c_start < toks.len() {
                let n = (toks.len() - c_start).min(PRE_S);
                let sc_toks = &toks[c_start..c_start + n];
                let pos_base = st.pos;
                // PLE rows of this super-chunk gathered (SSD + cache) on a helper thread while the GPU runs the first layers
                let ple_pre = if hp.ple_layer.is_some() && envv("QWEN4_PLE_PRE").is_some() {
                    let mut toks_v: Vec<i32> = st.tokens.clone();
                    toks_v.extend_from_slice(&toks[c_start..c_start + n]);
                    let me = &*self;
                    Some(sc.spawn(move || -> Result<Vec<Vec<f32>>, String> {
                        let mut out = Vec::new();
                        let mut c0 = 0;
                        while c0 < n { let len = (n - c0).min(sub); out.push(me.ple_gather(&toks_v[..pos_base + c0 + len], len)?); c0 += len; }
                        Ok(out)
                    }))
                } else { None };
                // PLE rows streamed by a helper thread from the start of the super-chunk, one slice at a time (the PLE layer
                // takes slice 0 without waiting for the rest); QWEN4_PLE_NOSTREAM gathers in place
                let ple_chan = if hp.ple_layer.is_some() && ple_pre.is_none() && envv("QWEN4_PLE_NOSTREAM").is_none() {
                    let mut toks_v: Vec<i32> = st.tokens.clone();
                    toks_v.extend_from_slice(&toks[c_start..c_start + n]);
                    let me = &*self;
                    let (tx, rx) = std::sync::mpsc::channel::<Result<Vec<f32>, String>>();
                    sc.spawn(move || {
                        let mut c0 = 0;
                        while c0 < n { let len = (n - c0).min(sub); if tx.send(me.ple_gather(&toks_v[..pos_base + c0 + len], len)).is_err() { break; } c0 += len; }
                    });
                    Some(rx)
                } else { None };
                let mut ple_pre = ple_pre;
                let mut ple_rows: Option<std::collections::VecDeque<Vec<f32>>> = None;
                st.tokens.extend_from_slice(sc_toks);
                // layer 0's experts first: the helper stages them while the embeddings are built
                unsafe { api.ck((api.cu_event_sync)(ev_dma[0]), "stage 0 free")? };
                req_tx.send(0).map_err(|e| e.to_string())?;
                // both staging halves are free at the start: ask for layer 1 too, so its copy follows layer 0's at once
                // opt-in: removes most of the layer-1 wait but delays the embedding build (CPU threads compete at the start)
                let early1 = hp.n_layer > 1 && envv("QWEN4_EARLY1").is_some();
                if early1 {
                    unsafe { api.ck((api.cu_event_sync)(ev_dma[1]), "stage 1 free")? };
                    req_tx.send(1).map_err(|e| e.to_string())?;
                }
                // embeddings -> res_all: one row a token built in parallel into the pinned buffer (compact, HC times fewer
                // bytes), uploaded, then broadcast to the HC streams by a kernel
                if pft { eprintln!("[pft] {:7.1} ms: embeddings start (super-chunk at {})", t_pf.elapsed().as_secs_f64() * 1e3, c_start); }
                let tp_embed = if ppt { g.cu.sync()?; Some(Instant::now()) } else { None };
                let hres = r.h_res.get() as usize;
                let per = (r.tb * hcd / ne).max(1);   // tokens a compact batch holds
                let mut c0 = 0;
                if self.tok_embd.ty == GgmlType::IQ4_NL && ne % 32 == 0 && envv("QWEN4_EMB_CPU").is_none() {
                    // raw rows copied (no CPU decode), uploaded, decoded + broadcast on the GPU
                    let rb = self.tok_embd.rb;
                    let per_raw = (per * ne * 4 / rb).min(r.gate.bytes / rb).max(1);
                    while c0 < n {
                        let len = (n - c0).min(per_raw);
                        let toks_c = &sc_toks[c0..c0 + len];
                        let data = self.tok_embd.data;
                        std::thread::scope(|es| {
                            for w in 0..8usize {
                                es.spawn(move || {
                                    let mut c = w;
                                    while c < len {
                                        let src = &data[toks_c[c] as usize * rb..(toks_c[c] as usize + 1) * rb];
                                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (hres as *mut u8).add(c * rb), rb) };
                                        c += 8;
                                    }
                                });
                            }
                        });
                        g.cu.htod_async(r.gate.ptr, unsafe { std::slice::from_raw_parts(hres as *const u8, len * rb) }, g.cu.st_main)?;
                        let (mut x0, mut x1, mut x2, mut x3, mut x4) = (r.gate.ptr, res_all + (c0 * hcd * 4) as u64, ne as i32, HC as i32, len as i32);
                        self.rl(r.f.embed_iq4nl, (((len * ne + 255) / 256).min(4096) as u32, 1, 1), 256, &mut [cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4)]);
                        g.cu.sync()?; // the staging buffer is reused next batch
                        c0 += len;
                    }
                }
                while c0 < n {
                    let len = (n - c0).min(per);
                    let toks_c = &sc_toks[c0..c0 + len];
                    let ew: usize = envv("QWEN4_EMB_THREADS").and_then(|v| v.parse().ok()).unwrap_or(8);
                    std::thread::scope(|es| {
                        for w in 0..ew {
                            es.spawn(move || {
                                let mut emb = vec![0.0f32; ne];
                                let mut c = w;
                                while c < len {
                                    self.tok_embd.row(toks_c[c] as usize, &mut emb);
                                    unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), (hres as *mut f32).add(c * ne), ne) };
                                    c += ew;
                                }
                            });
                        }
                    });
                    g.cu.htod_async(r.gate.ptr, unsafe { std::slice::from_raw_parts(hres as *const u8, len * ne * 4) }, g.cu.st_main)?;
                    let (mut x0, mut x1, mut x2, mut x3, mut x4) = (r.gate.ptr, res_all + (c0 * hcd * 4) as u64, ne as i32, HC as i32, len as i32);
                    self.rl(r.f.expand_hc, (((len * ne + 255) / 256).min(4096) as u32, 1, 1), 256, &mut [cp(&mut x0), cp(&mut x1), cp(&mut x2), cp(&mut x3), cp(&mut x4)]);
                    g.cu.sync()?; // the staging buffer is reused next batch
                    c0 += len;
                }
                if let Some(t) = tp_embed { g.cu.sync()?; ppt_add(PPT_EMBED, t, None); }
                let mut pending = 0usize; // layers requested from the helper and not yet DMA'd
                let _ = pending;
                let prog = envv("QWEN4_PROGRESS").is_some();
                let (mut ta, mut tb_) = (0.0f64, 0.0f64);
                let (mut tw_, mut tg_) = (0.0f64, 0.0f64);
                let tsc = Instant::now();
                let mut tl = Instant::now();
                for il in 0..hp.n_layer {
                    let l = &self.layers[il];
                    let gl = &r.layers[il];
                    if prog && il > 0 {
                        g.cu.sync()?;
                        tb_ += tl.elapsed().as_secs_f64();
                        tl = Instant::now();
                    }
                    let b = il % n_lay_bufs;
                    let hb_idx = il % 2;
                    let vb = cbase + (b * lay_bytes) as u64;
                    let submit_experts = || -> Result<(), String> {
                        // moe_miss_cpu: the host gather of this layer's experts into the pinned staging was not done yet
                        let tp = if ppt { Some(Instant::now()) } else { None };
                        let got = done_rx.recv().map_err(|e| e.to_string())?;
                        if let Some(t) = tp { ppt_add(PPT_MOE_MISS, t, Some(hp.recr[il])); }
                        assert_eq!(got, il);
                        unsafe { api.ck((api.cu_stream_wait_event)(g.cu.st_swap, ev_used[b], 0), "buffer free")? };
                        let hb = hst + hb_idx * lay_bytes;
                        // moe_upload: this layer's experts to VRAM
                        let tp = if ppt { Some(Instant::now()) } else { None };
                        g.cu.htod_async(vb, unsafe { std::slice::from_raw_parts(hb as *const u8, lay_bytes) }, g.cu.st_swap)?;
                        unsafe { api.ck((api.cu_event_record)(ev_dma[hb_idx], g.cu.st_swap), "dma rec")? };
                        if let Some(t) = tp { ppt_add(PPT_MOE_UP, t, Some(hp.recr[il])); }
                        // the staging half is free again once this DMA ran: ask for the next layer now (other half)
                        if il + 1 < hp.n_layer && !(early1 && il == 0) {
                            // the other staging half was read by the previous layer's DMA: wait for it before refilling
                            unsafe { api.ck((api.cu_event_sync)(ev_dma[(il + 1) % 2]), "stage free")? };
                            req_tx.send(il + 1).map_err(|e| e.to_string())?;
                        }
                        Ok(())
                    };
                    // Phase A uses dense weights and KV. The copy engine can
                    // load routed experts while those kernels run.
                    if overlap_experts { submit_experts()?; }
                    // host K/V: stage this layer's existing cells in VRAM for the phase-A attention
                    let staged = stage_kv && !hp.recr[il];
                    if staged {
                        if let GMix::Attn { kc, vc, .. } = &gl.mix {
                            for (dst, src, bytes) in [(kst, kc.ptr(), pos_base * krow), (vst, vc.ptr(), pos_base * vrow)] {
                                if bytes > 0 {
                                    let (mut a0, mut a1, mut a2) = (dst, src, (bytes / 16) as i64);
                                    self.rl(r.f.copy_u4, (512, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2)]);
                                }
                            }
                        }
                        r.kv_over[1].store(vst, std::sync::atomic::Ordering::Relaxed);
                        r.kv_over[0].store(kst, std::sync::atomic::Ordering::Relaxed);
                    }
                    // ---- phase A: everything up to the routing, per sub-chunk
                    let mut c0 = 0;
                    while c0 < n {
                        let len = (n - c0).min(sub);
                        let rs = res_all + (c0 * hcd * 4) as u64;
                        g.cu.dtod_async(r.res.ptr, rs, len * hcd * 4, g.cu.st_main)?;
                        let tp_ple = if ppt && Some(il) == hp.ple_layer { g.cu.sync()?; Some(Instant::now()) } else { None };
                        if Some(il) == hp.ple_layer {
                            let tpg = Instant::now();
                            if ple_rows.is_none() {
                                if let Some(h) = ple_pre.take() { ple_rows = Some(h.join().map_err(|_| "PLE thread panicked".to_string())??.into()); }
                            }
                            let e = match ple_rows.as_mut().and_then(|q| q.pop_front()) {
                                Some(e) => e,
                                None => match ple_chan.as_ref() {
                                    Some(rx) => rx.recv().map_err(|e| e.to_string())??,
                                    None => self.ple_gather(&st.tokens[..pos_base + c0 + len], len)?,
                                },
                            };
                            if prog { eprintln!("[qwen4] PLE gather layer {} tokens {}..{}: {:.1} ms", il, pos_base + c0, pos_base + c0 + len, tpg.elapsed().as_secs_f64() * 1e3); }
                            self.r_ple(r, e, len, false)?;
                        }
                        if let Some(t) = tp_ple { g.cu.sync()?; ppt_add(PPT_PLE, t, Some(hp.recr[il])); }
                        let tp = if ppt { g.cu.sync()?; Some(Instant::now()) } else { None };
                        if self.xn_lazy(&l.hc_attn, len) {
                            self.r_norm_lazy(r, r.res.ptr, gl.hc_attn_norm.ptr, len);
                            self.r_hc_mix_lazy(r, &l.hc_attn, gl.hc_attn_norm.ptr, len);
                        } else {
                            self.r_norm(r, r.res.ptr, gl.hc_attn_norm.ptr, len);
                            self.r_hc_mix(r, &l.hc_attn, len);
                        }
                        if let Some(t) = tp { g.cu.sync()?; ppt_add(PPT_NORM_ATTN, t, Some(hp.recr[il])); }
                        let tp = if ppt { g.cu.sync()?; Some(Instant::now()) } else { None };
                        if hp.recr[il] { self.r_gdn(r, il, l, gl, len, false); } else { self.r_attn(r, l, gl, pos_base + c0, len)?; }
                        if let Some(t) = tp {
                            g.cu.sync()?;
                            if hp.recr[il] { ppt_add(PPT_GDN, t, Some(true)) } else { ppt_add(PPT_ATTN, t, Some(false)) }
                        }
                        let tp = if ppt { g.cu.sync()?; Some(Instant::now()) } else { None };
                        if self.xn_lazy(&l.hc_ffn, len) {
                            self.r_post_norm_lazy(r, gl.hc_ffn_norm.ptr, len);
                            self.r_hc_mix_lazy(r, &l.hc_ffn, gl.hc_ffn_norm.ptr, len);
                        } else {
                            self.r_post_norm(r, gl.hc_ffn_norm.ptr, len);
                            self.r_hc_mix(r, &l.hc_ffn, len);
                        }
                        if let Some(t) = tp { g.cu.sync()?; ppt_add(PPT_NORM_FFN, t, Some(hp.recr[il])); }
                        self.rmv(&l.gate_inp, r.mixed.ptr, r.mq8.ptr, r.logits.ptr, len);
                        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) =
                            (r.logits.ptr, nx as i32, k as i32, ids_all + (c0 * k * 4) as u64, wts_all + (c0 * k * 4) as u64, gl.gsh.ptr, r.mixed.ptr, ne as i32, sg_all + (c0 * 4) as u64);
                        self.rl(r.f.route2, (len as u32, 1, 1), nx as u32, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                        g.cu.dtod_async(mq8_all + (c0 * q8b(ne)) as u64, r.mq8.ptr, len * q8b(ne), g.cu.st_main)?;
                        g.cu.dtod_async(inj_all + (c0 * HC * 4) as u64, r.inj.ptr, len * HC * 4, g.cu.st_main)?;
                        g.cu.dtod_async(rs, r.res.ptr, len * hcd * 4, g.cu.st_main)?;
                        c0 += len;
                    }
                    if staged {
                        // the new cells back to host memory
                        r.kv_over[0].store(0, std::sync::atomic::Ordering::Relaxed);
                        r.kv_over[1].store(0, std::sync::atomic::Ordering::Relaxed);
                        if let GMix::Attn { kc, vc, .. } = &gl.mix {
                            for (dst, src, bytes) in [(kc.ptr() + (pos_base * krow) as u64, kst + (pos_base * krow) as u64, n * krow), (vc.ptr() + (pos_base * vrow) as u64, vst + (pos_base * vrow) as u64, n * vrow)] {
                                let (mut a0, mut a1, mut a2) = (dst, src, (bytes / 16) as i64);
                                self.rl(r.f.copy_u4, (512, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2)]);
                            }
                        }
                    }
                    if prog {
                        g.cu.sync()?;
                        ta += tl.elapsed().as_secs_f64();
                        tl = Instant::now();
                    }
                    if !overlap_experts { submit_experts()?; }
                    // slot tables: gate|up and down of every expert in buffer b
                    let hs = r.h_slots as *mut u64;
                    for e in 0..nx {
                        let pr = parts(il, e);
                        unsafe {
                            *hs.add(e) = vb + (e * slot) as u64;
                            *hs.add(2 * nx + e) = vb + (e * slot + pr[0].len() + pr[1].len()) as u64;
                        }
                    }
                    if !gpu_sort { g.cu.htod_async(r.d_slots.ptr, unsafe { std::slice::from_raw_parts(hs as *const u8, 3 * nx * 8) }, g.cu.st_main)?; }
                    let dsl = if gpu_sort { dslots2 + (il * 3 * nx * 8) as u64 } else { r.d_slots.ptr };
                    // moe_upload: the wait of the main stream for this layer's experts to land in VRAM (the H2D above)
                    let tu = if ppt { g.cu.sync()?; Some(Instant::now()) } else { None };
                    let tw0 = Instant::now();
                    unsafe { api.ck((api.cu_stream_wait_event)(g.cu.st_main, ev_dma[hb_idx], 0), "dma join")? };
                    if prog { g.cu.sync()?; tw_ += tw0.elapsed().as_secs_f64(); }
                    if let Some(t) = tu { g.cu.sync()?; ppt_add(PPT_MOE_UP, t, Some(hp.recr[il])); }
                    // ---- phase B: MoE for the whole super-chunk on tensor cores, rows sorted by expert
                    let tp_moe = if ppt { Some(Instant::now()) } else { None };
                    if moe_sorted {
                        let pairs = n * k;
                        let hid = r.h_ids.get() as *mut u8;
                        let _ = hid;
                        let th = tabh as *mut u8;
                        let ids_h = unsafe { (th as *mut i32).add(1024 + 2 * pmax) }; // scratch after the tables
                        let _ = ids_h;
                        let (d_sl_sh, d_start, d_cnt, d_sh_seg, d_perm, d_inv, maxc, tiles_p) = if gpu_sort {
                            let (d_start, d_cnt, d_sh_seg, d_perm) = (tab + 4096, tab + 4096 + 1024, tab + 4096 + 2048, tab + 4096 + 4096);
                            let d_inv = d_perm + (pairs * 4) as u64;
                            let (fill_p, tiles_p) = (srt, srt + 2048);
                            let (mut z0, mut z1, mut z2) = (d_cnt, nx as i32, 0i32);
                            self.rl(r.f.fill_i32, (1, 1, 1), 256, &mut [cp(&mut z0), cp(&mut z1), cp(&mut z2)]);
                            let (mut z0, mut z1, mut z2) = (d_sh_seg, 1i32, pairs as i32);
                            self.rl(r.f.fill_i32, (1, 1, 1), 32, &mut [cp(&mut z0), cp(&mut z1), cp(&mut z2)]);
                            let (mut z0, mut z1, mut z2) = (d_sh_seg + 4, 1i32, n as i32);
                            self.rl(r.f.fill_i32, (1, 1, 1), 32, &mut [cp(&mut z0), cp(&mut z1), cp(&mut z2)]);
                            let (mut h0, mut h1, mut h2) = (ids_all, pairs as i32, d_cnt);
                            self.rl(r.f.sort_hist, (64, 1, 1), 256, &mut [cp(&mut h0), cp(&mut h1), cp(&mut h2)]);
                            let (mut s0, mut s1, mut s2, mut s3, mut s4) = (d_cnt, d_start, fill_p, tiles_p, nx as i32);
                            self.rl(r.f.sort_scan, (1, 1, 1), 256, &mut [cp(&mut s0), cp(&mut s1), cp(&mut s2), cp(&mut s3), cp(&mut s4)]);
                            let (mut c0_, mut c1_, mut c2_, mut c3_, mut c4_, mut c5_) = (ids_all, pairs as i32, k as i32, fill_p, d_perm, d_inv);
                            self.rl(r.f.sort_scatter, (((pairs + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut c0_), cp(&mut c1_), cp(&mut c2_), cp(&mut c3_), cp(&mut c4_), cp(&mut c5_)]);
                            if c_start + n >= toks.len().saturating_sub(WARM_W) {
                                let from = (toks.len().saturating_sub(WARM_W)).saturating_sub(c_start).min(n);
                                let (mut w0_, mut w1_, mut w2_, mut w3_) = (ids_all, (from * k) as i32, pairs as i32, hot_d + (il * nx * 4) as u64);
                                self.rl(r.f.hot_count, (((pairs - from * k + 255) / 256).max(1) as u32, 1, 1), 256, &mut [cp(&mut w0_), cp(&mut w1_), cp(&mut w2_), cp(&mut w3_)]);
                            }
                            if envv("QWEN4_SORT_CHECK").is_some() {
                                let rd = |p: u64, nn: usize| -> Vec<i32> { let mut b = vec![0u8; nn * 4]; g.cu.dtoh(&mut b, p).unwrap(); b.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
                                let (ids, st_, cn, pe, iv, tl, sh) = (rd(ids_all, pairs), rd(d_start, nx), rd(d_cnt, nx), rd(d_perm, pairs), rd(d_inv, pairs), rd(tiles_p, 2 + 2 * ntile_max), rd(d_sh_seg, 2));
                                let mut bad = 0;
                                let mut hc = vec![0i32; nx];
                                for &e in &ids { hc[e as usize] += 1; }
                                for e in 0..nx { if hc[e] != cn[e] { bad += 1; } }
                                let mut acc = 0; for e in 0..nx { if st_[e] != acc { bad += 1; } acc += hc[e]; }
                                for p in 0..pairs { let rk = iv[p] as usize; let e = ids[p] as usize; if pe[rk] != (p / k) as i32 || iv[p] < st_[e] || iv[p] >= st_[e] + cn[e] { bad += 1; } }
                                let nt: i32 = hc.iter().map(|c| (c + 63) / 64).sum();
                                if bad > 0 || tl[0] != nt || il == 39 { eprintln!("[check] gpu sort layer {}: pairs {} bad {} tiles {} (want {}) sh {:?}", il, pairs, bad, tl[0], nt, sh); }
                                let mut b8 = vec![0u8; 3 * nx * 8]; g.cu.dtoh(&mut b8, dsl).unwrap();
                                let gs: Vec<u64> = b8.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                                let hsv: Vec<u64> = (0..3 * nx).map(|i| unsafe { *(r.h_slots as *const u64).add(i) }).collect();
                                let nd = (0..nx).filter(|&e| gs[e] != hsv[e] || gs[2 * nx + e] != hsv[2 * nx + e]).count();
                                let mut b16 = vec![0u8; 16]; g.cu.dtoh(&mut b16, shp).unwrap();
                                let mut b16 = vec![0u8; 16]; g.cu.dtoh(&mut b16, shp + (il * 16) as u64).unwrap();
                                let shok = u64::from_le_bytes(b16[0..8].try_into().unwrap()) == l.cat_sh.dev && u64::from_le_bytes(b16[8..16].try_into().unwrap()) == l.down_sh.dev;
                                if nd > 0 || !shok { eprintln!("[check] layer {} slot tables differ {}, shared ok {}", il, nd, shok); }
                            }
                            if envv("QWEN4_NOTILES").is_some() {
                                let mut b = vec![0u8; nx * 4]; g.cu.dtoh(&mut b, d_cnt)?;
                                let mc = b.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).max().unwrap() as usize;
                                (shp + (il * 16) as u64, d_start, d_cnt, d_sh_seg, d_perm, d_inv, mc, 0u64)
                            } else {
                            (shp + (il * 16) as u64, d_start, d_cnt, d_sh_seg, d_perm, d_inv, 0usize, tiles_p)
                            }
                        } else {
                        // ids of every pair (pinned scratch: reuse the tail of tabh is too small -> use a Vec)
                        let mut ids = vec![0i32; pairs];
                        g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, pairs * 4) }, ids_all, g.cu.st_main)?;
                        g.cu.sync()?;
                        if c_start + n >= toks.len().saturating_sub(WARM_W) {
                            let mut h = hot.lock().unwrap();
                            let from = (toks.len().saturating_sub(WARM_W)).saturating_sub(c_start).min(n);
                            for &e in &ids[from * k..] { h[il * nx + e as usize] += 1; }
                        }
                        let mut cnt = vec![0i32; nx];
                        for &e in &ids { cnt[e as usize] += 1; }
                        let mut start = vec![0i32; nx];
                        let mut acc = 0;
                        for e in 0..nx { start[e] = acc; acc += cnt[e]; }
                        let maxc = *cnt.iter().max().unwrap() as usize;
                        let mut fill = start.clone();
                        let perm = unsafe { std::slice::from_raw_parts_mut((th.add(4096) as *mut i32).add(1024), pairs) };
                        let inv = unsafe { std::slice::from_raw_parts_mut((th.add(4096) as *mut i32).add(1024 + pairs), pairs) };
                        for (pp, &e) in ids.iter().enumerate() {
                            let rnk = fill[e as usize] as usize;
                            fill[e as usize] += 1;
                            perm[rnk] = (pp / k) as i32;
                            inv[pp] = rnk as i32;
                        }
                        let ints = unsafe { th.add(4096) as *mut i32 };
                        unsafe {
                            *(th as *mut u64) = l.cat_sh.dev;
                            *(th as *mut u64).add(1) = l.down_sh.dev;
                            std::ptr::copy_nonoverlapping(start.as_ptr(), ints, nx);
                            std::ptr::copy_nonoverlapping(cnt.as_ptr(), ints.add(256), nx);
                            *ints.add(512) = pairs as i32;
                            *ints.add(513) = n as i32;
                        }
                        g.cu.htod_async(tab, unsafe { std::slice::from_raw_parts(th, 4096 + (1024 + 2 * pairs) * 4) }, g.cu.st_main)?;
                        let (d_sl_sh, d_start, d_cnt, d_sh_seg, d_perm, d_inv) =
                            (tab, tab + 4096, tab + 4096 + 1024, tab + 4096 + 2048, tab + 4096 + 4096, tab + 4096 + 4096 + (pairs * 4) as u64);
                        (d_sl_sh, d_start, d_cnt, d_sh_seg, d_perm, d_inv, maxc, 0u64)
                        };
                        if !direct_x {
                            // Sorted routed rows followed by the shared expert's rows.
                            let (mut q0, mut q1, mut q2, mut q3) = (mq8_all, d_perm, xg_all, (ne / 32) as i32);
                            self.rl(r.f.gather_q8, (pairs as u32, 1, 1), 128, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                            g.cu.dtod_async(xg_all + (pairs * q8b(ne)) as u64, mq8_all, n * q8b(ne), g.cu.st_main)?;
                        }
                        if prog { g.cu.sync()?; }
                        let tg0 = Instant::now();
                        let mma1 = envv("QWEN4_MOE_MMA1").is_some();
                        let matrix_loads = envv("QWEN4_PREFILL_LDMATRIX").and_then(|v| v.parse::<u8>().ok()).unwrap_or(0) & 2 != 0;
                        let mma = |ty: GgmlType, slots: u64, st_: u64, cn: u64, x: u64, y: u64, nn: usize, kk: usize, ny: usize, nz: usize, tl: u64| {
                            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (ty as i32, slots, st_, cn, x, y, nn as i32, kk as i32, tl);
                            if mma1 {
                                self.rl(r.f.moe_mma, ((nn / 64) as u32, ny as u32, nz as u32), 128, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7)]);
                            } else {
                                if mma8_on { if let Some(f8) = r.f.mma8_plain(ty as i32).filter(|_| kk % 128 == 0) {
                                    let (mut yy, mut ni, mut zq, mut zf, mut z9, mut z10) = (y, nn as i32, 0u64, 0i32, 0u64, 0i32);
                                    self.rl(f8, (((nn + 127) / 128) as u32, ny as u32, nz as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut yy), cp(&mut zq), cp(&mut zf), cp(&mut ni), cp(&mut a7), cp(&mut a8), cp(&mut z9), cp(&mut z10)]);
                                    return;
                                } }
                                let fk = if kk % 64 == 0 && envv("QWEN4_MMA2").is_none() { r.f.moe_mma3 } else { r.f.moe_mma2 };
                                let fk = if tl != 0 { r.f.moe_mma3 } else { fk };
                                let fk = if matrix_loads && fk == r.f.moe_mma3 { r.f.moe_mma3_ldm } else { fk };
                                if let Some(sm) = mma6_smem(ty, kk) {
                                    self.rl_sm(r.f.moe_mma6, (((nn + 127) / 128) as u32, ny as u32, nz as u32), 256, sm, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                                } else {
                                    self.rl(fk, (((nn + 127) / 128) as u32, ny as u32, nz as u32), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                                }
                            }
                        };
                        let w0 = l.gate_exps.expert(0, ff);
                        let wd = l.down_exps.expert(0, ne);
                        if fuse_silu {
                            // gate|up with silu*up -> Q8_1 in the epilogue (no f32 gate|up round trip)
                            let mma_s = |ty: GgmlType, slots: u64, st_: u64, cn: u64, ny: usize, nz: usize, tl: u64| {
                                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (ty as i32, slots, st_, cn, xg_all, aq_all, ff as i32, ne as i32, tl);
                                if let Some(f8) = r.f.mma8_silu(ty as i32, direct_x).filter(|_| mma8_on) {
                                    let (mut a9, mut a10, mut a0z, mut a6z) = (if direct_x { d_perm } else { 0u64 }, if direct_x { pairs as i32 } else { 0i32 }, 0u64, 0i32);
                                    if direct_x { a4 = mq8_all; }
                                    self.rl(f8, ((ff / 64) as u32, ny as u32, nz as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a0z), cp(&mut a5), cp(&mut a6), cp(&mut a6z), cp(&mut a7), cp(&mut a8), cp(&mut a9), cp(&mut a10)]);
                                } else
                                if direct_x {
                                    a4 = mq8_all;
                                    let (mut perm, mut n_routed) = (d_perm, pairs as i32);
                                    self.rl(r.f.moe_mma3s_direct, ((ff / 64) as u32, ny as u32, nz as u32), 256, &mut [
                                        cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5),
                                        cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut perm), cp(&mut n_routed),
                                    ]);
                                } else if let Some(sm) = mma6_smem(ty, ne) {
                                    self.rl_sm(r.f.moe_mma6s, ((ff / 64) as u32, ny as u32, nz as u32), 256, sm, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                                } else {
                                    let kernel = if ty == GgmlType::IQ4_XS && envv("QWEN4_MOE_IQ4XS").is_some() {
                                        r.f.moe_mma3s_iq4xs
                                    } else if matrix_loads {
                                        r.f.moe_mma3s_ldm
                                    } else {
                                        r.f.moe_mma3s
                                    };
                                    self.rl(kernel, ((ff / 64) as u32, ny as u32, nz as u32), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                                }
                            };
                            if tiles_p != 0 { mma_s(w0.dev_ty, dsl, d_start, d_cnt, (pairs + 63) / 64 + nx, 1, tiles_p); }
                            else { mma_s(w0.dev_ty, dsl, d_start, d_cnt, (maxc + 63) / 64, nx, 0); }
                            mma_s(l.cat_sh.dev_ty, d_sl_sh, d_sh_seg, d_sh_seg + 4, (n + 63) / 64, 1, 0);
                            if check_silu && il < 3 {
                                let nb = (pairs + n) * q8b(ff);
                                let mut f1 = vec![0u8; nb];
                                g.cu.dtoh(&mut f1, aq_all)?;
                                mma(w0.dev_ty, dsl, d_start, d_cnt, xg_all, gu_all, 2 * ff, ne, (maxc + 63) / 64, nx, 0);
                                mma(l.cat_sh.dev_ty, d_sl_sh, d_sh_seg, d_sh_seg + 4, xg_all, gu_all, 2 * ff, ne, (n + 63) / 64, 1, 0);
                                for r0_ in (0..pairs + n).step_by(32768) {
                                    let nr_ = (pairs + n - r0_).min(32768);
                                    let (mut g0, mut g1, mut g2) = (gu_all + (r0_ * 2 * ff * 4) as u64, ff as i32, aq_all + (r0_ * q8b(ff)) as u64);
                                    self.rl(r.f.silu_q8, ((ff / 256) as u32, nr_ as u32, 1), 256, &mut [cp(&mut g0), cp(&mut g1), cp(&mut g2)]);
                                }
                                let mut f2 = vec![0u8; nb];
                                g.cu.dtoh(&mut f2, aq_all)?;
                                let (mut dq, mut dd, mut ds, mut maxq) = (0usize, 0usize, 0usize, 0i32);
                                for b in 0..nb / 36 {
                                    let (x, y) = (&f1[b * 36..b * 36 + 36], &f2[b * 36..b * 36 + 36]);
                                    if x[0..2] != y[0..2] { dd += 1; }
                                    if x[2..4] != y[2..4] { ds += 1; }
                                    for q in 4..36 { if x[q] != y[q] { dq += 1; maxq = maxq.max(((x[q] as i8) as i32 - (y[q] as i8) as i32).abs()); } }
                                }
                                eprintln!("[check] fused silu layer {}: {} blocks, d differs {}, s differs {}, qs differ {} (max {})", il, nb / 36, dd, ds, dq, maxq);
                            }
                        } else {
                        if tiles_p != 0 { mma(w0.dev_ty, dsl, d_start, d_cnt, xg_all, gu_all, 2 * ff, ne, (pairs + 63) / 64 + nx, 1, tiles_p); }
                        else { mma(w0.dev_ty, dsl, d_start, d_cnt, xg_all, gu_all, 2 * ff, ne, (maxc + 63) / 64, nx, 0); }
                        mma(l.cat_sh.dev_ty, d_sl_sh, d_sh_seg, d_sh_seg + 4, xg_all, gu_all, 2 * ff, ne, (n + 63) / 64, 1, 0);
                        // grid y is limited to 65535 rows: routed rows and shared rows in two launches
                        let tot_r = pairs + n;
                        for r0_ in (0..tot_r).step_by(32768) {
                            let nr_ = (tot_r - r0_).min(32768);
                            let (mut g0, mut g1, mut g2) = (gu_all + (r0_ * 2 * ff * 4) as u64, ff as i32, aq_all + (r0_ * q8b(ff)) as u64);
                            self.rl(r.f.silu_q8, ((ff / 256) as u32, nr_ as u32, 1), 256, &mut [cp(&mut g0), cp(&mut g1), cp(&mut g2)]);
                        }
                        }
                        if tiles_p != 0 { mma(wd.dev_ty, dsl + (2 * nx * 8) as u64, d_start, d_cnt, aq_all, ed_all, ne, ff, (pairs + 63) / 64 + nx, 1, tiles_p); }
                        else { mma(wd.dev_ty, dsl + (2 * nx * 8) as u64, d_start, d_cnt, aq_all, ed_all, ne, ff, (maxc + 63) / 64, nx, 0); }
                        mma(l.down_sh.dev_ty, d_sl_sh + 8, d_sh_seg, d_sh_seg + 4, aq_all, ed_all, ne, ff, (n + 63) / 64, 1, 0);
                        if prog { g.cu.sync()?; tg_ += tg0.elapsed().as_secs_f64(); }
                        if envv("QWEN4_NO_COMBRES").is_none() {
                            let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5, mut m6, mut m7, mut m8, mut m9) =
                                (ed_all, d_inv, wts_all, k as i32, ed_all + (pairs * ne * 4) as u64, sg_all, res_all, inj_all, ne as i32, HC as i32);
                            self.rl(r.f.combine_res, (((ne + 255) / 256) as u32, n as u32, 1), 256, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7), cp(&mut m8), cp(&mut m9)]);
                        } else {
                        let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5, mut m6, mut m7) =
                            (ed_all, d_inv, wts_all, k as i32, ed_all + (pairs * ne * 4) as u64, sg_all, out_all, ne as i32);
                        self.rl(r.f.combine_perm, (((ne + 255) / 256) as u32, n as u32, 1), 256, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7)]);
                        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6, mut p7) = (res_all, out_all, inj_all, 0u64, r.xn.ptr, ne as i32, HC as i32, hp.eps);
                        self.rl(r.f.post_norm, ((n * HC) as u32, 1, 1), 1024, &mut [cp(&mut p0), cp(&mut p1), cp(&mut p2), cp(&mut p3), cp(&mut p4), cp(&mut p5), cp(&mut p6), cp(&mut p7), cp(&mut 0u64)]);
                        }
                    } else {
                    let hid = r.h_ids.get() as *mut u8;
                    let w0 = l.gate_exps.expert(0, ff);
                    let wd = l.down_exps.expert(0, ne);
                    let mut c0 = 0;
                    while c0 < n {
                        let len = (n - c0).min(sub);
                        let pairs = len * k;
                        let rs = res_all + (c0 * hcd * 4) as u64;
                        g.cu.dtod_async(r.res.ptr, rs, len * hcd * 4, g.cu.st_main)?;
                        g.cu.dtod_async(r.mq8.ptr, mq8_all + (c0 * q8b(ne)) as u64, len * q8b(ne), g.cu.st_main)?;
                        g.cu.dtod_async(r.inj.ptr, inj_all + (c0 * HC * 4) as u64, len * HC * 4, g.cu.st_main)?;
                        g.cu.dtod_async(r.wts.ptr, wts_all + (c0 * k * 4) as u64, pairs * 4, g.cu.st_main)?;
                        g.cu.dtod_async(r.sg.ptr, sg_all + (c0 * 4) as u64, len * 4, g.cu.st_main)?;
                        g.cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(hid, pairs * 4) }, ids_all + (c0 * k * 4) as u64, g.cu.st_main)?;
                        g.cu.sync()?;
                        let ids: Vec<usize> = (0..pairs).map(|i| unsafe { *(hid as *const i32).add(i) } as usize).collect();
                        // sort pairs by expert; groups of <= 8 consecutive rows
                        let mut perm: Vec<usize> = (0..pairs).collect();
                        perm.sort_by_key(|&p| ids[p]);
                        let ph = r.perm_h as *mut i32;
                        let (o_perm, o_inv, o_eid, o_st, o_cnt) = (0usize, pairs, 2 * pairs, 3 * pairs, 4 * pairs);
                        let mut ng = 0usize;
                        let mut i = 0;
                        while i < pairs {
                            let e = ids[perm[i]];
                            let mut j = i;
                            while j < pairs && ids[perm[j]] == e && j - i < 8 { j += 1; }
                            unsafe { *ph.add(o_eid + ng) = e as i32; *ph.add(o_st + ng) = i as i32; *ph.add(o_cnt + ng) = (j - i) as i32; }
                            ng += 1;
                            i = j;
                        }
                        for (rnk, &pp) in perm.iter().enumerate() {
                            unsafe { *ph.add(o_perm + rnk) = (pp / k) as i32; *ph.add(o_inv + pp) = rnk as i32; }
                        }
                        g.cu.htod_async(r.perm_d.ptr, unsafe { std::slice::from_raw_parts(ph as *const u8, 5 * pairs * 4) }, g.cu.st_main)?;
                        let pd = r.perm_d.ptr;
                        let (dperm, dinv, deid, dst, dcnt) = (pd, pd + (o_inv * 4) as u64, pd + (o_eid * 4) as u64, pd + (o_st * 4) as u64, pd + (o_cnt * 4) as u64);
                        // token q8 rows in sorted order
                        let (mut q0, mut q1, mut q2, mut q3) = (r.mq8.ptr, dperm, r.xg.ptr, (ne / 32) as i32);
                        self.rl(r.f.gather_q8, (pairs as u32, 1, 1), 128, &mut [cp(&mut q0), cp(&mut q1), cp(&mut q2), cp(&mut q3)]);
                        let grpc = |which: usize, ty: GgmlType, n_in: usize, n_out: usize, x: u64, y: u64| {
                            let (mut a, mut sl, mut e0, mut s0, mut c0p, mut xp, mut yp) = (ty as i32, r.d_slots.ptr + (which * nx * 8) as u64, deid, dst, dcnt, x, y);
                            let (mut ni, mut no, mut ngr) = (n_in as i32, n_out as i32, ng as i32);
                            self.rl(r.f.moe_grpc, (((n_out + 3) / 4) as u32, ng as u32, 1), 128, &mut [cp(&mut a), cp(&mut sl), cp(&mut e0), cp(&mut s0), cp(&mut c0p), cp(&mut xp), cp(&mut yp), cp(&mut ni), cp(&mut no), cp(&mut ngr)]);
                        };
                        let sh_gu = r.ge.ptr + (pairs * 2 * ff * 4) as u64;
                        self.rmv(&l.cat_sh, 0, r.mq8.ptr, sh_gu, len);
                        grpc(0, w0.dev_ty, ne, 2 * ff, r.xg.ptr, r.ge.ptr);
                        let (mut g0, mut g1, mut g2) = (r.ge.ptr, ff as i32, r.eq8.ptr);
                        self.rl(r.f.silu_q8, ((ff / 256) as u32, (pairs + len) as u32, 1), 256, &mut [cp(&mut g0), cp(&mut g1), cp(&mut g2)]);
                        grpc(2, wd.dev_ty, ff, ne, r.eq8.ptr, r.ed.ptr);
                        self.rmv(&l.down_sh, 0, r.eq8.ptr + (pairs * q8b(ff)) as u64, r.dsh.ptr, len);
                        let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5, mut m6, mut m7) = (r.ed.ptr, dinv, r.wts.ptr, k as i32, r.dsh.ptr, r.sg.ptr, r.out.ptr, ne as i32);
                        self.rl(r.f.combine_perm, (((ne + 255) / 256) as u32, len as u32, 1), 256, &mut [cp(&mut m0), cp(&mut m1), cp(&mut m2), cp(&mut m3), cp(&mut m4), cp(&mut m5), cp(&mut m6), cp(&mut m7)]);
                        self.r_post_norm(r, 0, len);
                        g.cu.dtod_async(rs, r.res.ptr, len * hcd * 4, g.cu.st_main)?;
                        c0 += len;
                    }
                    }
                    unsafe { api.ck((api.cu_event_record)(ev_used[b], g.cu.st_main), "used rec")? };
                    if let Some(t) = tp_moe { g.cu.sync()?; ppt_add(PPT_MOE, t, Some(hp.recr[il])); }
                    let frac_pos = st.pos + (n * (il + 1)) / hp.n_layer.max(1);
                    PREFILL_POS.store(frac_pos, std::sync::atomic::Ordering::Relaxed);
                    let done_new = frac_pos.saturating_sub(start_pos);
                    let dt_s = t_pf.elapsed().as_secs_f64();
                    if dt_s >= 0.05 && done_new > 0 {
                        PREFILL_TOK_S_X10.store(((done_new as f64 / dt_s) * 10.0) as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                st.pos += n;
                PREFILL_POS.store(st.pos, std::sync::atomic::Ordering::Relaxed);
                // chunk checkpoint at the next snapshot boundary (a super-chunk may span several: the
                // chunk then covers up to it, and the next starts where this one ended); a failure is
                // logged once and never fails the prefill
                if let Some(dir) = &ckpt_dir {
                    if kvck_due(st.pos, ckpt_last) {
                        match self.prompt_cache_append_chunk(st, dir, ckpt_last, st.pos) {
                            Ok(()) => ckpt_last = st.pos,
                            Err(e) => {
                                if !ckpt_logged {
                                    ckpt_logged = true;
                                    eprintln!("[qwen4] kv chunk checkpoint failed (prefill continues): {}", e);
                                }
                            }
                        }
                    }
                }
                let tp_head = if ppt { g.cu.sync()?; Some(Instant::now()) } else { None };
                if want_logits && c_start + n == toks.len() {
                    let last = res_all + ((n - 1) * hcd * 4) as u64;
                    self.r_norm(r, last, r.head_norm.ptr, 1);
                    self.r_hc_mix(r, &self.head, 1);
                    logits = self.head_logits(r, 1)?;
                }
                if let Some(t) = tp_head { g.cu.sync()?; ppt_add(PPT_LOGITS, t, None); }
                let tp_mtp = if ppt { Some(Instant::now()) } else { None };
                if mtp {
                    let last_sc = c_start + n == toks.len();
                    let n_m = if last_sc { n - 1 } else { n };
                    let mut c0 = 0;
                    while c0 < n_m {
                        let len = (n_m - c0).min(sub);
                        let a = c_start + c0;
                        self.mtp_fill(st, &toks[a + 1..a + 1 + len], res_all + (c0 * hcd * 4) as u64, pos_base + c0)?;
                        c0 += len;
                    }
                    if last_sc {
                        g.cu.dtod_async(r.hm.ptr, res_all + ((n - 1) * hcd * 4) as u64, hcd * 4, g.cu.st_main)?;
                    }
                }
                if let Some(t) = tp_mtp { g.cu.sync()?; ppt_add(PPT_MTP, t, None); }
                if prog {
                    g.cu.sync()?;
                    tb_ += tl.elapsed().as_secs_f64();
                    eprintln!("[qwen4] prefill tokens {}..{}: {:.2}s ({:.0} tok/s); phase A {:.2}s, experts+phase B {:.2}s (DMA wait {:.2}s, expert GEMMs {:.2}s; ff {} ne {})",
                        c_start, c_start + n, tsc.elapsed().as_secs_f64(), n as f64 / tsc.elapsed().as_secs_f64(), ta, tb_, tw_, tg_, ff, ne);
                }
                c_start += n;
            }
            drop(req_tx);
            if pft { eprintln!("[pft] {:7.1} ms: last launch queued", t_pf.elapsed().as_secs_f64() * 1e3); }
            Ok(())
        })?;
        g.cu.sync()?;
        if pft { eprintln!("[pft] {:7.1} ms: GPU done", t_pf.elapsed().as_secs_f64() * 1e3); }
        if let Some(t) = t_loop { ppt_loop(t); }
        // the expert cache memory was used as scratch: forget its contents
        let mut c = g.experts.as_ref().unwrap().lock().unwrap();
        if pft { eprintln!("[pft] {:7.1} ms: cache lock", t_pf.elapsed().as_secs_f64() * 1e3); }
        c.map.clear();
        c.owner.iter_mut().for_each(|o| *o = None);
        c.stamp.iter_mut().for_each(|x| *x = 0);
        c.resv.iter_mut().for_each(|x| *x = false);
        if let Some(cm) = g.cpu.as_ref() {
            cm.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let tp_warm = if ppt { Some(Instant::now()) } else { None };
        if envv("QWEN4_NO_WARM").is_none() {
            // warm start: the experts the last prompt tokens used most go straight back into VRAM (decode would
            // otherwise start from an empty cache and run most experts on the CPU for its first ~100 tokens)
            let tw = Instant::now();
            let mut h = hot.into_inner().unwrap();
            if gpu_sort {
                // counts were kept on the GPU (scratch memory: read before the warm start reuses it)
                let mut hb = vec![0u8; hp.n_layer * nx * 4];
                g.cu.dtoh(&mut hb, hot_d)?;
                for (i, c) in hb.chunks(4).enumerate() { h[i] += u32::from_le_bytes([c[0], c[1], c[2], c[3]]); }
            }
            if pft { eprintln!("[pft] {:7.1} ms: warm counts read", t_pf.elapsed().as_secs_f64() * 1e3); }
            *self.last_hot.lock().unwrap() = Some(h.clone());
            drop(c);
            self.warm_experts(h, toks.len(), tw)?;
            self.rebalance_hot_expert_locks();
        }
        let warm = match tp_warm { Some(t) => { g.cu.sync()?; Some(t.elapsed().as_secs_f64() * 1e3) }, None => None };
        if pft { eprintln!("[pft] {:7.1} ms: return", t_pf.elapsed().as_secs_f64() * 1e3); }
        ppt_end(t_pf, warm);
        Ok(logits)
    }

    /// QWEN4_BENCHMV: decode GEMV variants on layer 0's GDN in-projection (Q8_0 engine mmvq vs Q8R kernels).
    /// prefill GEMM microbench: layer 0 mixer in-projection (Q8R, int8 TC) at 512 tokens, and the expert GEMMs over
    /// 32 experts x 256 sorted rows (gate|up and down)
    pub fn bench_gemm(&mut self) -> Result<(), String> {
        let (qkvz, ba) = match &self.layers[0].mixer { Mixer::Gdn { qkvz, ba, .. } => (*qkvz, *ba), _ => return Ok(()) };
        let mut g = self.gpu.take().unwrap();
        let q8r = g.upload_cat_q8r(&[&qkvz, &ba])?;
        self.gpu = Some(g);
        let g = self.gpu.as_ref().unwrap();
        let r = self.res_gpu.as_ref().unwrap();
        let api = &g.cu.api;
        let ev = || -> crate::cu::CuEvent { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e };
        let (e0, e1) = (ev(), ev());
        let time = |f: &dyn Fn()| -> f32 {
            for _ in 0..5 { f(); }
            unsafe { (api.cu_event_record)(e0, g.cu.st_main) };
            for _ in 0..30 { f(); }
            unsafe { (api.cu_event_record)(e1, g.cu.st_main) };
            g.cu.sync().unwrap();
            let mut ms = 0f32;
            unsafe { (api.cu_event_elapsed_time)(&mut ms, e0, e1) };
            ms * 1000.0 / 30.0
        };
        for (name, f) in [("gemm_q8r_i8v2", r.f.gemm_q8r_i8v2), ("moe_mma3", r.f.moe_mma3), ("moe_mma3s", r.f.moe_mma3s), ("moe_x2", r.f.moe_x2), ("moe_x3", r.f.moe_x3), ("moe_x4", r.f.moe_x4), ("moe_mma6", r.f.moe_mma6), ("moe_mma6s", r.f.moe_mma6s), ("moe_mma7", r.f.moe_mma7), ("moe_x5", r.f.moe_x5), ("gdn_ck1", r.f.gdn_ck1), ("gdn_ck2", r.f.gdn_ck2), ("gdn_rec4", r.f.gdn_rec4), ("gemm_fp", r.f.gemm_fp), ("gemm_fp2", r.f.gemm_fp2), ("gemm_fp3", r.f.gemm_fp3), ("gdn_rec6", r.f.gdn_rec6), ("moe_mma5", r.f.moe_mma5), ("mma8s23", r.f.moe_mma8s23), ("mma8s12", r.f.moe_mma8s12), ("mma8p23", r.f.moe_mma8p23), ("mma8p12", r.f.moe_mma8p12), ("mma8p13", r.f.moe_mma8p13)] {
            let at = |a: i32| -> i32 { let mut v = 0i32; unsafe { (api.cu_func_get_attribute)(&mut v, a, f as crate::cu::CuFunction) }; v };
            eprintln!("[benchgemm] {:14} regs {:3}  static smem {:6} B  local (spill) {:4} B", name, at(4), at(1), at(3));
        }
        let (k, n, t) = (q8r.n_in, q8r.n_out, 512usize);
        // scratch from the expert-cache memory (its contents do not matter here; new allocations would oversubscribe)
        struct B { ptr: u64 }
        let base = g.experts.as_ref().unwrap().lock().unwrap().base;
        let mut off = 0u64;
        let mut carve = |nb: usize| { let p = base + off; off += ((nb + 255) / 256 * 256) as u64; B { ptr: p } };
        let xq = carve(t * q8b(k));
        let xf = carve(t * k * 4);
        let y = carve(t * n * 4);
        let wd = q8r.dev + (n * k) as u64;
        let us = time(&|| {
            let (mut xp, mut wq, mut wdp, mut yp, mut tt, mut nn, mut kk) = (xq.ptr, q8r.dev, wd, y.ptr, t as i32, n as i32, k as i32);
            self.rl(r.f.gemm_q8r_i8, (((n + 127) / 128) as u32, ((t + 63) / 64) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut tt), cp(&mut nn), cp(&mut kk)]);
        });
        eprintln!("[benchgemm] mixer {}x{} T {}: gemm_q8r_i8 {:8.1} us {:6.1} TOPS", n, k, t, us, 2.0 * (n * k * t) as f64 / (us as f64 * 1e6));
        let us = time(&|| {
            let (mut xp, mut wq, mut wdp, mut yp, mut tt, mut nn, mut kk) = (xq.ptr, q8r.dev, wd, y.ptr, t as i32, n as i32, k as i32);
            self.rl(r.f.gemm_q8r_i8v2, (((n + 127) / 128) as u32, ((t + 127) / 128) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut tt), cp(&mut nn), cp(&mut kk)]);
        });
        eprintln!("[benchgemm] mixer {}x{} T {}: gemm_q8r_i8v2 {:6.1} us {:6.1} TOPS", n, k, t, us, 2.0 * (n * k * t) as f64 / (us as f64 * 1e6));
        let us = time(&|| {
            let (mut xp, mut wq, mut wdp, mut yp, mut tt, mut nn, mut kk) = (xf.ptr, q8r.dev, wd, y.ptr, t as i32, n as i32, k as i32);
            self.rl(r.f.gemm_q8r_h, (((n + 127) / 128) as u32, ((t + 63) / 64) as u32, 1), 256, &mut [cp(&mut xp), cp(&mut wq), cp(&mut wdp), cp(&mut yp), cp(&mut tt), cp(&mut nn), cp(&mut kk), cp(&mut 0u64), cp(&mut 0u64), cp(&mut 0i32)]);
        });
        eprintln!("[benchgemm] mixer {}x{} T {}: gemm_q8r_h  {:8.1} us {:6.1} TFLOPS", n, k, t, us, 2.0 * (n * k * t) as f64 / (us as f64 * 1e6));
        // experts
        let l = &self.layers[1];
        let (ne, ff) = (self.hp.n_embd, self.hp.n_ff_exp);
        let ex: usize = envv("QWEN4_BENCH_EX").and_then(|v| v.parse().ok()).unwrap_or(32);
        let rows: usize = envv("QWEN4_BENCH_ROWS").and_then(|v| v.parse().ok()).unwrap_or(256);
        let parts = |e: usize| [l.gate_exps.expert(e, ff).data, l.up_exps.expert(e, ff).data, l.down_exps.expert(e, ne).data];
        let slot: usize = parts(0).iter().map(|p| p.len()).sum();
        let wbuf = carve(ex * slot);
        for e in 0..ex { let mut o = 0; for p in parts(e) { g.cu.htod(wbuf.ptr + (e * slot + o) as u64, p)?; o += p.len(); } }
        let gu_off = (parts(0)[0].len() + parts(0)[1].len()) as u64;
        let mut tabh = vec![0u64; 2 * ex];
        for e in 0..ex { tabh[e] = wbuf.ptr + (e * slot) as u64; tabh[ex + e] = tabh[e] + gu_off; }
        let mut ints = vec![0i32; 2 * ex];
        for e in 0..ex { ints[e] = (e * rows) as i32; ints[ex + e] = rows as i32; }
        let dtab = carve(2 * ex * 8);
        let dint = carve(2 * ex * 4);
        g.cu.htod(dtab.ptr, unsafe { std::slice::from_raw_parts(tabh.as_ptr() as *const u8, 2 * ex * 8) })?;
        g.cu.htod(dint.ptr, unsafe { std::slice::from_raw_parts(ints.as_ptr() as *const u8, 2 * ex * 4) })?;
        let m = ex * rows;
        let xe = carve(m * q8b(ne.max(ff)));
        let ye = carve(m * (2 * ff).max(ne) * 4);
        for (name, ty, sl, nn, kk) in [("gate|up", l.gate_exps.ty as i32, dtab.ptr, 2 * ff, ne), ("down   ", l.down_exps.ty as i32, dtab.ptr + (ex * 8) as u64, ne, ff)] {
            for (kn, f, bx, th, by) in [("mma3", r.f.moe_mma3, 128usize, 256u32, 64usize), ("x2-noscale", r.f.moe_x2, 128usize, 256u32, 64usize), ("x3-noscale-nounpack", r.f.moe_x3, 128usize, 256u32, 64usize), ("x4-computeonly", r.f.moe_x4, 128usize, 256u32, 64usize), ("mma6", r.f.moe_mma6, 128usize, 256u32, 64usize), ("mma7", r.f.moe_mma7, 128usize, 256u32, 64usize), ("x5-per256", r.f.moe_x5, 128usize, 256u32, 64usize), ("mma5-128tok", r.f.moe_mma5, 128usize, 256u32, 128usize)] {
                let us = time(&|| {
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (ty, sl, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, nn as i32, kk as i32, 0u64);
                    let sm = if kn == "mma6" { (3 * 128 * (if ty == 13 { 80 } else { 48 }) + 20992) as u32 } else { 0 };
                    self.rl_sm(f, (((nn + bx - 1) / bx) as u32, (rows / by) as u32, ex as u32), th, sm, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                });
                eprintln!("[benchgemm] experts {} {}x{} M {} ty {}: {} {:8.1} us {:6.1} TOPS", name, nn, kk, m, ty, kn, us, 2.0 * (nn * kk * m) as f64 / (us as f64 * 1e6));
            }
            if let Some(f8) = r.f.mma8_plain(ty) {
                let us = time(&|| {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut zq, mut zf, mut a6, mut a7, mut z8, mut z9, mut z10) = (sl, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, 0u64, 0i32, nn as i32, kk as i32, 0u64, 0u64, 0i32);
                    self.rl(f8, (((nn + 127) / 128) as u32, (rows / 64) as u32, ex as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut zq), cp(&mut zf), cp(&mut a6), cp(&mut a7), cp(&mut z8), cp(&mut z9), cp(&mut z10)]);
                });
                eprintln!("[benchgemm] experts {} {}x{} M {} ty {}: {:14} {:8.1} us {:6.1} TOPS", name, nn, kk, m, ty, "mma8", us, 2.0 * (nn * kk * m) as f64 / (us as f64 * 1e6));
            }
            // mma6 against mma3 on the same inputs (random activations)
            {
                let nb = m * q8b(kk);
                let mut hx = vec![0u8; nb];
                let mut seed = 0x9E3779B9u32;
                for b in 0..nb / 36 {
                    let blk = &mut hx[b * 36..b * 36 + 36];
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let d = 0.001 + (seed >> 8) as f32 / 16777216.0 * 0.02;
                    let mut sum = 0i32;
                    for q in 0..32 { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); let v = ((seed >> 24) as i32) - 128; let v = v.max(-127); blk[4 + q] = v as i8 as u8; sum += v; }
                    let dh = quant::f32_to_f16(d); let sh = quant::f32_to_f16(d * sum as f32);
                    blk[0..2].copy_from_slice(&dh.to_le_bytes()); blk[2..4].copy_from_slice(&sh.to_le_bytes());
                }
                g.cu.htod(xe.ptr, &hx)?;
                let run = |f: usize, sm: u32| -> Result<Vec<f32>, String> {
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (ty, sl, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, nn as i32, kk as i32, 0u64);
                    let tt = if f == r.f.moe_mma5 { 128 } else { 64 };
                    self.rl_sm(f, (((nn + 127) / 128) as u32, ((rows + tt - 1) / tt) as u32, ex as u32), 256, sm, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
                    g.cu.sync()?;
                    let mut b = vec![0u8; m * nn * 4];
                    g.cu.dtoh(&mut b, ye.ptr)?;
                    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
                };
                let y3 = run(r.f.moe_mma3, 0)?;
                let y6 = if envv("QWEN4_CMP5").is_some() { run(r.f.moe_mma5, 0)? } else if envv("QWEN4_CMP7").is_some() { run(r.f.moe_mma7, 0)? } else { run(r.f.moe_mma6, (3 * 128 * (if ty == 13 { 80 } else { 48 }) + 20992) as u32)? };
                let (mut diff, mut maxa, mut maxd) = (0usize, 0f32, 0f32);
                for i in 0..y3.len() { if y3[i].to_bits() != y6[i].to_bits() { diff += 1; } maxa = maxa.max(y3[i].abs()); maxd = maxd.max((y3[i] - y6[i]).abs()); }
                eprintln!("[benchgemm] experts {} mma6 vs mma3: {} of {} values differ, max |diff| {:e} (max |y| {:e})", name, diff, y3.len(), maxd, maxa);
                if let Some(f8) = r.f.mma8_plain(ty) {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut zq, mut zf, mut a6, mut a7, mut z8, mut z9, mut z10) = (sl, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, 0u64, 0i32, nn as i32, kk as i32, 0u64, 0u64, 0i32);
                    self.rl(f8, (((nn + 127) / 128) as u32, (rows / 64) as u32, ex as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut zq), cp(&mut zf), cp(&mut a6), cp(&mut a7), cp(&mut z8), cp(&mut z9), cp(&mut z10)]);
                    g.cu.sync()?;
                    let mut b = vec![0u8; m * nn * 4];
                    g.cu.dtoh(&mut b, ye.ptr)?;
                    let y8: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let (mut diff, mut maxd) = (0usize, 0f32);
                    for i in 0..y3.len() { if y3[i].to_bits() != y8[i].to_bits() { diff += 1; } maxd = maxd.max((y3[i] - y8[i]).abs()); }
                    eprintln!("[benchgemm] experts {} mma8 vs mma3: {} of {} values differ, max |diff| {:e}", name, diff, y3.len(), maxd);
                }
            }
        }
        let uq = carve(ex * 2048 * 2048);
        let ud = carve(ex * 2048 * 64 * 8);
        for (name, ty, sl, nn, kk) in [("gate|up", l.gate_exps.ty as i32, dtab.ptr, 2 * ff, ne), ("down   ", l.down_exps.ty as i32, dtab.ptr + (ex * 8) as u64, ne, ff)] {
            let hm = (ty == 12 || ty == 13) as i32;
            let us_u = time(&|| {
                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (ty, sl, nn as i32, kk as i32, uq.ptr, ud.ptr);
                self.rl(r.f.exp_unpack, (((nn * kk / 32 + 255) / 256) as u32, ex as u32, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5)]);
            });
            let us = time(&|| {
                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (uq.ptr, ud.ptr, hm, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, nn as i32, kk as i32);
                self.rl(r.f.moe_gemm8, (((nn + 127) / 128) as u32, ((rows + 127) / 128) as u32, ex as u32), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8)]);
            });
            eprintln!("[benchgemm] experts {} unpack {:7.1} us + gemm8 {:7.1} us {:6.1} TOPS (gemm only)", name, us_u, us, 2.0 * (nn * kk * m) as f64 / (us as f64 * 1e6));
        }
        Ok(())
    }

    pub fn bench_mv(&mut self) -> Result<(), String> {
        let (qkvz, ba) = match &self.layers[0].mixer { Mixer::Gdn { qkvz, ba, .. } => (*qkvz, *ba), _ => return Ok(()) };
        let mut g = self.gpu.take().unwrap();
        let q80 = g.upload_cat(&[&qkvz, &ba])?;
        let q8r = g.upload_cat_q8r(&[&qkvz, &ba])?;
        self.gpu = Some(g);
        let g = self.gpu.as_ref().unwrap();
        let r = self.res_gpu.as_ref().unwrap();
        let (k, n) = (q80.n_in, q80.n_out);
        let xf = GpuAlloc::zero(&g.cu, 8 * k * 4)?;
        let xq = GpuAlloc::zero(&g.cu, 8 * q8b(k))?;
        let y = GpuAlloc::zero(&g.cu, 8 * n * 4)?;
        let api = &g.cu.api;
        let ev = || -> crate::cu::CuEvent { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e };
        let (e0, e1) = (ev(), ev());
        let time = |f: &dyn Fn()| -> f32 {
            for _ in 0..20 { f(); }
            unsafe { (api.cu_event_record)(e0, g.cu.st_main) };
            for _ in 0..200 { f(); }
            unsafe { (api.cu_event_record)(e1, g.cu.st_main) };
            g.cu.sync().unwrap();
            let mut ms = 0f32;
            unsafe { (api.cu_event_elapsed_time)(&mut ms, e0, e1) };
            ms * 1000.0 / 200.0
        };
        let bytes = (n * k + n * k / 32 * 2) as f64;
        for nc in [1usize, 2] {
            let us = time(&|| {
                let (mut ty, mut wp, mut xp, mut yp, mut ni, mut no, mut ncc) = (q80.dev_ty as i32, q80.dev, xq.ptr, y.ptr, k as i32, n as i32, nc as i32);
                g.k.launch(&g.cu, g.k.mmvq, (((n + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, g.cu.st_main, &mut [cp(&mut ty), cp(&mut wp), cp(&mut xp), cp(&mut yp), cp(&mut ni), cp(&mut no), cp(&mut ncc)]).unwrap();
            });
            eprintln!("[benchmv] nc {} engine mmvq Q8_0      {:7.1} us  {:6.1} GB/s", nc, us, bytes * 34.0 / 34.0 / (us as f64 * 1e3));
            for tpr in [8usize, 16, 32, 64] {
                for (name, f, x) in [("q8r_q8 ", r.f.mv_q8r_q8, xq.ptr), ("q8r_f32", r.f.mv_q8r, xf.ptr)] {
                    let rpb = 256 / tpr;
                    let us = time(&|| {
                        let (mut wq, mut wdp, mut xp, mut yp) = (q8r.dev, q8r.dev + (n * k) as u64, x, y.ptr);
                        let (mut nn, mut kk, mut ncc, mut tp) = (n as i32, k as i32, nc as i32, tpr as i32);
                        self.rl(f, (((n + rpb - 1) / rpb) as u32, 1, 1), 256, &mut [cp(&mut wq), cp(&mut wdp), cp(&mut xp), cp(&mut yp), cp(&mut nn), cp(&mut kk), cp(&mut ncc), cp(&mut tp)]);
                    });
                    eprintln!("[benchmv] nc {} {} tpr {:3}     {:7.1} us  {:6.1} GB/s", nc, name, tpr, us, bytes / (us as f64 * 1e3));
                }
            }
        }
        Ok(())
    }

    /// Fill MoeGpuGroups structs (pinned), upload them; returns how many structs to launch.
    fn r_groups(&self, r: &Resident, ids: &[usize], k: usize) -> usize {
        let g = self.gpu.as_ref().unwrap();
        let nx = self.hp.n_expert;
        let mut by: Vec<Vec<usize>> = vec![Vec::new(); nx];
        for (p, &e) in ids.iter().enumerate() {
            by[e].push(p);
        }
        let base = r.h_grp as *mut u8;
        let mut gi = 0usize; // struct index
        let mut ng = 0usize; // groups in the current struct
        let put = |gi: usize, ng: usize, e: usize, list: &[usize]| unsafe {
            let st = base.add(gi * GRP_BYTES) as *mut i32;
            *st.add(1 + ng) = e as i32;                       // eid
            *st.add(1 + 256 + ng) = list.len() as i32;        // cnt
            for (j, &p) in list.iter().enumerate() {
                *st.add(1 + 512 + ng * 8 + j) = p as i32;           // slot (pair)
                *st.add(1 + 512 + 2048 + ng * 8 + j) = (p / k) as i32; // row (token)
            }
        };
        for e in 0..nx {
            for chunk in by[e].chunks(8) {
                if ng == 256 {
                    unsafe { *(base.add(gi * GRP_BYTES) as *mut i32) = 256 };
                    gi += 1;
                    ng = 0;
                    assert!(gi < MAX_GRP, "too many expert groups");
                }
                put(gi, ng, e, chunk);
                ng += 1;
            }
        }
        unsafe { *(base.add(gi * GRP_BYTES) as *mut i32) = ng as i32 };
        let n = gi + 1;
        g.cu.htod_async(r.grp.ptr, unsafe { std::slice::from_raw_parts(base, n * GRP_BYTES) }, g.cu.st_main).unwrap();
        n
    }

    /// PLE rows of the newest t tokens, gathered from the SSD (run on a helper thread during layer 0).
    fn ple_rows(&self, tokens: &[i32], t: usize) -> Result<Vec<u32>, String> {
        let hash = &self.ple.as_ref().unwrap().hash;
        let nh = hash.head_count();
        let hl = hash.history_len();
        let mut rows = vec![0u32; t * nh];
        for c in 0..t {
            let at = tokens.len() - t + c;
            hash.rows(tokens[at], &tokens[at.saturating_sub(hl)..at], &mut rows[c * nh..(c + 1) * nh])
                .map_err(|e| e.to_string())?;
        }
        Ok(rows)
    }

    fn ple_gather(&self, tokens: &[i32], t: usize) -> Result<Vec<f32>, String> {
        let p = self.ple.as_ref().unwrap();
        let nh = p.hash.head_count();
        let th0 = Instant::now();
        let rows = self.ple_rows(tokens, t)?;
        let mut e = vec![0.0f32; t * nh * self.hp.ple_dim];
        let tg = Instant::now();
        let th = th0.elapsed();
        if t > 64 && !p.extra.is_empty() {
            // rows go to reader (row % n), so every reader's cache keeps its own share; same bytes: bit-identical
            let parts = p.extra.len() + 1;
            let w = self.hp.ple_dim;
            let mut idx: Vec<Vec<usize>> = vec![Vec::new(); parts];
            for (i, &rw) in rows.iter().enumerate() { idx[rw as usize % parts].push(i); }
            let outs: Vec<Vec<f32>> = std::thread::scope(|sc| -> Result<Vec<Vec<f32>>, String> {
                let hs: Vec<_> = idx.iter().enumerate().map(|(k, ix)| {
                    let rd = if k == 0 { p.reader.as_ref() } else { &p.extra[k - 1] };
                    let rr: Vec<u32> = ix.iter().map(|&i| rows[i]).collect();
                    sc.spawn(move || -> Result<Vec<f32>, String> {
                        let mut o = vec![0.0f32; rr.len() * w];
                        if !rr.is_empty() { rd.lock().unwrap().gather(&rr, &mut o).map_err(|e| format!("PLE gather: {}", e))?; }
                        Ok(o)
                    })
                }).collect();
                hs.into_iter().map(|h| h.join().map_err(|_| "PLE gather thread panicked".to_string())?).collect()
            })?;
            for (k, ix) in idx.iter().enumerate() {
                for (q, &i) in ix.iter().enumerate() { e[i * w..(i + 1) * w].copy_from_slice(&outs[k][q * w..(q + 1) * w]); }
            }
        } else {
            p.reader.lock().unwrap().gather(&rows, &mut e).map_err(|e| format!("PLE gather: {}", e))?;
        }
        if t > 2 && envv("QWEN4_PROGRESS").is_some() {
            eprintln!("[qwen4] PLE {} tokens x {} rows: hash {:.1} ms, read {:.1} ms", t, nh, th.as_secs_f64() * 1e3, tg.elapsed().as_secs_f64() * 1e3);
        }
        if t <= 2 {
            PLE_US.fetch_add(tg.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            PLE_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(e)
    }

    fn r_ple(&self, r: &Resident, e: Vec<f32>, t: usize, snap: bool) -> Result<(), String> {
        let hp = &self.hp;
        let p = self.ple.as_ref().unwrap();
        let (emb, key, value, pg, pmv, nkw, nqw, ncw, convw, hist, hsnap) = r.ple.as_ref().unwrap();
        let g = self.gpu.as_ref().unwrap();
        let ne = hp.n_embd;
        let _ = p;
        const PLE_HALF: usize = 48 << 20;
        if (t > 2 || e.len() * 4 > 4 << 20) && e.len() * 4 <= PLE_HALF && envv("QWEN4_PLE_SYNC").is_none() {
            // pinned double buffer + events: no stream sync (a pageable upload synchronises the stream), so the host
            // gathers the next slice's rows while the GPU still runs this one
            static PST: OnceLock<(usize, [usize; 2], std::sync::atomic::AtomicUsize)> = OnceLock::new();
            let api = &g.cu.api;
            let (hb, evs, nx) = PST.get_or_init(|| {
                let (h, _) = g.cu.alloc_pinned(2 * PLE_HALF).unwrap();
                let ev = || { let mut e: crate::cu::CuEvent = std::ptr::null_mut(); unsafe { (api.cu_event_create)(&mut e, 0) }; e as usize };
                (h as usize, [ev(), ev()], std::sync::atomic::AtomicUsize::new(0))
            });
            let k = nx.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 1;
            unsafe { api.ck((api.cu_event_sync)(evs[k] as crate::cu::CuEvent), "ple stage")? };
            let dst = hb + k * PLE_HALF;
            unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), dst as *mut f32, e.len()) };
            g.cu.htod_async(emb.ptr, unsafe { std::slice::from_raw_parts(dst as *const u8, e.len() * 4) }, g.cu.st_main)?;
            unsafe { api.ck((api.cu_event_record)(evs[k] as crate::cu::CuEvent, g.cu.st_main), "ple rec")? };
        } else if t > 2 || e.len() * 4 > 4 << 20 {
            g.cu.htod_async(emb.ptr, unsafe { std::slice::from_raw_parts(e.as_ptr() as *const u8, e.len() * 4) }, g.cu.st_main)?;
            g.cu.sync()?; // `e` is pageable and dropped below
        } else {
        // stage in mapped pinned memory and copy by kernel: no sync, no copy-engine queueing (the previous step's
        // kernels are long done reading the staging when the next step overwrites it)
        unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), r.h_ple.get(), e.len()) };
        {
            let (mut a0, mut a1, mut a2) = (emb.ptr, r.d_ple, e.len() as i32);
            self.rl(r.f.copy_f32, (((e.len() + 255) / 256).min(64) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2)]);
        }
        }
        self.rmv(&p.key, emb.ptr, 0, key.ptr, t);
        self.rmv(&p.value, emb.ptr, 0, value.ptr, t);
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8, mut a9) =
            (key.ptr, r.res.ptr, value.ptr, nkw.ptr, nqw.ptr, pg.ptr, pmv.ptr, ne as i32, HC as i32, hp.eps);
        self.rl(r.f.ple_gate, ((t * HC) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut a6), cp(&mut a7), cp(&mut a8), cp(&mut a9)]);
        let hcd = HC * ne;
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (r.res.ptr, value.ptr, pg.ptr, pmv.ptr, ncw.ptr, convw.ptr, hist.ptr);
        let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7) = (ne as i32, HC as i32, hp.ple_conv as i32, hp.ple_ngram as i32, t as i32, hp.eps,
            if snap { hsnap.ptr + (r.snap_off * hist.bytes.min(hsnap.bytes)) as u64 } else { 0u64 }, if snap { r.snap_n.load(std::sync::atomic::Ordering::Relaxed) } else { 0 });
        self.rl(r.f.ple_apply, (((hcd + 255) / 256) as u32, 1, 1), 256, &mut [cp(&mut b0), cp(&mut b1), cp(&mut b2), cp(&mut b3), cp(&mut b4), cp(&mut b5), cp(&mut b6),
            cp(&mut c0), cp(&mut c1), cp(&mut c2), cp(&mut c3), cp(&mut c4), cp(&mut c5), cp(&mut c6), cp(&mut c7)]);
        Ok(())
    }

    /// GPU-resident batch step (up to 8 tokens); same contract as step_batch.
    pub fn step_fast(&self, st: &mut State, toks: &[i32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        // issue #121: the chunked path (a prompt under 256 tokens, or QWEN4_NO_LM) times the wall of the call and the
        // four counters step_fast2 and r_moe already fill. The parts inside step_fast2 are not timed: that function is
        // another issue's region, so its parts print "-" and land in the gap.
        // A decode step comes through this function with one token: QWEN4_PPT times no call with fewer than 2 tokens,
        // so a decode step takes the plain path (no counter, no sync, no line) and leaves the timing state alone.
        // The fourth counter, 10, is the profile's `miss_dma`: the host-to-device copies of the experts the cache
        // lacks, as r_moe issues them. It is not the profile's `moe_upload` (counter 4), so it prints under its own name.
        let ppt = toks.len() >= 2 && ppt_begin("chunked prefill (step_fast)",
            "step_fast2 is not edited by issue #121: only the counters it and r_moe already fill are timed here; moe, ple, moe_miss_cpu and miss_dma are the rise of the decode profile's counters 3, 5, 9 and 10 over one call, and 9 and 10 sit inside moe (they are printed, not added to the sum); miss_dma is the profile's own counter 10 (the host-to-device copies of the experts the cache lacks), not the profile's moe_upload, which is counter 4; every '-' line and the gap are code inside step_fast2",
            toks.len(), self.hp.n_layer, self.hp.recr.iter().filter(|&&r| r).count()) > 0;
        if !ppt {
            return self.step_fast2(st, toks, want_logits, false, false);
        }
        let g = self.gpu.as_ref().ok_or("--fast not enabled")?;
        let read = || -> [u64; 11] { std::array::from_fn(|i| PROF[i].load(std::sync::atomic::Ordering::Relaxed)) };
        g.cu.sync()?;
        let before = read();
        let t = Instant::now();
        let out = self.step_fast2(st, toks, want_logits, false, false);
        g.cu.sync()?;
        let out = out?;
        let after = read();
        for (part, idx) in [(PPT_MOE, 3usize), (PPT_MOE_MISS, 9), (PPT_MOE_UP, 10), (PPT_PLE, 5)] {
            ppt_add_ms(part, after[idx].saturating_sub(before[idx]) as f64 / 1e3);
        }
        ppt_only(&[PPT_MOE, PPT_MOE_MISS, PPT_MOE_UP, PPT_PLE], &[PPT_MOE_MISS, PPT_MOE_UP]);
        // the fourth line shows counter 10 (`miss_dma`), not an upload: the layer-major path's `moe_upload` is a copy
        // it issues and waits for itself, and the `[prof]` line `moe_upload` is counter 4
        ppt_rename(PPT_MOE_UP, "miss_dma");
        ppt_end(t, None);
        Ok(out)
    }

    /// all_logits: logits for every token (t x vocab); snap: a verify window. The recurrent kernels keep what
    /// `snap_mode` says of the state: after each of the first `State::snap_rows` rows (MTP verify: one snapshot a draft,
    /// so a rejected draft is undone without a replay), or with QWEN4_COMMIT the state before the window alone, and the
    /// commit replays the kept rows (`commit_rows`).
    /// QWEN4_BELL=1, at the end of a step, after its last GPU sync and before anything is sampled: a ring the host
    /// answered late leaves rows the card never received, so the step's result must not be used. The engine thread runs a
    /// step ahead of the card, so a check at the next layer came too late: the step's token had gone out (review of 7 Dec).
    /// `failure` is what `CpuMoe::bell_failure` reports: nothing with the bell off or with every ring answered.
    fn bell_step_check(failure: Option<String>) -> Result<(), String> {
        failure.map_or(Ok(()), |m| Err(format!("the bell thread did not answer a ring: {m}")))
    }
    pub fn step_fast2(&self, st: &mut State, toks: &[i32], want_logits: bool, all_logits: bool, snap: bool) -> Result<Option<Vec<f32>>, String> {
        let r = self.res_gpu.as_ref().ok_or("--fast not enabled")?;
        let g = self.gpu.as_ref().unwrap();
        let hp = &self.hp;
        let ne = hp.n_embd;
        let hcd = HC * ne;
        let t = toks.len();
        assert!(t >= 1 && t <= r.tb);
        // GPU time by phases (QWEN4_GPUTIME=1): a window whose head follows now, or in mtp_step
        let gt = gt_begin(&g.cu, hp, t, want_logits || snap);
        let mut _gt_step = gt.map(|_| GtStep); // closed by its Drop on every return but the one that says otherwise
        // the recurrent kernels read this while the layers run (a field of Resident: no signature changes, issue #120)
        let mode = snap_mode(snap, roll_mode(), st.snap_rows);
        assert!(mode != SNAP_PRE_PASS || t <= WINDOW_ROWS_MAX, "a commit window is at most {WINDOW_ROWS_MAX} rows, not {t}");
        r.snap_n.store(mode, std::sync::atomic::Ordering::Relaxed);
        if snap && commit_check_on() {
            // the check's reference, ahead of the layers on the same stream: the state before the window, in slot 0
            self.snap_pre_pass()?;
        }
        st.tokens.extend_from_slice(toks);
        let ple_toks = &st.tokens[st.tokens.len().saturating_sub(t + 8)..];
        let mut ple_reply = if t <= 2 {
            self.ple.as_ref().and_then(|p| p.decode_worker.as_ref())
                .map(|worker| self.ple_rows(ple_toks, t).and_then(|rows| worker.submit(rows))).transpose()?
        } else { None };
        if !self.r_decode_embed_raw(r, toks, HC, r.res.ptr) {
            let hres = r.h_res.get();
            let mut emb = vec![0.0; ne];
            for (c, &tk) in toks.iter().enumerate() {
                self.tok_embd.row(tk as usize, &mut emb);
                for h in 0..HC {
                    unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), hres.add(c * hcd + h * ne), ne) };
                }
            }
            // read from mapped host memory by a kernel: an H2D copy would queue behind expert promotion DMAs
            let (mut a0, mut a1, mut a2) = (r.res.ptr, r.d_res, (t * hcd) as i32);
            self.rl(r.f.copy_f32, (((t * hcd + 255) / 256).min(64) as u32, 1, 1), 256, &mut [cp(&mut a0), cp(&mut a1), cp(&mut a2)]);
        }
        // the PLE rows come from the SSD: read them on a helper thread while the GPU runs the first layer(s)
        std::thread::scope(|sc| -> Result<(), String> {
        let mut ple_job = if hp.ple_layer.is_some() && ple_reply.is_none() {
            Some(sc.spawn(|| self.ple_gather(ple_toks, t)))
        } else { None };
        let mut normed = false; // r.xn holds this layer's attention-side norm
        for il in 0..hp.n_layer {
            let l = &self.layers[il];
            let gl = &r.layers[il];
            if Some(il) == hp.ple_layer {
                let t0 = Instant::now();
                let e = if let Some(reply) = ple_reply.take() {
                    reply.recv().map_err(|_| "PLE decode worker stopped".to_string())??
                } else {
                    ple_job.take().unwrap().join().map_err(|_| "PLE thread panicked".to_string())??
                };
                self.r_ple(r, e, t, snap)?;
                prof_add(5, t0);
                normed = false;
            }
            self.gt_layer(il, GT_L0);
            if !normed {
                self.r_norm(r, r.res.ptr, gl.hc_attn_norm.ptr, t);
            }
            self.r_hc_mix(r, &l.hc_attn, t);
            if hp.recr[il] {
                self.r_gdn(r, il, l, gl, t, snap);
            } else {
                self.r_attn(r, l, gl, st.pos, t)?;
            }
            self.r_post_norm(r, gl.hc_ffn_norm.ptr, t);
            self.r_hc_mix(r, &l.hc_ffn, t);
            self.gt_layer(il, GT_L1);
            let t0 = Instant::now();
            self.r_moe(r, il, l, gl, t, st.pos);
            prof_add(3, t0);
            let next = if il + 1 < hp.n_layer && Some(il + 1) != hp.ple_layer { r.layers[il + 1].hc_attn_norm.ptr } else { 0 };
            self.r_moe_post_norm(r, next, t);
            self.gt_layer(il, GT_L3);
            normed = next != 0;
        }
        Ok(())
        })?;
        st.pos += t;
        if self.mtp.is_some() {
            g.cu.dtod_async(r.hm.ptr, r.res.ptr, t * hcd * 4, g.cu.st_main)?; // trunk residuals feed the MTP head
        }
        if !want_logits {
            g.cu.sync()?;
            Self::bell_step_check(g.cpu.as_ref().and_then(|cm| cm.bell_failure()))?;
            std::mem::forget(_gt_step.take()); // the step stays open: mtp_step runs the head and reads it
            return Ok(None);
        }
        let (first, nl) = if all_logits { (0, t) } else { (t - 1, 1) };
        self.r_norm(r, r.res.ptr + (first * hcd * 4) as u64, r.head_norm.ptr, nl);
        self.r_hc_mix(r, &self.head, nl);
        let out = self.head_logits(r, nl);
        // a failed head never reached its sync: nothing is read (the guard closes the step)
        if out.is_ok() {
            if let Some(t0) = gt { self.gt_step_read(t, t0); }
            // QWEN4_BELL=1: after the head's sync and before anything is sampled (review of 7 Dec)
            Self::bell_step_check(g.cpu.as_ref().and_then(|cm| cm.bell_failure()))?;
        }
        out
    }
}

/// The sampler of issue #96 against the sampler as it was before (copied verbatim from master), on the same inputs.
#[cfg(test)]
mod sampler_tests {
    use super::*;

    // ---- the sampler before issue #96, verbatim from master: given temperature, top-k (20) and top-p ----------------------------
fn sample_old(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> i32 {
    if temp <= 0.0 {
        return cands(logits, 1).0[0] as i32;
    }
    let (idx, lv) = cands(logits, top_k);
    let mx = lv[0];
    let mut p: Vec<f32> = lv.iter().map(|&l| ((l - mx) / temp).exp()).collect();
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let mut cum = 0.0;
    let mut n = p.len();
    for (i, v) in p.iter().enumerate() {
        cum += v;
        if cum >= top_p {
            n = i + 1;
            break;
        }
    }
    let tot: f32 = p[..n].iter().sum();
    let mut r = rng.next() * tot;
    for i in 0..n {
        r -= p[i];
        if r <= 0.0 {
            return idx[i] as i32;
        }
    }
    idx[n - 1] as i32
}

fn spec_accept_old(logits: &[f32], d: i32, temp: f32, rng: &mut Rng) -> (bool, i32) {
    if temp <= 0.0 {
        let y = cands(logits, 1).0[0] as i32;
        return (y == d, y);
    }
    let top_k = 20usize;
    let (mut idx, lv) = cands(logits, top_k);
    let mx = lv[0];
    let mut pr: Vec<f32> = lv.iter().map(|&l| ((l - mx) / temp).exp()).collect();
    let sm: f32 = pr.iter().sum();
    pr.iter_mut().for_each(|v| *v /= sm);
    let mut cum = 0.0;
    let mut n = pr.len();
    for (i, v) in pr.iter().enumerate() {
        cum += v;
        if cum >= 0.95 { n = i + 1; break; }
    }
    idx.truncate(n);
    pr.truncate(n);
    let tot: f32 = pr.iter().sum();
    pr.iter_mut().for_each(|v| *v /= tot);
    let pd = idx.iter().position(|&i| i as i32 == d).map(|k| pr[k]).unwrap_or(0.0);
    if rng.next() < pd {
        return (true, d);
    }
    let rest: f32 = 1.0 - pd;
    let mut r = rng.next() * rest;
    for (k, &i) in idx.iter().enumerate() {
        if i as i32 == d { continue; }
        r -= pr[k];
        if r <= 0.0 { return (false, i as i32); }
    }
    let last = idx.iter().rev().find(|&&i| i as i32 != d).copied().unwrap_or(idx[0]);
    (false, last as i32)
}

    // -------------------------------------------------------------------------------------------------------------------------------------------

    /// A sampling with the defaults of the issue and the given temperature, top-k and top-p.
    fn sp(temp: f32, top_k: usize, top_p: f32) -> Sampling {
        Sampling { temp, top_k, top_p, ..Sampling::default() }
    }

    /// The server's generator for a request seed (serve_generate): the seed is mixed before the xorshift starts.
    fn gen(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1)
    }

    /// Wide pseudo-random logits.
    fn row(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| (rng.next() * 20.0 - 10.0) * 100.0).collect()
    }

    /// The GPU's compact row of a full row: [tag, idx x TOPK (as bits), logit x TOPK], the best first.
    fn compact(full: &[f32]) -> Vec<f32> {
        let (idx, lv) = cands(full, TOPK);
        let mut v = vec![f32::from_bits(TOPK_TAG)];
        for &i in &idx {
            v.push(f32::from_bits(i as u32));
        }
        v.extend_from_slice(&lv);
        v
    }

    #[test]
    fn the_defaults_draw_the_old_sampler_s_token() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let rows: Vec<Vec<f32>> = (0..10).map(|_| row(&mut rng, 1500)).collect();
        let mut checked = 0usize;
        for r in &rows {
            let c = compact(r);
            for &(temp, top_p) in &[(0.0f32, 0.95f32), (0.3, 0.95), (0.7, 0.95), (1.0, 0.95), (1.3, 0.9), (0.7, 1.0)] {
                for seed in 1..160u64 {
                    let mut cnt = None;
                    let a = sample(r, &sp(temp, 20, top_p), &[], &mut cnt, &mut Rng(seed));
                    let b = sample_old(r, temp, 20, top_p, &mut Rng(seed));
                    assert_eq!(a, b, "full row: temp {temp} top_p {top_p} seed {seed}");
                    assert!(cnt.is_none(), "nothing is allocated at the defaults");
                    let mut cnt = None;
                    let a2 = sample(&c, &sp(temp, 20, top_p), &[], &mut cnt, &mut Rng(seed));
                    let b2 = sample_old(&c, temp, 20, top_p, &mut Rng(seed));
                    assert_eq!(a2, b2, "compact row: temp {temp} top_p {top_p} seed {seed}");
                    checked += 2;
                }
            }
        }
        assert!(checked > 15_000);
    }

    #[test]
    fn the_draft_check_is_the_old_one_at_the_defaults() {
        let mut rng = Rng(12345);
        let rows: Vec<Vec<f32>> = (0..6).map(|_| row(&mut rng, 900)).collect();
        for r in &rows {
            let c = compact(r);
            for temp in [0.0f32, 0.5, 1.0] {
                for seed in 1..120u64 {
                    // a draft among the row's better tokens, so that accepts happen too
                    let d = cands(r, 30).0[(seed % 30) as usize] as i32;
                    let mut cnt = None;
                    let a = spec_accept(r, d, &sp(temp, 20, 0.95), &[], &mut cnt, &mut Rng(seed));
                    let b = spec_accept_old(r, d, temp, &mut Rng(seed));
                    assert_eq!(a, b, "full row: temp {temp} seed {seed}");
                    let a2 = spec_accept(&c, d, &sp(temp, 20, 0.95), &[], &mut cnt, &mut Rng(seed));
                    let b2 = spec_accept_old(&c, d, temp, &mut Rng(seed));
                    assert_eq!(a2, b2, "compact row: temp {temp} seed {seed}");
                }
            }
        }
    }

    #[test]
    fn top_k_one_is_the_greedy_token_at_any_temperature() {
        let mut rng = Rng(77);
        for _ in 0..40 {
            let r = row(&mut rng, 700);
            let g = sample(&r, &Sampling::default(), &[], &mut None, &mut Rng(1));
            for seed in 1..30u64 {
                assert_eq!(sample(&r, &sp(1.0, 1, 1.0), &[], &mut None, &mut Rng(seed)), g);
            }
        }
    }

    #[test]
    fn penalties_follow_the_issue() {
        let logits = [2.0f32, -2.0, 0.5, 1.0, -0.5];
        let ctx = [0i32, 0, 1, 2, 2];
        let mut cnt = None;
        assert!(penalised(&logits, &Sampling::default(), &ctx, &mut cnt).is_none() && cnt.is_none());
        let mut s = Sampling::default();
        s.repeat_penalty = 2.0;
        assert_eq!(penalised(&logits, &s, &ctx, &mut cnt).unwrap(), vec![1.0, -4.0, 0.25, 1.0, -0.5]);
        let mut cnt = None;
        s = Sampling::default();
        s.presence_penalty = 0.5;
        assert_eq!(penalised(&logits, &s, &ctx, &mut cnt).unwrap(), vec![1.5, -2.5, 0.0, 1.0, -0.5]);
        let mut cnt = None;
        s = Sampling::default();
        s.frequency_penalty = 0.25;
        assert_eq!(penalised(&logits, &s, &ctx, &mut cnt).unwrap(), vec![1.5, -2.25, 0.0, 1.0, -0.5]);
        // the choice moves: token 0 without penalties, token 3 once token 0 is divided by 10
        let mut cnt = None;
        assert_eq!(sample(&logits, &Sampling::default(), &ctx, &mut cnt, &mut Rng(1)), 0);
        s = Sampling::default();
        s.repeat_penalty = 10.0;
        assert_eq!(sample(&logits, &s, &ctx, &mut cnt, &mut Rng(1)), 3);
        // a compact row is penalised on its candidates only
        let mut cnt = None;
        s = Sampling::default();
        s.repeat_penalty = 4.0;
        let wide: Vec<f32> = (0..40).map(|i| match i { 0 => 2.0, 1 => -2.0, 2 => 0.5, 3 => 1.0, 4 => -0.5, _ => -9.0 - i as f32 }).collect();
        let c = compact(&wide);
        assert_eq!(c.len(), 1 + 2 * TOPK);
        let p = penalised(&c, &s, &ctx, &mut cnt).unwrap();
        let (idx, lv) = cands(&p, 5);
        assert_eq!(idx, vec![3, 0, 2, 4, 1], "the penalised compact row is sorted again");
        let get = |t: usize| lv[idx.iter().position(|&i| i == t).unwrap()];
        assert_eq!((get(0), get(1), get(2), get(3)), (0.5, -8.0, 0.125, 1.0));
    }

    #[test]
    fn min_p_drops_what_is_far_below_the_best() {
        let logits = [10.0f32, 9.0, 0.0, -5.0];
        for min_p in [0.1f32, 0.3] {
            let mut s = sp(1.0, 4, 1.0);
            s.min_p = min_p;
            let mut seen = [false; 4];
            for seed in 1..3000u64 {
                let t = sample(&logits, &s, &[], &mut None, &mut gen(seed)) as usize;
                seen[t] = true;
            }
            assert!(seen[0] && seen[1] && !seen[2] && !seen[3], "min_p {min_p}");
        }
        let mut s = sp(1.0, 4, 1.0);
        s.min_p = 0.6;
        for seed in 1..3000u64 {
            assert_eq!(sample(&logits, &s, &[], &mut None, &mut gen(seed)), 0);
        }
    }

    #[test]
    fn counts_follow_the_context_through_rollbacks() {
        let mut c = Counts::new(64, &[1, 2, 2, 3]);
        assert_eq!((c.at(2), c.at(1), c.at(3), c.at(4)), (2, 1, 1, 0));
        c.sync(&[1, 2]);
        assert_eq!((c.at(1), c.at(2), c.at(3)), (1, 1, 0));
        let mut rng = Rng(7);
        let mut ctx: Vec<i32> = (0..40).map(|i| i % 17).collect();
        let mut c = Counts::new(64, &ctx);
        for _ in 0..4000 {
            if rng.next() < 0.45 && ctx.len() > 1 {
                ctx.pop();
            } else {
                ctx.push((rng.next() * 64.0) as i32);
            }
            c.sync(&ctx);
            let mut fresh = vec![0u32; 64];
            for &t in &ctx {
                fresh[t as usize] += 1;
            }
            assert!((0..64).all(|i| c.at(i) == fresh[i]), "context of {} tokens", ctx.len());
        }
    }
}

/// The chained-draft pieces of issue #120 that need no GPU and no model: the acceptance walk of a verify window, the
/// context each position reads, the draft's top-1 probability and the per-position line.
#[cfg(test)]
mod mtp_draft_tests {
    use super::*;

    /// A full logits row of `w` entries, every one far below, with the given (token, logit) peaks.
    fn row(w: usize, peaks: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![-50.0f32; w];
        for &(t, l) in peaks {
            v[t] = l;
        }
        v
    }

    /// A `Sampling` with the given temperature and one presence penalty (0 = none).
    fn sp_presence(temp: f32, presence: f32) -> Sampling {
        Sampling { temp, presence_penalty: presence, ..Sampling::default() }
    }

    #[test]
    fn every_accepted_draft_moves_the_window_forward() {
        // k = 3: window x = 10, d1 = 20, d2 = 30, d3 = 40, and every row's best token is the draft it checks
        let drafts = [20i32, 30, 40];
        let w = 50usize;
        let mut lg = Vec::new();
        for &d in &drafts {
            lg.extend_from_slice(&row(w, &[(d as usize, 9.0), (7, 1.0)]));
        }
        lg.extend_from_slice(&row(w, &[(w - 1, 9.0), (7, 1.0)])); // row k: the token after the window
        let ctx: Vec<i32> = vec![10, 20, 30, 40];
        let mut cnt = None;
        let (a, y) = window_accept(&lg, w, &drafts, &Sampling::default(), &ctx, &mut cnt, &mut Rng(5));
        assert_eq!((a, y), (3, None), "all three drafts are the target's greedy token");
        assert!(cnt.is_none(), "a request without penalties allocates no counts");
    }

    #[test]
    fn the_first_rejection_ends_the_window() {
        let drafts = [20i32, 30, 40];
        let w = 50usize;
        let mut lg = Vec::new();
        lg.extend_from_slice(&row(w, &[(20, 9.0)])); // row 0 accepts d1
        lg.extend_from_slice(&row(w, &[(31, 9.0), (30, 1.0)])); // row 1: the target wants 31, d2 = 30
        lg.extend_from_slice(&row(w, &[(40, 9.0)])); // rows 2 and 3 are never read
        lg.extend_from_slice(&row(w, &[(41, 9.0)]));
        let ctx: Vec<i32> = vec![10, 20, 30, 40];
        let mut cnt = None;
        let (a, y) = window_accept(&lg, w, &drafts, &Sampling::default(), &ctx, &mut cnt, &mut Rng(5));
        assert_eq!((a, y), (1, Some(31)), "d1 is accepted, d2 is not, and the target's own token is 31");
    }

    #[test]
    fn each_position_reads_the_context_that_ends_at_its_own_token() {
        // k = 1: row 0 reads ctx[..1] = [10], so token 20 (the draft) is not in its context and wins the argmax
        let drafts = [20i32];
        let w = 64usize;
        let lg = row(w, &[(20, 5.0), (10, 4.0)]);
        let ctx: Vec<i32> = vec![10, 20];
        let mut cnt = None;
        let (a, y) = window_accept(&lg, w, &drafts, &sp_presence(0.0, 2.0), &ctx, &mut cnt, &mut Rng(5));
        assert_eq!((a, y), (1, None), "the draft's own token is not in the context of the row that checks it");
        assert!(cnt.is_some(), "a penalty builds the counts");
        // k = 2: row 1 reads ctx[..2] = [10, 20], so there token 20 IS penalised and 30 wins the row
        let drafts = [20i32, 30];
        let mut lg = Vec::new();
        lg.extend_from_slice(&row(w, &[(20, 9.0)])); // row 0: d1 = 20 accepted
        lg.extend_from_slice(&row(w, &[(30, 4.5), (20, 5.0)])); // row 1: 20 wins unless its context penalises it
        lg.extend_from_slice(&row(w, &[(63, 9.0)]));
        let ctx: Vec<i32> = vec![10, 20, 30];
        let mut cnt = None;
        let (a, y) = window_accept(&lg, w, &drafts, &sp_presence(0.0, 2.0), &ctx, &mut cnt, &mut Rng(5));
        assert_eq!((a, y), (2, None), "row 1 sees d1 = 20 in its context and accepts d2 = 30");
    }

    #[test]
    fn a_penalised_walk_leaves_the_counts_of_the_row_it_stopped_on() {
        // the counts must end up where the walk stopped: the prefix that ends at the last row it read
        let drafts = [3i32, 4];
        let w = 16usize;
        let mut lg = Vec::new();
        lg.extend_from_slice(&row(w, &[(3, 9.0)])); // row 0 accepts d1 = 3
        lg.extend_from_slice(&row(w, &[(7, 9.0), (4, 1.0)])); // row 1 rejects d2 = 4
        lg.extend_from_slice(&row(w, &[(9, 9.0)]));
        let mut s = Sampling::default();
        s.frequency_penalty = 0.5;
        let ctx: Vec<i32> = vec![1, 3, 4];
        let mut cnt = None;
        let (a, y) = window_accept(&lg, w, &drafts, &s, &ctx, &mut cnt, &mut Rng(5));
        assert_eq!((a, y), (1, Some(7)));
        let want = Counts::new(w, &[1, 3]);
        assert_eq!(cnt.expect("a penalty built the counts").n, want.n);
    }

    #[test]
    fn the_drafts_top_one_probability_is_its_softmax() {
        let full = vec![2.0f32.ln(), 0.0];
        let p = top1_prob(&full);
        assert!((p - 2.0 / 3.0).abs() < 1e-6, "full row: {p}");
        // the GPU's compact row: [tag, idx x TOPK, logit x TOPK], the same two candidates and 30 far below
        let mut c = vec![f32::from_bits(TOPK_TAG)];
        c.extend((0..TOPK).map(|i| f32::from_bits(i as u32)));
        let mut lv = vec![2.0f32.ln(), 0.0];
        lv.extend(std::iter::repeat(-1.0e9f32).take(TOPK - 2));
        c.extend_from_slice(&lv);
        let p2 = top1_prob(&c);
        assert!((p2 - 2.0 / 3.0).abs() < 1e-6, "compact row: {p2}");
        // a certain draft and a flat one
        assert!(top1_prob(&[0.0, -100.0]) > 0.999);
        assert!((top1_prob(&[0.0, 0.0]) - 0.5).abs() < 1e-6);
        assert_eq!(top1_prob(&[]), 0.0);
    }

    #[test]
    fn the_position_line_reads_as_the_issue_writes_it() {
        assert_eq!(mtp_pos_line(&[(102, 80), (38, 15)]), "80/102 (78%), 15/38 (39%)");
        assert_eq!(mtp_pos_line(&[(5, 0)]), "0/5 (0%)");
        assert_eq!(mtp_pos_line(&[(5, 5), (0, 0), (9, 1)]), "5/5 (100%)", "a position that was never reached ends the line");
        assert_eq!(mtp_pos_line(&[]), "");
    }
}

/// The hybrid MoE pieces that need no GPU and no model: the gate of a call (its rows and pairs against the pinned
/// buffers and the 64-bit mask) and the mask of the CPU-computed pairs the fused combine reads.
#[cfg(test)]
mod hybrid_moe_tests {
    use super::*;

    #[test]
    fn the_mask_is_sixty_four_bits_for_eight_rows_of_eight_experts() {
        // the kernels take `unsigned long long mask` and shift it by the pair: more pairs need a wider argument
        assert_eq!(std::mem::size_of::<u64>() * 8, HYB_PAIRS);
        assert_eq!(HYB_PAIRS, HYB_ROWS * 8, "this model routes 8 experts a row");
    }

    #[test]
    fn one_and_two_rows_take_the_hybrid_paths_as_before() {
        let (rows, fused) = (hyb_rows(), envv("QWEN4_UNFUSED").is_none());
        for k in [1usize, 8, 16, 32] {
            for t in 1..=2 {
                assert_eq!(hybrid_ok(t, k), t <= rows, "{t} rows of {k} experts");
                assert_eq!(hybrid_fused(t, k), t <= rows && fused, "{t} rows of {k} experts");
            }
        }
    }

    #[test]
    fn the_window_is_eight_rows_and_no_more() {
        let rows = hyb_rows();
        for t in 1..=HYB_ROWS {
            assert_eq!(hybrid_ok(t, 8), t <= rows, "{t} rows of 8 experts");
        }
        // 9 rows and a prefill chunk: the synchronous staging path
        assert!(!hybrid_ok(HYB_ROWS + 1, 8) && !hybrid_ok(512, 8));
    }

    #[test]
    fn the_pairs_must_fit_the_mask() {
        let rows = hyb_rows();
        for k in [1usize, 4, 8, 12, 16, 32] {
            for t in 1..=HYB_ROWS {
                assert_eq!(hybrid_ok(t, k), t <= rows && t * k <= HYB_PAIRS, "{t} rows of {k} experts");
            }
        }
        // a row that routes more than 8 experts: fewer rows fit the 64 pairs
        if rows == HYB_ROWS {
            assert!(hybrid_ok(4, 16) && !hybrid_ok(5, 16));
        }
    }

    #[test]
    fn the_switch_lowers_the_window_and_never_raises_it() {
        assert_eq!(hyb_rows_of(None), HYB_ROWS);
        assert_eq!(hyb_rows_of(Some("2")), 2, "the engine before the window widened");
        assert_eq!(hyb_rows_of(Some("1")), 1, "no verify row on the hybrid paths");
        assert_eq!(hyb_rows_of(Some("0")), 1, "below one is one row");
        assert_eq!(hyb_rows_of(Some("99")), HYB_ROWS, "above the window is the window: the buffers hold no more");
        assert_eq!(hyb_rows_of(Some("abc")), HYB_ROWS, "not a number is the window");
        assert_eq!(hyb_rows_of(Some(" 2")), HYB_ROWS, "as the environment gives it: no trimming");
    }

    #[test]
    fn the_mask_is_a_bit_a_pair() {
        assert_eq!(pair_mask(&[]), 0);
        assert_eq!(pair_mask(&[0]), 1);
        assert_eq!(pair_mask(&[5, 1]), (1 << 1) | (1 << 5));
        // pair 42 and up sit in the upper word, where a 32-bit mask had no bit
        assert_eq!(pair_mask(&[42]), 1u64 << 42);
        assert_eq!(pair_mask(&[63, 0, 31, 32]), (1u64 << 63) | 1 | (1 << 31) | (1u64 << 32));
        assert_eq!(pair_mask(&[7, 7, 7]), 1 << 7, "a pair listed twice is one bit");
        assert_eq!(pair_mask(&(0..HYB_PAIRS).collect::<Vec<_>>()), !0u64, "every pair");
    }

    #[test]
    fn a_pair_is_row_times_k_plus_expert() {
        // the combine kernel reads bit c * k + j for row c, expert j; the CPU writes pair s to hout row s from x row s / k
        for k in [4usize, 8] {
            for row in 0..HYB_ROWS {
                for j in 0..k {
                    let s = row * k + j;
                    assert_eq!((s / k, s % k), (row, j));
                    assert_eq!((pair_mask(&[s]) >> (row * k + j)) & 1, 1);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "past the 64-bit mask")]
    fn a_pair_past_the_mask_is_refused() {
        let _ = pair_mask(&[HYB_PAIRS]);
    }
}

/// The GPU-time pieces that need no GPU and no model: the switch, and the lines the sums print as.
#[cfg(test)]
mod gputime_tests {
    use super::*;

    /// The counters of one row count from what a step added up to.
    fn sums(steps: u64, dense: u64, router: u64, exp_k: u64, exp_w: u64, span: u64, wall: u64, head: u64, draft: u64) -> GtSums {
        GtSums { steps, dense, router, exp_k, exp_w, span, wall, head, draft, ..GtSums::default() }
    }

    #[test]
    fn the_line_is_the_sums_a_step_and_its_gap_is_the_printed_difference() {
        // two steps: 7.85 + 5.50 + (3.00 + 5.03) of the 22.10 span; the 0.72 left is the head and the time before and
        // between the layers
        let s = sums(2, 15_700, 11_000, 6_000, 10_060, 44_200, 46_000, 1_000, 2_400);
        assert_eq!(gt_line(&s), "[qwen4] gputime: dense 7.85 ms/step, router 5.50, experts 8.03, step span 22.10, host wall 23.00, gap 22.10 - (7.85 + 5.50 + 8.03) = 0.72, draft 1.20");
        // a mean rounds to a hundredth of a ms; four rounded means leave a gap that may be negative, and it keeps its sign
        let s = sums(3, 1_000, 1_000, 1_000, 0, 2_900, 3_100, 0, 0);
        assert_eq!(gt_line(&s), "[qwen4] gputime: dense 0.33 ms/step, router 0.33, experts 0.33, step span 0.97, host wall 1.03, gap 0.97 - (0.33 + 0.33 + 0.33) = -0.02, draft 0.00");
        // no step at all divides by one and prints zeros rather than nothing
        assert!(gt_line(&GtSums::default()).ends_with("gap 0.00 - (0.00 + 0.00 + 0.00) = 0.00, draft 0.00"));
        assert_eq!(gt_ms(0), "0.00");
        assert_eq!(gt_ms(5), "0.05");
        assert_eq!(gt_ms(12_345), "123.45");
        // the other two lines: the draft calls of every row count together, one line a row count with its own steps.
        // "a layer" divides by the layers read, so the sums carry their count: 30 recurrent and 10 attention a step
        let s = GtSums { calls: 3, draft_wall: 3_000, probe: 400, d_gdn: 12_000, d_attn: 3_700, n_gdn: 60, n_attn: 20, ..sums(2, 15_700, 11_000, 6_000, 10_060, 44_200, 46_000, 1_000, 2_400) };
        assert_eq!(gt_detail(&s), "[qwen4] gputime detail: 2 steps; experts = kernels 3.00 + wait 5.03 ms/step (the wait: the CPU's experts, then the combine, which also applies the next layer's attention norm); dense 7.85 (HC mixes, GDN or attention; the attention norm sits in the wait before it, except in the first layer and the PLE layer): 6.00 in the 30 recurrent layers (200 us a layer), 1.85 in the 10 attention layers (185 us a layer); head 0.50 (last layer to the logits), before and between the layers 0.22; draft 1.50 calls a step, 1.20 ms of GPU timeline, 1.50 ms of host; reading the events 0.20 ms/step; left out: 0 unread (layers of left-out steps; a step without its span or head counts as one)");
        assert_eq!(gt_rows_line(2, &s), "[qwen4] gputime, 2 rows: 2 steps, dense 7.85 (recurrent 6.00, attention 1.85), router 5.50, experts 8.03 (kernels 3.00, wait 5.03), step span 22.10, host wall 23.00, gap 0.72, draft 1.20 ms/step (1.50 calls a step, 0.80 ms a call)");
        assert!(gt_rows_line(1, &sums(1, 10, 0, 0, 0, 10, 12, 0, 0)).starts_with("[qwen4] gputime, 1 row: 1 steps, dense 0.01 (recurrent 0.00, attention 0.00), router 0.00, experts 0.00 (kernels 0.00, wait 0.00)"));
    }

    #[test]
    fn a_draft_call_counts_in_the_line_of_its_own_row_count() {
        // the one-draft path drafts 2 rows after an accepted draft and 1 after a rejection: pooled, `draft` was a mix
        // that followed the acceptance rate
        let acc = [const { GtAcc::new() }; HYB_ROWS + 1];
        gt_draft_add(&acc, 2, 1_000, 1_200);
        gt_draft_add(&acc, 2, 1_400, 1_600);
        gt_draft_add(&acc, 1, 800, 900);
        assert_eq!(acc[2].take(), GtSums { calls: 2, draft: 2_400, draft_wall: 2_800, ..GtSums::default() }, "the two 2-row calls");
        assert_eq!(acc[1].take(), GtSums { calls: 1, draft: 800, draft_wall: 900, ..GtSums::default() }, "the 1-row call, nowhere else");
        for r in [0, 3, HYB_ROWS] { assert_eq!(acc[r].take(), GtSums::default(), "{r} rows: nothing"); }
        // the row line says it: a draft a step for the steps of that row count, and a call alone where it has no step
        let s = GtSums { steps: 4, calls: 2, draft: 2_400, draft_wall: 2_800, ..sums(4, 0, 0, 0, 0, 0, 0, 0, 2_400) };
        assert!(gt_rows_line(2, &s).ends_with("gap 0.00, draft 0.60 ms/step (0.50 calls a step, 1.20 ms a call)"));
        assert_eq!(gt_rows_line(1, &GtSums { calls: 3, draft: 9_000, draft_wall: 10_500, ..GtSums::default() }), "[qwen4] gputime, 1 row: 0 steps, 3 draft calls, 3.00 ms a call");
    }

    #[test]
    fn a_step_before_the_prefill_is_over_is_not_counted() {
        // the prefill's last chunk wants logits too and may have 8 rows or fewer (a prompt under 2048 tokens on the
        // command line, under 256 in the server): only the flag set after the prefill tells it from decode
        for t in 1..=HYB_ROWS {
            assert!(!gt_counts(t, true, false), "{t} rows before the prefill is over");
        }
        assert!(gt_counts(1, true, true) && gt_counts(HYB_ROWS, true, true));
        assert!(!gt_counts(HYB_ROWS + 1, true, true), "a prefill chunk");
        assert!(!gt_counts(2, false, true), "a window whose head does not follow");
        // the flag itself, as the two generation functions set it
        let on = || GT_DECODE.load(std::sync::atomic::Ordering::Relaxed);
        gt_decode(true);
        assert!(on() && gt_counts(2, true, on()));
        gt_decode(false);
        assert!(!on() && !gt_counts(2, true, on()));
    }

    #[test]
    fn the_counters_hand_over_their_fields_in_order_and_are_zero_afterwards() {
        // the report sums the row counts: a field read into another one would move time between the phases, so the
        // counters are filled through the names gt_read uses
        let acc = GtAcc::new();
        acc.add(GT_STEPS, 1); acc.add(GT_DENSE, 15_700); acc.add(GT_ROUTER, 11_000); acc.add(GT_EXPK, 6_000); acc.add(GT_EXPW, 10_060); acc.add(GT_SPAN, 44_200);
        acc.add(GT_WALL, 46_000); acc.add(GT_HEAD, 1_000); acc.add(GT_DRAFT, 2_400); acc.add(GT_DWALL, 0); acc.add(GT_CALLS, 3); acc.add(GT_PROBE, 400); acc.add(GT_NREADY, 0);
        acc.add(GT_DGDN, 12_000); acc.add(GT_DATTN, 3_700); acc.add(GT_NGDN, 30); acc.add(GT_NATTN, 10);
        let want = GtSums { steps: 1, dense: 15_700, router: 11_000, exp_k: 6_000, exp_w: 10_060, span: 44_200, wall: 46_000, head: 1_000, draft: 2_400, draft_wall: 0, calls: 3, probe: 400, not_ready: 0, d_gdn: 12_000, d_attn: 3_700, n_gdn: 30, n_attn: 10 };
        assert_eq!(acc.take(), want, "the order of the constants is the order of GtSums");
        assert_eq!(acc.take(), GtSums::default(), "read counters are zero");
        let mut both = GtSums::default();
        both.plus(&want);
        both.plus(&GtSums::from(std::array::from_fn::<u64, GT_N, _>(|i| (i as u64 + 1) * 2)));
        assert_eq!((both.steps, both.router, both.draft, both.not_ready, both.d_attn, both.n_attn), (3, 11_006, 2_418, 26, 3_730, 44), "every field adds");
    }

    #[test]
    fn an_early_read_leaves_its_step_out_and_a_failed_read_ends_the_measurement() {
        // 600 is CUDA_ERROR_NOT_READY: the step ended before its sync (a head that failed), so its events are not
        // complete. That is not a failure of the events, and the measurement goes on
        assert_eq!(gt_elapsed(600, 0.0), None);
        assert!(!GT_DEAD.load(std::sync::atomic::Ordering::Relaxed), "an early read is not a failure");
        assert_eq!(gt_elapsed(0, 2.5), Some(2_500), "microseconds, rounded");
        assert_eq!(gt_elapsed(0, 1.2346), Some(1_235), "1234.6 rounds up; truncation would give 1234");
        assert_eq!(gt_elapsed(0, 0.0004), Some(0));
        // any other result means the events are wrong: nothing more is read
        assert_eq!(gt_elapsed(1, 0.0), None);
        assert!(GT_DEAD.swap(false, std::sync::atomic::Ordering::Relaxed), "a failed read stopped the measurement");
        // the bound of the layer's events: the MTP block (r_moe(n_layer)) and anything past the layers record nothing
        let ev = GtEv { e: (1..=204).collect(), nl: 40, ok: true };
        assert_eq!(ev.layer(39, GT_L3), 200);
        assert_eq!((ev.layer(40, GT_L2), ev.layer(40, GT_LX), ev.layer(41, GT_L0), ev.layer(0, GT_EPL)), (0, 0, 0, 0));
        assert_eq!((ev.step(GT_S0), ev.step(GT_S1), ev.step(GT_D0), ev.step(GT_D1), ev.step(4)), (201, 202, 203, 204, 0));
    }

    #[test]
    fn the_switch_is_off_unless_it_is_set_to_something_but_zero() {
        assert!(!gputime_of(None), "off by default");
        assert!(!gputime_of(Some("0")));
        assert!(gputime_of(Some("1")));
        assert!(gputime_of(Some("on")), "as the engine's other switches: set is on");
    }
}

/// The per-part timing of issue #121 on made-up numbers: no GPU, no model and no environment variable is needed.
#[cfg(test)]
mod ppt_tests {
    use super::*;

    #[test]
    fn level_follows_the_text_of_the_variable() {
        assert_eq!(ppt_level_of(None), 0, "not set: off");
        assert_eq!(ppt_level_of(Some("0")), 0, "0: off");
        assert_eq!(ppt_level_of(Some("1")), 1, "1: the totals over the whole prompt");
        assert_eq!(ppt_level_of(Some("2")), 2, "2: the totals and the split by kind of layer");
        assert_eq!(ppt_level_of(Some(" 1 ")), 1, "spaces around the number are allowed");
        for text in ["3", "10", "two", "2x", ""] {
            assert_eq!(ppt_level_of(Some(text)), 2, "{text:?}: anything else that is set counts as 2");
        }
    }

    #[test]
    fn sum_skips_a_part_measured_inside_another() {
        // the chunked path: moe took 32 ms, and inside it moe_miss_cpu 6 ms and miss_dma 2 ms; ple took 5 ms
        let mut ms = [0.0; PPT_N];
        (ms[PPT_MOE], ms[PPT_MOE_MISS], ms[PPT_MOE_UP], ms[PPT_PLE]) = (32.0, 6.0, 2.0, 5.0);
        let mut nested = [false; PPT_N];
        (nested[PPT_MOE_MISS], nested[PPT_MOE_UP]) = (true, true);
        assert_eq!(ppt_sum_gap(100.0, &ms, &nested).0, 37.0, "the two parts inside moe are not counted again");
        nested = [false; PPT_N];
        assert_eq!(ppt_sum_gap(100.0, &ms, &nested).0, 45.0, "no part inside another: every part counts");
        // `other` is a part like the others
        ms[PPT_OTHER] = 3.0;
        assert_eq!(ppt_sum_gap(100.0, &ms, &nested).0, 48.0);
    }

    #[test]
    fn gap_is_the_wall_minus_the_sum_of_the_parts() {
        // the wall took 100 ms and the 12 parts 1 ms each
        let (ms, nested) = ([1.0; PPT_N], [false; PPT_N]);
        assert_eq!(ppt_sum_gap(100.0, &ms, &nested), (12.0, 88.0));
        // a part left out of the sum stays in the wall, so the gap grows by its time
        let mut nested = nested;
        nested[PPT_MOE] = true;
        assert_eq!(ppt_sum_gap(100.0, &ms, &nested), (11.0, 89.0));
        // nothing timed: the whole wall is the gap
        assert_eq!(ppt_sum_gap(100.0, &[0.0; PPT_N], &nested), (0.0, 100.0));
        // the parts add up to more than the wall: the gap is negative, not clipped
        assert_eq!(ppt_sum_gap(6.0, &ms, &[false; PPT_N]), (12.0, -6.0));
    }

    #[test]
    fn other_is_what_the_loop_spent_outside_its_parts() {
        // one loop of 100 ms with 2 ms in each of the 11 parts before `other`
        let mut ms = [0.0; PPT_N];
        ms[..PPT_OTHER].fill(2.0);
        assert_eq!(ppt_other(&ms, 100.0), 78.0);
        // what `other` already holds is not a part: the loop's span and the parts decide
        ms[PPT_OTHER] = 500.0;
        assert_eq!(ppt_other(&ms, 100.0), 78.0);
        // two loops of 100 ms, added as ppt_loop does it: the parts of the first loop are 22 ms, of both 44 ms
        let mut ms = [0.0; PPT_N];
        for parts in [22.0, 44.0] {
            ms[..PPT_OTHER].fill(parts / PPT_OTHER as f64);
            ms[PPT_OTHER] += ppt_other(&ms, 100.0);
        }
        assert_eq!(ms[PPT_OTHER], 134.0, "78 ms after the first loop, 56 ms more after the second");
    }

    #[test]
    fn sections_by_kind_of_layer_need_the_layer_major_path() {
        // the chunked path at level 2: its four parts are on and it ran no super-chunk (it never calls ppt_tiles)
        let mut p = Ppt { level: 2, ..Ppt::off() };
        p.on = [false; PPT_N];
        for i in [PPT_MOE, PPT_MOE_MISS, PPT_MOE_UP, PPT_PLE] {
            p.on[i] = true;
        }
        assert!(!p.kind_split(), "this path fills no per-layer counters: its sections would hold zeros");
        // the layer-major path: one super-chunk, the same four parts on
        p.tiles = 1;
        assert!(p.kind_split());
        // level 1 prints the totals only
        p.level = 1;
        assert!(!p.kind_split());
    }
}

/// The bell without a GPU and without its thread: what a ring lists, the job both threads build from it, the card's wait.
#[cfg(test)]
mod bell_tests {
    use super::*;

    /// `q4_tab_bell` in Rust, for these tests: the jobs and the mask the card makes for `ids` against a layer's `slots`
    /// (a zero slot is a miss), in pair order. Returns the mask the combine takes.
    fn ring(bell: &mut Q4Bell, ids: &[usize], slots: &[u64], rows: usize, _k: usize, layer: usize) -> u64 {
        let (mut mask, mut j) = (0u64, 0usize);
        for (s, &e) in ids.iter().enumerate() {
            if slots[e] == 0 {
                mask |= 1 << s;
                bell.e[j] = e as i32;
                bell.row[j] = s as i32;
                j += 1;
            }
        }
        (bell.layer, bell.rows, bell.n) = (layer as i32, rows as i32, j as i32);
        mask
    }

    #[test]
    fn the_bell_is_laid_out_as_its_cuda_mirror() {
        // struct Q4Bell of the kernel source: three lines of a flag, four ints, then e, w, row
        assert_eq!(std::mem::size_of::<Q4Bell>(), 64 * 3 + 16 + 4 * 3 * HYB_PAIRS);
        assert_eq!(std::mem::offset_of!(Q4Bell, ring), 0);
        assert_eq!(std::mem::offset_of!(Q4Bell, ack), 64, "the card writes ring while the host writes ack: other lines");
        assert_eq!(std::mem::offset_of!(Q4Bell, abort_flag), 128);
        assert_eq!(std::mem::offset_of!(Q4Bell, layer), 192);
        assert_eq!(std::mem::offset_of!(Q4Bell, n), 196);
        assert_eq!(std::mem::offset_of!(Q4Bell, rows), 200);
        assert_eq!(std::mem::offset_of!(Q4Bell, late), 204);
        assert_eq!(std::mem::offset_of!(Q4Bell, e), 208);
        assert_eq!(std::mem::offset_of!(Q4Bell, w), 208 + 4 * HYB_PAIRS);
        assert_eq!(std::mem::offset_of!(Q4Bell, row), 208 + 8 * HYB_PAIRS);
    }

    #[test]
    fn the_card_lists_the_pairs_of_the_host_s_own_decision_in_its_order() {
        // the engine thread before the bell: pairs s with snap[ids[s]] == 0, lowest first. The card: the same, as jobs j < n.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut silent = 0;
        for _ in 0..2000 {
            let (rows, k) = (1 + rnd(8), if rnd(3) == 0 { 4 } else { 8 });
            let pairs = rows * k;
            let ids: Vec<usize> = (0..pairs).map(|_| rnd(256)).collect();
            let slots: Vec<u64> = (0..256).map(|i| if rnd(4) == 0 { 0 } else { 0x1000 + i as u64 }).collect();
            let mut bell = Q4Bell::zeroed();
            bell.ring = 9;
            let mask = ring(&mut bell, &ids, &slots, rows, k, 3);
            let host: Vec<usize> = (0..pairs).filter(|&s| slots[ids[s]] == 0).collect();
            if host.is_empty() {
                silent += 1; // no ring at all: the card writes seq[1] = 0 and the combine waits for nothing
                continue;
            }
            let jobs = bell_jobs(&bell, k, 40).unwrap();
            assert_eq!((jobs.0, jobs.1), (3, rows));
            assert_eq!(jobs.2, host.iter().map(|&s| (ids[s], s)).collect::<Vec<_>>(), "the card's list is the host's, pair by pair");
            assert_eq!(jobs.2.len(), mask.count_ones() as usize);
            assert_eq!(pair_mask(&host), mask, "the word the combine takes is the host's");
        }
        assert!(silent > 0, "some layers have no miss");
    }

    #[test]
    fn a_ring_the_host_cannot_read_is_refused_before_anything_is_read_through_it() {
        let mut bell = Q4Bell::zeroed();
        let ids = [5usize, 5, 9, 200];
        let slots: Vec<u64> = (0..256).map(|i| if i == 5 || i == 9 { 0 } else { 1 }).collect();
        ring(&mut bell, &ids, &slots, 1, 4, 7);
        assert_eq!(bell_jobs(&bell, 4, 40).unwrap(), (7, 1, vec![(5, 0), (5, 1), (9, 2)]), "an expert twice is two jobs");
        let refused = |b: &Q4Bell| bell_jobs(b, 4, 40).unwrap_err();
        bell.n = 0;
        assert!(refused(&bell).contains("buffers"));
        bell.n = 3;
        bell.rows = 0;
        assert!(refused(&bell).contains("buffers"));
        bell.rows = (HYB_ROWS + 1) as i32;
        assert!(refused(&bell).contains("buffers"));
        bell.rows = 1;
        bell.layer = 40;
        assert!(refused(&bell).contains("layer"));
        bell.layer = -1;
        assert!(refused(&bell).contains("layer"));
        bell.layer = 7;
        bell.row[2] = 4;
        assert!(refused(&bell).contains("pair 4 of 4"));
        bell.row[2] = 3;
        bell.e[2] = 256;
        assert!(refused(&bell).contains("expert 256"));
        bell.e[2] = 9;
        assert!(bell_jobs(&bell, 4, 40).is_ok());
        // eight rows of sixteen experts: 128 pairs, more than the mask has bits
        bell.rows = 8;
        bell.n = 1;
        assert!(bell_jobs(&bell, 16, 40).unwrap_err().contains("buffers"));
    }

    #[test]
    fn both_threads_build_the_same_job_from_a_pair() {
        // one job is (expert slices, the token's row of x, the pair's row of hout): the same on either thread gives
        // qwen4_cpu::moe the same list, so the same groups and the same results
        let bytes = vec![0u8; 3 * 98304]; // 256 experts: gate and up 3 rows of 64 bytes each, down 5 (81,920 bytes), one tensor per 96 KB
        let (ff, ne, k) = (3usize, 5usize, 4usize);
        let tensor = |off: usize, ty: GgmlType| Mat { dev: 0, dev_ty: ty, ty, data: &bytes[off * 98304..(off + 1) * 98304], n_in: 4, n_out: 256, rb: 64 };
        let (gate, up, down) = (tensor(0, GgmlType::Q4_K), tensor(1, GgmlType::Q4_K), tensor(2, GgmlType::Q6_K));
        let hout = 0x7f00_0000usize;
        for s in 0..8 * k {
            let e = (s * 37) % 256;
            let job = cpu_expert(&gate, &up, &down, e, s, k, ff, ne, hout);
            // the engine thread's own list, as r_moe_tab wrote it before the bell
            let (gm, um, dm) = (gate.expert(e, ff), up.expert(e, ff), down.expert(e, ne));
            assert_eq!(job.gate.as_ptr(), gm.data.as_ptr());
            assert_eq!(job.gate.len(), gm.data.len());
            assert_eq!(job.up.as_ptr(), um.data.as_ptr());
            assert_eq!(job.down.as_ptr(), dm.data.as_ptr());
            assert_eq!(job.down.len(), dm.data.len());
            assert_eq!((job.tg, job.tu, job.td), (gm.ty, um.ty, dm.ty));
            assert_eq!(job.x, s / k, "the token's row of x");
            assert_eq!(job.out, (hout + s * ne * 4) as *mut f32, "the pair's row of hout, unweighted");
        }
    }

    #[test]
    fn the_card_waits_until_the_ack_is_the_ring() {
        assert!(bell_wait_over(0, 0, false), "no ring: nothing to wait for");
        assert!(!bell_wait_over(0, 1, false) && !bell_wait_over(4, 5, false), "a ring not answered yet");
        assert!(bell_wait_over(5, 5, false), "answered");
        // a late ring: the card stopped waiting, so the wait of every later layer is over at once
        assert!(bell_wait_over(0, 7, true) && bell_wait_over(4, 5, true), "after a late ring no layer waits");
        // the counter never rings 0, which the combine would read as "no ring": after its largest ring comes 1 again
        let mut c = 0u32;
        assert_eq!((next_ring(&mut c), next_ring(&mut c), next_ring(&mut c)), (1, 2, 3));
        c = u32::MAX - 1;
        assert_eq!((next_ring(&mut c), next_ring(&mut c), next_ring(&mut c)), (u32::MAX, 1, 2));
        // across that wrap the card's compare (is the ack this ring?) holds, where "ack below the ring" would not
        assert!(!bell_wait_over(u32::MAX, 1, false) && bell_wait_over(1, 1, false));
    }

    #[test]
    fn a_step_is_refused_after_a_late_ring_and_passes_without_the_bell() {
        // the check at the end of a step: no failure (the bell is off, or every ring was answered) lets the step through
        assert_eq!(Model::bell_step_check(None), Ok(()));
        let err = Model::bell_step_check(Some("the card stopped waiting for ring 7".to_string())).unwrap_err();
        assert!(err.contains("ring 7"), "{err}");
    }
}

/// The commit of a verify window (`QWEN4_COMMIT`) without a GPU and without a model: which rows run again, what a
/// window keeps for it, the snapshot rows and the VRAM budget with the switch off and on, and the lines that say it.
/// The kernels themselves ran on this Mac as C++ (one OS thread a CUDA thread), not here: see the handoff.
#[cfg(test)]
mod commit_tests {
    use super::*;

    /// This model as the engine loads it: 40 trunk layers, 30 of them recurrent, 2048 wide; a recurrent layer projects
    /// [qkvz | beta alpha]: 8192 conv channels (128 x (2 x 16 key heads + 32 value heads)), 32 gates of 128, 32 betas,
    /// 32 alphas. Its PLE keeps 9 rows of history (the 0.295 MB the load line prints).
    const N_GDN: usize = 30;
    const NQ: usize = 8192 + 32 * 128 + 2 * 32;
    const NE: usize = 2048;
    fn snap_row() -> (usize, usize) {
        (N_GDN * (3 * 8192 * 4 + 32 * 128 * 128 * 4), 9 * HC * NE * 4)
    }

    #[test]
    fn a_window_is_as_long_as_the_hybrid_moe_path_takes_rows() {
        assert_eq!(WINDOW_ROWS_MAX, 8);
        assert_eq!(WINDOW_ROWS_MAX, HYB_ROWS, "every row of a window goes through the hybrid MoE paths");
        assert_eq!(WINDOW_ROWS_MAX, SNAP_ROWS_MAX + 1, "the certain token and the drafts");
    }

    #[test]
    fn every_row_kept_runs_nothing_again() {
        for rows in 2..=WINDOW_ROWS_MAX {
            assert_eq!(commit_replay(rows, rows), None, "{rows} rows, all kept: the live state is already theirs");
        }
        assert_eq!(commit_replay(2, 2), None, "the one-draft path with its draft accepted");
    }

    #[test]
    fn a_rejected_draft_runs_the_kept_rows_again_from_the_first() {
        assert_eq!(commit_replay(2, 1), Some((0, 1)), "the one-draft path: row 0, the certain token, again");
        for rows in 2..=WINDOW_ROWS_MAX {
            for keep in 1..rows {
                assert_eq!(commit_replay(rows, keep), Some((0, keep)), "{keep} of {rows} rows kept: rows 0..{keep}");
            }
        }
    }

    #[test]
    fn the_rollback_of_the_refused_drafts_keeps_the_certain_token_and_the_accepted_ones() {
        // mtp_step: a window of k + 1 rows, a drafts accepted, `rollback_rows(st, k - a)`: k + 1 - (k - a) = a + 1 rows
        // stay, which run again from row 0 unless every draft was accepted
        for k in 1..=SNAP_ROWS_MAX {
            for a in 0..=k {
                let (rows, r) = (k + 1, k - a);
                let keep = rows - r;
                assert_eq!(keep, a + 1);
                assert_eq!(commit_replay(rows, keep), (a < k).then_some((0, a + 1)), "k {k}, accepted {a}");
            }
        }
        assert_eq!(commit_replay(2, 2 - 1), Some((0, 1)), "rollback1: a window of 2 rows, 1 dropped");
    }

    #[test]
    fn a_window_keeps_the_projection_rows_of_its_recurrent_layers() {
        assert_eq!(NQ, 12352);
        let (per, ple_in) = commit_row_bytes(N_GDN, NQ, NE);
        assert_eq!(per, 1_482_240, "new VRAM a row: 30 layers of 49,408 bytes, against a snapshot row of 65.9 MB");
        assert_eq!(ple_in, 8_212, "the PLE's value, gate and mean of the row: the pass's own buffers, none new");
        assert_eq!(keep_bytes(N_GDN, NQ), 11_857_920, "every row a window can have: 8 x 1,482,240");
        assert_eq!(keep_bytes(N_GDN, NQ), per * WINDOW_ROWS_MAX);
        assert_eq!(keep_bytes(0, NQ), 0, "a model without recurrent layers keeps nothing");
    }

    #[test]
    fn a_snapshot_row_is_every_recurrent_layer_s_state_and_the_ple_history() {
        let (row, ple) = snap_row();
        assert_eq!(row, 65_863_680, "30 x (98,304 bytes of conv history + 2,097,152 of recurrent state)");
        assert_eq!(ple, 294_912, "9 x 4 x 2048 x 4");
        assert_eq!(row + ple, 66_158_592, "the 66 MB a row takes from the expert cache");
        assert_eq!((row + ple) / commit_row_bytes(N_GDN, NQ, NE).0, 44, "one snapshot row is 44.6 kept rows: 64.7 MB of its 66.2 are given back, a row");
    }

    #[test]
    fn one_snapshot_row_with_the_commit_however_many_drafts() {
        for d in 1..=SNAP_ROWS_MAX {
            assert_eq!(snap_rows_alloc(d, Roll::Snap), d, "{d} drafts: a row a draft (issue #120)");
            assert_eq!(snap_rows_alloc(d, Roll::Commit), 1, "{d} drafts: the state before the window only");
            assert_eq!(snap_rows_alloc(d, Roll::CommitChecked), d + 1, "{d} drafts with the check: that row and a row a draft");
        }
        assert_eq!(snap_rows_alloc(0, Roll::Snap), 1, "no drafts is the one-draft path");
        assert_eq!(snap_rows_alloc(99, Roll::Snap), SNAP_ROWS_MAX, "above the window is the window");
        assert_eq!(snap_rows_alloc(99, Roll::CommitChecked), WINDOW_ROWS_MAX, "the check's slots: a window of rows");
    }

    #[test]
    fn the_budget_gives_the_snapshot_rows_back_and_takes_the_kept_rows() {
        let row = snap_row();
        let keep = keep_bytes(N_GDN, NQ);
        assert_eq!(mtp_extra_bytes(1, Roll::Snap, row, keep), 0, "off, one draft: nothing beyond the one-draft path's 0.5 GB, as before");
        for d in 2..=SNAP_ROWS_MAX {
            assert_eq!(mtp_extra_bytes(d, Roll::Snap, row, keep), (d - 1) * (row.0 + row.1), "off, {d} drafts: as before");
            assert_eq!(mtp_extra_bytes(d, Roll::Commit, row, keep), keep, "on, {d} drafts: the replay's rows instead of the snapshots");
            assert_eq!(mtp_extra_bytes(d, Roll::CommitChecked, row, keep), d * (row.0 + row.1) + keep, "the check, {d} drafts: every snapshot row and the replay's rows");
        }
        assert_eq!(mtp_extra_bytes(1, Roll::Commit, row, keep), keep, "on, one draft: the replay's rows are new VRAM");
        // what the expert cache gains (positive) or gives (negative), in bytes, at 2, 4 and 8 rows of a window
        let gain = |d: usize| mtp_extra_bytes(d, Roll::Snap, row, keep) as i128 - mtp_extra_bytes(d, Roll::Commit, row, keep) as i128;
        assert_eq!(gain(1), -(keep as i128), "2 rows: 11.86 MB given");
        assert_eq!(gain(3), 120_459_264, "4 rows: two snapshot rows less the kept rows");
        assert_eq!(gain(7), 385_093_632, "8 rows: six snapshot rows less the kept rows");
        assert_eq!((gain(7) as f64 / 1e9 * 1000.0).round(), 385.0, "the GB of the budget line, in MB");
        assert_eq!(mtp_extra_bytes(7, Roll::Snap, row, keep) as f64 / 1e9, 0.396_951_552, "the 0.40 GB the budget took at 8 rows before");
        assert_eq!(mtp_extra_bytes(7, Roll::Commit, row, keep) as f64 / 1e9, 0.011_857_920, "and now");
        // the check is a test setting: it gives nothing back, it costs every snapshot row there was, one more for the
        // state before the window, and the replay's rows
        assert_eq!(mtp_extra_bytes(7, Roll::CommitChecked, row, keep), 7 * (row.0 + row.1) + keep);
        assert_eq!(mtp_extra_bytes(7, Roll::CommitChecked, row, keep) as f64 / 1e9, 0.474_968_064);
    }

    #[test]
    fn the_kernels_hear_minus_one_for_a_verify_window_only_with_the_switch_on() {
        assert_eq!(SNAP_PRE_PASS, -1);
        assert_eq!(snap_mode(false, Roll::Commit, 7), 0, "no verify window: nothing is kept, switch or not");
        assert_eq!(snap_mode(false, Roll::Snap, 7), 0);
        assert_eq!(snap_mode(false, Roll::CommitChecked, 7), 0);
        for rows in 1..=SNAP_ROWS_MAX {
            assert_eq!(snap_mode(true, Roll::Commit, rows), SNAP_PRE_PASS, "{rows} drafts: the state before the window, in slot 0");
            assert_eq!(snap_mode(true, Roll::Snap, rows), rows as i32, "{rows} drafts, switch off: a snapshot a row, as before");
            assert_eq!(snap_mode(true, Roll::CommitChecked, rows), rows as i32, "the check: the kernels write a snapshot a row again, one slot up");
        }
        assert_eq!(snap_mode(true, Roll::Snap, 0), 1, "no setting is the one-draft path");
        assert_eq!(snap_mode(true, Roll::Snap, 99), SNAP_ROWS_MAX as i32, "above the window is the window");
    }

    #[test]
    fn the_switches_are_one_and_nothing_else() {
        assert_eq!(roll_of(Some("1"), None), Roll::Commit);
        assert_eq!(roll_of(None, Some("1")), Roll::CommitChecked, "the check turns the commit on");
        assert_eq!(roll_of(Some("1"), Some("1")), Roll::CommitChecked, "and wins when both are set");
        assert_eq!(roll_of(None, None), Roll::Snap, "the default");
        for (c, k) in [(Some("0"), None), (Some(""), None), (Some("true"), None), (Some(" 1"), None), (None, Some("0")), (None, Some("yes")), (Some("1"), Some(""))] {
            assert_eq!(roll_of(c, k), if c == Some("1") { Roll::Commit } else { Roll::Snap }, "{c:?} and {k:?}");
        }
        assert!(Roll::Commit.commit() && Roll::CommitChecked.commit() && !Roll::Snap.commit());
    }

    #[test]
    fn the_check_reads_the_snapshot_of_the_last_kept_row() {
        // the pass writes slot c + 1 after row c (one slot above the state before the window): keep rows stay, so the
        // commit's result is the state after row keep - 1, which is slot keep
        for keep in 1..WINDOW_ROWS_MAX {
            assert_eq!(check_slot(Roll::CommitChecked, keep), Some(keep), "{keep} rows kept");
            assert_eq!(check_slot(Roll::Commit, keep), None, "no snapshots a row without the check");
            assert_eq!(check_slot(Roll::Snap, keep), None);
        }
        assert_eq!(snap_rows_alloc(SNAP_ROWS_MAX, Roll::CommitChecked), WINDOW_ROWS_MAX, "the last slot, keep = 7, exists: 1 + 7 rows");
    }

    /// A table of switch names and values, as `envv` answers from the environment.
    fn env_of(table: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<&'static str> {
        move |name| table.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
    }

    #[test]
    fn the_setting_is_read_from_its_two_switches_by_name() {
        const BOTH: &[(&str, &str)] = &[("QWEN4_MTP_DRAFTS", "7"), ("QWEN4_COMMIT_CHECK", "1"), ("QWEN4_COMMIT", "0")];
        const COMMIT: &[(&str, &str)] = &[("QWEN4_COMMIT", "1"), ("QWEN4_COMMIT_CHECK", "0")];
        const NONE: &[(&str, &str)] = &[("QWEN4_MTP_DRAFTS", "1")];
        assert_eq!(roll_env(&env_of(BOTH)), Roll::CommitChecked, "the check's switch, wherever it sits in the environment");
        assert_eq!(roll_env(&env_of(COMMIT)), Roll::Commit, "the commit's switch");
        assert_eq!(roll_env(&env_of(NONE)), Roll::Snap, "neither switch set: as before");
        assert_eq!(roll_env(&env_of(&[])), Roll::Snap);
        assert_eq!((ENV_COMMIT, ENV_CHECK), ("QWEN4_COMMIT", "QWEN4_COMMIT_CHECK"));
    }

    #[test]
    fn the_check_line_counts_the_commits_that_differ() {
        assert_eq!(commit_check_line_of(0, 0), "[qwen4] QWEN4_COMMIT_CHECK: 0 commits compared with the snapshot of the row each kept, 0 of them differ", "nothing compared: no verdict");
        assert_eq!(commit_check_line_of(37, 0), "[qwen4] QWEN4_COMMIT_CHECK: 37 commits compared with the snapshot of the row each kept, 0 of them differ (bit for bit the same)");
        assert_eq!(commit_check_line_of(37, 2), "[qwen4] QWEN4_COMMIT_CHECK: 37 commits compared with the snapshot of the row each kept, 2 of them differ", "a commit that differs leaves no verdict");
        // the run's line is made of the process's counters (which no test sets)
        let (n, d) = (CHECK_N.load(std::sync::atomic::Ordering::Relaxed), CHECK_DIFF.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(commit_check_line(), commit_check_line_of(n, d));
    }

    #[test]
    fn the_commit_line_counts_the_steps_that_ran_rows_again() {
        let mut s = MtpStats::new(7);
        assert_eq!(mtp_commit_line(false, &s), "", "switch off: the MTP: line is the one of issue #120");
        assert_eq!(mtp_commit_line(true, &s), "; commit replayed 0 steps (0 rows)", "switch on, every draft accepted");
        s.commits = 12;
        s.commit_rows = 25;
        assert_eq!(mtp_commit_line(true, &s), "; commit replayed 12 steps (25 rows)");
        assert_eq!((s.commits, s.commit_rows), (12, 25), "a step that replays a + 1 rows counts once and its rows");
    }

    #[test]
    fn the_ids_line_names_the_tokens_and_a_hash_of_their_bytes() {
        assert_eq!(ids_hash(&[]), 0xcbf29ce484222325, "FNV-1a's offset basis");
        let mut h = 0xcbf29ce484222325u64;
        for b in [1u32.to_le_bytes(), 2_147_483_648u32.to_le_bytes()].concat() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        assert_eq!(ids_hash(&[1, i32::MIN]), h, "the ids' little-endian bytes, in order");
        assert_ne!(ids_hash(&[1, 2]), ids_hash(&[2, 1]), "another order is another run");
        assert_eq!(gen_ids_line(&[151944, 198, 9707]), format!("[qwen4] generated 3 ids, hash {:016x}: 151944 198 9707", ids_hash(&[151944, 198, 9707])));
        assert_eq!(gen_ids_line(&[]), "[qwen4] generated 0 ids, hash cbf29ce484222325: ");
    }
}

/// Pure cache-size gate for `prefill_lm2` fallback (issue #135).
#[cfg(test)]
mod lm_cache_tests {
    use super::*;

    #[test]
    fn small_expert_cache_triggers_chunked_fallback_and_large_allows_lm() {
        // Qwen4-35B-A3B geometry
        let (n_layer, n_expert, slot, ne, ff, k) = (40, 256, 1_900_000, 2048, 512, 8);
        let need_2buf = Model::lm_required_cache_bytes(n_layer, n_expert, slot, ne, ff, k, 256, q8b(ne), 2 * ff * 4);
        let need_1buf = Model::lm_required_cache_bytes_nbufs(n_layer, n_expert, slot, ne, ff, k, 256, q8b(ne), 2 * ff * 4, 1);
        // 250 slots (0.475 GB) is below 1-buffer minimum and falls back to chunked
        assert!(250 * slot < need_1buf, "250 slots ({}) must be below 1-buf need ({})", 250 * slot, need_1buf);
        // 360 slots (0.684 GB, 4.0 GB VRAM budget!) fits 1-buffer layer-major prefill
        assert!(360 * slot >= need_1buf, "360 slots ({}) must satisfy 1-buf need ({})", 360 * slot, need_1buf);
        // 315 slots (0.60 GB) is still below 2-buffer need
        assert!(315 * slot < need_2buf, "315 slots ({}) must be below 2-buf need ({})", 315 * slot, need_2buf);
        // 1761 slots (3.35 GB) fits 2-buffer layer-major prefill
        assert!(1761 * slot >= need_2buf, "1761 slots ({}) must satisfy 2-buf need ({})", 1761 * slot, need_2buf);
        // Fixed tables (hot_d + dslots2 + shp) are included beyond the two layer buffers
        assert!(need_2buf > 2 * 256 * slot + 280_000, "fixed tables must be accounted for in need ({})", need_2buf);
    }
}

/// Hard VRAM/RAM budget planning and dynamic KV growth ladder tests (issue #134).
#[cfg(test)]
mod budget_tests {
    use super::*;

    fn qwen4_hp() -> Hp {
        Hp {
            n_layer: 40, n_embd: 2048, n_ff_exp: 512,
            n_head: 16, n_head_kv: 2, head_dim: 256, n_rot: 64,
            n_expert: 256, n_used: 8, rope_base: 1e6, eps: 1e-6,
            ssm_conv: 4, ssm_state: 128, ssm_groups: 16, ssm_vheads: 32,
            recr: vec![true; 40], ple_layer: Some(1),
            ple_ngram: 2, ple_conv: 4, ple_dim: 256,
            idx_heads: 4, idx_dim: 128, idx_topk: 2048, kpool: 4,
        }
    }

    #[test]
    fn vram_budget_4gb_1m_fits_with_host_pk() {
        let hp = qwen4_hp();
        let p = plan_vram_budget(
            4_000_000_000, 2_950_000_000, &hp, 10, 31, (4, 4), 1_048_576,
            true, true, 1, 1_900_000, 2_300_000, 16, 248_320, 0,
            0.0, None, None, None, false,
        ).expect("4.0 GB budget at 1M nvfp4c must fit");
        assert!(p.pk_in_host, "4.0 GB budget must move pk to host");
        assert!(p.est_total_vram <= 4_000_000_000, "est_total_vram {} > 4GB", p.est_total_vram);
        assert!(p.trunk_slots >= 200, "expected >= 200 expert slots, got {}", p.trunk_slots);
    }

    #[test]
    fn vram_budget_3_5gb_1m_uses_tight_tier() {
        let hp = qwen4_hp();
        let p = plan_vram_budget(
            3_500_000_000, 2_950_000_000, &hp, 10, 31, (4, 4), 1_048_576,
            true, true, 1, 1_900_000, 2_300_000, 16, 248_320, 0,
            0.0, None, None, None, false,
        ).expect("3.5 GB budget at 1M nvfp4c must fit");
        assert!(p.pk_in_host);
        assert_eq!(p.tb, 64);
        assert_eq!(p.kvc_blocks, 512);
        assert!(p.est_total_vram <= 3_500_000_000);
    }

    #[test]
    fn vram_budget_6gb_1m_keeps_pk_in_vram() {
        let hp = qwen4_hp();
        let p = plan_vram_budget(
            6_000_000_000, 2_950_000_000, &hp, 10, 31, (4, 4), 1_048_576,
            true, true, 1, 1_900_000, 2_300_000, 16, 248_320, 0,
            0.0, None, None, None, false,
        ).expect("6.0 GB budget must fit");
        assert!(!p.pk_in_host);
        assert_eq!(p.tb, 512);
        assert_eq!(p.kvc_blocks, 4096);
    }

    #[test]
    fn vram_budget_2gb_errors_clearly() {
        let hp = qwen4_hp();
        let err = plan_vram_budget(
            2_000_000_000, 2_950_000_000, &hp, 10, 31, (4, 4), 1_048_576,
            true, true, 1, 1_900_000, 2_300_000, 16, 248_320, 0,
            0.0, None, None, None, false,
        ).unwrap_err();
        assert!(err.contains("minimum"), "{err}");
    }

    #[test]
    fn kv_next_cells_step_ladder() {
        let m = 1_048_576;
        assert_eq!(kv_next_cells(65_536, 70_000, m), 131_072);
        assert_eq!(kv_next_cells(131_072, 200_000, m), 262_144);
        assert_eq!(kv_next_cells(262_144, 300_000, m), 393_216);
        assert_eq!(kv_next_cells(393_216, 500_000, m), 524_288);
        assert_eq!(kv_next_cells(524_288, 600_000, m), 786_432);
        assert_eq!(kv_next_cells(786_432, 900_000, m), 1_048_576);
    }

    #[test]
    fn ram_expert_lock_budget_scales_with_context() {
        let fixed = 320_000_000;
        let ple = 168_000_000;
        // 64K nvfp4c (~507 MB KV+pk) under 12 GB limit -> ~11.0 GB experts
        let b64 = ram_expert_lock_budget(12_000_000_000, fixed, 0, ple, 461_000_000, 46_000_000);
        assert!(b64 > 10_900_000_000 && b64 < 11_100_000_000, "b64={b64}");
        // 1M nvfp4c (~8.12 GB KV+pk) under 14 GB limit -> ~5.39 GB experts
        let b1m = ram_expert_lock_budget(14_000_000_000, fixed, 0, ple, 7_380_000_000, 740_000_000);
        assert!(b1m > 5_300_000_000 && b1m < 5_500_000_000, "b1m={b1m}");
        // Oversubscribed 6 GB limit at 1M saturates cleanly to 0
        assert_eq!(ram_expert_lock_budget(6_000_000_000, fixed, 0, ple, 7_380_000_000, 740_000_000), 0);
    }

    #[test]
    fn rank_experts_prioritizes_mtp_and_global_hot_counts() {
        let mut spans = Vec::new();
        for il in 0..4usize {
            for e in 0..4usize {
                spans.push(ExpertMemSpan { layer: il, expert: e, is_mtp: false, spans: [(0, 100); 3], bytes: 100 });
            }
        }
        spans.push(ExpertMemSpan { layer: 4, expert: 0, is_mtp: true, spans: [(0, 100); 3], bytes: 100 });

        // With empty hot counts: MTP first, then round-robin expert 0 across all 4 layers
        let boot = rank_experts_for_budget(&spans, &[], 4, 500);
        assert_eq!(boot.len(), 5);
        assert!(spans[boot[0]].is_mtp);
        let boot_layers: Vec<usize> = boot[1..].iter().map(|&i| spans[i].layer).collect();
        assert_eq!(boot_layers, vec![0, 1, 2, 3]);

        // With hot counts: MTP first, then globally hottest (layer 2 expert 3, layer 0 expert 2)
        let mut hot = vec![0u32; 4 * 4];
        hot[2 * 4 + 3] = 900;
        hot[0 * 4 + 2] = 500;
        let ranked = rank_experts_for_budget(&spans, &hot, 4, 300);
        assert_eq!(ranked.len(), 3);
        assert!(spans[ranked[0]].is_mtp);
        assert_eq!((spans[ranked[1]].layer, spans[ranked[1]].expert), (2, 3));
        assert_eq!((spans[ranked[2]].layer, spans[ranked[2]].expert), (0, 2));
    }
}
