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
        Ok(Self { dev: 0, ty: t.ty, data: b, n_in, n_out: nel / n_in, rb: t.ty.row_bytes(n_in) })
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        quant::dequant_row(self.ty, &self.data[r * self.rb..(r + 1) * self.rb], out)
    }
    /// One expert of a [n_in, rows, n_expert] tensor.
    fn expert(&self, e: usize, rows: usize) -> Mat<'a> {
        let sz = rows * self.rb;
        Mat { dev: if self.dev != 0 { self.dev + (e * sz) as u64 } else { 0 }, ty: self.ty, data: &self.data[e * sz..(e + 1) * sz], n_in: self.n_in, n_out: rows, rb: self.rb }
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
    x: &'b [f32],
    y: SPtr,
}

/// y_j = W_j x_j for several matrices at once, rows spread over all threads.
fn cpu_matvec_multi(jobs: &[Job]) {
    let mut starts = Vec::with_capacity(jobs.len() + 1);
    let mut total = 0usize;
    for j in jobs {
        assert_eq!(j.x.len(), j.w.n_in);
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
                unsafe { *j.y.0.add(lr) = dot(&buf, j.x) };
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

pub struct Gpu {
    cu: CuContextState,
    k: CudaKernels,
    xf: GpuAlloc,
    xq: GpuAlloc,
    y: GpuAlloc,
    keep: Vec<GpuAlloc>,
    pub bytes: usize,
    experts: Option<Mutex<ExpertCache>>,
}

/// LRU cache of routed experts in VRAM. One slot holds one expert's gate, up and down rows.
pub struct ExpertCache {
    base: u64,
    slot_bytes: usize,
    n_slots: usize,
    map: std::collections::HashMap<(u16, u16), usize>,
    owner: Vec<Option<(u16, u16)>>,
    stamp: Vec<u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    _mem: GpuAlloc,
}

impl ExpertCache {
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

const GPU_X_FLOATS: usize = 1 << 16;
const GPU_Y_FLOATS: usize = 1 << 19;

impl Gpu {
    pub fn new() -> Result<Self, String> {
        let cu = CuContextState::new(0)?;
        let k = CudaKernels::compile(&cu)?;
        let xf = GpuAlloc::new(&cu, GPU_X_FLOATS * 4)?;
        let xq = GpuAlloc::new(&cu, GPU_X_FLOATS / 32 * 36)?;
        let y = GpuAlloc::new(&cu, GPU_Y_FLOATS * 4)?;
        Ok(Self { cu, k, xf, xq, y, keep: Vec::new(), bytes: 0, experts: None })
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
    let mut stage: Vec<f32> = Vec::new();
    let mut x_off: Vec<usize> = Vec::with_capacity(gj.len());
    let mut seen: Vec<(*const f32, usize, usize)> = Vec::new();
    for j in &gj {
        let key = (j.x.as_ptr(), j.x.len());
        let off = match seen.iter().find(|s| s.0 == key.0 && s.1 == key.1) {
            Some(s) => s.2,
            None => {
                let off = stage.len();
                stage.extend_from_slice(j.x);
                stage.resize((stage.len() + 31) / 32 * 32, 0.0);
                seen.push((key.0, key.1, off));
                off
            }
        };
        x_off.push(off);
    }
    assert!(stage.len() <= GPU_X_FLOATS, "gpu x staging overflow");
    let sb = unsafe { std::slice::from_raw_parts(stage.as_ptr() as *const u8, stage.len() * 4) };
    g.cu.htod_async(g.xf.ptr, sb, g.cu.st_main).unwrap();
    let st = g.cu.st_main;
    for s in &seen {
        let (mut px, mut pq) = (g.xf.ptr + (s.2 * 4) as u64, g.xq.ptr + (s.2 / 32 * 36) as u64);
        let (mut ni, mut nr) = (((s.1 + 31) / 32 * 32) as i32, 1i32);
        g.k.launch(&g.cu, g.k.quantize_q8_1, (1, 1, 1), (256, 1, 1), 0, st, &mut [cp(&mut px), cp(&mut pq), cp(&mut ni), cp(&mut nr)]).unwrap();
    }
    let mut y_off = Vec::with_capacity(gj.len());
    let mut yo = 0usize;
    for (j, &xo) in gj.iter().zip(&x_off) {
        let float_in = matches!(j.w.ty, GgmlType::F32 | GgmlType::BF16);
        let mut xp = if float_in { g.xf.ptr + (xo * 4) as u64 } else { g.xq.ptr + (xo / 32 * 36) as u64 };
        let (mut ty, mut wp, mut yp) = (j.w.ty as i32, j.w.dev, g.y.ptr + (yo * 4) as u64);
        let (mut ni, mut no, mut nc) = (j.w.n_in as i32, j.w.n_out as i32, 1i32);
        g.k.launch(&g.cu, g.k.mmvq, (((j.w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, st,
            &mut [cp(&mut ty), cp(&mut wp), cp(&mut xp), cp(&mut yp), cp(&mut ni), cp(&mut no), cp(&mut nc)]).unwrap();
        y_off.push(yo);
        yo += j.w.n_out;
    }
    assert!(yo <= GPU_Y_FLOATS, "gpu y overflow");
    // CPU share runs while the GPU works
    if !cj.is_empty() {
        let owned: Vec<Job> = cj.iter().map(|j| Job { w: j.w, x: j.x, y: j.y }).collect();
        cpu_matvec_multi(&owned);
    }
    for (j, &o) in gj.iter().zip(&y_off) {
        let dst = unsafe { std::slice::from_raw_parts_mut(j.y.get() as *mut u8, j.w.n_out * 4) };
        g.cu.dtoh_async(dst, g.y.ptr + (o * 4) as u64, st).unwrap();
    }
    g.cu.sync().unwrap();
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
}

struct HcW<'a> {
    norm: Vec<f32>,
    down: Mat<'a>, // [hc*n_embd -> low_rank (+hc inject rows when merged)]
    up: Mat<'a>,   // [low_rank -> hc*n_embd]
}

enum Mixer<'a> {
    Gdn { qkvz: Mat<'a>, ba: Mat<'a>, conv: Vec<f32>, dt: Vec<f32>, a: Vec<f32>, norm: Vec<f32>, out: Mat<'a> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, qn: Vec<f32>, kn: Vec<f32> },
}

struct Layer<'a> {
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

struct PleW<'a> {
    hash: crate::qwen4_ple::PleHash,
    reader: Mutex<crate::qwen4_ple::PleReader>,
    key: Mat<'a>,
    value: Mat<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [hc_dim][kernel]
}

pub struct Model<'a> {
    hp: Hp,
    layers: Vec<Layer<'a>>,
    tok_embd: Mat<'a>,
    output: Mat<'a>,
    head: HcW<'a>,
    ple: Option<PleW<'a>>,
    gpu: Option<Gpu>,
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
        };
        if meta_i(g, "hyper_connection.count")? != HC {
            return Err("expected 4 hyper-connection streams".into());
        }
        let f = |n: &str| g.tensor_f32(n);
        let m = |n: &str| Mat::get(g, n);
        let hcw = |pfx: &str, down: &str| -> Result<HcW<'a>, String> {
            Ok(HcW { norm: f(&format!("{}_norm.weight", pfx))?, down: m(&format!("{}_{}.weight", pfx, down))?, up: m(&format!("{}_up.weight", pfx))? })
        };
        let mut layers = Vec::new();
        for il in 0..hp.n_layer {
            let p = |s: &str| format!("blk.{}.{}", il, s);
            let mixer = if hp.recr[il] {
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
                }
            };
            layers.push(Layer {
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
            });
        }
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
                let reader = crate::qwen4_ple::PleReader::open(path, (g.data_start + ti.offset) as u64, rows, ti.dims[0], fmt)
                    .map_err(|e| format!("PLE reader: {}", e))?;
                let p = |s: &str| format!("blk.{}.{}", il, s);
                Some(PleW {
                    hash,
                    reader: Mutex::new(reader),
                    key: m(&p("ple_key.weight"))?,
                    value: m(&p("ple_value.weight"))?,
                    norm_key: f(&p("ple_norm_key.weight"))?,
                    norm_query: f(&p("ple_norm_query.weight"))?,
                    norm_conv: f(&p("ple_norm_conv.weight"))?,
                    conv: f(&p("ple_conv1d.weight"))?,
                })
            }
        };
        Ok(Self { hp, layers, tok_embd: m("token_embd.weight")?, output: m("output.weight")?, head, ple, gpu: None })
    }
}

// ---------------------------------------------------------------- state

struct GdnState {
    conv: Vec<f32>, // (kernel-1) past inputs, oldest first, each [channels]
    s: Vec<f32>,    // [v_heads][v_lane][k] = S[k][v_lane]
}

pub struct State {
    res: Vec<f32>, // [HC][n_embd]
    gdn: Vec<Option<GdnState>>,
    kv: Vec<(Vec<f32>, Vec<f32>)>, // per layer: K, V as [pos][kv_head][head_dim]
    ple_hist: Vec<f32>,            // (kernel-1)*ngram past normalized PLE inputs, oldest first
    pub tokens: Vec<i32>,
    pub pos: usize,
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
        }
    }
}

// ---------------------------------------------------------------- forward

impl<'a> Model<'a> {
    /// Upload every dense (non-expert) matrix to VRAM.
    pub fn enable_gpu(&mut self, expert_cache_gb: f64) -> Result<(), String> {
        let mut g = Gpu::new()?;
        for l in self.layers.iter_mut() {
            for m in [&mut l.hc_attn.down, &mut l.hc_attn.up, &mut l.hc_ffn.down, &mut l.hc_ffn.up, &mut l.gate_inp, &mut l.gate_sh, &mut l.up_sh, &mut l.down_sh] {
                g.upload(m)?;
            }
            match &mut l.mixer {
                Mixer::Gdn { qkvz, ba, out, .. } => { g.upload(qkvz)?; g.upload(ba)?; g.upload(out)?; }
                Mixer::Attn { q, k, v, o, .. } => { g.upload(q)?; g.upload(k)?; g.upload(v)?; g.upload(o)?; }
            }
        }
        g.upload(&mut self.head.down)?;
        g.upload(&mut self.head.up)?;
        g.upload(&mut self.output)?;
        if let Some(p) = self.ple.as_mut() {
            g.upload(&mut p.key)?;
            g.upload(&mut p.value)?;
        }
        eprintln!("[qwen4] GPU: {:.2} GB of dense weights in VRAM", g.bytes as f64 / 1e9);
        if expert_cache_gb > 0.0 {
            let ff = self.hp.n_ff_exp;
            let ne = self.hp.n_embd;
            let slot = self.layers.iter().map(|l| (l.gate_exps.rb + l.up_exps.rb) * ff + l.down_exps.rb * ne).max().unwrap();
            let n_slots = ((expert_cache_gb * 1e9) as usize / slot).max(self.hp.n_used * 2);
            let mem = GpuAlloc::new(&g.cu, n_slots * slot)?;
            eprintln!("[qwen4] GPU expert cache: {} slots of {:.2} MB ({:.2} GB)", n_slots, slot as f64 / 1e6, (n_slots * slot) as f64 / 1e9);
            g.experts = Some(Mutex::new(ExpertCache {
                base: mem.ptr, slot_bytes: slot, n_slots,
                map: std::collections::HashMap::new(), owner: vec![None; n_slots], stamp: vec![0; n_slots], clock: 0,
                hits: 0, misses: 0, _mem: mem,
            }));
        }
        self.gpu = Some(g);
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
                cpu_matvec_multi(&[Job { w: e, x: &x, y: SPtr(yc.as_mut_ptr()) }]);
                e.dev = a.ptr;
                let mut yg = vec![0.0; rows];
                mv(Some(g), &[Job { w: e, x: &x, y: SPtr(yg.as_mut_ptr()) }]);
                let num: f64 = yc.iter().zip(&yg).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                let den: f64 = yc.iter().map(|a| (*a as f64).powi(2)).sum();
                eprintln!("[check] layer {:2} {} {:?}: rel err {:.4}  cpu[0..3] {:?} gpu[0..3] {:?}", il, name, m.ty, (num / den.max(1e-30)).sqrt(), &yc[..3], &yg[..3]);
            }
        }
        Ok(())
    }
    fn mvj(&self, jobs: &[Job]) {
        mv(self.gpu.as_ref(), jobs)
    }
    fn mv1(&self, w: &Mat, x: &[f32], y: &mut [f32]) {
        assert_eq!(y.len(), w.n_out);
        mv(self.gpu.as_ref(), &[Job { w: *w, x, y: SPtr(y.as_mut_ptr()) }]);
    }

    /// Hyper-connection mixer: returns the mixed stream and (for merged down|inject weights) the 4 inject logits.
    fn hc_mix(&self, res: &[f32], w: &HcW, xn_out: &mut Vec<f32>) -> (Vec<f32>, [f32; HC]) {
        let ne = self.hp.n_embd;
        xn_out.clear();
        xn_out.extend_from_slice(res);
        for h in 0..HC {
            let s = &mut xn_out[h * ne..(h + 1) * ne];
            let inv = rms_inv(s, self.hp.eps);
            for (i, v) in s.iter_mut().enumerate() {
                *v *= inv * w.norm[h * ne + i];
            }
        }
        let mut lo = vec![0.0; w.down.n_out];
        self.mv1(&w.down, xn_out, &mut lo);
        for v in lo.iter_mut() {
            *v /= HC as f32;
        }
        let n_lo = w.up.n_in;
        let mut inject = [0.0; HC];
        if lo.len() == n_lo + HC {
            inject.copy_from_slice(&lo[n_lo..]);
        }
        let lo: Vec<f32> = lo[..n_lo].iter().map(|&v| silu(v)).collect();
        let mut gate = vec![0.0; w.up.n_out];
        self.mv1(&w.up, &lo, &mut gate);
        let mut mixed = vec![0.0; ne];
        for h in 0..HC {
            for i in 0..ne {
                mixed[i] += xn_out[h * ne + i] * sigmoid(gate[h * ne + i]);
            }
        }
        for v in mixed.iter_mut() {
            *v /= HC as f32;
        }
        (mixed, inject)
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32; HC]) {
        let ne = self.hp.n_embd;
        for h in 0..HC {
            let w = 2.0 * sigmoid(inject[h]);
            for i in 0..ne {
                res[h * ne + i] += out[i] * w;
            }
        }
    }

    fn ple_step(&self, st: &mut State, token: i32) -> Result<(), String> {
        let p = self.ple.as_ref().unwrap();
        let hp = &self.hp;
        let ne = hp.n_embd;
        let hcd = HC * ne;
        let n_heads = p.hash.head_count();
        let mut rows = vec![0u32; n_heads];
        let hist_start = st.tokens.len().saturating_sub(p.hash.history_len() + 1);
        let prev = &st.tokens[hist_start..st.tokens.len() - 1]; // tokens already includes `token`
        p.hash.rows(token, prev, &mut rows).map_err(|e| e.to_string())?;
        let mut emb = vec![0.0; n_heads * hp.ple_dim];
        p.reader.lock().unwrap().gather(&rows, &mut emb).map_err(|e| format!("PLE gather: {}", e))?;
        let mut key = vec![0.0; hcd];
        let mut value = vec![0.0; ne];
        self.mvj(&[
            Job { w: p.key, x: &emb, y: SPtr(key.as_mut_ptr()) },
            Job { w: p.value, x: &emb, y: SPtr(value.as_mut_ptr()) },
        ]);
        let grouped = |x: &mut [f32], w: &[f32]| {
            for h in 0..HC {
                rms_norm(&mut x[h * ne..(h + 1) * ne], &w[h * ne..(h + 1) * ne], hp.eps);
            }
        };
        grouped(&mut key, &p.norm_key);
        let mut query = st.res.clone();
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
        let kern = hp.ple_conv;
        let dil = hp.ple_ngram;
        let hist = (kern - 1) * dil; // past frames kept, oldest first
        for c in 0..hcd {
            let mut acc = 0.0;
            for k in 0..kern {
                let back = (kern - 1 - k) * dil; // frames back from now
                let x = if back == 0 { normalized[c] } else { st.ple_hist[(hist - back) * hcd + c] };
                acc += p.conv[c * kern + k] * x;
            }
            st.res[c] += gated[c] + silu(acc);
        }
        st.ple_hist.copy_within(hcd.., 0);
        let last = (hist - 1) * hcd;
        st.ple_hist[last..last + hcd].copy_from_slice(&normalized);
        Ok(())
    }

    fn gdn_step(&self, l: &Layer, gs: &mut GdnState, cur: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let (qkvz_w, ba_w, convw, dt, a, norm, outw) = match &l.mixer {
            Mixer::Gdn { qkvz, ba, conv, dt, a, norm, out } => (qkvz, ba, conv, dt, a, norm, out),
            _ => unreachable!(),
        };
        let d = hp.ssm_state;
        let nk = hp.ssm_groups;
        let nv = hp.ssm_vheads;
        let ch = d * (2 * nk + nv);
        let mut qkvz = vec![0.0; qkvz_w.n_out];
        let mut ba = vec![0.0; ba_w.n_out];
        self.mvj(&[
            Job { w: *qkvz_w, x: cur, y: SPtr(qkvz.as_mut_ptr()) },
            Job { w: *ba_w, x: cur, y: SPtr(ba.as_mut_ptr()) },
        ]);
        let kc = hp.ssm_conv;
        let mut co = vec![0.0; ch];
        for c in 0..ch {
            let mut acc = convw[c * kc + kc - 1] * qkvz[c];
            for k in 0..kc - 1 {
                acc += convw[c * kc + k] * gs.conv[k * ch + c];
            }
            co[c] = silu(acc);
        }
        gs.conv.copy_within(ch.., 0);
        let last = (kc - 2) * ch;
        gs.conv[last..last + ch].copy_from_slice(&qkvz[..ch]);
        for row in co[..2 * nk * d].chunks_exact_mut(d) {
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss + hp.eps).sqrt();
            row.iter_mut().for_each(|v| *v *= inv);
        }
        let (q, rest) = co.split_at(nk * d);
        let (k, v) = rest.split_at(nk * d);
        let z = &qkvz[ch..];
        let scale = 1.0 / (d as f32).sqrt();
        let mut o = vec![0.0; nv * d];
        let sp = SPtr(gs.s.as_mut_ptr());
        let op = SPtr(o.as_mut_ptr());
        let body = |h: usize| {
            let hk = h % nk; // ggml repeats q/k heads: iq1 = iv1 % neq1
            let qh = &q[hk * d..(hk + 1) * d];
            let kh = &k[hk * d..(hk + 1) * d];
            let vh = &v[h * d..(h + 1) * d];
            let decay = (softplus(ba[nv + h] + dt[h]) * a[h]).exp();
            let beta = sigmoid(ba[h]);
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
        let mut y = vec![0.0; outw.n_out];
        self.mv1(outw, &o, &mut y);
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

    fn attn_step(&self, l: &Layer, kv: &mut (Vec<f32>, Vec<f32>), cur: &[f32], pos: usize) -> Vec<f32> {
        let hp = &self.hp;
        let (qw, kw, vw, ow, qn, kn) = match &l.mixer {
            Mixer::Attn { q, k, v, o, qn, kn } => (q, k, v, o, qn, kn),
            _ => unreachable!(),
        };
        let hd = hp.head_dim;
        let (nh, nkv) = (hp.n_head, hp.n_head_kv);
        let mut qf = vec![0.0; qw.n_out];
        let mut k = vec![0.0; kw.n_out];
        let mut v = vec![0.0; vw.n_out];
        self.mvj(&[
            Job { w: *qw, x: cur, y: SPtr(qf.as_mut_ptr()) },
            Job { w: *kw, x: cur, y: SPtr(k.as_mut_ptr()) },
            Job { w: *vw, x: cur, y: SPtr(v.as_mut_ptr()) },
        ]);
        for h in 0..nkv {
            let kh = &mut k[h * hd..(h + 1) * hd];
            rms_norm(kh, kn, hp.eps);
            self.rope(kh, pos);
        }
        kv.0.extend_from_slice(&k);
        kv.1.extend_from_slice(&v);
        let n_ctx = pos + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; nh * hd];
        let op = SPtr(out.as_mut_ptr());
        let (kc, vc) = (&kv.0, &kv.1);
        let body = |h: usize| {
            let mut qh = qf[h * 2 * hd..h * 2 * hd + hd].to_vec();
            let gate = &qf[h * 2 * hd + hd..(h + 1) * 2 * hd];
            rms_norm(&mut qh, qn, hp.eps);
            self.rope(&mut qh, pos);
            let g = h / (nh / nkv);
            let mut sc: Vec<f32> = (0..n_ctx).map(|t| dot(&qh, &kc[(t * nkv + g) * hd..(t * nkv + g + 1) * hd]) * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(h * hd), hd) };
            for t in 0..n_ctx {
                let p = sc[t] / sum;
                let vr = &vc[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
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
        let mut y = vec![0.0; ow.n_out];
        self.mv1(ow, &out, &mut y);
        y
    }

    fn moe_step(&self, il: usize, l: &Layer, cur: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let ne = hp.n_embd;
        let ff = hp.n_ff_exp;
        let mut logits = vec![0.0; hp.n_expert];
        self.mv1(&l.gate_inp, cur, &mut logits);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
        let s: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= s);
        let mut idx: Vec<usize> = (0..hp.n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        idx.truncate(hp.n_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum();
        let n = hp.n_used + 1; // + shared expert
        // routed experts: device copies from the VRAM cache when the GPU is on
        let mut ex: Vec<(Mat, Mat, Mat)> = idx.iter().map(|&e| (l.gate_exps.expert(e, ff), l.up_exps.expert(e, ff), l.down_exps.expert(e, ne))).collect();
        if let Some(cache) = self.gpu.as_ref().and_then(|g| g.experts.as_ref().map(|c| (g, c))) {
            let (g, c) = cache;
            let mut c = c.lock().unwrap();
            for (s, &e) in idx.iter().enumerate() {
                let (gm, um, dm) = &mut ex[s];
                let p = c.get(&g.cu, il, e, [gm.data, um.data, dm.data]).unwrap();
                gm.dev = p;
                um.dev = p + gm.data.len() as u64;
                dm.dev = p + (gm.data.len() + um.data.len()) as u64;
            }
        }
        let mut g = vec![0.0; n * ff];
        let mut u = vec![0.0; n * ff];
        let mut jobs = Vec::with_capacity(2 * n);
        for (s, &e) in idx.iter().enumerate() {
            let _ = e;
            jobs.push(Job { w: ex[s].0, x: cur, y: SPtr(unsafe { g.as_mut_ptr().add(s * ff) }) });
            jobs.push(Job { w: ex[s].1, x: cur, y: SPtr(unsafe { u.as_mut_ptr().add(s * ff) }) });
        }
        jobs.push(Job { w: l.gate_sh, x: cur, y: SPtr(unsafe { g.as_mut_ptr().add(hp.n_used * ff) }) });
        jobs.push(Job { w: l.up_sh, x: cur, y: SPtr(unsafe { u.as_mut_ptr().add(hp.n_used * ff) }) });
        self.mvj(&jobs);
        let act: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
        let mut d = vec![0.0; n * ne];
        let mut jobs = Vec::with_capacity(n);
        for (s, &e) in idx.iter().enumerate() {
            let _ = e;
            jobs.push(Job { w: ex[s].2, x: &act[s * ff..(s + 1) * ff], y: SPtr(unsafe { d.as_mut_ptr().add(s * ne) }) });
        }
        jobs.push(Job { w: l.down_sh, x: &act[hp.n_used * ff..], y: SPtr(unsafe { d.as_mut_ptr().add(hp.n_used * ne) }) });
        self.mvj(&jobs);
        let sg = sigmoid(dot(&l.gate_inp_sh, cur));
        let mut out = vec![0.0; ne];
        for (s, &e) in idx.iter().enumerate() {
            let w = probs[e] / wsum;
            for i in 0..ne {
                out[i] += w * d[s * ne + i];
            }
        }
        for i in 0..ne {
            out[i] += sg * d[hp.n_used * ne + i];
        }
        out
    }

    /// Feed one token; returns logits when `want_logits`.
    pub fn step(&self, st: &mut State, token: i32, want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let hp = &self.hp;
        let ne = hp.n_embd;
        st.tokens.push(token);
        let mut emb = vec![0.0; ne];
        self.tok_embd.row(token as usize, &mut emb);
        for h in 0..HC {
            st.res[h * ne..(h + 1) * ne].copy_from_slice(&emb);
        }
        let mut xn = Vec::with_capacity(HC * ne);
        for il in 0..hp.n_layer {
            if Some(il) == hp.ple_layer {
                self.ple_step(st, token)?;
            }
            let l = &self.layers[il];
            let (mixed, inject) = self.hc_mix(&st.res, &l.hc_attn, &mut xn);
            let out = if hp.recr[il] {
                let gs = st.gdn[il].as_mut().unwrap();
                self.gdn_step(l, gs, &mixed)
            } else {
                let mut kv = std::mem::take(&mut st.kv[il]);
                let y = self.attn_step(l, &mut kv, &mixed, st.pos);
                st.kv[il] = kv;
                y
            };
            self.hc_combine(&mut st.res, &out, &inject);
            let (mixed, inject) = self.hc_mix(&st.res, &l.hc_ffn, &mut xn);
            let out = self.moe_step(il, l, &mixed);
            self.hc_combine(&mut st.res, &out, &inject);
        }
        st.pos += 1;
        if !want_logits {
            return Ok(None);
        }
        let (mixed, _) = self.hc_mix(&st.res, &self.head, &mut xn);
        let mut logits = vec![0.0; self.output.n_out];
        self.mv1(&self.output, &mixed, &mut logits);
        Ok(Some(logits))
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

fn sample(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> i32 {
    if temp <= 0.0 {
        return logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as i32;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(top_k.min(logits.len()) - 1, |&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    idx.truncate(top_k);
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let mx = logits[idx[0]];
    let mut p: Vec<f32> = idx.iter().map(|&i| ((logits[i] - mx) / temp).exp()).collect();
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

/// strata8gb --qwen4 <model.gguf> [--prompt TEXT] [--raw] [-n N] [--temp T] [--threads N] [--top 5]
pub fn cli(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut prompt = String::from("Write one short paragraph about the ocean.");
    let mut raw = false;
    let mut n_gen = 64usize;
    let mut temp = 0.0f32;
    let mut top_show = 0usize;
    let mut think = false;
    let mut use_gpu = true;
    let mut cache_gb = 4.5f64;
    let mut check = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("{} needs a value", a))
        };
        match a {
            "--prompt" | "-p" => prompt = val()?,
            "--raw" => raw = true,
            "--think" => think = true,
            "--cpu" => use_gpu = false,
            "--check" => check = true,
            "--expert-cache-gb" => cache_gb = val()?.parse().map_err(|_| "bad --expert-cache-gb")?,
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
    let path = model_path.ok_or("usage: strata8gb --qwen4 <model.gguf> [--prompt TEXT] [-n N] [--temp T]")?;
    let t0 = Instant::now();
    let g = GgufFile::open(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut model = Model::load(&g, &path)?;
    if use_gpu {
        model.enable_gpu(cache_gb)?;
    }
    if check {
        return model.check_kernels();
    }
    eprintln!("[qwen4] loaded {} layers in {:.1}s, {} threads", model.hp.n_layer, t0.elapsed().as_secs_f32(), n_threads());
    let text = if raw {
        prompt.clone()
    } else {
        let effort = if think { "high" } else { "off" };
        let tail = if think { "<think>" } else { "<think></think>" };
        format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}", effort, prompt, tail)
    };
    let ids = tok.encode(&text, true)?;
    eprintln!("[qwen4] prompt {} tokens: {:?}", ids.len(), &ids[..ids.len().min(48)]);
    let stop: Vec<i32> = [tok.eos_id, tok.eot_id, model.ple.as_ref().map(|_| 248044).unwrap_or(-1)].to_vec();
    let mut st = State::new(&model);
    let tp = Instant::now();
    let mut logits = None;
    for (k, &id) in ids.iter().enumerate() {
        logits = model.step(&mut st, id, k + 1 == ids.len())?;
    }
    let pf = tp.elapsed().as_secs_f32();
    eprintln!("[qwen4] prefill {} tok in {:.2}s ({:.2} tok/s)", ids.len(), pf, ids.len() as f32 / pf);
    let mut logits = logits.unwrap();
    if top_show > 0 {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        for &i in idx.iter().take(top_show) {
            eprintln!("[qwen4] top {:6} {:10.4} {:?}", i, logits[i], tok.decode(&[i as i32]));
        }
    }
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let td = Instant::now();
    let mut bytes: Vec<u8> = Vec::new();
    let mut printed = 0usize;
    let mut n_done = 0;
    use std::io::Write;
    for _ in 0..n_gen {
        let id = sample(&logits, temp, 20, 0.95, &mut rng);
        if stop.contains(&id) {
            break;
        }
        bytes.extend(tok.token_bytes(id));
        let valid = match std::str::from_utf8(&bytes[printed..]) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        print!("{}", String::from_utf8_lossy(&bytes[printed..printed + valid]));
        let _ = std::io::stdout().flush();
        printed += valid;
        n_done += 1;
        logits = model.step(&mut st, id, true)?.unwrap();
    }
    println!();
    let dt = td.elapsed().as_secs_f32();
    eprintln!("[qwen4] decode {} tok in {:.2}s ({:.2} tok/s)", n_done, dt, n_done as f32 / dt.max(1e-6));
    if let Some(c) = model.gpu.as_ref().and_then(|g| g.experts.as_ref()) {
        let c = c.lock().unwrap();
        eprintln!("[qwen4] expert cache: {} hits, {} misses ({:.1}% hit)", c.hits, c.misses, 100.0 * c.hits as f64 / (c.hits + c.misses).max(1) as f64);
    }
    Ok(())
}
