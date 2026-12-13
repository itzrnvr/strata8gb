//! CPU-only benchmark of the hybrid MoE's CPU expert path (issue 81): `strata8gb --cpu-bench [quick]`.
//!
//! The engine keeps routed experts in system RAM and computes on the CPU the ones the VRAM cache
//! misses (`qwen4_cpu::moe`). On the target PC one expert costs ~78 us against ~1.8 MB of DRAM read
//! (about 22 GB/s), and the open question is whether that path is limited by its arithmetic or by
//! reading RAM. One process measures three things with made-up experts that carry the model's real
//! shapes and quantised types:
//!   - `moe`:  the engine's own `moe` over E distinct experts x R activation rows (pairs = E x R,
//!             one `CpuExpert` per pair, R of them sharing each expert's weights, as the engine
//!             passes them), on T pool threads;
//!   - `read`: the same E experts' bytes touched line by line in moe's own work split (16-row
//!             gate/up items, 32-row down items), on T threads - the practical RAM read rate to
//!             compare `moe` against;
//!   - `copy`: the same bytes copied into a scratch buffer, one and two threads (the engine's
//!             promotion ring copies whole expert slots on one thread).
//! Every point prints one greppable line; the summary names the best GB/s of `moe` and of `read`
//! and the ratio of the two at E=13, T=8, then the same two rates at E=40, T=8: those are the RAM
//! rates, because 40 experts are 72.1 MB of weights, 4.5 times the CPU's 16 MB level-3 cache (a
//! small E fits in that cache and measures cache speed). `quick` runs E={4,13,26}, R=2, T={8,16};
//! it has no E=40 point, so its two RAM lines say `n/a`.
//!
//! A run stops at the first loop top after `BUDGET` (20 s) and prints `[cpubench] budget_stop`
//! and then its summary with the points measured so far. The sweep walks its grids so that the
//! points of the two RAM lines come first (T=8 opens the thread loop, the largest R opens the
//! `moe` pass, E=40 opens every expert loop; the rest keep their order), so a run that the limit
//! ends early still has them.
//!
//! No model file, no GPU, no environment variable is needed: `main` dispatches the switch before
//! any model or GPU work and exits. `moe` reads `QWEN4_NO_CPUSHARE` to decide whether several rows
//! share one read of an expert's weights (src/qwen4_cpu.rs, `moe`); `run` removes that variable at
//! start so the printed GB/s - bytes read once per distinct expert per call - always matches what
//! ran, whatever the calling shell exported. `QWEN4_CPU_PF` (the CPU expert path's software-prefetch
//! distance in cache lines, src/qwen4_cpu.rs) is not removed: it is the variable under test, and
//! `run` prints the active distance (`pf_lines`) in its plan line and its summary.
//!
//! The weight payloads are random bytes and the f16 scale bytes are written sane (d = 2^-9,
//! dmin = 2^-10): the dot kernels are table lookups and integer multiplies, so their time does not
//! depend on the payload, but denormal/NaN scale bytes hit slow FP paths (the engine's own
//! `bench_cpu_moe` test notes this), and with sane scales no NaN can appear either. Nothing inspects
//! the outputs, so a NaN anywhere would only change timing-free traffic, never a reported value.

use crate::qwen4_cpu::{CpuExpert, Scratch, SpinPool, moe};
use crate::quant::GgmlType;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Hidden width of the expert input `x` (the model's hidden size; `moe`'s `ne`).
pub const NE: usize = 2048;
/// Expert intermediate width (`moe`'s `ff`): gate/up are FF rows of NE weights, down is NE rows of FF weights.
pub const FF: usize = 512;

/// Distinct-expert counts of the full sweep.
pub const ES_FULL: &[usize] = &[1, 2, 4, 8, 13, 18, 26, 40];
/// Activation rows of the full sweep (R `CpuExpert` entries per expert, one row each).
pub const RS_FULL: &[usize] = &[1, 2, 8];
/// Pool thread counts of the full sweep (`moe` and `read` run at each).
pub const TS_FULL: &[usize] = &[4, 6, 8, 10, 12, 16];
/// The `quick` sweep.
pub const ES_QUICK: &[usize] = &[4, 13, 26];
pub const RS_QUICK: &[usize] = &[2];
pub const TS_QUICK: &[usize] = &[8, 16];
/// Copy points run at these thread counts only (the promotion ring copies on one thread).
pub const TS_COPY: &[usize] = &[1, 2];
/// The RAM-rate point of the summary (`moe_E40_T8_gbps`, `read_over_moe_E40_T8`): 40 experts at 8 threads,
/// at the largest R of the sweep. The run measures it first (`run_order`).
pub const E_RAM: usize = 40;
pub const T_RAM: usize = 8;

/// Timed calls per point; the report is their median.
pub const CALLS: usize = 20;
/// Unrecorded calls before the timed ones (fill `Scratch`, warm the caches).
pub const WARMUPS: usize = 3;

/// Wall-clock limit of one run. The full sweep takes 8 to 12 s on the target PC and 20 to 30 s on a
/// slow or hot one; past this limit the sweep stops at the next loop top (a point that has started
/// runs to its end) and the summary prints with the points measured so far.
pub const BUDGET: Duration = Duration::from_secs(20);

/// `moe`'s work item, in gate/up rows (src/qwen4_cpu.rs, `CHUNK`); its down phase hands out 2 * CHUNK.
const CHUNK: usize = 16;

/// Deterministic xorshift64* byte generator (same shape as the tests of `qwen4_cpu`).
fn rng(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 16) as u32
}

// ---------------------------------------------------------------- made-up experts

/// One expert family: the quantised types and byte sizes of its three tensors. `CpuExpert` lays
/// gate/up out as FF rows of NE weights and down as NE rows of FF weights (src/qwen4_cpu.rs).
pub struct Family {
    pub tg: GgmlType,
    pub tu: GgmlType,
    pub td: GgmlType,
    pub gsz: usize,
    pub usz: usize,
    pub dsz: usize,
}

impl Family {
    fn new(tg: GgmlType, tu: GgmlType, td: GgmlType) -> Self {
        Self { tg, tu, td, gsz: FF * tg.row_bytes(NE), usz: FF * tu.row_bytes(NE), dsz: NE * td.row_bytes(FF) }
    }
    fn bytes(&self) -> usize {
        self.gsz + self.usz + self.dsz
    }
}

/// E made-up experts: family 0 carries the types of blocks 0-23 (gate/up IQ4_XS, down Q4_K),
/// family 1 those of blocks 24-39 (gate/up Q4_K, down Q5_K). Expert i belongs to family i % 2 and
/// its gate|up|down bytes are contiguous at family-buffer offset (i / 2) * stride.
pub struct Experts {
    fams: [Family; 2],
    stride: [usize; 2],
    buf: [Vec<u8>; 2],
}

impl Experts {
    pub fn make(n: usize) -> Self {
        let fams = [Family::new(GgmlType::IQ4_XS, GgmlType::IQ4_XS, GgmlType::Q4_K),
                    Family::new(GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q5_K)];
        let per_family = n.div_ceil(2);
        let stride = [fams[0].bytes(), fams[1].bytes()];
        let mut s = 0x243F_6A88_85A3_08D3u64;
        let mut buf = [Vec::new(), Vec::new()];
        for f in 0..2 {
            let mut v = vec![0u8; per_family * stride[f]];
            for b in v.iter_mut() {
                *b = rng(&mut s) as u8;
            }
            // sane f16 block scales at the layout the dot kernels read: d (and dmin for K-quants)
            for j in 0..per_family {
                let base = j * stride[f];
                for (t, off, sz) in [
                    (fams[f].tg, 0, fams[f].gsz),
                    (fams[f].tu, fams[f].gsz, fams[f].usz),
                    (fams[f].td, fams[f].gsz + fams[f].usz, fams[f].dsz),
                ] {
                    for o in (0..sz).step_by(t.block_bytes()) {
                        let p = base + off + o;
                        v[p..p + 2].copy_from_slice(&0x1800u16.to_le_bytes());
                        if matches!(t, GgmlType::Q4_K | GgmlType::Q5_K) {
                            v[p + 2..p + 4].copy_from_slice(&0x1400u16.to_le_bytes());
                        }
                    }
                }
            }
            buf[f] = v;
        }
        Self { fams, stride, buf }
    }

    /// Bytes read for one call over the first `e` experts (each expert's three tensors once).
    pub fn total_bytes(&self, e: usize) -> u64 {
        (0..e).map(|i| self.stride[i & 1] as u64).sum()
    }

    /// The three weight slices and types of expert i.
    fn parts(&self, i: usize) -> (&[u8], &[u8], &[u8], GgmlType, GgmlType, GgmlType) {
        let (f, j) = (i & 1, i >> 1);
        let fam = &self.fams[f];
        let b = j * self.stride[f];
        let (g, u, d) = (b + 0, b + fam.gsz, b + fam.gsz + fam.usz);
        (&self.buf[f][g..g + fam.gsz], &self.buf[f][u..u + fam.usz], &self.buf[f][d..d + fam.dsz], fam.tg, fam.tu, fam.td)
    }

    /// Expert i's gate (`half` = 0) or up (`half` = 1) weight row `rr`, exactly as `moe` addresses it.
    fn gate_up_row(&self, i: usize, half: usize, rr: usize) -> &[u8] {
        let (f, j) = (i & 1, i >> 1);
        let fam = &self.fams[f];
        let t = if half == 0 { fam.tg } else { fam.tu };
        let rb = t.row_bytes(NE);
        let base = j * self.stride[f] + if half == 0 { 0 } else { fam.gsz } + rr * rb;
        &self.buf[f][base..base + rb]
    }

    /// Expert i's down weight row `rr` (rr in 0..NE), as `moe`'s phase 2 addresses it.
    fn down_row(&self, i: usize, rr: usize) -> &[u8] {
        let (f, j) = (i & 1, i >> 1);
        let fam = &self.fams[f];
        let rb = fam.td.row_bytes(FF);
        let base = j * self.stride[f] + fam.gsz + fam.usz + rr * rb;
        &self.buf[f][base..base + rb]
    }
}

/// Scratch with the same shape as `exps` (zeroed) for the `copy` reference.
fn mirror_buffers(exps: &Experts) -> Vec<Vec<u8>> {
    (0..exps.buf.len()).map(|f| vec![0u8; exps.buf[f].len()]).collect()
}

/// Expert activations: `rows` rows of NE floats in [-1, 1] (deterministic).
fn make_x(rows: usize) -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    (0..rows * NE).map(|_| (rng(&mut s) as f32 / u32::MAX as f32) * 2.0 - 1.0).collect()
}

/// The pairs the engine passes: one `CpuExpert` per (row, expert), E entries per row sharing the
/// expert's weights, row-major as `src/qwen4.rs` builds them (`x: s / k`).
fn pair_list<'a>(exps: &'a Experts, e: usize, rows: usize, out: *mut f32) -> Vec<CpuExpert<'a>> {
    let mut v = Vec::with_capacity(e * rows);
    for r in 0..rows {
        for i in 0..e {
            let (g, u, d, tg, tu, td) = exps.parts(i);
            v.push(CpuExpert {
                gate: g, up: u, down: d, tg, tu, td,
                x: r,
                out: unsafe { out.add((r * e + i) * NE) },
            });
        }
    }
    v
}

// ---------------------------------------------------------------- reference passes

/// Add every byte of `b` into the running sum, as 8-byte words (row sizes are multiples of 8):
/// one load and one add per 8 bytes keeps the pass RAM-bound instead of 1-add-per-byte compute-bound.
fn word_sum(b: &[u8]) -> u64 {
    let mut s = 0u64;
    for w in b.chunks_exact(8) {
        s = s.wrapping_add(u64::from_le_bytes(w.try_into().unwrap()));
    }
    for x in b.chunks_exact(8).remainder() {
        s += *x as u64;
    }
    s
}

/// Touch every cache line of the first `e` experts' bytes in `moe`'s own work split - 16-row gate/up
/// items, 32-row down items, items grabbed from an atomic counter - and add the bytes into a sum.
pub fn read_pass(pool: &SpinPool, exps: &Experts, e: usize) -> u64 {
    let sum = AtomicU64::new(0);
    {
        let rows = e * 2 * FF;
        let next = AtomicUsize::new(0);
        pool.run(&|_tid| {
            let mut s = 0u64;
            loop {
                let r0 = next.fetch_add(CHUNK, Ordering::Relaxed);
                if r0 >= rows {
                    break;
                }
                for r in r0..(r0 + CHUNK).min(rows) {
                    let (i, rr) = (r / (2 * FF), r % (2 * FF));
                    s = s.wrapping_add(if rr < FF {
                        word_sum(exps.gate_up_row(i, 0, rr))
                    } else {
                        word_sum(exps.gate_up_row(i, 1, rr - FF))
                    });
                }
            }
            sum.fetch_add(s, Ordering::Relaxed);
        });
    }
    {
        let rows = e * NE;
        let next = AtomicUsize::new(0);
        pool.run(&|_tid| {
            let mut s = 0u64;
            loop {
                let r0 = next.fetch_add(2 * CHUNK, Ordering::Relaxed);
                if r0 >= rows {
                    break;
                }
                for r in r0..(r0 + 2 * CHUNK).min(rows) {
                    let (i, rr) = (r / NE, r % NE);
                    s = s.wrapping_add(word_sum(exps.down_row(i, rr)));
                }
            }
            sum.fetch_add(s, Ordering::Relaxed);
        });
    }
    sum.load(Ordering::Relaxed)
}

/// Raw destination pointer shareable across the pool's threads (the engine's `P(*mut f32)` pattern).
struct PB(*mut u8);
unsafe impl Send for PB {}
unsafe impl Sync for PB {}

/// Copy the first `e` experts' bytes into `dst` (same layout), one contiguous expert region per work
/// item - the promotion ring's shape: one thread copies whole expert slots (src/qwen4.rs, q4promote).
pub fn copy_pass(pool: &SpinPool, exps: &Experts, e: usize, dst: &mut [Vec<u8>]) -> usize {
    let db: Vec<PB> = dst.iter_mut().map(|v| PB(v.as_mut_ptr())).collect();
    let next = AtomicUsize::new(0);
    let copied = AtomicUsize::new(0);
    pool.run(&|_tid| {
        let mut c = 0usize;
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= e {
                break;
            }
            let (f, j) = (i & 1, i >> 1);
            let b = j * exps.stride[f];
            unsafe {
                std::ptr::copy_nonoverlapping(exps.buf[f].as_ptr().add(b), db[f].0.add(b), exps.stride[f]);
            }
            c += exps.stride[f];
        }
        copied.fetch_add(c, Ordering::Relaxed);
    });
    copied.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------- measurement

/// One reported point. `bytes` is the read volume of one call (GB/s = bytes / call time).
pub struct Meas {
    pub kind: &'static str,
    pub e: usize,
    pub r: usize,
    pub t: usize,
    pub pairs: usize,
    pub us_call: f64,
    pub gbps: f64,
}

impl Meas {
    fn moe(e: usize, r: usize, t: usize, pairs: usize, us_call: f64, bytes: u64) -> Self {
        Self { kind: "moe", e, r, t, pairs, us_call, gbps: gbps(bytes, us_call) }
    }
    /// A `read`/`copy` point: rows do not apply (the weights are read once per distinct expert).
    fn other(kind: &'static str, e: usize, t: usize, us_call: f64, bytes: u64) -> Self {
        Self { kind, e, r: 0, t, pairs: e, us_call, gbps: gbps(bytes, us_call) }
    }
    /// The one-line report, easy to grep and to read.
    pub fn line(&self) -> String {
        format!("[cpubench] kind={} E={} R={} T={} pairs={} us_call={:.1} us_expert={:.1} gbps={:.1}",
                self.kind, self.e, self.r, self.t, self.pairs, self.us_call, self.us_call / self.e as f64, self.gbps)
    }
}

fn gbps(bytes: u64, us_call: f64) -> f64 {
    bytes as f64 / (us_call * 1e-6) / 1e9
}

/// `calls` timed invocations of `f` after `warmups` unrecorded ones; returns their median, in us.
fn median_us(warmups: usize, calls: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmups {
        f();
    }
    let mut v = vec![0.0f64; calls];
    for s in v.iter_mut() {
        let t0 = Instant::now();
        f();
        *s = t0.elapsed().as_secs_f64() * 1e6;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    (v[calls / 2 - 1] + v[calls / 2]) / 2.0
}

/// Rough whole-run estimate at target-PC rates (~20 GB/s moe, ~30 GB/s read, ~12 GB/s copy), plus
/// setup. The sweep is sized so even the arithmetic-bound worst case stays under 25 s on that PC.
fn estimate_seconds(sum_bytes: u64, n_r: usize, n_t: usize) -> f64 {
    let b = sum_bytes as f64 * (WARMUPS + CALLS) as f64;
    b * (n_r * n_t) as f64 / 2.0e10
        + b * n_t as f64 / 3.0e10
        + b * TS_COPY.len() as f64 / 1.2e10
        + 0.5
}

/// The point with the best GB/s of a kind.
fn best(v: &[Meas]) -> Result<&Meas, &'static str> {
    v.iter().max_by(|a, b| a.gbps.total_cmp(&b.gbps)).ok_or("no points measured")
}

/// The `moe` point at E=`e`, T=`t` with the largest R measured there (`read` and `copy` points carry R=0).
fn moe_largest_r(pts: &[Meas], e: usize, t: usize) -> Option<&Meas> {
    pts.iter().filter(|m| m.kind == "moe" && m.e == e && m.t == t).max_by_key(|m| m.r)
}

/// `read.gbps / moe.gbps` for two points: `None` without both, or when the `moe` rate is not a positive
/// finite number (nothing to divide by).
fn over(read: Option<&Meas>, moe: Option<&Meas>) -> Option<f64> {
    let (r, m) = read.zip(moe)?;
    (m.gbps > 0.0 && m.gbps.is_finite()).then_some(r.gbps / m.gbps)
}

/// One summary line: `name=value (detail)`, or `name=n/a (what is missing)`.
fn summary_line(name: &str, value: Option<String>, missing: &str) -> String {
    match value {
        Some(s) => format!("[cpubench] summary {name}={s}"),
        None => format!("[cpubench] summary {name}=n/a ({missing})"),
    }
}

/// The closing lines of one run, in print order. The summary prints only when at least one point exists.
/// Every line is computed from points that exist: when a point was not measured (a `quick` sweep has no
/// E=40; a budget stop can end a full sweep inside its first thread block, before the read point of E=40)
/// its line says `n/a` instead of taking a number from another point, so nothing is divided that was not
/// measured.
pub fn summary_lines(moe_pts: &[Meas], read_pts: &[Meas], budget_stopped: bool) -> Vec<String> {
    let mut v = Vec::new();
    if budget_stopped {
        v.push("[cpubench] budget_stop".to_string());
    }
    if moe_pts.is_empty() && read_pts.is_empty() {
        return v;
    }
    // The four lines below are the summary of the first version of this bench, kept as they were.
    // `best_*` takes the highest GB/s of all points, and a small E sits inside the CPU's level-3 cache:
    // 1 to 8 experts are 1.7 to 14.4 MB of weights against 16 MB of cache, so a best rate from one of
    // those points is a cache speed, not a RAM speed. The RAM rates are the two E=40 lines below.
    let (bm, br) = (best(moe_pts).ok(), best(read_pts).ok());
    let mt = moe_pts.iter().filter(|m| m.e == 13 && m.t == 8).max_by(|a, b| a.gbps.total_cmp(&b.gbps));
    v.push(summary_line("best_moe_gbps", bm.map(|m| format!("{:.1} (E={} R={} T={})", m.gbps, m.e, m.r, m.t)),
                        "no moe point measured"));
    v.push(summary_line("best_read_gbps", br.map(|m| format!("{:.1} (E={} T={})", m.gbps, m.e, m.t)),
                        "no read point measured"));
    v.push(summary_line("moe_E13_T8_gbps", mt.map(|m| format!("{:.1} (best R={})", m.gbps, m.r)),
                        "moe at E=13 T=8 not measured"));
    v.push(summary_line("read_over_moe_E13_T8", over(br, mt).map(|x| format!("{x:.2}")),
                        "read and moe at E=13 T=8 not both measured"));
    // The RAM rates: E=40 is 72.1 MB of weights, more than any cache holds, at the engine's own thread
    // count and at the largest R the sweep measured there (the most dots per byte read).
    let (m40, r40) = (moe_largest_r(moe_pts, E_RAM, T_RAM), read_pts.iter().find(|m| m.e == E_RAM && m.t == T_RAM));
    v.push(summary_line("moe_E40_T8_gbps", m40.map(|m| format!("{:.1} (largest measured R={})", m.gbps, m.r)),
                        "moe at E=40 T=8 not measured"));
    v.push(summary_line("read_over_moe_E40_T8",
                        m40.and_then(|m| over(r40, Some(m)).map(|x| format!("{x:.2} (largest measured R={})", m.r))),
                        "read and moe at E=40 T=8 not both measured"));
    v
}

/// `grid` with `first` moved to the front (when the grid has it); every other value keeps its order.
fn first_then_rest(grid: &[usize], first: usize) -> Vec<usize> {
    let mut v: Vec<usize> = grid.iter().copied().filter(|&x| x == first).collect();
    v.extend(grid.iter().copied().filter(|&x| x != first));
    v
}

/// The order a run walks the three grids in, as (experts, rows, threads): the same points as the grids,
/// with the values of the RAM-rate point in front of each. T=8 opens the thread loop of the `moe` and
/// `read` passes, the largest R opens the `moe` pass, and E=40 opens every expert loop (the inner loop
/// of the `moe` pass, `read` and `copy`). The first point of a full run is therefore the point of
/// `moe_E40_T8_gbps`, and its `read` point follows that thread block, before any other thread count:
/// a run that the budget ends early still has both. `quick` keeps its old order: its T=8 is already
/// first, it has one R and no E=40.
pub fn run_order(es: &[usize], rs: &[usize], ts: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let r_max = rs.iter().copied().max().unwrap_or(0);
    (first_then_rest(es, E_RAM), first_then_rest(rs, r_max), first_then_rest(ts, T_RAM))
}

/// One run of the sweep under the default `BUDGET`.
pub fn run(quick: bool) -> Result<(), String> {
    run_with_budget(quick, BUDGET)
}

/// One run with its own wall-clock limit (the tests pass `Duration::ZERO` to stop before the first point).
pub fn run_with_budget(quick: bool, budget: Duration) -> Result<(), String> {
    let t0 = Instant::now();
    // `moe` reads QWEN4_NO_CPUSHARE to decide whether rows share one read of an expert's weights;
    // the printed GB/s assumes they do, so make sure the var cannot flip moe's path mid-benchmark.
    std::env::remove_var("QWEN4_NO_CPUSHARE");
    let (es, rs, ts) = if quick { (ES_QUICK, RS_QUICK, TS_QUICK) } else { (ES_FULL, RS_FULL, TS_FULL) };
    let e_max = *es.last().ok_or("empty expert sweep")?;
    let r_max = *rs.last().ok_or("empty row sweep")?;
    let exps = Experts::make(e_max);
    // From here on the grids are walked in the order of `run_order`: only the order changes, every
    // point of the grids is measured.
    let (es, rs, ts) = run_order(es, rs, ts);
    let bytes_per_point: Vec<u64> = es.iter().map(|&e| exps.total_bytes(e)).collect();
    let (n_moe, n_read, n_copy) =
        (es.len() * rs.len() * ts.len(), es.len() * ts.len(), es.len() * TS_COPY.len());
    let est = estimate_seconds(bytes_per_point.iter().sum(), rs.len(), ts.len());
    println!("[cpubench] plan mode={} points={} (moe={} read={} copy={}) calls_per_point={} est_seconds={:.0} pf_lines={}",
            if quick { "quick" } else { "full" }, n_moe + n_read + n_copy, n_moe, n_read, n_copy,
            WARMUPS + CALLS, est, crate::qwen4_cpu::cpu_prefetch_lines());
    let mut out = vec![0.0f32; e_max * r_max * NE];
    let mut moe_pts: Vec<Meas> = Vec::new();
    let mut read_pts: Vec<Meas> = Vec::new();
    // The budget is checked at the top of the thread loop and of every point loop. Past it the sweep
    // stops at the next of these checks and leaves both loops; the summary then reports the stop
    // (`budget_stop`) and the points measured so far.
    let mut budget_stopped = false;
    'sweep: for &t in &ts {
        if t0.elapsed() >= budget {
            budget_stopped = true;
            break 'sweep;
        }
        let pool = SpinPool::new(t);
        let mut sc = Scratch::new();
        for &r in &rs {
            let x = make_x(r);
            for (&e, &bytes) in es.iter().zip(&bytes_per_point) {
                if t0.elapsed() >= budget {
                    budget_stopped = true;
                    break 'sweep;
                }
                let ex = pair_list(&exps, e, r, out.as_mut_ptr());
                // moe returns the units it computed (the GPU timer's per-expert counter): the timing wants no value
                let us = median_us(WARMUPS, CALLS, || { moe(&pool, &mut sc, &x, NE, FF, &ex); });
                black_box(out[0]);
                let m = Meas::moe(e, r, t, e * r, us, bytes);
                println!("{}", m.line());
                moe_pts.push(m);
            }
        }
        for (&e, &bytes) in es.iter().zip(&bytes_per_point) {
            if t0.elapsed() >= budget {
                budget_stopped = true;
                break 'sweep;
            }
            let mut sink = 0u64;
            let us = median_us(WARMUPS, CALLS, || sink = sink.wrapping_add(read_pass(&pool, &exps, e)));
            black_box(sink);
            let m = Meas::other("read", e, t, us, bytes);
            println!("{}", m.line());
            read_pts.push(m);
        }
        drop(sc);
        drop(pool);
    }
    let mut dst = mirror_buffers(&exps);
    let mut copy_pts: Vec<Meas> = Vec::new();
    'copy: for &t in TS_COPY {
        if t0.elapsed() >= budget {
            budget_stopped = true;
            break 'copy;
        }
        let pool = SpinPool::new(t);
        for (&e, &bytes) in es.iter().zip(&bytes_per_point) {
            if t0.elapsed() >= budget {
                budget_stopped = true;
                break 'copy;
            }
            let us = median_us(WARMUPS, CALLS, || {
                copy_pass(&pool, &exps, e, &mut dst);
            });
            let mut sink = 0u64;
            for i in 0..e {
                let (f, j) = (i & 1, i >> 1);
                let b = j * exps.stride[f];
                sink ^= u64::from_le_bytes(dst[f][b..b + 8].try_into().unwrap());
            }
            black_box(sink);
            let m = Meas::other("copy", e, t, us, bytes);
            println!("{}", m.line());
            copy_pts.push(m);
        }
        drop(pool);
    }
    for l in summary_lines(&moe_pts, &read_pts, budget_stopped) {
        println!("{}", l);
    }
    println!("[cpubench] summary pf_lines={}", crate::qwen4_cpu::cpu_prefetch_lines());
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("[cpubench] logical_cpus={}", cpus);
    Ok(())
}

// ---------------------------------------------------------------- tests (no AVX2, no timing)

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_sizes_match_the_type_block_layout() {
        let ex = Experts::make(4);
        let f0 = &ex.fams[0];
        let f1 = &ex.fams[1];
        // blocks 0-23: gate/up IQ4_XS (FF rows x NE weights), down Q4_K (NE rows x FF weights)
        assert_eq!(f0.tg, GgmlType::IQ4_XS);
        assert_eq!(f0.tu, GgmlType::IQ4_XS);
        assert_eq!(f0.td, GgmlType::Q4_K);
        assert_eq!(f0.gsz, 557_056);
        assert_eq!(f0.usz, 557_056);
        assert_eq!(f0.dsz, 589_824);
        assert_eq!(f0.bytes(), 1_703_936);
        // blocks 24-39: gate/up Q4_K, down Q5_K
        assert_eq!(f1.tg, GgmlType::Q4_K);
        assert_eq!(f1.td, GgmlType::Q5_K);
        assert_eq!(f1.gsz, 589_824);
        assert_eq!(f1.usz, 589_824);
        assert_eq!(f1.dsz, 720_896);
        assert_eq!(f1.bytes(), 1_900_544);
        // the sizes follow from the types, not from hand-set constants
        assert_eq!(f0.gsz, FF * GgmlType::IQ4_XS.row_bytes(NE));
        assert_eq!(f0.dsz, NE * GgmlType::Q4_K.row_bytes(FF));
        assert_eq!(f1.gsz, FF * GgmlType::Q4_K.row_bytes(NE));
        assert_eq!(f1.dsz, NE * GgmlType::Q5_K.row_bytes(FF));
        assert_eq!(ex.stride, [f0.bytes(), f1.bytes()]);
        assert_eq!(ex.buf[0].len(), ex.buf[0].len() / f0.bytes() * f0.bytes());
        // expert i is family i % 2; per-expert bytes alternate with i
        assert_eq!(ex.total_bytes(1), 1_703_936u64);
        assert_eq!(ex.total_bytes(2), 1_703_936 + 1_900_544);
        assert_eq!(ex.total_bytes(40), 20 * (1_703_936 + 1_900_544));
        // moe's row addressing: a gate row is row_bytes(NE) wide, a down row row_bytes(FF)
        assert_eq!(ex.gate_up_row(0, 0, 0).len(), GgmlType::IQ4_XS.row_bytes(NE));
        assert_eq!(ex.gate_up_row(1, 1, 5).len(), GgmlType::Q4_K.row_bytes(NE));
        assert_eq!(ex.down_row(0, 7).len(), GgmlType::Q4_K.row_bytes(FF));
        assert_eq!(ex.down_row(1, 7).len(), GgmlType::Q5_K.row_bytes(FF));
    }

    #[test]
    fn sweep_points_are_the_specified_ones() {
        assert_eq!(ES_FULL, &[1usize, 2, 4, 8, 13, 18, 26, 40]);
        assert_eq!(RS_FULL, &[1usize, 2, 8]);
        assert_eq!(TS_FULL, &[4usize, 6, 8, 10, 12, 16]);
        assert_eq!(ES_QUICK, &[4usize, 13, 26]);
        assert_eq!(RS_QUICK, &[2usize]);
        assert_eq!(TS_QUICK, &[8usize, 16]);
        // full run: 8 x 3 x 6 moe + 8 x 6 read + 8 x 2 copy points; quick: 6 + 6 + 6
        assert_eq!(ES_FULL.len() * RS_FULL.len() * TS_FULL.len(), 144);
        assert_eq!(ES_FULL.len() * TS_FULL.len(), 48);
        assert_eq!(ES_FULL.len() * TS_COPY.len(), 16);
        assert_eq!(144 + 48 + 16, 208);
        assert_eq!(ES_QUICK.len() * RS_QUICK.len() * TS_QUICK.len(), 6);
        assert_eq!(ES_QUICK.len() * TS_QUICK.len() + ES_QUICK.len() * TS_COPY.len(), 12);
    }

    #[test]
    fn printed_line_matches_the_stated_format() {
        let m = Meas::moe(13, 2, 8, 26, 390.0, 11_700_000);
        assert_eq!(m.line(),
            "[cpubench] kind=moe E=13 R=2 T=8 pairs=26 us_call=390.0 us_expert=30.0 gbps=30.0");
        let r = Meas::other("read", 13, 8, 200.0, 1_900_544);
        assert_eq!(r.line(),
            "[cpubench] kind=read E=13 R=0 T=8 pairs=13 us_call=200.0 us_expert=15.4 gbps=9.5");
        let c = Meas::other("copy", 1, 1, 1000.0, 1_703_936);
        assert_eq!(c.line(),
            "[cpubench] kind=copy E=1 R=0 T=1 pairs=1 us_call=1000.0 us_expert=1000.0 gbps=1.7");
    }

    #[test]
    fn weights_carry_sane_scales_over_random_payload() {
        let ex = Experts::make(2);
        let (g, _u, d, _, _, _) = ex.parts(0);
        assert_eq!(&g[0..2], &0x1800u16.to_le_bytes()); // each IQ4_XS block starts with a normal f16 d
        assert_eq!(&g[136..138], &0x1800u16.to_le_bytes());
        assert_eq!(&d[0..2], &0x1800u16.to_le_bytes()); // Q4_K block: d then dmin
        assert_eq!(&d[2..4], &0x1400u16.to_le_bytes());
        let (g1, u1, d1, _, _, _) = ex.parts(1);
        assert_eq!(&g1[144..146], &0x1800u16.to_le_bytes()); // expert 1: blocks 24-39 types
        assert_eq!(&u1[8 * 144 + 2..8 * 144 + 4], &0x1400u16.to_le_bytes()); // row 1's first block
        assert_eq!(&d1[176..178], &0x1800u16.to_le_bytes()); // Q5_K block 176 bytes
        // payload bytes are random, not a constant filler
        let payload = &g[136 + 8..136 + 40];
        assert!(payload.iter().any(|&b| b != payload[0]));
    }

    #[test]
    fn read_pass_covers_every_byte_once() {
        let mut ex = Experts::make(2);
        let pool = SpinPool::new(2);
        let s = read_pass(&pool, &ex, 2);
        let mut want = 0u64;
        for i in 0..2 {
            let (g, u, d, _, _, _) = ex.parts(i);
            for b in [g, u, d] {
                want = want.wrapping_add(word_sum(b));
            }
        }
        assert_eq!(s, want);
        // one flipped byte inside expert 1's gate must move the sum
        ex.buf[1][100] ^= 0xFF;
        assert_ne!(read_pass(&pool, &ex, 2), s);
    }

    #[test]
    fn copy_pass_copies_every_byte() {
        let ex = Experts::make(3);
        let mut dst = mirror_buffers(&ex);
        for t in TS_COPY {
            let pool = SpinPool::new(*t);
            let n = copy_pass(&pool, &ex, 3, &mut dst);
            assert_eq!(n, ex.total_bytes(3) as usize);
            for i in 0..3 {
                let (g, u, d, _, _, _) = ex.parts(i);
                let (f, j) = (i & 1, i >> 1);
                let b = j * ex.stride[f];
                assert_eq!(&dst[f][b..b + g.len()], g);
                assert_eq!(&dst[f][b + g.len()..b + g.len() + u.len()], u);
                assert_eq!(&dst[f][b + g.len() + u.len()..b + g.len() + u.len() + d.len()], d);
            }
        }
    }

    #[test]
    fn moe_runs_on_the_made_up_experts() {
        let ex = Experts::make(1);
        let pool = SpinPool::new(2);
        let mut sc = Scratch::new();
        let x = make_x(2);
        let mut out = vec![7.7e33f32; 2 * NE];
        let ex = pair_list(&ex, 1, 2, out.as_mut_ptr());
        assert_eq!(ex.len(), 2);
        moe(&pool, &mut sc, &x, NE, FF, &ex);
        for v in &out {
            assert_ne!(*v, 7.7e33); // every pair's NE outputs were written
        }
    }

    // ---- summary lines (made-up points, no timing)

    /// Bytes of the first `e` made-up experts (the two families alternate: 1,703,936 and 1,900,544).
    fn experts_bytes(e: usize) -> u64 {
        (0..e).map(|i| if i & 1 == 0 { 1_703_936u64 } else { 1_900_544 }).sum()
    }

    /// A `moe` point of `e` experts read at `rate` GB/s (`us_call` follows from the bytes).
    fn moe_at_rate(e: usize, r: usize, t: usize, rate: f64) -> Meas {
        let bytes = experts_bytes(e);
        Meas::moe(e, r, t, e * r, bytes as f64 / (rate * 1e3), bytes)
    }

    /// A `read` point of `e` experts read at `rate` GB/s.
    fn read_at_rate(e: usize, t: usize, rate: f64) -> Meas {
        let bytes = experts_bytes(e);
        Meas::other("read", e, t, bytes as f64 / (rate * 1e3), bytes)
    }

    #[test]
    fn summary_names_the_ram_rates_at_e40_t8() {
        let moe = vec![
            moe_at_rate(1, 1, 4, 70.0), // 1.7 MB: cache speed, and so the best moe rate of the sweep
            moe_at_rate(13, 1, 8, 58.0),
            moe_at_rate(13, 2, 8, 60.0),
            moe_at_rate(40, 1, 8, 32.0),
            moe_at_rate(40, 2, 8, 20.0),
            moe_at_rate(40, 8, 8, 16.0), // the largest R measured at E=40: the RAM-rate point
        ];
        let read = vec![read_at_rate(1, 8, 85.0), read_at_rate(40, 8, 40.0)];
        assert_eq!(summary_lines(&moe, &read, false), [
            "[cpubench] summary best_moe_gbps=70.0 (E=1 R=1 T=4)",
            "[cpubench] summary best_read_gbps=85.0 (E=1 T=8)",
            "[cpubench] summary moe_E13_T8_gbps=60.0 (best R=2)",
            "[cpubench] summary read_over_moe_E13_T8=1.42",
            // 40.0 GB/s of read over 16.0 GB/s of moe at the same point
            "[cpubench] summary moe_E40_T8_gbps=16.0 (largest measured R=8)",
            "[cpubench] summary read_over_moe_E40_T8=2.50 (largest measured R=8)",
        ]);
    }

    #[test]
    fn summary_says_n_a_where_the_sweep_has_no_point() {
        // a `quick` sweep (E={4,13,26}) has no E=40: the RAM lines say so and take nothing from E=26
        let moe = vec![moe_at_rate(13, 2, 8, 60.0), moe_at_rate(26, 2, 8, 22.0)];
        let read = vec![read_at_rate(26, 8, 30.0)];
        assert_eq!(summary_lines(&moe, &read, false), [
            "[cpubench] summary best_moe_gbps=60.0 (E=13 R=2 T=8)",
            "[cpubench] summary best_read_gbps=30.0 (E=26 T=8)",
            "[cpubench] summary moe_E13_T8_gbps=60.0 (best R=2)",
            "[cpubench] summary read_over_moe_E13_T8=0.50",
            "[cpubench] summary moe_E40_T8_gbps=n/a (moe at E=40 T=8 not measured)",
            "[cpubench] summary read_over_moe_E40_T8=n/a (read and moe at E=40 T=8 not both measured)",
        ]);
    }

    #[test]
    fn the_ram_rate_points_are_measured_first() {
        // the full sweep: the same points, with the RAM-rate point's values in front of each grid
        assert_eq!(run_order(ES_FULL, RS_FULL, TS_FULL),
            (vec![40, 1, 2, 4, 8, 13, 18, 26], vec![8, 1, 2], vec![8, 4, 6, 10, 12, 16]));
        // the `quick` sweep keeps its old order: its T=8 is already first, it has one R and no E=40
        assert_eq!(run_order(ES_QUICK, RS_QUICK, TS_QUICK),
            (ES_QUICK.to_vec(), RS_QUICK.to_vec(), TS_QUICK.to_vec()));
        // nothing is lost or doubled: sorted, every ordered grid is the grid it came from
        let (es, rs, ts) = run_order(ES_FULL, RS_FULL, TS_FULL);
        for (ordered, grid) in [(es, ES_FULL), (rs, RS_FULL), (ts, TS_FULL)] {
            let mut sorted = ordered;
            sorted.sort_unstable();
            assert_eq!(sorted, grid);
        }
    }

    #[test]
    fn summary_after_a_budget_stop_keeps_the_points_measured() {
        // the stop came inside the first thread block: the RAM-rate moe point (the first of the run) is
        // there and its read point is not
        let moe = vec![moe_at_rate(40, 8, 8, 16.0), moe_at_rate(1, 8, 8, 70.0)];
        assert_eq!(summary_lines(&moe, &[], true), [
            "[cpubench] budget_stop",
            "[cpubench] summary best_moe_gbps=70.0 (E=1 R=8 T=8)",
            "[cpubench] summary best_read_gbps=n/a (no read point measured)",
            "[cpubench] summary moe_E13_T8_gbps=n/a (moe at E=13 T=8 not measured)",
            "[cpubench] summary read_over_moe_E13_T8=n/a (read and moe at E=13 T=8 not both measured)",
            "[cpubench] summary moe_E40_T8_gbps=16.0 (largest measured R=8)",
            "[cpubench] summary read_over_moe_E40_T8=n/a (read and moe at E=40 T=8 not both measured)",
        ]);
        // the stop came after the read pass of T=8: both RAM lines hold their numbers
        let moe = vec![
            moe_at_rate(40, 8, 8, 16.0),
            moe_at_rate(13, 8, 8, 58.0),
            moe_at_rate(1, 8, 8, 70.0),
            moe_at_rate(40, 8, 4, 10.0), // the first point of the next thread block
        ];
        let read = vec![read_at_rate(40, 8, 40.0), read_at_rate(1, 8, 85.0)];
        assert_eq!(summary_lines(&moe, &read, true), [
            "[cpubench] budget_stop",
            "[cpubench] summary best_moe_gbps=70.0 (E=1 R=8 T=8)",
            "[cpubench] summary best_read_gbps=85.0 (E=1 T=8)",
            "[cpubench] summary moe_E13_T8_gbps=58.0 (best R=8)",
            "[cpubench] summary read_over_moe_E13_T8=1.47",
            "[cpubench] summary moe_E40_T8_gbps=16.0 (largest measured R=8)",
            "[cpubench] summary read_over_moe_E40_T8=2.50 (largest measured R=8)",
        ]);
        // nothing measured: the stop line alone, and no summary line that could divide by zero
        assert_eq!(summary_lines(&[], &[], true), ["[cpubench] budget_stop"]);
        assert!(summary_lines(&[], &[], false).is_empty());
    }

    #[test]
    fn a_zero_budget_stops_before_the_first_point() {
        // the check at the top of the thread loop: no pool is built, no point is measured, and the stop
        // is not an error (the summary has nothing to divide)
        assert_eq!(run_with_budget(true, Duration::ZERO), Ok(()));
        assert_eq!(run_with_budget(false, Duration::ZERO), Ok(()));
    }
}
