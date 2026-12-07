//! Faster dot products for the experts the hybrid MoE computes on the CPU (issue 81), behind `QWEN4_CPU_DOT`.
//!
//! The engine's kernel (`qwen4_cpu::avx`) is already an int8 kernel: the 4-bit weights go through a byte shuffle,
//! the products through `vpmaddubsw` and `vpmaddwd`. This module is the same arithmetic with fewer operations, and
//! two other splits of the work. Every kernel keeps the engine's integer groups and its order of float operations,
//! so an output is meant to be identical bit for bit to the engine's; `--cpu-dot-check` measures that on the PC.
//!
//! Layers:
//! * selection: `select` (a pure function of the variable's value) and `selected` (reads it once a process);
//! * scalar twins (`twin_*`), on every target: the same algebra as the vector kernels as plain scalar code, vector
//!   lanes kept, with the `i16` saturation of `vpmaddubsw`. The tests of the arithmetic run on them;
//! * `x86` (`target_arch = "x86_64"` only): the vector kernels, each `#[target_feature(enable = "avx2,fma,f16c")]`
//!   as the engine's are. A plain `cargo build --release` compiles for the baseline (SSE2) target, so a
//!   `cfg(target_feature = "avx2")` would leave them out of the binary;
//! * `moe`: the engine's `moe` for one kernel; `cpu_dot_check`: the PC's `--cpu-dot-check`.
//!
//! Handoff, with the block layouts and the engine's order of accumulation: `docs/handoffs/issue81-cpudot.md`.

use crate::qwen4_cpu::{BlockQ8K, QK};
use crate::quant::{self, GgmlType};
use std::ffi::OsStr;
use std::sync::OnceLock;

/// Bytes per 256-weight block of each weight type the CPU experts use (`GgmlType::block_bytes`).
pub const BLOCK_BYTES_IQ4XS: usize = 136;
pub const BLOCK_BYTES_Q4K: usize = 144;
pub const BLOCK_BYTES_Q5K: usize = 176;

// ---------------------------------------------------------------- selection

/// A kernel of this module. `None` is the engine's own (`qwen4_cpu::moe_engine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The engine's arithmetic with fewer operations: IQ4_XS scales extracted with vector operations and a broadcast
    /// from memory per sub-block (the engine spends about 9 scalar operations on each), 32 bytes of weights a load.
    Int8,
    /// The engine's arithmetic, the weight lines prefetched ahead inside a row and the next rows before their turn.
    Ntload,
    /// `Int8`, and the work split differently: a weight row is decoded once for two tokens of the same expert (the
    /// engine reads it once but decodes it for each token), and the hidden stage (silu, product, Q8_K) runs on the
    /// pool instead of the calling thread.
    Rows,
    /// `Int8`, and only the hidden stage moved to the pool. Extra: not in the brief; it separates the two parts of
    /// `Rows`.
    Hidden,
}

impl Kernel {
    pub const ALL: [Kernel; 4] = [Kernel::Int8, Kernel::Ntload, Kernel::Rows, Kernel::Hidden];

    pub fn name(self) -> &'static str {
        match self {
            Kernel::Int8 => "int8",
            Kernel::Ntload => "ntload",
            Kernel::Rows => "rows",
            Kernel::Hidden => "hidden",
        }
    }

    /// A known name, as `selected` accepts it: ASCII case and surrounding whitespace are forgiven, because
    /// `set X=int8 && app` in cmd stores a trailing space.
    pub fn parse(name: &str) -> Option<Kernel> {
        let n = name.trim();
        Self::ALL.into_iter().find(|k| n.eq_ignore_ascii_case(k.name()))
    }
}

/// What a value of `QWEN4_CPU_DOT` selects. Unset, empty or unknown: `None`, the engine's kernel.
pub fn select(var: Option<&OsStr>) -> Option<Kernel> {
    var.and_then(|v| v.to_str()).and_then(Kernel::parse)
}

/// The kernel of this process: `QWEN4_CPU_DOT`, read once. `None` is the engine's kernel.
pub fn selected() -> Option<Kernel> {
    static SEL: OnceLock<Option<Kernel>> = OnceLock::new();
    *SEL.get_or_init(|| {
        let raw = std::env::var_os("QWEN4_CPU_DOT");
        let k = select(raw.as_deref());
        // One line a process, so that a measurement arm is what its log line says it is.
        match (raw.as_deref(), k) {
            (_, Some(k)) => eprintln!("[cpudot] QWEN4_CPU_DOT={:?} -> kernel {}", raw, k.name()),
            (Some(r), None) => eprintln!(
                "[cpudot] QWEN4_CPU_DOT={:?} is unset, empty or not a kernel of this build ({:?}): the engine's kernel",
                raw,
                Kernel::ALL.iter().map(|k| k.name()).collect::<Vec<_>>()
            ),
            (None, None) => {}
        }
        k
    })
}

// ---------------------------------------------------------------- scalar twins

const K: [i8; 16] = quant::KVALUES_IQ4NL;

#[inline]
fn f16(b: &[u8], o: usize) -> f32 {
    quant::f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]))
}

/// The engine's unpack of the 12 scale bytes of Q4_K / Q5_K (`scales_k4`): 8 six-bit scales, 8 six-bit mins.
pub fn scales_k4(q: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        if j < 4 {
            sc[j] = q[j] & 63;
            mn[j] = q[j + 4] & 63;
        } else {
            sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            mn[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
    (sc, mn)
}

/// The eight sub-block scales `ls - 32` of an IQ4_XS block, in sub-block order. `b` is the block (its first 8 bytes).
///
/// Twin of the vector route of `x86::iq4xs_scales16`:
/// * `scales_l[4]` is put in every dword. `n_k = scales_l[k] & 0xF` (sub-block `2k`) and `m_k = (scales_l[k] >> 4) & 0xF`
///   (sub-block `2k + 1`) are interleaved to bytes `[n0 m0 n1 m1 n2 m2 n3 m3]` and unpacked to 8 x i16;
/// * the high two bits of sub-block `ib` are `(scales_h >> 2*ib) & 3`. The shift is a multiply: `vpmulhuw(2*scales_h,
///   2^(15-2*ib)) = scales_h >> 2*ib`;
/// * `ls - 32 = (n | (h << 4)) - 32`.
pub fn iq4xs_scales(b: &[u8]) -> [i16; 8] {
    let sh = u16::from_le_bytes([b[2], b[3]]);
    let mut s = [0i16; 8];
    for k in 0..4 {
        let l = b[4 + k];
        let (n, m) = ((l & 0x0F) as i16, ((l >> 4) & 0x0F) as i16);
        s[2 * k] = (n | (mulhu_sh(sh, 4 * k) << 4)) - 32;
        s[2 * k + 1] = (m | (mulhu_sh(sh, 4 * k + 2) << 4)) - 32;
    }
    s
}

/// `vpmulhuw(2*scales_h, 2^(15-c)) & 3` for one lane, which is `(scales_h >> c) & 3` for `c` below 16.
#[inline]
fn mulhu_sh(sh: u16, c: usize) -> i16 {
    ((((sh as u32) << 1) * (1u32 << (15 - c))) >> 16 & 3) as i16
}

/// `vpmaddubsw` on one pair: `u8 x i8 + u8 x i8`, saturated to i16.
#[inline]
fn maddubs_pair(a0: u8, b0: i8, a1: u8, b1: i8) -> i16 {
    (a0 as i32 * b0 as i32 + a1 as i32 * b1 as i32).clamp(-32768, 32767) as i16
}

/// `vpsignb` on one byte: `a` with the sign of `b` (0 when `b` is 0; -128 stays -128).
#[inline]
fn sign_byte(a: i8, b: i8) -> i8 {
    if b > 0 {
        a
    } else if b < 0 {
        a.wrapping_neg()
    } else {
        0
    }
}

/// The 8-lane float accumulator's last sum (the engine's `hsum`): `((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7))`.
pub fn hsum8(a: [f32; 8]) -> f32 {
    let s = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    (s[0] + s[2]) + (s[1] + s[3])
}

/// The 4-lane float accumulator's last sum (`accm` in the engine's `dot_k45`): `(l0+l2) + (l1+l3)`.
pub fn hsum4(a: [f32; 4]) -> f32 {
    (a[0] + a[2]) + (a[1] + a[3])
}

/// Twin of `x86::dot_iq4xs`: one IQ4_XS row against the Q8_K activations of one token.
pub fn twin_iq4xs(row: &[u8], y: &[BlockQ8K], ya: &[[i8; QK]]) -> f32 {
    let mut acc = [0.0f32; 8];
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * BLOCK_BYTES_IQ4XS..(i + 1) * BLOCK_BYTES_IQ4XS];
        let d = yb.d * f16(b, 0);
        let ls = iq4xs_scales(b);
        let (mut s0, mut s1) = ([0i32; 8], [0i32; 8]);
        for ib in (0..8).step_by(2) {
            // 32 bytes of nibbles, the sub-blocks ib and ib + 1: `lo` = the low nibble of each byte, `hi` = the high one.
            let q = &b[8 + 16 * ib..8 + 16 * ib + 32];
            let mut lo = [0u8; 32];
            let mut hi = [0u8; 32];
            for j in 0..32 {
                lo[j] = q[j] & 0x0F;
                hi[j] = (q[j] >> 4) & 0x0F;
            }
            // Through the table, then the two blends: `va` is sub-block ib against y[32ib .. 32ib+32], `vb` is
            // sub-block ib + 1 against the 32 bytes after them.
            let (mut va, mut vb) = ([0i8; 32], [0i8; 32]);
            for j in 0..16 {
                va[j] = K[lo[j] as usize] as i8;
                va[16 + j] = K[hi[j] as usize] as i8;
                vb[j] = K[lo[16 + j] as usize] as i8;
                vb[16 + j] = K[hi[16 + j] as usize] as i8;
            }
            for (sub, v, s) in [(ib, &va, &mut s0), (ib + 1, &vb, &mut s1)] {
                let q8 = &yb.qs[32 * sub..32 * sub + 32];
                let qa = &ya[i][32 * sub..32 * sub + 32];
                let mut p = [0i16; 16];
                for pair in 0..16 {
                    let j = 2 * pair;
                    p[pair] = maddubs_pair(qa[j] as u8, sign_byte(v[j], q8[j]), qa[j + 1] as u8, sign_byte(v[j + 1], q8[j + 1]));
                }
                // `vpmaddwd(p, ls)`: each lane is two pair sums, times the scale of the sub-block.
                for l in 0..8 {
                    s[l] += ls[sub] as i32 * (p[2 * l] as i32 + p[2 * l + 1] as i32);
                }
            }
        }
        for l in 0..8 {
            acc[l] = d.mul_add((s0[l] + s1[l]) as f32, acc[l]);
        }
    }
    hsum8(acc)
}

/// Twin of `x86::dot_k45`: one Q4_K (`q5` false) or Q5_K (`q5` true) row against the Q8_K activations of one token.
pub fn twin_k45(row: &[u8], y: &[BlockQ8K], q5: bool) -> f32 {
    let bs = if q5 { BLOCK_BYTES_Q5K } else { BLOCK_BYTES_Q4K };
    let mut acc = [0.0f32; 8];
    let mut accm = [0.0f32; 4];
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * bs..(i + 1) * bs];
        let (sc, mn) = scales_k4(&b[4..16]);
        let d = yb.d * f16(b, 0);
        let dmin = -yb.d * f16(b, 2);
        // Min term, four lanes: `vpmaddwd(mins, pair sums)` gives lane s = mn[2s] * (bsums[4s] + bsums[4s+1]) +
        // mn[2s+1] * (bsums[4s+2] + bsums[4s+3]), the mins of sub-blocks 2s and 2s+1 with their activation sums.
        for s in 0..4 {
            let prod = mn[2 * s] as i32 * (yb.bsums[4 * s] as i32 + yb.bsums[4 * s + 1] as i32)
                + mn[2 * s + 1] as i32 * (yb.bsums[4 * s + 2] as i32 + yb.bsums[4 * s + 3] as i32);
            accm[s] = dmin.mul_add(prod as f32, accm[s]);
        }
        let (qh, qs) = if q5 { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
        let mut sumi = [0i32; 8];
        for j in 0..4 {
            for half in 0..2 {
                // `half` 0: the low nibbles of qs[32j .. 32j+32], the weights 64j .. 64j+32, scale sc[2j].
                // `half` 1: the high nibbles, the weights 64j+32 .. 64j+64, scale sc[2j+1].
                let mut nib = [0u8; 32];
                for l in 0..32 {
                    let byte = qs[32 * j + l];
                    nib[l] = if half == 0 { byte & 0x0F } else { byte >> 4 };
                    if q5 {
                        // The 5th bit of weight 64j + 32*half + l is bit 2j + half of qh[l], moved to bit 4.
                        nib[l] |= ((qh[l] >> (2 * j + half)) & 1) << 4;
                    }
                }
                let scale = sc[2 * j + half] as i32;
                let yv = &yb.qs[64 * j + 32 * half..64 * j + 32 * half + 32];
                let mut p = [0i16; 16];
                for pair in 0..16 {
                    let l = 2 * pair;
                    p[pair] = maddubs_pair(nib[l], yv[l], nib[l + 1], yv[l + 1]);
                }
                // `vpmaddwd(p, scale)`: lane l is the two pair sums of weights 4l .. 4l+3.
                for l in 0..8 {
                    sumi[l] += scale * (p[2 * l] as i32 + p[2 * l + 1] as i32);
                }
            }
        }
        for l in 0..8 {
            acc[l] = d.mul_add(sumi[l] as f32, acc[l]);
        }
    }
    hsum8(acc) + hsum4(accm)
}

/// The twin of the dot a weight type uses.
pub fn twin_dot(t: GgmlType, row: &[u8], y: &[BlockQ8K], ya: &[[i8; QK]]) -> f32 {
    match t {
        GgmlType::IQ4_XS => twin_iq4xs(row, y, ya),
        GgmlType::Q4_K => twin_k45(row, y, false),
        GgmlType::Q5_K => twin_k45(row, y, true),
        _ => panic!("cpudot: unsupported type {:?}", t as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_cpu::{dot, dot_a, dot_ref, quantize_q8k};

    fn rng(s: &mut u64) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 16) as u32
    }

    /// Random bytes; the f16 scales are kept in [0.001, 0.031] (random f16 bits give NaN and denormals, which
    /// change what a timing means and what a difference is).
    fn make_row(t: GgmlType, n: usize, s: &mut u64) -> Vec<u8> {
        let mut v: Vec<u8> = (0..t.row_bytes(n)).map(|_| rng(s) as u8).collect();
        let (bs, offs): (usize, &[usize]) = match t {
            GgmlType::Q4_K | GgmlType::Q5_K => (if t == GgmlType::Q5_K { 176 } else { 144 }, &[0, 2]),
            _ => (136, &[0]),
        };
        for b in 0..n / QK {
            for &o in offs {
                let h = 0x1400u16 + (rng(s) % 0x1800) as u16;
                v[b * bs + o..b * bs + o + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        v
    }

    fn quantize(x: &[f32]) -> (Vec<BlockQ8K>, Vec<[i8; QK]>, Vec<f32>) {
        let mut xq = vec![BlockQ8K::default(); x.len() / QK];
        quantize_q8k(x, &mut xq);
        let mut xa = Vec::new();
        for b in &xq {
            let mut a = [0i8; QK];
            for j in 0..QK {
                a[j] = b.qs[j].unsigned_abs() as i8;
            }
            xa.push(a);
        }
        let xd: Vec<f32> = (0..x.len()).map(|j| xq[j / QK].d * xq[j / QK].qs[j % QK] as f32).collect();
        (xq, xa, xd)
    }

    /// The straightforward reference: the engine's dequantiser, then the products and their sum in f64.
    fn float_reference(t: GgmlType, row: &[u8], xd: &[f32]) -> (f64, f64) {
        let mut w = vec![0.0f32; xd.len()];
        quant::dequant_row(t, row, &mut w);
        let abs: f64 = w.iter().zip(xd).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
        (w.iter().zip(xd).map(|(a, b)| *a as f64 * *b as f64).sum(), abs)
    }

    /// `|a - b| <= 2^-19 * (sum of |w * x|) + 1e-6`: about 16 float32 ulps of the size of the terms.
    const TOL_REL: f64 = 1.0 / 524288.0;

    #[test]
    fn unset_empty_or_unknown_selects_the_engine() {
        assert_eq!(select(None), None, "unset");
        assert_eq!(select(Some(OsStr::new(""))), None, "empty");
        for bad in ["bogus", "int", "int88", "avx2", "engine", "none", " ", "off", "0"] {
            assert_eq!(select(Some(OsStr::new(bad))), None, "{bad:?}");
        }
        assert_eq!(select(Some(OsStr::new("int8"))), Some(Kernel::Int8));
        assert_eq!(select(Some(OsStr::new("ntload"))), Some(Kernel::Ntload));
        assert_eq!(select(Some(OsStr::new("rows"))), Some(Kernel::Rows));
        assert_eq!(select(Some(OsStr::new("hidden"))), Some(Kernel::Hidden));
        // cmd's trailing space and a name in capitals are forgiven.
        assert_eq!(select(Some(OsStr::new("int8 "))), Some(Kernel::Int8));
        assert_eq!(select(Some(OsStr::new(" INT8"))), Some(Kernel::Int8));
    }

    #[test]
    fn process_selection_is_the_engine_while_the_variable_is_unset() {
        if std::env::var_os("QWEN4_CPU_DOT").is_some() {
            eprintln!("QWEN4_CPU_DOT is set in this environment: the unset case cannot be observed here");
            return;
        }
        assert_eq!(std::env::var_os("QWEN4_CPU_DOT"), None);
        assert_eq!(selected(), None);
        assert_eq!(selected(), None, "the same answer a second time");
    }

    /// The engine's own scale formula (`dot_ref`, qwen4_cpu.rs:123), to compare the twin's route against.
    fn engine_ls(b: &[u8], ib: usize) -> i32 {
        let sh = u16::from_le_bytes([b[2], b[3]]);
        ((((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4)) - 32
    }

    #[test]
    fn iq4xs_scales_twin_equals_the_engine_formula() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut b = [0u8; 8];
        let mut cases = 0u64;
        let check = |b: &[u8; 8], cases: &mut u64| {
            let got = iq4xs_scales(b);
            for ib in 0..8 {
                assert_eq!(got[ib] as i32, engine_ls(b, ib), "header {b:02x?}, sub-block {ib}");
            }
            *cases += 1;
        };
        // The nibble comes from scales_l and the two bits from scales_h: disjoint bits, so each side is run
        // exhaustive with the other at a few values. First every scales_h.
        for sh in 0..=u16::MAX {
            for k in 0..4 {
                for &l in &[0x00, 0x0F, 0xF0, 0xFF, 0x5A] {
                    b = [0; 8];
                    b[2..4].copy_from_slice(&sh.to_le_bytes());
                    b[4 + k] = l;
                    check(&b, &mut cases);
                }
            }
        }
        // Then every scales_l byte in every position.
        for k in 0..4 {
            for l in 0..=u8::MAX {
                for sh in [0x0000, 0xFFFF, 0x5555, 0xAAAA, 0x1234, 0xABCD, 0x8001, 0x7FFE, (l as u16) << 8 | l as u16] {
                    b = [0; 8];
                    b[2..4].copy_from_slice(&sh.to_le_bytes());
                    b[4 + k] = l;
                    check(&b, &mut cases);
                }
            }
        }
        // Random headers on top.
        for _ in 0..1_000_000 {
            for v in b.iter_mut() {
                *v = rng(&mut s) as u8;
            }
            check(&b, &mut cases);
        }
        eprintln!("iq4xs_scales: {cases} headers agree with the engine's formula");
    }

    #[test]
    fn twins_match_the_float_reference() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let types = [(GgmlType::IQ4_XS, false), (GgmlType::Q4_K, false), (GgmlType::Q5_K, true)];
        let mut worst = 0.0f64;
        let mut count = 0;
        for n in [512usize, 2048] {
            for &(t, q5) in &types {
                for amp in [1.0f32, 4.0] {
                    let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * amp).collect();
                    let (xq, xa, xd) = quantize(&x);
                    for _ in 0..12 {
                        let row = make_row(t, n, &mut s);
                        let (want, abs) = float_reference(t, &row, &xd);
                        let got = if q5 { twin_k45(&row, &xq, true) } else { twin_dot(t, &row, &xq, &xa) };
                        let tol = TOL_REL * abs + 1e-6;
                        let err = (got as f64 - want).abs();
                        assert!(err <= tol, "{:?} n {} amp {}: twin {} reference {} |diff| {} > {}", t as u32, n, amp, got, want, err, tol);
                        worst = worst.max(err / (abs + 1e-300));
                        count += 1;
                    }
                }
            }
        }
        eprintln!("twins against the float reference: {count} dots, largest |diff| / sum|w*x| = {:.3e} (limit {:.3e})", worst, TOL_REL);
    }

    #[test]
    fn twins_match_the_engine_dot_within_rounding() {
        // The twins keep the AVX2 kernel's lanes; the engine's dot on a host without AVX2 is the scalar `dot_ref`,
        // which groups and rounds differently. Both must agree to rounding.
        let mut s = 0x51ed_270b_1234_5678u64;
        let types = [(GgmlType::IQ4_XS, false), (GgmlType::Q4_K, false), (GgmlType::Q5_K, true)];
        for n in [512usize, 2048] {
            for &(t, q5) in &types {
                let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();
                let (xq, xa, xd) = quantize(&x);
                for _ in 0..16 {
                    let row = make_row(t, n, &mut s);
                    let (_, abs) = float_reference(t, &row, &xd);
                    let got = twin_dot(t, &row, &xq, &xa);
                    let a = if q5 { dot(t, &row, &xq) } else { dot_a(t, &row, &xq, &xa) };
                    let r = dot_ref(t, &row, &xq);
                    let tol = TOL_REL * abs + 1e-6;
                    assert!((got - a).abs() as f64 <= tol, "{:?} n {}: twin {} engine {} |diff| {} > {}", t as u32, n, got, a, (got - a).abs(), tol);
                    assert!((got - r).abs() as f64 <= tol, "{:?} n {}: twin {} dot_ref {} |diff| {} > {}", t as u32, n, got, r, (got - r).abs(), tol);
                }
            }
        }
    }

    /// Why the twins use the engine's form `|y| x sign(v, y)` and not the bias form `maddubs(v + 128, y)`: with the
    /// bias the 16-bit lanes of `vpmaddubsw` saturate on ordinary data, which changes the result.
    #[test]
    fn the_bias_form_saturates_and_the_sign_form_does_not() {
        let mut s = 0xabcd_ef01_2345_6789u64;
        let n = 2048;
        let (mut pairs, mut biased_saturated, mut biased_wrong, mut sign_max) = (0u64, 0u64, 0u64, 0i32);
        for _ in 0..64 {
            let row = make_row(GgmlType::IQ4_XS, n, &mut s);
            let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();
            let (xq, xa, _) = quantize(&x);
            for (i, yb) in xq.iter().enumerate() {
                let b = &row[i * 136..(i + 1) * 136];
                for ib in 0..8 {
                    // One lane of `vpmaddubsw` is a pair: weights 32ib + 2p and 32ib + 2p + 1 with their activations
                    // (here the low nibbles of the sub-block).
                    for p in 0..8 {
                        let (j0, j1) = (2 * p, 2 * p + 1);
                        let q = &b[8 + 16 * ib..8 + 16 * ib + 16];
                        let (v0, v1) = (K[(q[j0] & 0xF) as usize] as i32, K[(q[j1] & 0xF) as usize] as i32);
                        let (y0, y1) = (yb.qs[32 * ib + j0] as i32, yb.qs[32 * ib + j1] as i32);
                        pairs += 1;
                        let exact = v0 * y0 + v1 * y1;
                        let biased = (v0 + 128) * y0 + (v1 + 128) * y1;
                        if !(-32768..=32767).contains(&biased) {
                            biased_saturated += 1;
                        }
                        // The correction the bias form would apply: 128 x the signed sum of the pair's activations.
                        let corrected = biased.clamp(-32768, 32767) - 128 * (y0 + y1);
                        if corrected != exact {
                            biased_wrong += 1;
                        }
                        sign_max = sign_max.max(xa[i][32 * ib + j0] as i32 * v0.abs() + xa[i][32 * ib + j1] as i32 * v1.abs());
                    }
                }
            }
        }
        assert!(biased_wrong > 0, "the bias form was expected to change results");
        assert_eq!(biased_saturated, biased_wrong, "a saturated lane is a changed lane: nothing else can differ");
        assert!(sign_max <= 2 * 127 * 127, "the sign form's lane is at most 127 x 127 + 127 x 127 = 32258, inside i16");
        eprintln!(
            "IQ4_XS lanes: {pairs}; with the bias 128, {biased_saturated} saturate and give another result; \
             the sign form's largest lane is {sign_max} (limit 32258)"
        );
    }
}
