//! Faster dot products for the experts the hybrid MoE computes on the CPU (issue 81), behind `QWEN4_CPU_DOT`.
//!
//! The engine's kernel (`qwen4_cpu::avx`) is already an int8 kernel: the 4-bit weights go through a byte shuffle,
//! the products through `vpmaddubsw` and `vpmaddwd`. This module is the same arithmetic with fewer operations, and
//! two other splits of the work. Every kernel keeps the engine's integer groups and its order of float operations,
//! so an output is meant to be identical bit for bit to the engine's; `--cpu-dot-check` compares each kernel on its
//! own and, where the candidates run as hardware instructions, passes only an identical result.
//!
//! Layers:
//! * selection: `select` (a pure function of the variable's value) and `selected` (reads it once a process);
//! * scalar twins (`twin_*`), on every target: the same algebra as the vector kernels as plain scalar code, vector
//!   lanes kept, with the `i16` saturation of `vpmaddubsw`. The tests of the arithmetic run on them;
//! * `x86` (`target_arch = "x86_64"` only): the vector kernels, run inside `kernel_entry`, whose attribute is
//!   `#[target_feature(enable = "avx2,fma")]`. A plain `cargo build --release` compiles for the baseline (SSE2)
//!   target, so a `cfg(target_feature = "avx2")` would leave them out of the binary;
//! * `moe`: the engine's `moe` for one kernel; `cpu_dot_check`: the PC's `--cpu-dot-check`.
//!
//! Handoff, with the block layouts: `docs/handoffs/issue81-cpudot.md`. The engine's order of accumulation is that of
//! the twins and the kernels (`twin_iq4xs`, `twin_k45`, `kernel_iq4xs`, `kernel_k45`), read from `qwen4_cpu.rs`.

use crate::qwen4_cpu::{abs_blocks, quantize_q8k, BlockQ8K, CpuExpert, Scratch, SpinPool, QK};
use crate::quant::{self, GgmlType};
use std::ffi::OsStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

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
                "[cpudot] QWEN4_CPU_DOT={:?} is empty or is not a kernel of this build ({:?}): the engine's kernel",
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

/// The two scale bits that lane `k` (below 4) takes from the low byte of a word: on bit 4, as `16 * h`. The vector
/// route: `vpmullw` by `256 >> 2k` moves them to bits 8 and 9, `vpsrlw` 4 and `vpand` 0x30 keep them. All in the 16
/// bits of a lane, as the instructions compute it.
#[inline]
#[cfg(test)]
fn field16(lo: u16, k: usize) -> i16 {
    ((lo.wrapping_mul(256 >> (2 * k)) >> 4) & 0x30) as i16
}

/// The eight sub-block scales `ls - 32` of an IQ4_XS block, in sub-block order. `b` is the block (its first 8 bytes).
///
/// Twin of the vector route `scale_vec`:
/// * `scales_l[4]` is put in every dword. `n_k = scales_l[k] & 0xF` (sub-block `2k`) and `m_k = (scales_l[k] >> 4) & 0xF`
///   (sub-block `2k + 1`) are interleaved to bytes `[n0 m0 n1 m1 n2 m2 n3 m3]` and unpacked to 8 x i16;
/// * sub-blocks 0..4 take their high two bits from the low byte of `scales_h`, sub-blocks 4..8 from its high byte
///   (`vpsrlw` 8), each as `field16`; the low 64 bits of the two are put side by side (`vpunpcklqdq`), so sub-block
///   `ib` is lane `ib`;
/// * `ls - 32 = (n | (16 * h)) - 32`.
#[cfg(test)]
pub fn iq4xs_scales(b: &[u8]) -> [i16; 8] {
    let sh = u16::from_le_bytes([b[2], b[3]]);
    let mut s = [0i16; 8];
    for ib in 0..8 {
        let n = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) as i16;
        let byte = if ib < 4 { sh & 0xFF } else { sh >> 8 };
        s[ib] = (n | field16(byte, ib % 4)) - 32;
    }
    s
}

/// `vpmaddubsw` on one pair: `u8 x i8 + u8 x i8`, saturated to i16.
#[inline]
#[cfg(test)]
fn maddubs_pair(a0: u8, b0: i8, a1: u8, b1: i8) -> i16 {
    (a0 as i32 * b0 as i32 + a1 as i32 * b1 as i32).clamp(-32768, 32767) as i16
}

/// `vpsignb` on one byte: `a` with the sign of `b` (0 when `b` is 0; -128 stays -128).
#[inline]
#[cfg(test)]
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
#[cfg(test)]
pub fn hsum8(a: [f32; 8]) -> f32 {
    let s = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    (s[0] + s[2]) + (s[1] + s[3])
}

/// The 4-lane float accumulator's last sum (`accm` in the engine's `dot_k45`): `(l0+l2) + (l1+l3)`.
#[cfg(test)]
pub fn hsum4(a: [f32; 4]) -> f32 {
    (a[0] + a[2]) + (a[1] + a[3])
}

/// Twin of `x86::dot_iq4xs`: one IQ4_XS row against the Q8_K activations of one token.
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
pub fn twin_dot(t: GgmlType, row: &[u8], y: &[BlockQ8K], ya: &[[i8; QK]]) -> f32 {
    match t {
        GgmlType::IQ4_XS => twin_iq4xs(row, y, ya),
        GgmlType::Q4_K => twin_k45(row, y, false),
        GgmlType::Q5_K => twin_k45(row, y, true),
        _ => panic!("cpudot: unsupported type {:?}", t as u32),
    }
}

// ---------------------------------------------------------------- the instructions the kernels are written in

/// The 256-bit instructions the kernels use. Two providers give them: `x86::X86`, the intrinsics, and `Soft`, the
/// same instructions as scalar code on every target. The kernel source is one text for both, so it runs under `Soft`
/// in the tests on a machine without AVX2, and under `X86` in the engine.
trait Isa: Copy {
    /// Integer lanes: 32 x u8, 16 x i16 or 8 x i32, little-endian.
    type I: Copy;
    /// 8 x f32.
    type F: Copy;

    unsafe fn zero(self) -> Self::I;
    /// 32 bytes, any alignment.
    unsafe fn load(self, p: *const u8) -> Self::I;
    /// 16 bytes into the low half; the high half is zero.
    unsafe fn load16(self, p: *const u8) -> Self::I;
    /// The low half in both halves.
    unsafe fn dup_low(self, a: Self::I) -> Self::I;
    unsafe fn store(self, a: Self::I, p: *mut u8);
    unsafe fn splat_i8(self, v: i8) -> Self::I;
    unsafe fn splat_u16(self, v: u16) -> Self::I;
    unsafe fn splat_u32(self, v: u32) -> Self::I;
    unsafe fn and(self, a: Self::I, b: Self::I) -> Self::I;
    unsafe fn or(self, a: Self::I, b: Self::I) -> Self::I;
    unsafe fn add32(self, a: Self::I, b: Self::I) -> Self::I;
    unsafe fn add16(self, a: Self::I, b: Self::I) -> Self::I;
    unsafe fn sub16(self, a: Self::I, b: Self::I) -> Self::I;
    /// Every 16-bit lane to the right by `N` (0 to 15), zeros in.
    unsafe fn srli16<const N: i32>(self, a: Self::I) -> Self::I;
    /// Every 16-bit lane to the left by `N` (0 to 15).
    unsafe fn slli16<const N: i32>(self, a: Self::I) -> Self::I;
    /// Every 64-bit lane to the right by `N` (0 to 63), zeros in.
    unsafe fn srli64<const N: i32>(self, a: Self::I) -> Self::I;
    /// `vpshufb`: in each 128-bit half, byte i is `table[idx[i] & 0x0F]` of the same half, or 0 when bit 7 of
    /// `idx[i]` is set.
    unsafe fn shuffle8(self, table: Self::I, idx: Self::I) -> Self::I;
    /// `vpmaddubsw`: `sat16(a_u8[2i] * b_i8[2i] + a_u8[2i+1] * b_i8[2i+1])`, 16 x i16.
    unsafe fn maddubs(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vpmaddwd`: `a_i16[2i] * b_i16[2i] + a_i16[2i+1] * b_i16[2i+1]`, 8 x i32.
    unsafe fn madd(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vpsignb`: each byte of `a` with the sign of `b` (0 where `b` is 0).
    unsafe fn sign8(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vperm2i128 a, b, 0x20`: the low half of `a` below the low half of `b`.
    unsafe fn join_lo(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vpunpcklbw`: in each 128-bit half, the low 8 bytes interleaved: a0 b0 a1 b1 ... a7 b7.
    unsafe fn unpacklo8(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vpunpcklqdq`: in each 128-bit half, the low 64 bits of `a` then the low 64 bits of `b` (four 16-bit lanes each).
    unsafe fn unpacklo64(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vpmullw`: the low 16 bits of each i16 x i16 product.
    unsafe fn mullo16(self, a: Self::I, b: Self::I) -> Self::I;
    /// `vpermq`: 64-bit lane i of the result is 64-bit lane `(SEL >> 2i) & 3` of `a`.
    unsafe fn permute_q<const SEL: i32>(self, a: Self::I) -> Self::I;
    /// `vpmovzxbw`: the low 16 bytes, zero-extended to 16 x i16.
    unsafe fn cvtepu8_epi16(self, a: Self::I) -> Self::I;

    unsafe fn zero_f(self) -> Self::F;
    unsafe fn splat_f32(self, v: f32) -> Self::F;
    /// `vcvtdq2ps`: each i32 lane to f32, the current rounding mode (nearest even).
    unsafe fn cvt_i32_f32(self, a: Self::I) -> Self::F;
    /// `vfmadd231ps`: `a * b + c`, one rounding.
    unsafe fn fmadd(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    /// The engine's `hsum` (qwen4_cpu.rs:216): `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`.
    unsafe fn hsum8(self, a: Self::F) -> f32;

    /// A hint: bring the line of `p` towards the caches. `far` is for the rows after the current work item, which
    /// should not displace what the caches hold now. It changes no result.
    unsafe fn prefetch(self, p: *const u8, far: bool);
}

#[derive(Clone, Copy)]
#[cfg(not(target_arch = "x86_64"))]
struct Vi([u8; 32]);
#[derive(Clone, Copy)]
#[cfg(not(target_arch = "x86_64"))]
struct Vf([f32; 8]);

/// The instructions as scalar code, on every target. Each one is written from the instruction's definition in the
/// Intel manual (the pages of the SDM's "Operation" sections), not from what the kernels need.
#[derive(Clone, Copy)]
#[cfg(not(target_arch = "x86_64"))]
pub struct Soft;

#[inline(always)]
#[cfg(not(target_arch = "x86_64"))]
fn sat16(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}

#[cfg(not(target_arch = "x86_64"))]
impl Vi {
    #[inline(always)]
    fn w(self) -> [u16; 16] {
        let mut o = [0u16; 16];
        for i in 0..16 {
            o[i] = u16::from_le_bytes([self.0[2 * i], self.0[2 * i + 1]]);
        }
        o
    }
    #[inline(always)]
    fn from_w(v: &[u16; 16]) -> Vi {
        let mut o = [0u8; 32];
        for i in 0..16 {
            o[2 * i..2 * i + 2].copy_from_slice(&v[i].to_le_bytes());
        }
        Vi(o)
    }
    #[inline(always)]
    fn d(self) -> [i32; 8] {
        let mut o = [0i32; 8];
        for i in 0..8 {
            o[i] = i32::from_le_bytes(self.0[4 * i..4 * i + 4].try_into().unwrap());
        }
        o
    }
    #[inline(always)]
    fn from_d(v: &[i32; 8]) -> Vi {
        let mut o = [0u8; 32];
        for i in 0..8 {
            o[4 * i..4 * i + 4].copy_from_slice(&v[i].to_le_bytes());
        }
        Vi(o)
    }
    #[inline(always)]
    fn q(self) -> [u64; 4] {
        let mut o = [0u64; 4];
        for i in 0..4 {
            o[i] = u64::from_le_bytes(self.0[8 * i..8 * i + 8].try_into().unwrap());
        }
        o
    }
    #[inline(always)]
    fn from_q(v: &[u64; 4]) -> Vi {
        let mut o = [0u8; 32];
        for i in 0..4 {
            o[8 * i..8 * i + 8].copy_from_slice(&v[i].to_le_bytes());
        }
        Vi(o)
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl Isa for Soft {
    type I = Vi;
    type F = Vf;

    #[inline(always)]
    unsafe fn zero(self) -> Vi {
        Vi([0; 32])
    }
    #[inline(always)]
    unsafe fn load(self, p: *const u8) -> Vi {
        let mut v = [0u8; 32];
        std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 32);
        Vi(v)
    }
    #[inline(always)]
    unsafe fn load16(self, p: *const u8) -> Vi {
        let mut v = [0u8; 32];
        std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 16);
        Vi(v)
    }
    #[inline(always)]
    unsafe fn dup_low(self, a: Vi) -> Vi {
        let mut v = a;
        v.0[16..].copy_from_slice(&a.0[..16]);
        v
    }
    #[inline(always)]
    unsafe fn store(self, a: Vi, p: *mut u8) {
        std::ptr::copy_nonoverlapping(a.0.as_ptr(), p, 32);
    }
    #[inline(always)]
    unsafe fn splat_i8(self, v: i8) -> Vi {
        Vi([v as u8; 32])
    }
    #[inline(always)]
    unsafe fn splat_u16(self, v: u16) -> Vi {
        Vi::from_w(&[v; 16])
    }
    #[inline(always)]
    unsafe fn splat_u32(self, v: u32) -> Vi {
        Vi::from_d(&[v as i32; 8])
    }
    #[inline(always)]
    unsafe fn and(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u8; 32];
        for i in 0..32 {
            v[i] = a.0[i] & b.0[i];
        }
        Vi(v)
    }
    #[inline(always)]
    unsafe fn or(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u8; 32];
        for i in 0..32 {
            v[i] = a.0[i] | b.0[i];
        }
        Vi(v)
    }
    #[inline(always)]
    unsafe fn add32(self, a: Vi, b: Vi) -> Vi {
        let (a, b) = (a.d(), b.d());
        let mut v = [0i32; 8];
        for i in 0..8 {
            v[i] = a[i].wrapping_add(b[i]);
        }
        Vi::from_d(&v)
    }
    #[inline(always)]
    unsafe fn add16(self, a: Vi, b: Vi) -> Vi {
        let (a, b) = (a.w(), b.w());
        let mut v = [0u16; 16];
        for i in 0..16 {
            v[i] = a[i].wrapping_add(b[i]);
        }
        Vi::from_w(&v)
    }
    #[inline(always)]
    unsafe fn sub16(self, a: Vi, b: Vi) -> Vi {
        let (a, b) = (a.w(), b.w());
        let mut v = [0u16; 16];
        for i in 0..16 {
            v[i] = a[i].wrapping_sub(b[i]);
        }
        Vi::from_w(&v)
    }
    #[inline(always)]
    unsafe fn srli16<const N: i32>(self, a: Vi) -> Vi {
        let mut v = a.w();
        for x in v.iter_mut() {
            *x = if (0..16).contains(&N) { *x >> N as u32 } else { 0 };
        }
        Vi::from_w(&v)
    }
    #[inline(always)]
    unsafe fn slli16<const N: i32>(self, a: Vi) -> Vi {
        let mut v = a.w();
        for x in v.iter_mut() {
            *x = if (0..16).contains(&N) { *x << N as u32 } else { 0 };
        }
        Vi::from_w(&v)
    }
    #[inline(always)]
    unsafe fn srli64<const N: i32>(self, a: Vi) -> Vi {
        let mut v = a.q();
        for x in v.iter_mut() {
            *x = if (0..64).contains(&N) { *x >> N as u32 } else { 0 };
        }
        Vi::from_q(&v)
    }
    #[inline(always)]
    unsafe fn shuffle8(self, table: Vi, idx: Vi) -> Vi {
        let mut v = [0u8; 32];
        for half in 0..2 {
            for i in 0..16 {
                let c = idx.0[16 * half + i];
                v[16 * half + i] = if c & 0x80 != 0 { 0 } else { table.0[16 * half + (c & 0x0F) as usize] };
            }
        }
        Vi(v)
    }
    #[inline(always)]
    unsafe fn maddubs(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u16; 16];
        for i in 0..16 {
            let (a0, a1) = (a.0[2 * i] as i32, a.0[2 * i + 1] as i32);
            let (b0, b1) = (b.0[2 * i] as i8 as i32, b.0[2 * i + 1] as i8 as i32);
            v[i] = sat16(a0 * b0 + a1 * b1) as u16;
        }
        Vi::from_w(&v)
    }
    #[inline(always)]
    unsafe fn madd(self, a: Vi, b: Vi) -> Vi {
        let (a, b) = (a.w(), b.w());
        let mut v = [0i32; 8];
        for i in 0..8 {
            v[i] = (a[2 * i] as i16 as i32).wrapping_mul(b[2 * i] as i16 as i32)
                .wrapping_add((a[2 * i + 1] as i16 as i32).wrapping_mul(b[2 * i + 1] as i16 as i32));
        }
        Vi::from_d(&v)
    }
    #[inline(always)]
    unsafe fn sign8(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u8; 32];
        for i in 0..32 {
            let (a, b) = (a.0[i] as i8, b.0[i] as i8);
            v[i] = if b > 0 { a } else if b < 0 { a.wrapping_neg() } else { 0 } as u8;
        }
        Vi(v)
    }
    #[inline(always)]
    unsafe fn join_lo(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u8; 32];
        v[..16].copy_from_slice(&a.0[..16]);
        v[16..].copy_from_slice(&b.0[..16]);
        Vi(v)
    }
    #[inline(always)]
    unsafe fn unpacklo8(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u8; 32];
        for half in 0..2 {
            for i in 0..8 {
                v[16 * half + 2 * i] = a.0[16 * half + i];
                v[16 * half + 2 * i + 1] = b.0[16 * half + i];
            }
        }
        Vi(v)
    }
    #[inline(always)]
    unsafe fn unpacklo64(self, a: Vi, b: Vi) -> Vi {
        let mut v = [0u8; 32];
        for half in 0..2 {
            v[16 * half..16 * half + 8].copy_from_slice(&a.0[16 * half..16 * half + 8]);
            v[16 * half + 8..16 * half + 16].copy_from_slice(&b.0[16 * half..16 * half + 8]);
        }
        Vi(v)
    }
    #[inline(always)]
    unsafe fn permute_q<const SEL: i32>(self, a: Vi) -> Vi {
        let (a, mut v) = (a.q(), [0u64; 4]);
        for i in 0..4 {
            v[i] = a[((SEL >> (2 * i)) & 3) as usize];
        }
        Vi::from_q(&v)
    }
    #[inline(always)]
    unsafe fn mullo16(self, a: Vi, b: Vi) -> Vi {
        let (a, b) = (a.w(), b.w());
        let mut v = [0u16; 16];
        for i in 0..16 {
            v[i] = a[i].wrapping_mul(b[i]);
        }
        Vi::from_w(&v)
    }
    #[inline(always)]
    unsafe fn cvtepu8_epi16(self, a: Vi) -> Vi {
        let mut v = [0u16; 16];
        for i in 0..16 {
            v[i] = a.0[i] as u16;
        }
        Vi::from_w(&v)
    }

    #[inline(always)]
    unsafe fn zero_f(self) -> Vf {
        Vf([0.0; 8])
    }
    #[inline(always)]
    unsafe fn splat_f32(self, v: f32) -> Vf {
        Vf([v; 8])
    }
    #[inline(always)]
    unsafe fn cvt_i32_f32(self, a: Vi) -> Vf {
        let a = a.d();
        let mut v = [0f32; 8];
        for i in 0..8 {
            v[i] = a[i] as f32;
        }
        Vf(v)
    }
    #[inline(always)]
    unsafe fn fmadd(self, a: Vf, b: Vf, c: Vf) -> Vf {
        let mut v = [0f32; 8];
        for i in 0..8 {
            v[i] = a.0[i].mul_add(b.0[i], c.0[i]);
        }
        Vf(v)
    }
    #[inline(always)]
    unsafe fn hsum8(self, a: Vf) -> f32 {
        hsum8(a.0)
    }
    #[inline(always)]
    unsafe fn prefetch(self, _p: *const u8, _far: bool) {}
}

/// The instructions as the AVX2, FMA and SSE intrinsics: each method is one intrinsic, or the two that the 128-bit
/// form of a 256-bit instruction needs. The immediates are the methods' own const parameters, in the turbofish form
/// that Rust 1.94 and 1.100 both accept (checked for the Windows target with both).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Isa;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct X86;

    impl Isa for X86 {
        type I = __m256i;
        type F = __m256;

        #[inline(always)]
        unsafe fn zero(self) -> __m256i {
            _mm256_setzero_si256()
        }
        #[inline(always)]
        unsafe fn load(self, p: *const u8) -> __m256i {
            _mm256_loadu_si256(p as *const __m256i)
        }
        #[inline(always)]
        unsafe fn load16(self, p: *const u8) -> __m256i {
            _mm256_set_m128i(_mm_setzero_si128(), _mm_loadu_si128(p as *const __m128i))
        }
        #[inline(always)]
        unsafe fn dup_low(self, a: __m256i) -> __m256i {
            _mm256_permute2x128_si256::<0>(a, a)
        }
        #[inline(always)]
        unsafe fn store(self, a: __m256i, p: *mut u8) {
            _mm256_storeu_si256(p as *mut __m256i, a)
        }
        #[inline(always)]
        unsafe fn splat_i8(self, v: i8) -> __m256i {
            _mm256_set1_epi8(v)
        }
        #[inline(always)]
        unsafe fn splat_u16(self, v: u16) -> __m256i {
            _mm256_set1_epi16(v as i16)
        }
        #[inline(always)]
        unsafe fn splat_u32(self, v: u32) -> __m256i {
            _mm256_set1_epi32(v as i32)
        }
        #[inline(always)]
        unsafe fn and(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_and_si256(a, b)
        }
        #[inline(always)]
        unsafe fn or(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_or_si256(a, b)
        }
        #[inline(always)]
        unsafe fn add32(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_add_epi32(a, b)
        }
        #[inline(always)]
        unsafe fn add16(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_add_epi16(a, b)
        }
        #[inline(always)]
        unsafe fn sub16(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_sub_epi16(a, b)
        }
        #[inline(always)]
        unsafe fn srli16<const N: i32>(self, a: __m256i) -> __m256i {
            _mm256_srli_epi16::<N>(a)
        }
        #[inline(always)]
        unsafe fn slli16<const N: i32>(self, a: __m256i) -> __m256i {
            _mm256_slli_epi16::<N>(a)
        }
        #[inline(always)]
        unsafe fn srli64<const N: i32>(self, a: __m256i) -> __m256i {
            _mm256_srli_epi64::<N>(a)
        }
        #[inline(always)]
        unsafe fn shuffle8(self, table: __m256i, idx: __m256i) -> __m256i {
            _mm256_shuffle_epi8(table, idx)
        }
        #[inline(always)]
        unsafe fn maddubs(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_maddubs_epi16(a, b)
        }
        #[inline(always)]
        unsafe fn madd(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_madd_epi16(a, b)
        }
        #[inline(always)]
        unsafe fn sign8(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_sign_epi8(a, b)
        }
        #[inline(always)]
        unsafe fn join_lo(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_permute2x128_si256::<0x20>(a, b)
        }
        #[inline(always)]
        unsafe fn unpacklo8(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_unpacklo_epi8(a, b)
        }
        #[inline(always)]
        unsafe fn unpacklo64(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_unpacklo_epi64(a, b)
        }
        #[inline(always)]
        unsafe fn permute_q<const SEL: i32>(self, a: __m256i) -> __m256i {
            _mm256_permute4x64_epi64::<SEL>(a)
        }
        #[inline(always)]
        unsafe fn mullo16(self, a: __m256i, b: __m256i) -> __m256i {
            _mm256_mullo_epi16(a, b)
        }
        #[inline(always)]
        unsafe fn cvtepu8_epi16(self, a: __m256i) -> __m256i {
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a))
        }

        #[inline(always)]
        unsafe fn zero_f(self) -> __m256 {
            _mm256_setzero_ps()
        }
        #[inline(always)]
        unsafe fn splat_f32(self, v: f32) -> __m256 {
            _mm256_set1_ps(v)
        }
        #[inline(always)]
        unsafe fn cvt_i32_f32(self, a: __m256i) -> __m256 {
            _mm256_cvtepi32_ps(a)
        }
        #[inline(always)]
        unsafe fn fmadd(self, a: __m256, b: __m256, c: __m256) -> __m256 {
            _mm256_fmadd_ps(a, b, c)
        }
        #[inline(always)]
        unsafe fn hsum8(self, v: __m256) -> f32 {
            let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_movehdup_ps(s));
            _mm_cvtss_f32(s)
        }
        #[inline(always)]
        unsafe fn prefetch(self, p: *const u8, far: bool) {
            // `prefetcht2` for the rows after this work item (the L2 and what lies behind it), `prefetcht0` for the
            // lines of the row being computed. `_mm_prefetch` takes a `*const i8` and an `i32` hint on Rust 1.94
            // and on 1.100.
            if far {
                _mm_prefetch(p as *const i8, _MM_HINT_T2);
            } else {
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
            }
        }
    }
}

// ---------------------------------------------------------------- the kernels

/// `vpmullw` factors of the IQ4_XS scale bits: lane k (below 4) gets `256 >> 2k` (`field16`).
#[rustfmt::skip]
const FIELD_MUL: [u16; 16] = [
    256, 64, 16, 4, 0, 0, 0, 0,
    256, 64, 16, 4, 0, 0, 0, 0,
];
/// `vpshufb` control for the activation sums of the K-quants: the pair sums sit in the even 16-bit lanes (words
/// 0, 2, 4, 6 of each half); the low four go to words 0..4, the rest is zeroed.
#[rustfmt::skip]
const Q8S_CTRL: [u8; 32] = [
    0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];
/// Blocks ahead of the current one whose weight lines `Ntload` prefetch.
const PREFETCH_BLOCKS: usize = 6;
/// Rows after the current work item whose first lines `Ntload` prefetch.
const PREFETCH_ROWS: usize = 4;

/// The eight IQ4_XS scales `ls - 32` of a block header `hb` as 16-bit lanes 0..8: the vector route that
/// `iq4xs_scales` writes as scalar code.
#[inline(always)]
unsafe fn scale_vec<S: Isa>(isa: S, hb: &[u8]) -> S::I {
    let (m0f, zero) = (isa.splat_i8(0x0F), isa.zero());
    // The nibbles: [n0 m0 n1 m1 n2 m2 n3 m3] as 8 x i16.
    let sl = isa.splat_u32(u32::from_le_bytes([hb[4], hb[5], hb[6], hb[7]]));
    let nlo = isa.and(sl, m0f);
    let nhi = isa.and(isa.srli16::<4>(sl), m0f);
    let n16 = isa.unpacklo8(isa.unpacklo8(nlo, nhi), zero);
    // `16 * h` of sub-blocks 0..4 from the low byte of scales_h, of sub-blocks 4..8 from its high byte.
    let field = |x| isa.and(isa.srli16::<4>(isa.mullo16(x, isa.load(FIELD_MUL.as_ptr() as *const u8))), isa.splat_u16(0x30));
    let sh = isa.splat_u16(u16::from_le_bytes([hb[2], hb[3]]));
    // The low quadword of each: lanes 0..4 from the low byte, lanes 4..8 from the high byte.
    let h = isa.unpacklo64(field(sh), field(isa.srli16::<8>(sh)));
    isa.sub16(isa.or(n16, h), isa.splat_u16(32))
}

/// One IQ4_XS row (256 * `nb` weights) against `T` tokens: `out[t] = row . y[t]`. `y[t]` is the first activation
/// block of token t and `ya[t]` the first of its `|q|` arrays. The arithmetic is `twin_iq4xs` for each token.
#[inline(always)]
unsafe fn kernel_iq4xs<S: Isa, const NT: bool, const T: usize>(
    isa: S,
    row: *const u8,
    nb: usize,
    y: [*const BlockQ8K; T],
    ya: [*const i8; T],
    out: &mut [f32],
) {
    let m0f = isa.splat_i8(0x0F);
    let values = isa.dup_low(isa.load16(K.as_ptr() as *const u8));
    let mut acc = [isa.zero_f(); T];
    for i in 0..nb {
        let b = row.add(i * BLOCK_BYTES_IQ4XS);
        if NT {
            // the weight bytes of a later block: 8 + 128 bytes, three lines
            for off in [8usize, 72, 136] {
                isa.prefetch((row as usize + (i + PREFETCH_BLOCKS) * BLOCK_BYTES_IQ4XS + off) as *const u8, false);
            }
        }
        let hb = std::slice::from_raw_parts(b, 8);
        // The eight scales `ls - 32` in lanes 0..8 (the route of `iq4xs_scales`), and in memory for the broadcasts.
        let mut ls_mem = [0u16; 16];
        isa.store(scale_vec(isa, hb), ls_mem.as_mut_ptr() as *mut u8);
        // Through a pointer the compiler cannot look through: a provider then reads each scale where it lies (one
        // broadcast from memory), instead of fishing the eight out into registers (seen in the assembly).
        let ls_ptr = std::hint::black_box(ls_mem.as_ptr());
        // Two sub-blocks at a time, the even one into `s0` and the odd one into `s1` (the engine's two chains).
        let (mut s0, mut s1) = ([isa.zero(); T], [isa.zero(); T]);
        for pair in 0..4 {
            for (ib, s) in [(2 * pair, &mut s0), (2 * pair + 1, &mut s1)] {
                // 16 bytes, sub-block ib. `lo` and `hi` are its nibbles; their low halves joined index the table,
                // so `v` is the sub-block's 32 weights in the order of their activations.
                let q = isa.load16(b.add(8 + 16 * ib));
                let v = isa.shuffle8(values, isa.join_lo(isa.and(q, m0f), isa.and(isa.srli16::<4>(q), m0f)));
                for t in 0..T {
                    let (q8, qa) = ((*y[t].add(i)).qs.as_ptr() as *const u8, (ya[t] as *const u8).add(i * QK));
                    let p = isa.maddubs(isa.load(qa.add(32 * ib)), isa.sign8(v, isa.load(q8.add(32 * ib))));
                    s[t] = isa.add32(s[t], isa.madd(p, isa.splat_u16(*ls_ptr.add(ib))));
                }
            }
        }
        for t in 0..T {
            let d = (*y[t].add(i)).d * f16(hb, 0);
            acc[t] = isa.fmadd(isa.splat_f32(d), isa.cvt_i32_f32(isa.add32(s0[t], s1[t])), acc[t]);
        }
    }
    for t in 0..T {
        out[t] = isa.hsum8(acc[t]);
    }
}

/// One Q4_K (`q5` false) or Q5_K (`q5` true) row (256 * `nb` weights) against `T` tokens; `y[t]` is the first
/// activation block of token t. The arithmetic is `twin_k45` for each token.
#[inline(always)]
unsafe fn kernel_k45<S: Isa, const NT: bool, const T: usize>(
    isa: S,
    row: *const u8,
    nb: usize,
    q5: bool,
    y: [*const BlockQ8K; T],
    out: &mut [f32],
) {
    let bs = if q5 { BLOCK_BYTES_Q5K } else { BLOCK_BYTES_Q4K };
    let m0f = isa.splat_i8(0x0F);
    let m10 = isa.splat_i8(0x10);
    let qctrl = isa.load(Q8S_CTRL.as_ptr() as *const u8);
    let mut acc = [isa.zero_f(); T];
    let mut accm = [isa.zero_f(); T];
    for i in 0..nb {
        let b = row.add(i * bs);
        if NT {
            for off in [16usize, 80, 144] {
                isa.prefetch((row as usize + (i + PREFETCH_BLOCKS) * bs + off) as *const u8, false);
            }
        }
        let hb = std::slice::from_raw_parts(b, 48);
        let (sc, mn) = scales_k4(&hb[4..16]);
        // The mins as 16 x i16: the first four in the low quadword of each half, the last four beside them
        // (`vpmovzxbw`, then `vpermq` 0x58), to pair with the layout of the pair sums below.
        let mut mn16 = [0u8; 32];
        mn16[..8].copy_from_slice(&mn);
        let mnv = isa.permute_q::<0x58>(isa.cvtepu8_epi16(isa.load(mn16.as_ptr())));
        // The scales as i16 in memory, for the broadcasts.
        let mut sc16 = [0u16; 16];
        for k in 0..8 {
            sc16[k] = sc[k] as u16;
        }
        let sc_ptr = std::hint::black_box(sc16.as_ptr());
        for t in 0..T {
            // Min term, four lanes among eight (the zeros do not change the sums): `vpsrlq` 16 puts each odd block
            // sum into the low half of its dword, `vpaddw` makes the pair sums in the even 16-bit lanes, `vpshufb`
            // keeps the low four of each half, `vpmaddwd` with the mins pairs them into [p0 p1 0 0 p2 p3 0 0].
            let yb = &*y[t].add(i);
            let bsum = isa.load(yb.bsums.as_ptr() as *const u8);
            let q8s = isa.shuffle8(isa.add16(bsum, isa.srli64::<16>(bsum)), qctrl);
            let dmin = -yb.d * f16(hb, 2);
            accm[t] = isa.fmadd(isa.splat_f32(dmin), isa.cvt_i32_f32(isa.madd(mnv, q8s)), accm[t]);
        }
        let (qs, qh) = if q5 { (b.add(48), b.add(16)) } else { (b.add(16), b) };
        let zero = isa.zero();
        let hbits = if q5 { isa.load(qh) } else { zero };
        let mut sumi = [zero; T];
        // Four groups of 64 weights, unrolled so that every shift amount is a literal, and a valid one: the 5th
        // bit of weight 64j + l (and of 64j + 32 + l) is bit 2j (then 2j + 1) of qh[l], and a 16-bit lane shift
        // moves it to bit 4 of its own byte: left by 4 - c while c <= 4, else right by c - 4.
        macro_rules! group {
            ($j:literal, $lo:ident, $ln:literal, $hi:ident, $hn:literal) => {{
                let bits = isa.load(qs.add(32 * $j));
                let mut lo = isa.and(bits, m0f);
                let mut hi = isa.and(isa.srli16::<4>(bits), m0f);
                if q5 {
                    macro_rules! bit4 {
                        (l, $n:literal) => {
                            isa.slli16::<$n>(hbits)
                        };
                        (r, $n:literal) => {
                            isa.srli16::<$n>(hbits)
                        };
                    }
                    lo = isa.or(lo, isa.and(bit4!($lo, $ln), m10));
                    hi = isa.or(hi, isa.and(bit4!($hi, $hn), m10));
                }
                for t in 0..T {
                    let q8 = (*y[t].add(i)).qs.as_ptr() as *const u8;
                    let pl = isa.maddubs(lo, isa.load(q8.add(64 * $j)));
                    let ph = isa.maddubs(hi, isa.load(q8.add(64 * $j + 32)));
                    let a = isa.madd(pl, isa.splat_u16(*sc_ptr.add(2 * $j)));
                    let c = isa.madd(ph, isa.splat_u16(*sc_ptr.add(2 * $j + 1)));
                    sumi[t] = isa.add32(sumi[t], isa.add32(a, c));
                }
            }};
        }
        // j, then the shifts for bits 2j and 2j + 1: left or right, by how much
        group!(0, l, 4, l, 3);
        group!(1, l, 2, l, 1);
        group!(2, l, 0, r, 1);
        group!(3, r, 2, r, 3);
        for t in 0..T {
            let d = (*y[t].add(i)).d * f16(hb, 0);
            acc[t] = isa.fmadd(isa.splat_f32(d), isa.cvt_i32_f32(sumi[t]), acc[t]);
        }
    }
    for t in 0..T {
        // The engine: `hsum(acc) + ((accm0 + accm2) + (accm1 + accm3))`; here the four lanes of `accm` are in
        // lanes 0, 1, 4, 5 and `hsum8` gives the same two sums.
        out[t] = isa.hsum8(acc[t]) + isa.hsum8(accm[t]);
    }
}

/// The kernel of a weight type for `T` tokens.
#[inline(always)]
unsafe fn kernel_dot<S: Isa, const NT: bool, const T: usize>(
    isa: S,
    t: GgmlType,
    row: &[u8],
    y: [&[BlockQ8K]; T],
    ya: [&[[i8; QK]]; T],
    out: &mut [f32],
) {
    let nb = y[0].len();
    let y = std::array::from_fn::<*const BlockQ8K, T, _>(|t| y[t].as_ptr());
    let ya = std::array::from_fn::<*const i8, T, _>(|t| ya[t].as_ptr() as *const i8);
    match t {
        GgmlType::IQ4_XS => kernel_iq4xs::<_, NT, T>(isa, row.as_ptr(), nb, y, ya, out),
        GgmlType::Q4_K => kernel_k45::<_, NT, T>(isa, row.as_ptr(), nb, false, y, out),
        GgmlType::Q5_K => kernel_k45::<_, NT, T>(isa, row.as_ptr(), nb, true, y, out),
        _ => panic!("cpudot: unsupported type {:?}", t as u32),
    }
}

/// Where the kernel runs on x86: one function with the target features. The intrinsics of `std` are inlined only
/// into a function that has them; in a plain function each one stays a call (seen in the emitted assembly). This
/// function stays out of line (one call a row-dot, as the engine's kernel functions); the kernel and the provider's
/// methods, all `#[inline(always)]`, are folded into it first, and the intrinsics follow.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_entry<const NT: bool, const T: usize>(
    t: GgmlType,
    row: &[u8],
    y: [&[BlockQ8K]; T],
    ya: [&[[i8; QK]]; T],
    out: &mut [f32],
) {
    kernel_dot::<x86::X86, NT, T>(x86::X86, t, row, y, ya, out)
}

/// Elsewhere the kernel runs under `Soft`.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn kernel_entry<const NT: bool, const T: usize>(
    t: GgmlType,
    row: &[u8],
    y: [&[BlockQ8K]; T],
    ya: [&[[i8; QK]]; T],
    out: &mut [f32],
) {
    kernel_dot::<Soft, NT, T>(Soft, t, row, y, ya, out)
}

/// Run `kernel_entry` through the compile-time switch for prefetching.
macro_rules! run_dot {
    ($nt:expr, $n:literal, $t:expr, $row:expr, [$($y:expr),+], [$($ya:expr),+], $out:expr) => {
        if $nt {
            unsafe { kernel_entry::<true, $n>($t, $row, [$($y),+], [$($ya),+], $out) }
        } else {
            unsafe { kernel_entry::<false, $n>($t, $row, [$($y),+], [$($ya),+], $out) }
        }
    };
}

/// The provider of this build: the intrinsics on x86_64, `Soft` elsewhere.
#[cfg(target_arch = "x86_64")]
type Provider = x86::X86;
#[cfg(not(target_arch = "x86_64"))]
type Provider = Soft;

/// The provider when this CPU has the instructions; `None` on an x86 without AVX2 and FMA.
fn provider() -> Option<Provider> {
    static P: OnceLock<bool> = OnceLock::new();
    let ok = *P.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            true
        }
    });
    #[cfg(target_arch = "x86_64")]
    {
        ok.then(|| x86::X86)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ok;
        Some(Soft)
    }
}

/// What computes the candidates here, for the log.
pub fn backend_name() -> &'static str {
    match provider() {
        #[cfg(target_arch = "x86_64")]
        Some(_) => "avx2 intrinsics",
        #[cfg(not(target_arch = "x86_64"))]
        Some(_) => "scalar emulation of the instructions (no x86 here)",
        None => "the engine's scalar kernel (no AVX2 and FMA on this CPU)",
    }
}

/// The dots of one weight row for 1, 2 or more tokens: `out[t] = row . y[t]`.
pub fn dot_tokens(k: Kernel, t: GgmlType, row: &[u8], y: &[&[BlockQ8K]], ya: &[&[[i8; QK]]], out: &mut [f32]) {
    debug_assert!(y.len() == ya.len() && y.len() <= out.len());
    // on an x86 without AVX2 and FMA: the engine's scalar kernel, which the engine uses there as well
    if provider().is_none() {
        for (o, (yb, yab)) in out.iter_mut().zip(y.iter().zip(ya)) {
            *o = crate::qwen4_cpu::dot_a(t, row, yb, yab);
        }
        return;
    }
    let nt = k == Kernel::Ntload;
    let pairs = k == Kernel::Rows;
    let mut i = 0;
    while i < y.len() {
        if pairs && i + 1 < y.len() {
            run_dot!(nt, 2, t, row, [y[i], y[i + 1]], [ya[i], ya[i + 1]], &mut out[i..i + 2]);
            i += 2;
        } else {
            run_dot!(nt, 1, t, row, [y[i]], [ya[i]], &mut out[i..i + 1]);
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- the engine's `moe` for one kernel

/// Rows a work item takes (the engine's `CHUNK`, qwen4_cpu.rs).
const CHUNK: usize = 16;
/// From this many experts on, `Rows` and `Hidden` run the hidden stage on the pool.
const HIDDEN_POOL_MIN: usize = 4;
/// Experts a work item of the hidden stage takes.
const HIDDEN_CHUNK: usize = 8;

/// A raw pointer for a pool closure (the engine's `P`).
#[derive(Clone, Copy)]
struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

/// Phase 1 row `r` of an expert group (the gate rows, then the up rows): its type and its bytes.
#[inline]
fn gate_up_row<'a>(e: &CpuExpert<'a>, ne: usize, ff: usize, r: usize) -> (GgmlType, &'a [u8]) {
    if r < ff {
        let rb = e.tg.row_bytes(ne);
        (e.tg, &e.gate[r * rb..(r + 1) * rb])
    } else {
        let (rb, q) = (e.tu.row_bytes(ne), r - ff);
        (e.tu, &e.up[q * rb..(q + 1) * rb])
    }
}

/// The hidden stage of one expert: silu(gate) * up, in Q8_K. The engine's expression, element for element.
#[inline]
fn hidden_one(g: &[f32], u: &[f32], h: &mut [f32], out: &mut [BlockQ8K]) {
    for i in 0..h.len() {
        h[i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
    }
    quantize_q8k(h, out);
}

/// `qwen4_cpu::moe` with the kernel `k`: the engine's phases, grouping and work items, with the kernel's dots. The
/// hidden stage goes to the pool for `Rows` and `Hidden`.
pub fn moe(k: Kernel, pool: &SpinPool, sc: &mut Scratch, x: &[f32], ne: usize, ff: usize, ex: &[CpuExpert]) -> usize {
    if ex.is_empty() {
        return 0;
    }
    let nx = x.len() / ne;
    let (bx, bh) = (ne / QK, ff / QK);
    sc.xq.resize(nx * bx, BlockQ8K::default());
    for r in 0..nx {
        quantize_q8k(&x[r * ne..(r + 1) * ne], &mut sc.xq[r * bx..(r + 1) * bx]);
    }
    abs_blocks(&sc.xq, &mut sc.xa);
    let m = ex.len();
    sc.gu.resize(m * 2 * ff, 0.0);
    // The engine's grouping (qwen4_cpu.rs:613): the same expert for several tokens is one work item per weight row.
    let share = std::env::var_os("QWEN4_NO_CPUSHARE").is_none();
    let (mut grp, mut mem) = (Vec::with_capacity(m), Vec::with_capacity(m));
    {
        let mut done = vec![false; m];
        for a in 0..m {
            if done[a] {
                continue;
            }
            let st = mem.len();
            for b in a..m {
                if !done[b] && (b == a || (share && ex[b].gate.as_ptr() == ex[a].gate.as_ptr() && ex[b].down.as_ptr() == ex[a].down.as_ptr())) {
                    done[b] = true;
                    mem.push(b);
                }
            }
            grp.push((st, mem.len() - st));
        }
    }
    let nu = grp.len();
    let (nt, pairs) = (k == Kernel::Ntload, k == Kernel::Rows);
    let pf = provider();
    // phase 1: gate and up rows of every expert, in CHUNK-row work items
    {
        let rows = nu * 2 * ff;
        let gu = Raw(sc.gu.as_mut_ptr());
        let (xq, xa) = (&sc.xq, &sc.xa);
        let (grp, mem) = (&grp, &mem);
        let next = AtomicUsize::new(0);
        pool.run(&|_tid| {
            let gu = gu; // the whole wrapper, not its pointer field (as the engine's closure does)
            loop {
                let r0 = next.fetch_add(CHUNK, Ordering::Relaxed);
                if r0 >= rows {
                    break;
                }
                if let (true, Some(isa)) = (nt, pf) {
                    // the first two lines of the rows after this work item
                    for r in r0 + CHUNK..(r0 + CHUNK + PREFETCH_ROWS).min(rows) {
                        let (u, rr) = (r / (2 * ff), r % (2 * ff));
                        let (_, bytes) = gate_up_row(&ex[mem[grp[u].0]], ne, ff, rr);
                        for line in 0..2 {
                            unsafe { isa.prefetch(bytes.as_ptr().add(64 * line), true) };
                        }
                    }
                }
                for r in r0..(r0 + CHUNK).min(rows) {
                    let (u, rr) = (r / (2 * ff), r % (2 * ff));
                    let (st, cnt) = grp[u];
                    let toks = &mem[st..st + cnt];
                    let (ty, bytes) = gate_up_row(&ex[toks[0]], ne, ff, rr);
                    let mut i = 0;
                    while i < cnt {
                        let mut o = [0f32; 2];
                        let take = if pairs && i + 1 < cnt { 2 } else { 1 };
                        if take == 2 {
                            let (a, b) = (&ex[toks[i]], &ex[toks[i + 1]]);
                            dot_tokens(
                                k,
                                ty,
                                bytes,
                                &[&xq[a.x * bx..(a.x + 1) * bx], &xq[b.x * bx..(b.x + 1) * bx]],
                                &[&xa[a.x * bx..(a.x + 1) * bx], &xa[b.x * bx..(b.x + 1) * bx]],
                                &mut o,
                            );
                        } else {
                            let a = &ex[toks[i]];
                            dot_tokens(k, ty, bytes, &[&xq[a.x * bx..(a.x + 1) * bx]], &[&xa[a.x * bx..(a.x + 1) * bx]], &mut o[..1]);
                        }
                        for (j, &pair) in toks[i..i + take].iter().enumerate() {
                            unsafe { *gu.0.add(pair * 2 * ff + rr) = o[j] };
                        }
                        i += take;
                    }
                }
            }
        });
    }
    // hidden: silu(g) * u, in Q8_K
    sc.hq.resize(m * bh, BlockQ8K::default());
    if (k == Kernel::Rows || k == Kernel::Hidden) && m >= HIDDEN_POOL_MIN && pool.n() > 1 {
        let gu: &[f32] = &sc.gu;
        let hq = Raw(sc.hq.as_mut_ptr());
        let next = AtomicUsize::new(0);
        pool.run(&|_tid| {
            let hq = hq; // the whole wrapper, not its pointer field
            let mut h = vec![0.0f32; ff];
            loop {
                let k0 = next.fetch_add(HIDDEN_CHUNK, Ordering::Relaxed);
                if k0 >= m {
                    break;
                }
                for e in k0..(k0 + HIDDEN_CHUNK).min(m) {
                    unsafe {
                        hidden_one(
                            &gu[e * 2 * ff..e * 2 * ff + ff],
                            &gu[e * 2 * ff + ff..(e + 1) * 2 * ff],
                            &mut h,
                            std::slice::from_raw_parts_mut(hq.0.add(e * bh), bh),
                        );
                    }
                }
            }
        });
    } else {
        let mut h = vec![0.0f32; ff];
        for e in 0..m {
            hidden_one(&sc.gu[e * 2 * ff..e * 2 * ff + ff], &sc.gu[e * 2 * ff + ff..(e + 1) * 2 * ff], &mut h, &mut sc.hq[e * bh..(e + 1) * bh]);
        }
    }
    abs_blocks(&sc.hq, &mut sc.ha);
    // phase 2: down rows, in work items of 2 x CHUNK rows
    {
        let rows = nu * ne;
        let (hq, ha) = (&sc.hq, &sc.ha);
        let (grp, mem) = (&grp, &mem);
        let next = AtomicUsize::new(0);
        pool.run(&|_tid| loop {
            let r0 = next.fetch_add(2 * CHUNK, Ordering::Relaxed);
            if r0 >= rows {
                break;
            }
            if let (true, Some(isa)) = (nt, pf) {
                for r in r0 + 2 * CHUNK..(r0 + 2 * CHUNK + PREFETCH_ROWS).min(rows) {
                    let (u, rr) = (r / ne, r % ne);
                    let e = &ex[mem[grp[u].0]];
                    let rb = e.td.row_bytes(ff);
                    let bytes = &e.down[rr * rb..(rr + 1) * rb];
                    for line in 0..2 {
                        unsafe { isa.prefetch(bytes.as_ptr().add(64 * line), true) };
                    }
                }
            }
            for r in r0..(r0 + 2 * CHUNK).min(rows) {
                let (u, rr) = (r / ne, r % ne);
                let (st, cnt) = grp[u];
                let toks = &mem[st..st + cnt];
                let e = &ex[toks[0]];
                let rb = e.td.row_bytes(ff);
                let bytes = &e.down[rr * rb..(rr + 1) * rb];
                let mut i = 0;
                while i < cnt {
                    let mut o = [0f32; 2];
                    let take = if pairs && i + 1 < cnt { 2 } else { 1 };
                    let a = toks[i];
                    if take == 2 {
                        let b = toks[i + 1];
                        dot_tokens(
                            k,
                            e.td,
                            bytes,
                            &[&hq[a * bh..(a + 1) * bh], &hq[b * bh..(b + 1) * bh]],
                            &[&ha[a * bh..(a + 1) * bh], &ha[b * bh..(b + 1) * bh]],
                            &mut o,
                        );
                        unsafe {
                            *ex[a].out.add(rr) = o[0];
                            *ex[b].out.add(rr) = o[1];
                        }
                    } else {
                        dot_tokens(k, e.td, bytes, &[&hq[a * bh..(a + 1) * bh]], &[&ha[a * bh..(a + 1) * bh]], &mut o[..1]);
                        unsafe { *ex[a].out.add(rr) = o[0] };
                    }
                    i += take;
                }
            }
        });
    }
    // the units of the call, as the engine's `moe` returns them (issue 81, the GPU timer's per-expert counter): one
    // for each expert whose weights were read once, its pairs sharing the read
    nu
}

// ---------------------------------------------------------------- --cpu-dot-check

/// The tolerance of the check where it does not require an identical result (`Diff::passes`): a difference passes up
/// to this fraction of the root mean square of the engine's outputs of its shape, 2^-17 (7.6e-6). The candidates keep
/// the engine's AVX2 kernel's groups and its order of float operations. Where the engine's kernel and the candidates
/// do not both run as AVX2 instructions (an x86 without them, where the engine falls back to its scalar kernel; a
/// machine where the candidates are an emulation of the instructions), the two sum in another order and differ by
/// rounding: 2.2e-6 of the rms was the largest such difference in the tests, 2.6e-6 in the check on a Mac. One wrong
/// sub-block scale or min would show as 1e-3 or more of the rms. So the band lies above the rounding of a summation
/// order and far below an arithmetic error.
pub const TOL_REL: f64 = 1.0 / 131072.0;

/// The rounds of a `[cpudot-l1]` timing loop: the first only warms up and is not timed; the line prints the fastest
/// of the `L1_TIMED_ROUNDS` after it.
const L1_WARMUP_ROUNDS: usize = 1;
const L1_TIMED_ROUNDS: usize = 2;

fn next(s: &mut u64) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 16) as u32
}

/// `rows` rows of `n` weights of type `t`, random bytes; the f16 scale(s) of every block in [0.001, 0.03] (random
/// f16 bits give NaN and denormals, which change what a timing and a difference mean).
fn random_weights(s: &mut u64, t: GgmlType, rows: usize, n: usize) -> Vec<u8> {
    let rb = t.row_bytes(n);
    let (bs, offs): (usize, &[usize]) = match t {
        GgmlType::Q4_K => (BLOCK_BYTES_Q4K, &[0, 2]),
        GgmlType::Q5_K => (BLOCK_BYTES_Q5K, &[0, 2]),
        _ => (BLOCK_BYTES_IQ4XS, &[0]),
    };
    let mut v: Vec<u8> = (0..rows * rb).map(|_| next(s) as u8).collect();
    for b in 0..rows * rb / bs {
        for &o in offs {
            let h = 0x1400u16 + (next(s) % 0x1800) as u16;
            v[b * bs + o..b * bs + o + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    v
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn type_name(t: GgmlType) -> &'static str {
    match t {
        GgmlType::IQ4_XS => "IQ4_XS",
        GgmlType::Q4_K => "Q4_K",
        GgmlType::Q5_K => "Q5_K",
        _ => "?",
    }
}

/// A candidate's outputs against the engine's, over one shape and token count.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Diff {
    /// The largest `|candidate - engine|` over the outputs.
    max_abs: f64,
    /// The largest `|candidate - engine|` over the outputs, over the rms of the engine's outputs.
    max_rel: f64,
}

impl Diff {
    /// The pass rule of `--cpu-dot-check`. `identical`: the candidates run as hardware instructions here (an x86
    /// with AVX2 and FMA), and only a result identical to the engine's passes, `max_abs` exactly 0. These kernels
    /// keep the engine's integer groups and its order of float operations, so a difference there, however small,
    /// means that the kernel is not a drop-in replacement for the engine's. Otherwise the engine's kernel and the
    /// candidates run as plain scalar code, in two summation orders, and `max_rel` up to `TOL_REL` passes.
    fn passes(self, identical: bool) -> bool {
        if identical {
            self.max_abs == 0.0
        } else {
            self.max_rel <= TOL_REL
        }
    }

    /// The words at the end of a kernel's line: none when its result is identical to the engine's.
    fn note(self, good: bool, identical: bool) -> &'static str {
        if self.max_abs == 0.0 {
            ""
        } else if good {
            "  <- not identical to the engine, within tolerance"
        } else if identical {
            "  <- not identical to the engine: not a drop-in replacement on this machine"
        } else {
            "  <- outside tolerance"
        }
    }
}

/// The difference of a candidate's outputs from the engine's; `rms` is that of the engine's outputs. A NaN on
/// either side, or two infinite outputs of different signs, is an infinite difference: `max` passes over a NaN, so
/// without this a NaN output would read as no difference at all.
fn diff(engine: &[f32], candidate: &[f32], rms: f64) -> Diff {
    debug_assert_eq!(engine.len(), candidate.len());
    let mut d = Diff { max_abs: 0.0, max_rel: 0.0 };
    for (c, e) in candidate.iter().zip(engine) {
        let abs = if c.is_finite() && e.is_finite() {
            (*c - *e).abs() as f64
        } else if c == e {
            0.0
        } else {
            f64::INFINITY
        };
        // With no rms to measure against (0, or not finite) a difference keeps no size relative to it.
        let rel = if rms > 0.0 && rms.is_finite() { abs / rms } else if abs == 0.0 { 0.0 } else { f64::INFINITY };
        d.max_abs = d.max_abs.max(abs);
        d.max_rel = d.max_rel.max(rel);
    }
    d
}

/// Whether only an identical result passes the check on this machine: the candidates run as hardware instructions
/// here, the AVX2 intrinsics on an x86 with AVX2 and FMA. Elsewhere the engine's kernel and the candidates run as
/// plain scalar code (on an x86 without the instructions both are the engine's kernel). The engine's AVX2 kernel
/// asks for F16C as well (`has_avx2`, qwen4_cpu.rs); this does not test it, so on an x86 with AVX2 and FMA and
/// without F16C the engine would run its scalar kernel, and the check reports the difference.
fn identical_required() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        provider().is_some()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// One kernel on one shape and token count: its difference from the engine and its verdict, as its line says.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Verdict {
    kernel: Kernel,
    diff: Diff,
    good: bool,
}

fn all_pass(verdicts: &[Verdict]) -> bool {
    verdicts.iter().all(|v| v.good)
}

/// `--cpu-dot-check`: random experts with the real shapes and types, the engine's kernel against every candidate
/// through `moe`, on the same data and each candidate into an output buffer of its own. No model file, no GPU, no
/// environment variable. Returns true when every candidate passes `Diff::passes` on every shape: a result identical
/// to the engine's where the candidates run as hardware instructions, within `TOL_REL` elsewhere.
///
/// Prints, for a shape and a token count, a line `[cpudot] shape="..." tokens=N pairs=M`, then one line a kernel with
/// that kernel's own difference and timing, `[cpudot] name=<kernel> max_abs_diff=<x> max_rel_diff=<y> us_engine=<a>
/// us_candidate=<b>` (and a note when the kernel is not identical to the engine or does not pass), then
/// `[cpudot-l1]` lines: dots on a row that stays in the L1 cache (the arithmetic alone, one thread); at the end
/// `[cpudot] OK` or `[cpudot] FAIL`.
pub fn cpu_dot_check(experts: usize, repeats: usize) -> bool {
    cpu_dot_check_with(experts, repeats, 4000)
}

/// `cpu_dot_check` with the number of dots of each L1 timing loop given too (small in the tests on a machine
/// without AVX2, where the kernel runs as emulated instructions).
pub fn cpu_dot_check_with(experts: usize, repeats: usize, l1_reps: usize) -> bool {
    all_pass(&cpu_dot_check_verdicts(experts, repeats, l1_reps, None))
}

/// `--cpu-dot-check` itself: the verdict of every kernel on every shape and token count, in the order of its lines.
/// `wrong` is for the test of the check: the outputs of that kernel are negated right after each of its own runs, as
/// the outputs of a kernel with a wrong result would be there for the comparison. `None` in the engine.
fn cpu_dot_check_verdicts(experts: usize, repeats: usize, l1_reps: usize, wrong: Option<Kernel>) -> Vec<Verdict> {
    let (ne, ff) = (2048usize, 512usize);
    let (identical, rounds) = (identical_required(), repeats.max(1));
    let threads = std::env::var("QWEN4_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).max(1);
    let pool = SpinPool::new(threads);
    println!("[cpudot] --cpu-dot-check: the engine's CPU kernel against the QWEN4_CPU_DOT candidates through moe; no model, no GPU");
    println!("[cpudot] the candidates run on: {}", backend_name());
    println!("[cpudot] {threads} threads, {experts} experts a shape, {rounds} timed rounds each, ne {ne}, ff {ff}, activations in [-1, 1]");
    if identical {
        println!("[cpudot] pass rule on this machine: a kernel passes only when its result is identical to the engine's (max_abs_diff = 0 on every output)");
    } else {
        println!("[cpudot] pass rule on this machine: max_rel_diff = max |candidate - engine| / rms(engine outputs of the shape) up to {TOL_REL:.3e} passes; 0 is expected from these kernels");
    }
    let mut verdicts = Vec::new();
    let shapes = [
        ("blocks 0-23: IQ4_XS gate and up, Q4_K down", GgmlType::IQ4_XS, GgmlType::Q4_K),
        ("blocks 24-39: Q4_K gate and up, Q5_K down", GgmlType::Q4_K, GgmlType::Q5_K),
    ];
    let mut s = 0x81e1_2a7b_c4d5_e6f7u64;
    for (name, tg, td) in shapes {
        let rbg = tg.row_bytes(ne);
        let rbd = td.row_bytes(ff);
        let gate: Vec<Vec<u8>> = (0..experts).map(|_| random_weights(&mut s, tg, ff, ne)).collect();
        let up: Vec<Vec<u8>> = (0..experts).map(|_| random_weights(&mut s, tg, ff, ne)).collect();
        let down: Vec<Vec<u8>> = (0..experts).map(|_| random_weights(&mut s, td, ne, ff)).collect();
        for toks in [1usize, 8] {
            // pairs: expert e with 1 token, or with 1..=toks of them
            let pairs: Vec<(usize, usize)> = (0..experts)
                .flat_map(|e| {
                    let c = if toks == 1 { 1 } else { 1 + next(&mut s) as usize % toks };
                    (0..c).map(move |j| (e, (e + j) % toks))
                })
                .collect();
            let x: Vec<f32> = (0..toks * ne).map(|_| next(&mut s) as f32 / u32::MAX as f32 * 2.0 - 1.0).collect();
            let m = pairs.len();
            let n = Kernel::ALL.len();
            // One output buffer a kernel, next to the engine's. The raw pointers to the buffers are taken here, before
            // anything runs through them, and the list of each kernel holds the pointer of its own buffer.
            let (mut out_e, mut out_c) = (vec![0f32; m * ne], vec![vec![0f32; m * ne]; n]);
            let out_e_ptr = out_e.as_mut_ptr();
            let out_c_ptr: Vec<*mut f32> = out_c.iter_mut().map(|o| o.as_mut_ptr()).collect();
            let list = |out: *mut f32| -> Vec<CpuExpert> {
                pairs
                    .iter()
                    .enumerate()
                    .map(|(i, &(e, tok))| CpuExpert {
                        gate: &gate[e],
                        up: &up[e],
                        down: &down[e],
                        tg,
                        tu: tg,
                        td,
                        x: tok,
                        out: unsafe { out.add(i * ne) },
                    })
                    .collect()
            };
            let ex_e = list(out_e_ptr);
            let ex_c: Vec<Vec<CpuExpert>> = out_c_ptr.iter().map(|&out| list(out)).collect();
            let mut us = vec![vec![0f64; rounds]; n + 1];
            for rep in 0..rounds {
                let mut sc = Scratch::new();
                let t0 = Instant::now();
                crate::qwen4_cpu::moe_engine(&pool, &mut sc, &x, ne, ff, &ex_e);
                us[0][rep] = t0.elapsed().as_secs_f64() * 1e6;
                for (i, k) in Kernel::ALL.iter().enumerate() {
                    let mut sc = Scratch::new();
                    let t0 = Instant::now();
                    moe(*k, &pool, &mut sc, &x, ne, ff, &ex_c[i]);
                    us[i + 1][rep] = t0.elapsed().as_secs_f64() * 1e6;
                    if Some(*k) == wrong {
                        // for the test of the check: after this kernel's own run
                        unsafe {
                            for j in 0..m * ne {
                                *out_c_ptr[i].add(j) = -*out_c_ptr[i].add(j);
                            }
                        }
                    }
                }
            }
            let rms = (out_e.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / out_e.len() as f64).sqrt();
            let us_engine = median(&mut us[0]);
            println!("[cpudot] shape=\"{name}\" tokens={toks} pairs={m}");
            for (i, k) in Kernel::ALL.iter().enumerate() {
                // the buffer of this kernel against the engine's, and the time of this kernel
                let d = diff(&out_e, &out_c[i], rms);
                let good = d.passes(identical);
                println!(
                    "[cpudot] name={} max_abs_diff={:.3e} max_rel_diff={:.3e} us_engine={us_engine:.1} us_candidate={:.1}{}",
                    k.name(),
                    d.max_abs,
                    d.max_rel,
                    median(&mut us[i + 1]),
                    d.note(good, identical)
                );
                verdicts.push(Verdict { kernel: *k, diff: d, good });
            }
        }
        // the arithmetic alone: one row-dots again and again, the row in the L1 cache, one thread
        for (t, n, rows) in [(tg, ne, &gate[0]), (td, ff, &down[0])] {
            let rb = t.row_bytes(n);
            let row = &rows[..rb];
            let xv: Vec<f32> = (0..n).map(|_| next(&mut s) as f32 / u32::MAX as f32 * 2.0 - 1.0).collect();
            let mut xq = vec![BlockQ8K::default(); n / QK];
            quantize_q8k(&xv, &mut xq);
            let mut xa = Vec::new();
            abs_blocks(&xq, &mut xa);
            let reps = l1_reps.max(1);
            // ns a dot, the engine's and each kernel's: the fastest of the timed rounds (the warm-up round is not timed)
            let mut ns = [f64::INFINITY; 5];
            for round in 0..L1_WARMUP_ROUNDS + L1_TIMED_ROUNDS {
                let timed = round >= L1_WARMUP_ROUNDS;
                let t0 = Instant::now();
                let mut acc = 0f32;
                for _ in 0..reps {
                    acc += std::hint::black_box(crate::qwen4_cpu::dot_a(t, std::hint::black_box(row), &xq, &xa));
                }
                if timed {
                    ns[0] = ns[0].min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
                }
                let _ = acc;
                for (i, k) in Kernel::ALL.iter().enumerate() {
                    let t0 = Instant::now();
                    let mut acc = 0f32;
                    for _ in 0..reps {
                        let mut o = [0f32; 1];
                        dot_tokens(*k, t, std::hint::black_box(row), &[&xq], &[&xa], &mut o);
                        acc += o[0];
                    }
                    if timed {
                        ns[i + 1] = ns[i + 1].min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
                    }
                    let _ = acc;
                }
            }
            println!(
                "[cpudot-l1] type={} weights={n} ns_per_dot: engine={:.1} int8={:.1} ntload={:.1} rows={:.1} hidden={:.1}  (the fastest of {L1_TIMED_ROUNDS} timed rounds, after {L1_WARMUP_ROUNDS} round of warm-up; one thread, the row in L1)",
                type_name(t), ns[0], ns[1], ns[2], ns[3], ns[4]
            );
        }
    }
    println!("[cpudot] {}", if all_pass(&verdicts) { "OK" } else { "FAIL" });
    verdicts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_cpu::{dot, dot_a, dot_ref, quantize_q8k};

    /// The folder of the two CPU modules, read when the test runs: `src` of the engine crate, or the folder this file
    /// lies in when another crate includes it through a path (the tests on the Mac).
    fn src_dir() -> std::path::PathBuf {
        let me = std::path::PathBuf::from(file!());
        match me.parent().filter(|_| me.is_absolute()) {
            Some(dir) => dir.to_path_buf(),
            None => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src"),
        }
    }

    /// The names of the functions of one file that start with `dot_`, in file order (a definition, a method, or
    /// one that another word precedes: not a quoted or commented one).
    fn names_starting_with_dot(text: &str) -> Vec<String> {
        const HEAD: &str = "fn dot_";
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(p) = text[i..].find(HEAD) {
            let at = i + p;
            let name = at + 3;
            let end = text[name..]
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map_or(text.len(), |e| name + e);
            if at == 0 || bytes[at - 1].is_ascii_whitespace() {
                out.push(text[name..end].to_string());
            }
            i = end.max(at + HEAD.len());
        }
        out
    }

    /// The dot functions are the known ones: seven in the engine's CPU module and `dot_tokens` here. A function of
    /// either file whose name starts with `dot_` fails this test until it is written into the list below, so that a
    /// new way to compute a dot product on the CPU path cannot arrive unnoticed (issue 81).
    #[test]
    fn the_dot_functions_are_the_known_ones() {
        const KNOWN: [(&str, &str); 8] = [
            ("qwen4_cpu.rs", "dot_ref"),
            ("qwen4_cpu.rs", "dot_k45"),
            ("qwen4_cpu.rs", "dot_q4k"),
            ("qwen4_cpu.rs", "dot_q5k"),
            ("qwen4_cpu.rs", "dot_iq4xs_abs"),
            ("qwen4_cpu.rs", "dot_iq4xs"),
            ("qwen4_cpu.rs", "dot_a"),
            ("qwen4_cpu_dot.rs", "dot_tokens"),
        ];
        let dir = src_dir();
        let mut found = Vec::new();
        for file in ["qwen4_cpu.rs", "qwen4_cpu_dot.rs"] {
            let path = dir.join(file);
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            found.extend(names_starting_with_dot(&text).into_iter().map(|name| (file, name)));
        }
        let found: Vec<(&str, &str)> = found.iter().map(|(file, name)| (*file, name.as_str())).collect();
        assert_eq!(
            found,
            KNOWN.to_vec(),
            "a function that starts with dot_ is not in the list of this test, or one is gone"
        );
    }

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
    const TOL_TERMS: f64 = 1.0 / 524288.0;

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
                        let tol = TOL_TERMS * abs + 1e-6;
                        let err = (got as f64 - want).abs();
                        assert!(err <= tol, "{:?} n {} amp {}: twin {} reference {} |diff| {} > {}", t as u32, n, amp, got, want, err, tol);
                        worst = worst.max(err / (abs + 1e-300));
                        count += 1;
                    }
                }
            }
        }
        eprintln!("twins against the float reference: {count} dots, largest |diff| / sum|w*x| = {:.3e} (limit {:.3e})", worst, TOL_TERMS);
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
                    let tol = TOL_TERMS * abs + 1e-6;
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

    // ---- the kernel source itself: `Soft` on a machine without AVX2, the intrinsics on the PC

    /// The provider the tests of the kernel source use: `Soft` here, the intrinsics where they exist.
    #[cfg(not(target_arch = "x86_64"))]
    type TestProvider = Soft;
    #[cfg(target_arch = "x86_64")]
    type TestProvider = x86::X86;
    #[cfg(not(target_arch = "x86_64"))]
    fn test_provider() -> TestProvider {
        Soft
    }
    #[cfg(target_arch = "x86_64")]
    fn test_provider() -> TestProvider {
        x86::X86
    }

    /// On x86 these tests run the instructions: they are for the PC and are skipped by default there
    /// (`cargo test --bin strata8gb -- --ignored qwen4_cpu_dot` runs them; the tests sit under that module).
    #[cfg(target_arch = "x86_64")]
    macro_rules! pc_only {
        ($($t:tt)*) => {
            #[ignore]
            $($t)*
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! pc_only {
        ($($t:tt)*) => { $($t)* };
    }
    /// A test that needs the engine's AVX2 kernel too (it compares with it bit for bit): only on x86, and skipped
    /// by default there.
    #[cfg(target_arch = "x86_64")]
    macro_rules! x86_only {
        ($($t:tt)*) => {
            #[ignore]
            $($t)*
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! x86_only {
        ($($t:tt)*) => {};
    }

    /// `kernel_dot` through the test provider, with the switches (`NT`: prefetch on, `T`: tokens).
    fn kdot<const NT: bool, const T: usize>(t: GgmlType, row: &[u8], y: &[&[BlockQ8K]], out: &mut [f32]) {
        let ya: Vec<Vec<[i8; QK]>> = y.iter().map(|yb| abs_of(yb)).collect();
        let ys = std::array::from_fn::<&[BlockQ8K], T, _>(|t| y[t]);
        unsafe {
            kernel_entry::<NT, T>(t, row, ys, std::array::from_fn(|t| ya[t].as_slice()), out);
        }
    }

    /// Bit for bit the same float (so +0.0 and -0.0 differ).
    fn same_bits(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits()
    }

    /// A random row of each type against one random activation (Q8_K and its |q|).
    fn rows_of_three_types(s: &mut u64, n: usize) -> Vec<(GgmlType, Vec<u8>, Vec<BlockQ8K>, Vec<[i8; QK]>)> {
        let x: Vec<f32> = (0..n).map(|_| (rng(s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();
        let (xq, xa, _) = quantize(&x);
        [GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q5_K].iter().map(|&t| (t, make_row(t, n, s), xq.clone(), xa.clone())).collect()
    }

    pc_only! {
        #[test]
        fn kernel_equals_the_twin_bit_for_bit() {
            let mut s = 0x0f1e_2d3c_4b5a_6978u64;
            let mut count = 0;
            for n in [512usize, 2048] {
                for _ in 0..24 {
                    for (t, row, xq, xa) in rows_of_three_types(&mut s, n) {
                        let mut out = [0f32];
                        kdot::<false, 1>(t, &row, &[&xq], &mut out);
                        let want = twin_dot(t, &row, &xq, &xa);
                        assert!(same_bits(out[0], want), "{:?} n {}: kernel {:?}, twin {:?}", t as u32, n, out[0], want);
                        count += 1;
                    }
                }
            }
            eprintln!("kernel against twin: {count} row-dots of 512 and 2048 weights, identical bit for bit");
        }
    }

    pc_only! {
        #[test]
        fn two_token_kernel_equals_two_single_ones() {
            let mut s = 0x1357_9bdf_2468_ace0u64;
            for n in [512usize, 2048] {
                for _ in 0..12 {
                    let (x0, x1) = ((0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect::<Vec<_>>(),
                                    (0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect::<Vec<_>>());
                    let (q0, _, _) = quantize(&x0);
                    let (q1, _, _) = quantize(&x1);
                    for (t, row, _, _) in rows_of_three_types(&mut s, n) {
                        let (mut pair, mut a, mut b) = ([0f32; 2], [0f32; 1], [0f32; 1]);
                        kdot::<false, 2>(t, &row, &[&q0, &q1], &mut pair);
                        kdot::<false, 1>(t, &row, &[&q0], &mut a);
                        kdot::<false, 1>(t, &row, &[&q1], &mut b);
                        assert!(same_bits(pair[0], a[0]) && same_bits(pair[1], b[0]), "{:?} n {}: pair {:?}, singles {:?} {:?}", t as u32, n, pair, a[0], b[0]);
                    }
                }
            }
        }
    }

    pc_only! {
        #[test]
        fn prefetching_kernel_equals_the_plain_one() {
            let mut s = 0xfeed_face_dead_beefu64;
            for n in [512usize, 2048] {
                for _ in 0..8 {
                    for (t, row, xq, _) in rows_of_three_types(&mut s, n) {
                        let (mut a, mut b) = ([0f32; 1], [0f32; 1]);
                        kdot::<true, 1>(t, &row, &[&xq], &mut a);
                        kdot::<false, 1>(t, &row, &[&xq], &mut b);
                        assert!(same_bits(a[0], b[0]), "{:?} n {}: with prefetch {:?}, without {:?}", t as u32, n, a[0], b[0]);
                    }
                }
            }
        }
    }

    // Every kernel through the public way in (`dot_tokens`), for 1, 2 and 5 tokens.
    pc_only! {
        #[test]
        fn every_kernel_equals_the_twin_through_dot_tokens() {
            let mut s = 0x0123_4567_89ab_cdefu64;
            let n = 2048;
            let mut count = 0;
            for (t, row, _, _) in rows_of_three_types(&mut s, n) {
                let xs: Vec<Vec<BlockQ8K>> = (0..5)
                    .map(|_| {
                        let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();
                        quantize(&x).0
                    })
                    .collect();
                let yas: Vec<Vec<[i8; QK]>> = xs.iter().map(|xb| abs_of(xb)).collect();
                for k in Kernel::ALL {
                    for toks in [1usize, 2, 5] {
                        let y: Vec<&[BlockQ8K]> = xs[..toks].iter().map(|v| v.as_slice()).collect();
                        let ya: Vec<&[[i8; QK]]> = yas[..toks].iter().map(|v| v.as_slice()).collect();
                        let mut out = vec![0f32; toks];
                        dot_tokens(k, t, &row, &y, &ya, &mut out);
                        for (i, xb) in xs[..toks].iter().enumerate() {
                            let want = twin_dot(t, &row, xb, &yas[i]);
                            assert!(same_bits(out[i], want), "{:?} n {} kernel {}: token {} of {}: {} against twin {}", t as u32, n, k.name(), i, toks, out[i], want);
                        }
                        count += 1;
                    }
                }
            }
            eprintln!("dot_tokens against twin: {count} calls over the 3 types and 4 kernels, identical bit for bit");
        }
    }

    // The vector route of the IQ4_XS scales against its twin, each side exhaustive as in the twin's own test.
    pc_only! {
        #[test]
        fn scale_vec_equals_the_twin() {
            let mut s = 0x77aa_55bb_ccdd_eeffu64;
            let mut b = [0u8; 8];
            let mut cases = 0u64;
            let check = |b: &[u8; 8], cases: &mut u64| {
                let mut got = [0u16; 16];
                unsafe { test_provider().store(scale_vec(test_provider(), b), got.as_mut_ptr() as *mut u8) };
                let want = iq4xs_scales(b);
                for ib in 0..8 {
                    assert_eq!(got[ib] as i16, want[ib], "header {b:02x?}, sub-block {ib}");
                }
                *cases += 1;
            };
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
            for _ in 0..200_000 {
                for v in b.iter_mut() {
                    *v = rng(&mut s) as u8;
                }
                check(&b, &mut cases);
            }
            eprintln!("scale_vec: {cases} headers agree with the twin");
        }
    }

    /// |q| of the activation blocks.
    fn abs_of(y: &[BlockQ8K]) -> Vec<[i8; QK]> {
        y.iter()
            .map(|b| {
                let mut a = [0i8; QK];
                for j in 0..QK {
                    a[j] = b.qs[j].unsigned_abs() as i8;
                }
                a
            })
            .collect()
    }

    // ---- moe: the engine's against each kernel's, on random experts with the real shapes

    /// Random experts of one shape, with the pairs (expert, token) the engine would list.
    struct Case {
        name: &'static str,
        tg: GgmlType,
        td: GgmlType,
        gate: Vec<Vec<u8>>,
        up: Vec<Vec<u8>>,
        down: Vec<Vec<u8>>,
        pairs: Vec<(usize, usize)>,
        x: Vec<f32>,
    }

    fn make_case(s: &mut u64, name: &'static str, tg: GgmlType, td: GgmlType, experts: usize, toks: usize) -> Case {
        let (ne, ff) = (2048usize, 512usize);
        let gate: Vec<Vec<u8>> = (0..experts).map(|_| random_weights(s, tg, ff, ne)).collect();
        let up: Vec<Vec<u8>> = (0..experts).map(|_| random_weights(s, tg, ff, ne)).collect();
        let down: Vec<Vec<u8>> = (0..experts).map(|_| random_weights(s, td, ne, ff)).collect();
        // expert e with one token, or with 1..=toks of them
        let pairs: Vec<(usize, usize)> = (0..experts)
            .flat_map(|e| {
                let c = if toks == 1 { 1 } else { 1 + rng(s) as usize % toks };
                (0..c).map(move |j| (e, (e + j) % toks))
            })
            .collect();
        let x: Vec<f32> = (0..toks * ne).map(|_| rng(s) as f32 / u32::MAX as f32 * 2.0 - 1.0).collect();
        Case { name, tg, td, gate, up, down, pairs, x }
    }

    /// `moe` with a kernel (`None`: the engine's) on the case: the output of every pair.
    fn run_case(case: &Case, kernel: Option<Kernel>, pool: &SpinPool) -> Vec<f32> {
        let (ne, m) = (2048usize, case.pairs.len());
        let mut out = vec![0f32; m * ne];
        let ex: Vec<CpuExpert> = case
            .pairs
            .iter()
            .enumerate()
            .map(|(i, &(e, tok))| CpuExpert {
                gate: &case.gate[e],
                up: &case.up[e],
                down: &case.down[e],
                tg: case.tg,
                tu: case.tg,
                td: case.td,
                x: tok,
                out: unsafe { out.as_mut_ptr().add(i * ne) },
            })
            .collect();
        let mut sc = Scratch::new();
        match kernel {
            Some(k) => { moe(k, pool, &mut sc, &case.x, ne, 512, &ex); }
            None => { crate::qwen4_cpu::moe_engine(pool, &mut sc, &case.x, ne, 512, &ex); }
        }
        out
    }

    fn rms(v: &[f32]) -> f64 {
        (v.iter().map(|a| (*a as f64) * (*a as f64)).sum::<f64>() / v.len() as f64).sqrt()
    }

    fn cases() -> Vec<Case> {
        let mut s = 0x3c4e_5f6a_7b8c_9d0eu64;
        let mut v = Vec::new();
        for (name, tg, td) in [("IQ4_XS, IQ4_XS, Q4_K", GgmlType::IQ4_XS, GgmlType::Q4_K), ("Q4_K, Q4_K, Q5_K", GgmlType::Q4_K, GgmlType::Q5_K)] {
            for toks in [1usize, 6] {
                v.push(make_case(&mut s, name, tg, td, 6, toks));
            }
        }
        v
    }

    /// Every kernel through `moe` against the engine, under the rule of `--cpu-dot-check` (`Diff::passes`): an
    /// identical result where the candidates run as the intrinsics. Where the engine's kernel is its scalar one (a
    /// machine without AVX2), it groups the sums in another way than the candidates do, and the two agree to rounding.
    #[test]
    fn every_kernel_through_moe_passes_the_rule_of_the_check() {
        let pool = SpinPool::new(6);
        let identical = identical_required();
        for case in cases() {
            let want = run_case(&case, None, &pool);
            let r = rms(&want);
            for k in Kernel::ALL {
                let got = run_case(&case, Some(k), &pool);
                let d = diff(&want, &got, r);
                assert!(d.passes(identical), "{} tokens {}: kernel {}: {d:?}, an identical result required: {identical}", case.name, case.x.len() / 2048, k.name());
                eprintln!("moe {}: tokens {}: kernel {:<7} max |diff| = {:.3e}, over the rms {:.3e}", case.name, case.x.len() / 2048, k.name(), d.max_abs, d.max_rel);
            }
        }
    }

    x86_only! {
        #[test]
        fn every_kernel_through_moe_is_the_engine_bit_for_bit() {
            let pool = SpinPool::new(8);
            let mut count = 0;
            for case in cases() {
                let want = run_case(&case, None, &pool);
                for k in Kernel::ALL {
                    let got = run_case(&case, Some(k), &pool);
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert!(same_bits(*a, *b), "{} tokens {}: kernel {}: output {i}: {} against the engine's {}", case.name, case.x.len() / 2048, k.name(), a, b);
                    }
                    count += got.len();
                }
            }
            eprintln!("moe: {count} outputs of the 4 kernels, identical bit for bit to the engine's");
        }
    }

    /// The kernels share one arithmetic, so they must give the same bits although they split the work differently
    /// (`Rows`: two tokens a row, the hidden stage on the pool; `Hidden`: the hidden stage on the pool).
    #[test]
    fn the_kernels_agree_bit_for_bit_through_moe() {
        let pool = SpinPool::new(6);
        for case in cases() {
            let base = run_case(&case, Some(Kernel::Int8), &pool);
            for k in [Kernel::Ntload, Kernel::Rows, Kernel::Hidden] {
                let got = run_case(&case, Some(k), &pool);
                for (i, (a, b)) in got.iter().zip(&base).enumerate() {
                    assert!(same_bits(*a, *b), "{} tokens {}: kernel {} against int8 at output {i}: {} and {}", case.name, case.x.len() / 2048, k.name(), a, b);
                }
            }
        }
    }

    /// With the variable unset, `moe` is `moe_engine`.
    #[test]
    fn moe_is_the_engine_while_the_variable_is_unset() {
        if std::env::var_os("QWEN4_CPU_DOT").is_some() {
            eprintln!("QWEN4_CPU_DOT is set in this environment: the unset case cannot be observed here");
            return;
        }
        let mut s = 0x0dd_ba11_5eed_f00du64;
        let case = make_case(&mut s, "IQ4_XS, IQ4_XS, Q4_K", GgmlType::IQ4_XS, GgmlType::Q4_K, 5, 4);
        let pool = SpinPool::new(6);
        let mut via_moe = vec![0f32; case.pairs.len() * 2048];
        {
            let ex: Vec<CpuExpert> = case
                .pairs
                .iter()
                .enumerate()
                .map(|(i, &(e, tok))| CpuExpert {
                    gate: &case.gate[e],
                    up: &case.up[e],
                    down: &case.down[e],
                    tg: case.tg,
                    tu: case.tg,
                    td: case.td,
                    x: tok,
                    out: unsafe { via_moe.as_mut_ptr().add(i * 2048) },
                })
                .collect();
            let mut sc = Scratch::new();
            crate::qwen4_cpu::moe(&pool, &mut sc, &case.x, 2048, 512, &ex);
        }
        let engine = run_case(&case, None, &pool);
        assert!(via_moe.iter().zip(&engine).all(|(a, b)| same_bits(*a, *b)));
        assert!(engine.iter().any(|v| *v != 0.0), "the case must produce something");
    }

    /// The check itself, end to end, on a small input (the kernels run as emulated instructions here).
    #[test]
    fn cpu_dot_check_runs_and_passes() {
        assert!(cpu_dot_check_with(2, 1, 12));
    }

    // ---- the comparison and the pass rule of the check

    /// The comparison of the check on made-up outputs: four kernels, one of them wrong in one output. Only that
    /// kernel's difference is not 0, and it passes under neither rule. One step of float rounding is inside the
    /// tolerance where no identical result is required, and is not an identical result. A NaN output is a difference.
    #[test]
    fn the_check_measures_the_difference_of_one_kernel_alone() {
        let engine = [1.0f32, -2.0, 4.0, -8.0, 16.0];
        let mut kernels = [engine; 4];
        kernels[2][3] = 2.0 * engine[3];
        let r = rms(&engine);
        for (i, candidate) in kernels.iter().enumerate() {
            let d = diff(&engine, candidate, r);
            if i == 2 {
                assert!(d.max_abs > 0.0 && d.max_rel > 0.0, "the wrong kernel: {d:?}");
                assert!(!d.passes(true) && !d.passes(false), "the wrong kernel passes under a rule: {d:?}");
                assert_ne!(d.note(false, true), "");
                assert_ne!(d.note(false, false), "");
            } else {
                assert_eq!(d, Diff { max_abs: 0.0, max_rel: 0.0 }, "kernel {i}");
                assert!(d.passes(true) && d.passes(false), "kernel {i}");
                assert_eq!(d.note(true, true), "");
                assert_eq!(d.note(true, false), "");
            }
        }
        let mut rounded = engine;
        rounded[0] = f32::from_bits(engine[0].to_bits() ^ 1);
        let d = diff(&engine, &rounded, r);
        assert!(d.max_abs > 0.0 && d.max_rel <= TOL_REL, "{d:?}");
        assert!(d.passes(false), "one step of rounding is inside the tolerance");
        assert!(!d.passes(true), "one step of rounding is not an identical result");
        let mut nan = engine;
        nan[1] = f32::NAN;
        let d = diff(&engine, &nan, r);
        assert_eq!((d.max_abs, d.max_rel), (f64::INFINITY, f64::INFINITY));
        assert!(!d.passes(true) && !d.passes(false), "a NaN output passes under a rule");
        // The rms of outputs that are all 0 is 0: a difference has no size relative to it, and still fails.
        let d = diff(&[0.0f32; 4], &[0.0, 1.0, 0.0, 0.0], 0.0);
        assert_eq!((d.max_abs, d.max_rel), (1.0, f64::INFINITY));
        assert!(!d.passes(false) && !d.passes(true));
    }

    /// A kernel with a wrong result fails the check on its own line: its difference is outside the tolerance, it is
    /// the only kernel that fails, and the verdicts make the final line FAIL (and the exit code 1). The wrong outputs
    /// are put in after the kernel's own run and before the next one's, so a check that compared one buffer for every
    /// kernel (its first version) lets the first three kernels pass here and fails this test.
    #[test]
    fn a_kernel_with_a_wrong_result_fails_the_check() {
        for wrong in Kernel::ALL {
            let verdicts = cpu_dot_check_verdicts(2, 1, 4, Some(wrong));
            assert_eq!(verdicts.len(), 2 * 2 * Kernel::ALL.len(), "a kernel, a shape and a token count each");
            assert!(!all_pass(&verdicts), "kernel {} made wrong: the check passed", wrong.name());
            for v in &verdicts {
                let made_wrong = v.kernel == wrong;
                assert_eq!(v.good, !made_wrong, "kernel {}, {:?}, with {} made wrong", v.kernel.name(), v.diff, wrong.name());
                if made_wrong {
                    // its own line: a difference outside the tolerance on every shape, under either rule
                    assert!(v.diff.max_abs > 0.0 && v.diff.max_rel > TOL_REL, "kernel {}, {:?}, with {} made wrong", v.kernel.name(), v.diff, wrong.name());
                } else if identical_required() {
                    // the other lines are identical to the engine's where that is the rule (elsewhere they differ by
                    // rounding from the engine's scalar kernel, inside the tolerance)
                    assert_eq!(v.diff.max_abs, 0.0, "kernel {}, {:?}, with {} made wrong", v.kernel.name(), v.diff, wrong.name());
                }
            }
        }
        assert!(all_pass(&cpu_dot_check_verdicts(2, 1, 4, None)), "no kernel made wrong: the check failed");
    }
}