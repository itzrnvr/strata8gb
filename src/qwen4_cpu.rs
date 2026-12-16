//! CPU side of the hybrid MoE (issue 81): routed experts that are not in the VRAM cache are computed here,
//! from the weights in RAM (the GGUF mapping, i.e. the page cache), while the GPU computes the cached ones.
//! One missed expert costs ~1.9 MB of DRAM reads at ~50 GB/s instead of a 1.9 MB PCIe copy (~0.16 ms + latency).
//!
//! The dot products follow ggml-cpu (arch/x86/quants.c): weights IQ4_XS / Q4_K / Q5_K against Q8_K activations,
//! AVX2 `maddubs` + `madd`, f32 accumulation per 256-block. Same math as llama.cpp's CPU backend: no extra loss.

use crate::quant::{self, GgmlType};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

pub const QK: usize = 256;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK],
    pub bsums: [i16; 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self { d: 0.0, qs: [0; QK], bsums: [0; 16] }
    }
}

/// ggml quantize_row_q8_K_ref
pub fn quantize_q8k(x: &[f32], y: &mut [BlockQ8K]) {
    assert!(x.len() % QK == 0 && y.len() >= x.len() / QK);
    for (i, b) in y.iter_mut().take(x.len() / QK).enumerate() {
        let xs = &x[i * QK..(i + 1) * QK];
        let (mut amax, mut max) = (0.0f32, 0.0f32);
        for &v in xs {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            b.d = 0.0;
            b.qs = [0; QK];
            b.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0 / max;
        for j in 0..QK {
            let v = (iscale * xs[j]).round_ties_even() as i32;
            b.qs[j] = v.min(127) as i8;
        }
        for j in 0..16 {
            let mut s = 0i32;
            for l in 0..16 {
                s += b.qs[j * 16 + l] as i32;
            }
            b.bsums[j] = s as i16;
        }
        b.d = 1.0 / iscale;
    }
}

const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

#[inline]
fn f16(b: &[u8], o: usize) -> f32 {
    quant::f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]))
}

#[inline]
fn scales_k4(q: &[u8]) -> ([u8; 8], [u8; 8]) {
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

pub fn supported(t: GgmlType) -> bool {
    matches!(t, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::IQ4_XS)
}

/// Scalar reference dot of one weight row (`n` = 256 * y.len() elements) with Q8_K activations.
pub fn dot_ref(t: GgmlType, row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        match t {
            GgmlType::Q4_K | GgmlType::Q5_K => {
                let bs = if t == GgmlType::Q4_K { 144 } else { 176 };
                let b = &row[i * bs..(i + 1) * bs];
                let (d, dmin) = (f16(b, 0), f16(b, 2));
                let (sc, mn) = scales_k4(&b[4..16]);
                let (qh, qs) = if t == GgmlType::Q4_K { (&b[0..0], &b[16..144]) } else { (&b[16..48], &b[48..176]) };
                let (mut si, mut sm) = (0i32, 0i32);
                for j in 0..4 {
                    for half in 0..2 {
                        let s = 2 * j + half;
                        let mut p = 0i32;
                        for l in 0..32 {
                            let mut q = if half == 0 { qs[32 * j + l] & 0xF } else { qs[32 * j + l] >> 4 } as i32;
                            if t == GgmlType::Q5_K {
                                q |= (((qh[l] >> (2 * j + half)) & 1) as i32) << 4;
                            }
                            p += q * yb.qs[64 * j + 32 * half + l] as i32;
                        }
                        si += sc[s] as i32 * p;
                        sm += mn[s] as i32 * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
                    }
                }
                sum += yb.d * (d * si as f32 - dmin * sm as f32);
            }
            GgmlType::IQ4_XS => {
                let b = &row[i * 136..(i + 1) * 136];
                let d = f16(b, 0);
                let sh = u16::from_le_bytes([b[2], b[3]]);
                let mut si = 0i32;
                for ib in 0..8 {
                    let ls = (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let mut p = 0i32;
                    for j in 0..16 {
                        let q = b[8 + 16 * ib + j];
                        p += KVALUES_IQ4NL[(q & 0xF) as usize] as i32 * yb.qs[32 * ib + j] as i32;
                        p += KVALUES_IQ4NL[(q >> 4) as usize] as i32 * yb.qs[32 * ib + 16 + j] as i32;
                    }
                    si += (ls - 32) * p;
                }
                sum += yb.d * d * si as f32;
            }
            _ => panic!("cpu expert dot: unsupported type {:?}", t as u32),
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn h2f(p: *const u8) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(std::ptr::read_unaligned(p as *const u16) as i32)))
    }

    /// ggml's K-quant scale unpack: 8 six-bit scales and 8 six-bit mins as 16 x i16 (scales low, mins high).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn k4_scales(sc: *const u8) -> __m256i {
        const KM1: u32 = 0x3f3f3f3f;
        const KM2: u32 = 0x0f0f0f0f;
        const KM3: u32 = 0x03030303;
        let mut u = [0u32; 4];
        std::ptr::copy_nonoverlapping(sc, u.as_mut_ptr() as *mut u8, 12);
        u[3] = ((u[2] >> 4) & KM2) | (((u[1] >> 6) & KM3) << 4);
        let uaux = u[1] & KM1;
        u[1] = (u[2] & KM2) | (((u[0] >> 6) & KM3) << 4);
        u[2] = uaux;
        u[0] &= KM1;
        _mm256_cvtepu8_epi16(_mm_set_epi32(u[3] as i32, u[2] as i32, u[1] as i32, u[0] as i32))
    }

    /// Q4_K / Q5_K (`q5`): ggml-style, scales by byte shuffle, mins against the Q8_K block sums.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_k45(row: *const u8, y: &[BlockQ8K], q5: bool) -> f32 {
        let m4 = _mm256_set1_epi8(0xF);
        let one = _mm256_set1_epi8(1);
        let bs = if q5 { 176 } else { 144 };
        let mut acc = _mm256_setzero_ps();
        let mut accm = _mm_setzero_ps();
        for (i, yb) in y.iter().enumerate() {
            let b = row.add(i * bs);
            let d = yb.d * h2f(b);
            let dmin = -yb.d * h2f(b.add(2));
            let ms = k4_scales(b.add(4));
            let q8sums = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), q8s);
            accm = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), accm);
            let sc128 = _mm256_castsi256_si128(ms);
            let scales = _mm256_set_m128i(sc128, sc128);
            let (qs, qh) = if q5 { (b.add(48), b.add(16)) } else { (b.add(16), b) };
            let hbits = if q5 { _mm256_loadu_si256(qh as *const __m256i) } else { _mm256_setzero_si256() };
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let sl = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((((4 * j + 1) << 8) | (4 * j)) as i16));
                let shh = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((((4 * j + 3) << 8) | (4 * j + 2)) as i16));
                let bits = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
                let mut lo = _mm256_and_si256(bits, m4);
                let mut hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                if q5 {
                    let h0 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128((2 * j) as i32)), one);
                    let h1 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128((2 * j + 1) as i32)), one);
                    lo = _mm256_or_si256(lo, _mm256_slli_epi16(h0, 4));
                    hi = _mm256_or_si256(hi, _mm256_slli_epi16(h1, 4));
                }
                let pl = _mm256_madd_epi16(sl, _mm256_maddubs_epi16(lo, _mm256_loadu_si256(q8.add(64 * j) as *const __m256i)));
                let ph = _mm256_madd_epi16(shh, _mm256_maddubs_epi16(hi, _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i)));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        let accm = _mm_add_ps(accm, _mm_movehl_ps(accm, accm));
        let accm = _mm_add_ss(accm, _mm_movehdup_ps(accm));
        hsum(acc) + _mm_cvtss_f32(accm)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4k(row: *const u8, y: &[BlockQ8K]) -> f32 {
        let m4 = _mm256_set1_epi8(0xF);
        let mut acc = _mm256_setzero_ps();
        let mut accm = 0.0f32;
        for (i, yb) in y.iter().enumerate() {
            let b = row.add(i * 144);
            let bs = std::slice::from_raw_parts(b, 16);
            let d = yb.d * f16(bs, 0);
            let dmin = yb.d * f16(bs, 2);
            let (sc, mn) = scales_k4(&bs[4..16]);
            let mut sm = 0i32;
            for s in 0..8 {
                sm += mn[s] as i32 * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
            }
            accm -= dmin * sm as f32;
            let q4 = b.add(16);
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let bits = _mm256_loadu_si256(q4.add(32 * j) as *const __m256i);
                let lo = _mm256_and_si256(bits, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                let pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256(q8.add(64 * j) as *const __m256i));
                let ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i));
                let pl = _mm256_madd_epi16(pl, _mm256_set1_epi16(sc[2 * j] as i16));
                let ph = _mm256_madd_epi16(ph, _mm256_set1_epi16(sc[2 * j + 1] as i16));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc) + accm
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5k(row: *const u8, y: &[BlockQ8K]) -> f32 {
        let m4 = _mm256_set1_epi8(0xF);
        let one = _mm256_set1_epi8(1);
        let mut acc = _mm256_setzero_ps();
        let mut accm = 0.0f32;
        for (i, yb) in y.iter().enumerate() {
            let b = row.add(i * 176);
            let bs = std::slice::from_raw_parts(b, 16);
            let d = yb.d * f16(bs, 0);
            let dmin = yb.d * f16(bs, 2);
            let (sc, mn) = scales_k4(&bs[4..16]);
            let mut sm = 0i32;
            for s in 0..8 {
                sm += mn[s] as i32 * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
            }
            accm -= dmin * sm as f32;
            let hbits = _mm256_loadu_si256(b.add(16) as *const __m256i);
            let q5 = b.add(48);
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let bits = _mm256_loadu_si256(q5.add(32 * j) as *const __m256i);
                let sl = _mm_cvtsi32_si128((2 * j) as i32);
                let sh = _mm_cvtsi32_si128((2 * j + 1) as i32);
                let hl = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hbits, sl), one), 4);
                let hh = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hbits, sh), one), 4);
                let lo = _mm256_or_si256(_mm256_and_si256(bits, m4), hl);
                let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), hh);
                let pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256(q8.add(64 * j) as *const __m256i));
                let ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i));
                let pl = _mm256_madd_epi16(pl, _mm256_set1_epi16(sc[2 * j] as i16));
                let ph = _mm256_madd_epi16(ph, _mm256_set1_epi16(sc[2 * j + 1] as i16));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc) + accm
    }

    /// IQ4_XS with |y| precomputed once per activation: maddubs(|y|, sign(v, y)) saves a vpsignb per 32 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4xs_abs(row: *const u8, y: &[BlockQ8K], ya: &[[i8; QK]]) -> f32 {
        let m4 = _mm_set1_epi8(0xF);
        let t128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let values = _mm256_set_m128i(t128, t128);
        let mut acc = _mm256_setzero_ps();
        for (i, yb) in y.iter().enumerate() {
            let b = row.add(i * 136);
            let d = yb.d * h2f(b);
            let sh = u16::from_le_bytes([*b.add(2), *b.add(3)]) as u32;
            let sl = u32::from_le_bytes([*b.add(4), *b.add(5), *b.add(6), *b.add(7)]);
            let q8 = yb.qs.as_ptr();
            let qa = ya[i].as_ptr();
            let mut s0 = _mm256_setzero_si256();
            let mut s1 = _mm256_setzero_si256();
            for ib in (0..8).step_by(2) {
                let ls0 = (((sl >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) as i16 - 32;
                let ls1 = (((sl >> (4 * ib + 4)) & 0xF) | (((sh >> (2 * ib + 2)) & 3) << 4)) as i16 - 32;
                let q0 = _mm_loadu_si128(b.add(8 + 16 * ib) as *const __m128i);
                let q1 = _mm_loadu_si128(b.add(24 + 16 * ib) as *const __m128i);
                let v0 = _mm256_shuffle_epi8(values, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4), _mm_and_si128(q0, m4)));
                let v1 = _mm256_shuffle_epi8(values, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4), _mm_and_si128(q1, m4)));
                let y0 = _mm256_loadu_si256(q8.add(32 * ib) as *const __m256i);
                let y1 = _mm256_loadu_si256(q8.add(32 * ib + 32) as *const __m256i);
                let a0 = _mm256_loadu_si256(qa.add(32 * ib) as *const __m256i);
                let a1 = _mm256_loadu_si256(qa.add(32 * ib + 32) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(a0, _mm256_sign_epi8(v0, y0));
                let p1 = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(v1, y1));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(p0, _mm256_set1_epi16(ls0)));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, _mm256_set1_epi16(ls1)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), acc);
        }
        hsum(acc)
    }

    /// `dot_k45` of one row against up to `MULTI` activations (issue 81: the tokens of a verify pass that share an
    /// expert). Each 256-block of the row is unpacked once (nibbles, high bits, the scale shuffles, the mins) and every
    /// token reuses it from registers and L1. Per token the integer sums, the scale products and the order of the
    /// float accumulation are `dot_k45`'s, so each output is bit-identical to `dot_k45(row, ys[t], q5)`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_k45_multi(row: *const u8, ys: &[&[BlockQ8K]], q5: bool, out: &mut [f32]) {
        let n = ys.len();
        debug_assert!(n >= 1 && n <= MULTI && out.len() >= n);
        let m4 = _mm256_set1_epi8(0xF);
        let one = _mm256_set1_epi8(1);
        let bs = if q5 { 176 } else { 144 };
        let mut acc = [_mm256_setzero_ps(); MULTI];
        let mut accm = [_mm_setzero_ps(); MULTI];
        let mut lo = [_mm256_setzero_si256(); 4];
        let mut hi = [_mm256_setzero_si256(); 4];
        let mut sl = [_mm256_setzero_si256(); 4];
        let mut shh = [_mm256_setzero_si256(); 4];
        for i in 0..ys[0].len() {
            let b = row.add(i * bs);
            let wd = h2f(b);
            let wdmin = h2f(b.add(2));
            let ms = k4_scales(b.add(4));
            let mins = _mm256_extracti128_si256(ms, 1);
            let sc128 = _mm256_castsi256_si128(ms);
            let scales = _mm256_set_m128i(sc128, sc128);
            let (qs, qh) = if q5 { (b.add(48), b.add(16)) } else { (b.add(16), b) };
            let hbits = if q5 { _mm256_loadu_si256(qh as *const __m256i) } else { _mm256_setzero_si256() };
            for j in 0..4 {
                sl[j] = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((((4 * j + 1) << 8) | (4 * j)) as i16));
                shh[j] = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((((4 * j + 3) << 8) | (4 * j + 2)) as i16));
                let bits = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
                let mut l = _mm256_and_si256(bits, m4);
                let mut h = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                if q5 {
                    let h0 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128((2 * j) as i32)), one);
                    let h1 = _mm256_and_si256(_mm256_srl_epi16(hbits, _mm_cvtsi32_si128((2 * j + 1) as i32)), one);
                    l = _mm256_or_si256(l, _mm256_slli_epi16(h0, 4));
                    h = _mm256_or_si256(h, _mm256_slli_epi16(h1, 4));
                }
                lo[j] = l;
                hi[j] = h;
            }
            for t in 0..n {
                let yb = ys[t].get_unchecked(i);
                let d = yb.d * wd;
                let dmin = -yb.d * wdmin;
                let q8sums = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
                let q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
                let prod = _mm_madd_epi16(mins, q8s);
                accm[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), accm[t]);
                let q8 = yb.qs.as_ptr();
                let mut sumi = _mm256_setzero_si256();
                for j in 0..4 {
                    let pl = _mm256_madd_epi16(sl[j], _mm256_maddubs_epi16(lo[j], _mm256_loadu_si256(q8.add(64 * j) as *const __m256i)));
                    let ph = _mm256_madd_epi16(shh[j], _mm256_maddubs_epi16(hi[j], _mm256_loadu_si256(q8.add(64 * j + 32) as *const __m256i)));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
        for t in 0..n {
            let a = accm[t];
            let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
            let a = _mm_add_ss(a, _mm_movehdup_ps(a));
            out[t] = hsum(acc[t]) + _mm_cvtss_f32(a);
        }
    }

    /// `dot_iq4xs_abs` of one row against up to `MULTI` activations: the 4-bit codes are looked up once a block into
    /// their signed values v and |v|, and each token pays only maddubs(|v|, sign(y, v)) (the same byte products and
    /// i16 pair sums as maddubs(|y|, sign(v, y)), so every integer lane and each output is bit-identical to
    /// `dot_iq4xs_abs(row, ys[t], |ys[t]|)`). No |y| is needed.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_iq4xs_multi(row: *const u8, ys: &[&[BlockQ8K]], out: &mut [f32]) {
        let n = ys.len();
        debug_assert!(n >= 1 && n <= MULTI && out.len() >= n);
        let m4 = _mm_set1_epi8(0xF);
        let t128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let values = _mm256_set_m128i(t128, t128);
        let mut acc = [_mm256_setzero_ps(); MULTI];
        let mut v = [_mm256_setzero_si256(); 8];
        let mut av = [_mm256_setzero_si256(); 8];
        let mut ls = [_mm256_setzero_si256(); 8];
        for i in 0..ys[0].len() {
            let b = row.add(i * 136);
            let wd = h2f(b);
            let sh = u16::from_le_bytes([*b.add(2), *b.add(3)]) as u32;
            let slo = u32::from_le_bytes([*b.add(4), *b.add(5), *b.add(6), *b.add(7)]);
            for ib in 0..8 {
                let s = (((slo >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) as i16 - 32;
                let q = _mm_loadu_si128(b.add(8 + 16 * ib) as *const __m128i);
                let vv = _mm256_shuffle_epi8(values, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4)));
                v[ib] = vv;
                av[ib] = _mm256_sign_epi8(vv, vv);
                ls[ib] = _mm256_set1_epi16(s);
            }
            for t in 0..n {
                let yb = ys[t].get_unchecked(i);
                let d = yb.d * wd;
                let q8 = yb.qs.as_ptr();
                let mut s0 = _mm256_setzero_si256();
                let mut s1 = _mm256_setzero_si256();
                for ib in (0..8).step_by(2) {
                    let y0 = _mm256_loadu_si256(q8.add(32 * ib) as *const __m256i);
                    let y1 = _mm256_loadu_si256(q8.add(32 * ib + 32) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(av[ib], _mm256_sign_epi8(y0, v[ib]));
                    let p1 = _mm256_maddubs_epi16(av[ib + 1], _mm256_sign_epi8(y1, v[ib + 1]));
                    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(p0, ls[ib]));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, ls[ib + 1]));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), acc[t]);
            }
        }
        for t in 0..n {
            out[t] = hsum(acc[t]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4xs(row: *const u8, y: &[BlockQ8K]) -> f32 {
        let m4 = _mm_set1_epi8(0xF);
        let t128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let values = _mm256_set_m128i(t128, t128);
        let mut acc = _mm256_setzero_ps();
        for (i, yb) in y.iter().enumerate() {
            let b = row.add(i * 136);
            let bs = std::slice::from_raw_parts(b, 8);
            let d = yb.d * f16(bs, 0);
            let sh = u16::from_le_bytes([bs[2], bs[3]]);
            let q8 = yb.qs.as_ptr();
            let mut sumi = _mm256_setzero_si256();
            for ib in 0..8 {
                let ls = (((bs[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i16) | ((((sh >> (2 * ib)) & 3) as i16) << 4);
                let q = _mm_loadu_si128(b.add(8 + 16 * ib) as *const __m128i);
                let lo = _mm_and_si128(q, m4);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
                let v = _mm256_shuffle_epi8(values, _mm256_set_m128i(hi, lo));
                let yv = _mm256_loadu_si256(q8.add(32 * ib) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(v, v), _mm256_sign_epi8(yv, v));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p16, _mm256_set1_epi16(ls - 32)));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc)
    }
}

fn has_avx2() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// `dot` with |y| of the activation blocks available (used by IQ4_XS).
#[inline]
pub fn dot_a(t: GgmlType, row: &[u8], y: &[BlockQ8K], ya: &[[i8; QK]]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if t == GgmlType::IQ4_XS && has_avx2() {
        return unsafe { avx::dot_iq4xs_abs(row.as_ptr(), y, ya) };
    }
    dot(t, row, y)
}

/// |q| of each block in `y`, written into the matching entry of `out`.
fn abs_blocks_into(y: &[BlockQ8K], out: &mut [[i8; QK]]) {
    for (b, a) in y.iter().zip(out.iter_mut()) {
        for j in 0..QK {
            a[j] = b.qs[j].unsigned_abs() as i8; // |q| <= 127
        }
    }
}

pub(crate) fn abs_blocks(y: &[BlockQ8K], out: &mut Vec<[i8; QK]>) {
    out.resize(y.len(), [0i8; QK]);
    abs_blocks_into(y, out);
}

/// Dot of one weight row with Q8_K activations (AVX2 when present).
#[inline]
pub fn dot(t: GgmlType, row: &[u8], y: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe {
            return match t {
                GgmlType::Q4_K => avx::dot_k45(row.as_ptr(), y, false),
                GgmlType::Q5_K => avx::dot_k45(row.as_ptr(), y, true),
                GgmlType::IQ4_XS => avx::dot_iq4xs(row.as_ptr(), y),
                _ => dot_ref(t, row, y),
            };
        }
    }
    dot_ref(t, row, y)
}

/// Activations one `dot_multi` call takes: the rows of a verify pass (an anchor and up to 7 drafts).
pub const MULTI: usize = 8;

/// `dot` of one weight row against several activations (issue 81): the row is unpacked once a block for all of them.
/// Each `out[k]` is bit-identical to `dot(t, row, ys[k])` (and to `dot_a` for IQ4_XS).
#[inline]
pub fn dot_multi(t: GgmlType, row: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    debug_assert!(out.len() >= ys.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && !ys.is_empty() && ys.len() <= MULTI {
        unsafe {
            match t {
                GgmlType::Q4_K => return avx::dot_k45_multi(row.as_ptr(), ys, false, out),
                GgmlType::Q5_K => return avx::dot_k45_multi(row.as_ptr(), ys, true, out),
                GgmlType::IQ4_XS => return avx::dot_iq4xs_multi(row.as_ptr(), ys, out),
                _ => {}
            }
        }
    }
    for (k, y) in ys.iter().enumerate() {
        out[k] = dot(t, row, y);
    }
}

/// The switches of `moe_engine`, read once a process (they were read on every call).
struct EngineEnv {
    share: bool, // QWEN4_NO_CPUSHARE unset: one work item for the pairs of one expert
    multi: bool, // QWEN4_CPU_MULTI not exactly 0: those pairs go through `dot_multi`, the row unpacked once
    pf: usize,   // QWEN4_CPU_PF: rows ahead whose weights are prefetched inside a work item (0: none)
}

/// Software prefetch of `len` bytes at `p` into L1, a cache line at a time. The weights stream from the page cache
/// in 4 KB pages, and the hardware streamer does not cross a page: a row ahead hides that latency.
#[inline(always)]
fn prefetch(p: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let mut o = 0usize;
        while o < len {
            _mm_prefetch(p.add(o) as *const i8, _MM_HINT_T0);
            o += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (p, len);
    }
}

fn engine_env() -> &'static EngineEnv {
    static E: OnceLock<EngineEnv> = OnceLock::new();
    E.get_or_init(|| {
        let share = std::env::var_os("QWEN4_NO_CPUSHARE").is_none();
        let multi = share && std::env::var("QWEN4_CPU_MULTI").map(|v| v != "0").unwrap_or(true);
        // off by default: 2 and 4 rows ahead measured no gain on the 8-row verify (16 Dec 2026, 61.3 and 63.2 ms of CPU
        // experts a pass against 61.9 without); the weights stream at about 24 GB/s either way
        let pf = std::env::var("QWEN4_CPU_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(8);
        eprintln!("[qwen4-cpu] expert sharing {}, multi-token dot {} (QWEN4_CPU_MULTI=0 turns it off), prefetch {} rows ahead (QWEN4_CPU_PF)",
            if share { "on" } else { "off" }, if multi { "on" } else { "off" }, pf);
        EngineEnv { share, multi, pf }
    })
}

/// `QWEN4_CPU_PIN`: workers of the expert pool pinned one a physical core, `step` logical CPUs apart (2 on an SMT
/// part: worker t on CPU 2t), and raised in priority. Unset or 0: not pinned (the OS schedules them).
pub fn pin_step_from_env() -> usize {
    std::env::var("QWEN4_CPU_PIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

// ---------------------------------------------------------------- spin pool

#[cfg(windows)]
mod osthread {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
        fn SetThreadPriority(h: isize, prio: i32) -> i32;
    }
    /// Pin the calling thread to one logical CPU and raise its priority.
    pub fn pin(cpu: usize) {
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
            SetThreadPriority(GetCurrentThread(), 2); // THREAD_PRIORITY_HIGHEST
        }
    }
}
#[cfg(not(windows))]
mod osthread {
    pub fn pin(_cpu: usize) {}
}

/// Logical CPU for worker `tid` when pinning: one per physical core (SMT siblings are 2k, 2k+1), `step` apart.
pub fn pin_cpu(tid: usize, step: usize) -> usize {
    tid * step
}

/// Low-latency worker pool for per-layer work (~0.1 ms jobs): workers spin on a generation counter while
/// jobs keep coming, and park after 3 ms without one so an idle engine does not burn the CPU.
pub struct SpinPool {
    n: usize,
    sh: Arc<Shared>,
    threads: Vec<std::thread::Thread>,
}

struct Shared {
    gen: AtomicU64,
    done: AtomicUsize,
    job: AtomicU64, // fat pointer halves are stored in job_data/job_vt
    job_vt: AtomicU64,
    sleeping: Vec<AtomicBool>,
    quit: AtomicBool,
}

type Job<'a> = &'a (dyn Fn(usize) + Sync);

impl SpinPool {
    pub fn new(n: usize) -> Self {
        Self::new_pinned(n, 0)
    }

    /// `pin_step` > 0: worker tid runs only on logical CPU tid * pin_step (tid 0 is the caller, not pinned).
    pub fn new_pinned(n: usize, pin_step: usize) -> Self {
        let n = n.max(1);
        let sh = Arc::new(Shared {
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: AtomicU64::new(0),
            job_vt: AtomicU64::new(0),
            sleeping: (0..n).map(|_| AtomicBool::new(false)).collect(),
            quit: AtomicBool::new(false),
        });
        let mut threads = Vec::new();
        for tid in 1..n {
            let s = sh.clone();
            let h = std::thread::Builder::new()
                .name(format!("q4cpu{}", tid))
                .spawn(move || {
                    if pin_step > 0 {
                        osthread::pin(pin_cpu(tid, pin_step));
                    }
                    let mut seen = 0u64;
                    loop {
                        let mut spins = 0u32;
                        let mut t_idle = std::time::Instant::now();
                        loop {
                            let g = s.gen.load(Ordering::Acquire);
                            if g != seen {
                                seen = g;
                                break;
                            }
                            if s.quit.load(Ordering::Relaxed) {
                                return;
                            }
                            std::hint::spin_loop();
                            spins += 1;
                            if spins & 1023 == 0 {
                                if t_idle.elapsed().as_micros() > 3000 {
                                    s.sleeping[tid].store(true, Ordering::SeqCst);
                                    if s.gen.load(Ordering::SeqCst) == seen {
                                        std::thread::park();
                                    }
                                    s.sleeping[tid].store(false, Ordering::SeqCst);
                                    t_idle = std::time::Instant::now();
                                }
                            }
                        }
                        let (a, b) = (s.job.load(Ordering::Acquire), s.job_vt.load(Ordering::Acquire));
                        let f: Job = unsafe { std::mem::transmute::<(u64, u64), Job>((a, b)) };
                        f(tid);
                        s.done.fetch_add(1, Ordering::AcqRel);
                    }
                })
                .expect("spawn cpu worker");
            threads.push(h.thread().clone());
        }
        Self { n, sh, threads }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// Run f(tid) for tid in 0..n (0 on the caller) and wait for all.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.n == 1 {
            f(0);
            return;
        }
        let (a, b): (u64, u64) = unsafe { std::mem::transmute::<Job, (u64, u64)>(f) };
        self.sh.job.store(a, Ordering::Release);
        self.sh.job_vt.store(b, Ordering::Release);
        self.sh.done.store(0, Ordering::Release);
        self.sh.gen.fetch_add(1, Ordering::SeqCst);
        for (i, t) in self.threads.iter().enumerate() {
            if self.sh.sleeping[i + 1].load(Ordering::SeqCst) {
                t.unpark();
            }
        }
        f(0);
        while self.sh.done.load(Ordering::Acquire) < self.n - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.sh.quit.store(true, Ordering::SeqCst);
        for t in &self.threads {
            t.unpark();
        }
    }
}

// ---------------------------------------------------------------- expert FFN

/// One routed expert to compute on the CPU: gate/up rows [ff][ne], down rows [ne][ff], output [ne] (unweighted).
pub struct CpuExpert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub tg: GgmlType,
    pub tu: GgmlType,
    pub td: GgmlType,
    pub x: usize, // which activation (token) row
    pub out: *mut f32,
}
unsafe impl Send for CpuExpert<'_> {}
unsafe impl Sync for CpuExpert<'_> {}

#[derive(Clone, Copy)]
struct P(*mut f32);
unsafe impl Send for P {}
unsafe impl Sync for P {}

/// Scratch for `moe`: activations in Q8_K, gate|up results, hidden in Q8_K. The fields are for `qwen4_cpu_dot`.
pub struct Scratch {
    pub(crate) xq: Vec<BlockQ8K>,
    pub(crate) xa: Vec<[i8; QK]>,
    pub(crate) gu: Vec<f32>,
    pub(crate) hq: Vec<BlockQ8K>,
    pub(crate) ha: Vec<[i8; QK]>,
    pub(crate) seen: Vec<bool>, // per activation row: already quantized by `moe_engine` in this call
}

impl Scratch {
    pub fn new() -> Self {
        Self { xq: Vec::new(), xa: Vec::new(), gu: Vec::new(), hq: Vec::new(), ha: Vec::new(), seen: Vec::new() }
    }
}

const CHUNK: usize = 16; // rows a work item (dynamic: fast threads take more)

/// out_e = down_e(silu(gate_e x) * up_e x) for every listed expert; x has `nx` rows of `ne` floats. Returns the units
/// it computed: one for each expert whose weights it read once (its pairs share the read), which is what a call
/// costs, not the number of pairs.
pub fn moe(pool: &SpinPool, sc: &mut Scratch, x: &[f32], ne: usize, ff: usize, ex: &[CpuExpert]) -> usize {
    // QWEN4_CPU_DOT (issue 81): one branch a call. Unset, empty or unknown keeps the engine's kernel and its loops.
    if let Some(k) = crate::qwen4_cpu_dot::selected() {
        return crate::qwen4_cpu_dot::moe(k, pool, sc, x, ne, ff, ex);
    }
    moe_engine(pool, sc, x, ne, ff, ex)
}

/// The engine's kernel, used by `moe` while `QWEN4_CPU_DOT` selects no other kernel. Returns the units, as `moe` does.
pub fn moe_engine(pool: &SpinPool, sc: &mut Scratch, x: &[f32], ne: usize, ff: usize, ex: &[CpuExpert]) -> usize {
    if ex.is_empty() {
        return 0;
    }
    let nx = x.len() / ne;
    let (bx, bh) = (ne / QK, ff / QK);
    sc.xq.resize(nx * bx, BlockQ8K::default());
    sc.xa.resize(nx * bx, [0i8; QK]);
    sc.seen.resize(nx, false);
    sc.seen.fill(false);
    // Only the activation rows a listed expert reads are quantized and abs-blocked, once each at
    // first use. Scratch keeps its old layout (`row * bx`), so a referenced row's blocks stay where
    // phase 1 looks for them; rows nobody referenced are never read there.
    for e in ex {
        if !sc.seen[e.x] {
            sc.seen[e.x] = true;
            let r = e.x;
            quantize_q8k(&x[r * ne..(r + 1) * ne], &mut sc.xq[r * bx..(r + 1) * bx]);
            abs_blocks_into(&sc.xq[r * bx..(r + 1) * bx], &mut sc.xa[r * bx..(r + 1) * bx]);
        }
    }
    let m = ex.len();
    sc.gu.resize(m * 2 * ff, 0.0);
    // the same expert for several tokens (MTP verify): one work item per weight row computes every token's dot, so
    // the row comes from DRAM once (same dot function, same results). QWEN4_NO_CPUSHARE: one item per pair.
    // With QWEN4_CPU_MULTI (on unless exactly 0) the row is also unpacked once for all of them (`dot_multi`).
    let env = engine_env();
    let (share, multi, pf) = (env.share, env.multi, env.pf);
    let mut grp: Vec<(usize, usize)> = Vec::with_capacity(m); // (first member in `mem`, count)
    let mut mem: Vec<usize> = Vec::with_capacity(m);
    {
        let mut done = vec![false; m];
        for k in 0..m {
            if done[k] { continue; }
            let st = mem.len();
            for j in k..m {
                if !done[j] && (j == k || (share && ex[j].gate.as_ptr() == ex[k].gate.as_ptr() && ex[j].down.as_ptr() == ex[k].down.as_ptr())) {
                    done[j] = true;
                    mem.push(j);
                }
            }
            grp.push((st, mem.len() - st));
        }
    }
    let nu = grp.len();
    // phase 1: gate and up rows of every expert, in CHUNK-row work items
    {
        let rows = nu * 2 * ff;
        let gu = P(sc.gu.as_mut_ptr());
        let (xq, xa) = (&sc.xq, &sc.xa);
        let (grp, mem) = (&grp, &mem);
        let next = AtomicUsize::new(0);
        pool.run(&|_tid| {
            let gu = gu;
            loop {
                let r0 = next.fetch_add(CHUNK, Ordering::Relaxed);
                if r0 >= rows {
                    break;
                }
                let r1 = (r0 + CHUNK).min(rows);
                for r in r0..r1 {
                    let (u, rr) = (r / (2 * ff), r % (2 * ff));
                    let (st, cnt) = grp[u];
                    if pf > 0 {
                        // the weight row `pf` rows on, inside this item and this expert (gate and up are separate arrays)
                        let ra = r + pf;
                        if ra < r1 && ra / (2 * ff) == u {
                            let (ea, rra) = (&ex[mem[st]], ra % (2 * ff));
                            if rra < ff {
                                let rb = ea.tg.row_bytes(ne);
                                prefetch(ea.gate[rra * rb..].as_ptr(), rb);
                            } else {
                                let rb = ea.tu.row_bytes(ne);
                                prefetch(ea.up[(rra - ff) * rb..].as_ptr(), rb);
                            }
                        }
                    }
                    if multi && cnt > 1 {
                        // the tokens that share this expert: the row is unpacked once for up to MULTI of them
                        let e0 = &ex[mem[st]];
                        let (t, w) = if rr < ff {
                            let rb = e0.tg.row_bytes(ne);
                            (e0.tg, &e0.gate[rr * rb..(rr + 1) * rb])
                        } else {
                            let rb = e0.tu.row_bytes(ne);
                            let q = rr - ff;
                            (e0.tu, &e0.up[q * rb..(q + 1) * rb])
                        };
                        for part in mem[st..st + cnt].chunks(MULTI) {
                            let none: &[BlockQ8K] = &[];
                            let mut ys = [none; MULTI];
                            for (j, &k) in part.iter().enumerate() {
                                ys[j] = &xq[ex[k].x * bx..(ex[k].x + 1) * bx];
                            }
                            let mut o = [0.0f32; MULTI];
                            dot_multi(t, w, &ys[..part.len()], &mut o);
                            for (j, &k) in part.iter().enumerate() {
                                unsafe { *gu.0.add(k * 2 * ff + rr) = o[j] };
                            }
                        }
                        continue;
                    }
                    for &k in &mem[st..st + cnt] {
                        let e = &ex[k];
                        let (y, ya) = (&xq[e.x * bx..(e.x + 1) * bx], &xa[e.x * bx..(e.x + 1) * bx]);
                        let v = if rr < ff {
                            let rb = e.tg.row_bytes(ne);
                            dot_a(e.tg, &e.gate[rr * rb..(rr + 1) * rb], y, ya)
                        } else {
                            let rb = e.tu.row_bytes(ne);
                            let q = rr - ff;
                            dot_a(e.tu, &e.up[q * rb..(q + 1) * rb], y, ya)
                        };
                        unsafe { *gu.0.add(k * 2 * ff + rr) = v };
                    }
                }
            }
        });
    }
    // hidden: silu(g) * u, in Q8_K, and |q| of its blocks: one pair a work item over the pool (a verify pass has
    // hundreds of pairs; on the caller alone this was a serial tail between the two parallel phases)
    sc.hq.resize(m * bh, BlockQ8K::default());
    sc.ha.resize(m * bh, [0i8; QK]);
    {
        #[derive(Clone, Copy)]
        struct PQ(*mut BlockQ8K, *mut [i8; QK]);
        unsafe impl Send for PQ {}
        unsafe impl Sync for PQ {}
        let dst = PQ(sc.hq.as_mut_ptr(), sc.ha.as_mut_ptr());
        let gu = &sc.gu;
        let next = AtomicUsize::new(0);
        let hidden = |k: usize, h: &mut [f32]| {
            let dst = dst;
            let g = &gu[k * 2 * ff..k * 2 * ff + ff];
            let u = &gu[k * 2 * ff + ff..(k + 1) * 2 * ff];
            for i in 0..ff {
                h[i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
            }
            // disjoint: pair k owns blocks k * bh .. (k + 1) * bh of both arrays
            let (hq, ha) = unsafe {
                (std::slice::from_raw_parts_mut(dst.0.add(k * bh), bh), std::slice::from_raw_parts_mut(dst.1.add(k * bh), bh))
            };
            quantize_q8k(h, hq);
            abs_blocks_into(hq, ha);
        };
        if m < 4 {
            let mut h = vec![0.0f32; ff];
            for k in 0..m {
                hidden(k, &mut h);
            }
        } else {
            pool.run(&|_tid| {
                let mut h = vec![0.0f32; ff];
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= m {
                        break;
                    }
                    hidden(k, &mut h);
                }
            });
        }
    }
    // phase 2: down rows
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
            let r1 = (r0 + 2 * CHUNK).min(rows);
            for r in r0..r1 {
                let (u, rr) = (r / ne, r % ne);
                let (st, cnt) = grp[u];
                if pf > 0 {
                    // down rows are short (2 blocks): look twice as far ahead
                    let ra = r + 2 * pf;
                    if ra < r1 && ra / ne == u {
                        let ea = &ex[mem[st]];
                        let rb = ea.td.row_bytes(ff);
                        prefetch(ea.down[(ra % ne) * rb..].as_ptr(), rb);
                    }
                }
                if multi && cnt > 1 {
                    let e0 = &ex[mem[st]];
                    let rb = e0.td.row_bytes(ff);
                    let w = &e0.down[rr * rb..(rr + 1) * rb];
                    for part in mem[st..st + cnt].chunks(MULTI) {
                        let none: &[BlockQ8K] = &[];
                        let mut ys = [none; MULTI];
                        for (j, &k) in part.iter().enumerate() {
                            ys[j] = &hq[k * bh..(k + 1) * bh];
                        }
                        let mut o = [0.0f32; MULTI];
                        dot_multi(e0.td, w, &ys[..part.len()], &mut o);
                        for (j, &k) in part.iter().enumerate() {
                            unsafe { *ex[k].out.add(rr) = o[j] };
                        }
                    }
                    continue;
                }
                for &k in &mem[st..st + cnt] {
                    let e = &ex[k];
                    let rb = e.td.row_bytes(ff);
                    let v = dot_a(e.td, &e.down[rr * rb..(rr + 1) * rb], &hq[k * bh..(k + 1) * bh], &ha[k * bh..(k + 1) * bh]);
                    unsafe { *e.out.add(rr) = v };
                }
            }
        });
    }
    nu
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u64) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 16) as u32
    }

    #[test]
    fn moe_returns_one_unit_for_every_expert_it_read() {
        // the cost of a call is per expert, not per pair: 8 pairs over 3 experts read 3 weight sets. (With
        // QWEN4_NO_CPUSHARE every pair is its own unit.)
        let (ne, ff) = (256usize, 256usize);
        let (tg, td) = (GgmlType::IQ4_XS, GgmlType::Q4_K);
        let gsz = ff * tg.row_bytes(ne);
        let dsz = ne * td.row_bytes(ff);
        let mut s = 4242u64;
        let mut buf = vec![0u8; 3 * (2 * gsz + dsz)];
        for b in buf.iter_mut() { *b = rng(&mut s) as u8; }
        let x: Vec<f32> = (0..2 * ne).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut out = vec![0.0f32; 8 * ne];
        let pool = SpinPool::new(2);
        let mut sc = Scratch::new();
        assert_eq!(moe(&pool, &mut sc, &x, ne, ff, &[]), 0, "nothing to compute");
        // (row of x, expert) of the 8 pairs
        let pairs = [(0usize, 0usize), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 1), (1, 0)];
        let mut list = |pairs: &[(usize, usize)]| -> Vec<CpuExpert> {
            pairs.iter().enumerate().map(|(p, &(row, e))| {
                let b = e * (2 * gsz + dsz);
                CpuExpert { gate: &buf[b..b + gsz], up: &buf[b + gsz..b + 2 * gsz], down: &buf[b + 2 * gsz..b + 2 * gsz + dsz], tg, tu: tg, td, x: row, out: unsafe { out.as_mut_ptr().add(p * ne) } }
            }).collect()
        };
        assert_eq!(moe(&pool, &mut sc, &x, ne, ff, &list(&pairs)), 3, "8 pairs, 3 experts");
        let rev: Vec<(usize, usize)> = pairs.iter().rev().copied().collect();
        assert_eq!(moe(&pool, &mut sc, &x, ne, ff, &list(&rev)), 3, "the same pairs in the other order");
    }

    #[test]
    fn moe_engine_sparse_rows_match_compact_bit_for_bit() {
        // Only rows 1 and 3 of 5 are referenced, with experts repeated across them (sharing), and
        // the unreferenced rows poisoned in one run. Outputs must be bit-identical to the compact
        // two-row input, and a reused scratch must not leak its previous blocks into them.
        let pool = SpinPool::new(2);
        for (ne, ff) in [(256usize, 256usize), (512, 256), (256, 512)] {
            let (tg, tu, td) = (GgmlType::IQ4_XS, GgmlType::Q5_K, GgmlType::Q4_K);
            let mut s = 0x5eed_0000u64 + (ne * 131 + ff) as u64;
            let mut experts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
            for _ in 0..2 {
                let gate: Vec<u8> = (0..ff).flat_map(|_| make_row(tg, ne, &mut s)).collect();
                let up: Vec<u8> = (0..ff).flat_map(|_| make_row(tu, ne, &mut s)).collect();
                let down: Vec<u8> = (0..ne).flat_map(|_| make_row(td, ff, &mut s)).collect();
                experts.push((gate, up, down));
            }
            let nx = 5;
            let x: Vec<f32> = (0..nx * ne).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();
            let mut poisoned = x.clone();
            for r in [0usize, 2, 4] {
                for v in &mut poisoned[r * ne..(r + 1) * ne] {
                    *v = f32::NAN;
                }
            }
            let compact: Vec<f32> = [1usize, 3].iter().flat_map(|&r| x[r * ne..(r + 1) * ne].iter().copied()).collect();
            // (row of x, expert) of the pairs; row 3 first and repeated, so dedup order is exercised
            let pairs = [(3usize, 0usize), (1, 1), (3, 1), (1, 0), (3, 0)];
            let remapped = [(1usize, 0usize), (0, 1), (1, 1), (0, 0), (1, 0)];
            let units = if std::env::var_os("QWEN4_NO_CPUSHARE").is_some() { pairs.len() } else { 2 };
            let run = |input: &[f32], pairs: &[(usize, usize)], sc: &mut Scratch| -> Vec<u32> {
                let mut out = vec![0.0f32; pairs.len() * ne];
                let ex: Vec<CpuExpert> = pairs
                    .iter()
                    .enumerate()
                    .map(|(p, &(row, e))| {
                        let (gate, up, down) = &experts[e];
                        CpuExpert { gate, up, down, tg, tu, td, x: row, out: unsafe { out.as_mut_ptr().add(p * ne) } }
                    })
                    .collect();
                assert_eq!(moe_engine(&pool, sc, input, ne, ff, &ex), units, "two experts, shared reads");
                out.iter().map(|v| v.to_bits()).collect()
            };
            let bx = ne / QK;
            let mut sc = Scratch::new();
            let sparse = run(&x, &pairs, &mut sc);
            assert_eq!(sc.xq.len(), nx * bx, "scratch keeps row * bx indexing");
            assert_eq!(sc.xa.len(), nx * bx);
            assert_eq!(run(&poisoned, &pairs, &mut sc), sparse, "unreferenced rows and stale scratch must not matter");
            assert_eq!(sc.seen.len(), nx);
            // A second call on the same scratch with new values in the referenced rows: `seen` must
            // be reset each call, or the previous call's blocks would be reused for them.
            let mut x2 = x.clone();
            for r in [1usize, 3] {
                for v in &mut x2[r * ne..(r + 1) * ne] {
                    *v = *v * -1.5 + 0.25;
                }
            }
            let compact2: Vec<f32> = [1usize, 3].iter().flat_map(|&r| x2[r * ne..(r + 1) * ne].iter().copied()).collect();
            let mut sc_fresh2 = Scratch::new();
            assert_eq!(run(&x2, &pairs, &mut sc), run(&compact2, &remapped, &mut sc_fresh2), "reused scratch re-quantizes changed rows");
            let mut sc_compact = Scratch::new();
            assert_eq!(run(&compact, &remapped, &mut sc_compact), sparse, "compact referenced rows give the same bits");
            // Unreferenced scratch blocks are left alone; a referenced block is exactly quantize + abs of its row.
            let sentinel = BlockQ8K { d: 999.0, qs: [7; QK], bsums: [3; 16] };
            sc.xq = vec![sentinel; nx * bx];
            sc.xa = vec![[9i8; QK]; nx * bx];
            assert_eq!(run(&x, &pairs, &mut sc), sparse);
            for b in 0..bx {
                let q = &sc.xq[b]; // row 0 is never referenced
                assert_eq!((q.d.to_bits(), q.qs, q.bsums), (sentinel.d.to_bits(), sentinel.qs, sentinel.bsums), "unreferenced row 0 was quantized");
                assert_eq!(sc.xa[b], [9i8; QK], "unreferenced row 0 got abs blocks");
            }
            let mut want = vec![BlockQ8K::default(); bx];
            quantize_q8k(&x[ne..2 * ne], &mut want); // row 1
            for b in 0..bx {
                let (got, wantb) = (&sc.xq[bx + b], &want[b]);
                assert_eq!((got.d.to_bits(), got.qs, got.bsums), (wantb.d.to_bits(), wantb.qs, wantb.bsums), "referenced row 1 block {b}");
                let mut want_abs = [0i8; QK];
                for j in 0..QK {
                    want_abs[j] = wantb.qs[j].unsigned_abs() as i8;
                }
                assert_eq!(sc.xa[bx + b], want_abs, "referenced row 1 abs block {b}");
            }
        }
    }

    fn q8k_of(n: usize, s: &mut u64) -> Vec<BlockQ8K> {
        let x: Vec<f32> = (0..n).map(|_| (rng(s) as f32 / u32::MAX as f32 - 0.5) * 3.0).collect();
        let mut y = vec![BlockQ8K::default(); n / QK];
        quantize_q8k(&x, &mut y);
        y
    }

    #[test]
    fn dot_multi_gives_each_token_the_bits_of_dot() {
        // issue 81: one unpack of the row for up to MULTI tokens must not change any token's result
        let mut s = 0xd07_3417u64;
        for t in [GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q5_K] {
            for n in [256usize, 512, 2048] {
                let row = make_row(t, n, &mut s);
                for cnt in 1..=MULTI {
                    let acts: Vec<Vec<BlockQ8K>> = (0..cnt).map(|_| q8k_of(n, &mut s)).collect();
                    let ys: Vec<&[BlockQ8K]> = acts.iter().map(|v| v.as_slice()).collect();
                    let mut out = vec![0.0f32; cnt];
                    dot_multi(t, &row, &ys, &mut out);
                    for k in 0..cnt {
                        let want = dot(t, &row, ys[k]);
                        assert_eq!(out[k].to_bits(), want.to_bits(), "{:?} n {n} token {k} of {cnt}: {} against {}", t as u32, out[k], want);
                        let mut ya = Vec::new();
                        abs_blocks(ys[k], &mut ya);
                        assert_eq!(out[k].to_bits(), dot_a(t, &row, ys[k], &ya).to_bits(), "dot_a {:?} n {n}", t as u32);
                    }
                }
            }
        }
    }

    #[test]
    fn moe_engine_matches_a_pair_by_pair_reference_bit_for_bit() {
        // the shapes of a verify pass: 8 token rows, experts shared by 1 to 8 of them, both layer kinds of the model
        // (IQ4_XS gate/up with Q4_K down; Q4_K gate/up with Q5_K down)
        let pool = SpinPool::new(3);
        let (ne, ff) = (512usize, 256usize);
        for (tg, td) in [(GgmlType::IQ4_XS, GgmlType::Q4_K), (GgmlType::Q4_K, GgmlType::Q5_K)] {
            let mut s = 0xbeef_0081u64 + tg as u64;
            let experts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..5).map(|_| {
                let gate: Vec<u8> = (0..ff).flat_map(|_| make_row(tg, ne, &mut s)).collect();
                let up: Vec<u8> = (0..ff).flat_map(|_| make_row(tg, ne, &mut s)).collect();
                let down: Vec<u8> = (0..ne).flat_map(|_| make_row(td, ff, &mut s)).collect();
                (gate, up, down)
            }).collect();
            let nx = 8;
            let x: Vec<f32> = (0..nx * ne).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 2.0).collect();
            // expert 0 in all 8 rows, 1 in 5, 2 in 3, 3 in 2, 4 in 1
            let mut pairs = Vec::new();
            for r in 0..8 { pairs.push((r, 0usize)); }
            for r in [0usize, 2, 3, 5, 7] { pairs.push((r, 1)); }
            for r in [1usize, 4, 6] { pairs.push((r, 2)); }
            for r in [3usize, 6] { pairs.push((r, 3)); }
            pairs.push((5, 4));
            let mut out = vec![0.0f32; pairs.len() * ne];
            let ex: Vec<CpuExpert> = pairs.iter().enumerate().map(|(p, &(row, e))| {
                let (gate, up, down) = &experts[e];
                CpuExpert { gate, up, down, tg, tu: tg, td, x: row, out: unsafe { out.as_mut_ptr().add(p * ne) } }
            }).collect();
            let mut sc = Scratch::new();
            let units = moe_engine(&pool, &mut sc, &x, ne, ff, &ex);
            assert_eq!(units, if std::env::var_os("QWEN4_NO_CPUSHARE").is_some() { pairs.len() } else { 5 });
            let (bx, bh) = (ne / QK, ff / QK);
            for (p, &(row, e)) in pairs.iter().enumerate() {
                let (gate, up, down) = &experts[e];
                let mut y = vec![BlockQ8K::default(); bx];
                quantize_q8k(&x[row * ne..(row + 1) * ne], &mut y);
                let mut ya = Vec::new();
                abs_blocks(&y, &mut ya);
                let (rg, rd) = (tg.row_bytes(ne), td.row_bytes(ff));
                let mut h = vec![0.0f32; ff];
                for i in 0..ff {
                    let g = dot_a(tg, &gate[i * rg..(i + 1) * rg], &y, &ya);
                    let u = dot_a(tg, &up[i * rg..(i + 1) * rg], &y, &ya);
                    h[i] = g / (1.0 + (-g).exp()) * u;
                }
                let mut hq = vec![BlockQ8K::default(); bh];
                quantize_q8k(&h, &mut hq);
                let mut ha = Vec::new();
                abs_blocks(&hq, &mut ha);
                for i in 0..ne {
                    let want = dot_a(td, &down[i * rd..(i + 1) * rd], &hq, &ha);
                    assert_eq!(out[p * ne + i].to_bits(), want.to_bits(), "pair {p} (row {row}, expert {e}) output {i}");
                }
            }
        }
    }

    fn make_row(t: GgmlType, n: usize, s: &mut u64) -> Vec<u8> {
        let mut v: Vec<u8> = (0..t.row_bytes(n)).map(|_| rng(s) as u8).collect();
        // sane f16 scales: d in [0.001, 0.03]
        let (bs, offs): (usize, &[usize]) = match t {
            GgmlType::Q4_K | GgmlType::Q5_K => (if t == GgmlType::Q4_K { 144 } else { 176 }, &[0, 2]),
            _ => (136, &[0]),
        };
        for b in 0..n / QK {
            for &o in offs {
                let h = 0x1400u16 + (rng(s) % 0x0c00) as u16;
                v[b * bs + o..b * bs + o + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn cpu_dots_match_dequant() {
        let mut s = 0x9e3779b97f4a7c15u64;
        for t in [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::IQ4_XS] {
            for n in [512usize, 2048] {
                let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) as f32 / u32::MAX as f32 - 0.5) * 4.0).collect();
                let mut xq = vec![BlockQ8K::default(); n / QK];
                quantize_q8k(&x, &mut xq);
                // dequantized activations
                let xd: Vec<f32> = (0..n).map(|j| xq[j / QK].d * xq[j / QK].qs[j % QK] as f32).collect();
                for _ in 0..8 {
                    let row = make_row(t, n, &mut s);
                    let mut w = vec![0.0f32; n];
                    quant::dequant_row(t, &row, &mut w);
                    let want: f64 = w.iter().zip(&xd).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let r = dot_ref(t, &row, &xq);
                    let a = dot(t, &row, &xq);
                    let tol = 1e-4 * w.iter().zip(&xd).map(|(a, b)| (a * b).abs() as f64).sum::<f64>() + 1e-6;
                    assert!((r as f64 - want).abs() < tol, "{:?} ref {} want {}", t as u32, r, want);
                    assert!((a as f64 - want).abs() < tol, "{:?} avx {} want {}", t as u32, a, want);
                    let mut xa = Vec::new();
                    abs_blocks(&xq, &mut xa);
                    let a2 = dot_a(t, &row, &xq, &xa);
                    assert!((a2 as f64 - want).abs() < tol, "{:?} abs {} want {}", t as u32, a2, want);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_cpu_moe() {
        let (ne, ff) = (2048usize, 512usize);
        let mut s = 12345u64;
        let ne_exp = std::env::var("QB_EXP").ok().and_then(|v| v.parse().ok()).unwrap_or(160usize); // 160 ~ 300 MB: beyond the L3
        let (tg, td) = (GgmlType::IQ4_XS, GgmlType::Q4_K);
        let gsz = ff * tg.row_bytes(ne);
        let dsz = ne * td.row_bytes(ff);
        let mut buf = vec![0u8; ne_exp * (2 * gsz + dsz)];
        for b in buf.iter_mut() { *b = rng(&mut s) as u8; }
        // sane f16 block scales (random bytes give denormals / NaN, which hit slow FP paths)
        for e in 0..ne_exp {
            let b = e * (2 * gsz + dsz);
            for o in (b..b + 2 * gsz).step_by(136) { buf[o..o + 2].copy_from_slice(&0x1800u16.to_le_bytes()); }
            for o in (b + 2 * gsz..b + 2 * gsz + dsz).step_by(144) {
                buf[o..o + 2].copy_from_slice(&0x1800u16.to_le_bytes());
                buf[o + 2..o + 4].copy_from_slice(&0x1400u16.to_le_bytes());
            }
        }
        // sane scales are irrelevant for timing
        let x: Vec<f32> = (0..2 * ne).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut out = vec![0.0f32; 16 * ne];
        let pin: usize = std::env::var("QB_PIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for nt in [1usize, 6, 7, 8] {
            let pool = SpinPool::new_pinned(nt, pin);
            let mut sc = Scratch::new();
            for m in [1usize, 2, 8] {
                let reps = 200;
                let t0 = std::time::Instant::now();
                for rep in 0..reps {
                    let ex: Vec<CpuExpert> = (0..m).map(|k| {
                        let e = (rep * 7 + k * 13) % ne_exp;
                        let b = e * (2 * gsz + dsz);
                        CpuExpert { gate: &buf[b..b + gsz], up: &buf[b + gsz..b + 2 * gsz], down: &buf[b + 2 * gsz..b + 2 * gsz + dsz],
                            tg, tu: tg, td, x: 0, out: unsafe { out.as_mut_ptr().add(k * ne) } }
                    }).collect();
                    assert_eq!(moe(&pool, &mut sc, &x[..ne], ne, ff, &ex), m, "m distinct experts: one unit each");
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                let gbs = (m * (2 * gsz + dsz)) as f64 / (us * 1e-6) / 1e9;
                println!("threads {:2} experts {} : {:7.1} us/call  {:5.1} us/expert  {:5.1} GB/s", nt, m, us, us / m as f64, gbs);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_dot_l1() {
        let mut s = 777u64;
        for t in [GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q5_K] {
            let n = 2048;
            let row = make_row(t, n, &mut s);
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1).sin()).collect();
            let mut xq = vec![BlockQ8K::default(); n / QK];
            quantize_q8k(&x, &mut xq);
            let mut xa = Vec::new();
            abs_blocks(&xq, &mut xa);
            let reps = 200000;
            let mut acc = 0.0f32;
            let t0 = std::time::Instant::now();
            for _ in 0..reps { acc += dot(t, std::hint::black_box(&row), &xq); }
            let a = t0.elapsed().as_nanos() as f64 / reps as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..reps { acc += dot_a(t, std::hint::black_box(&row), &xq, &xa); }
            let b = t0.elapsed().as_nanos() as f64 / reps as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..reps / 10 { acc += dot_ref(t, std::hint::black_box(&row), &xq); }
            let c = t0.elapsed().as_nanos() as f64 / (reps / 10) as f64;
            println!("dot {:?}: avx {:.1} ns/row ({:.1} ns/block), abs {:.1} ns/row, scalar {:.1} ns/row  [{}]", t as u32, a, a / 8.0, b, c, acc);
        }
    }

    #[test]
    fn spin_pool_runs_all() {
        let p = SpinPool::new(6);
        for _ in 0..1000 {
            let c = AtomicUsize::new(0);
            p.run(&|_| {
                c.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(c.load(Ordering::Relaxed), 6);
        }
        std::thread::sleep(std::time::Duration::from_millis(10)); // workers park
        let c = AtomicUsize::new(0);
        p.run(&|_| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(c.load(Ordering::Relaxed), 6);
    }
}
