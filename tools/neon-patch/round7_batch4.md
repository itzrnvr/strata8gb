edit
more_vert

V3_SPEED_LOG.md exposed the single biggest remaining gap between strata8gb and PolyStrata:

PolyStrata only runs 21.1 CPU expert uses/token (11% of picks) with 1,080 VRAM slots (33% in L0..5, 30% in core, 37% in L18..23), whereas strata8gb was running 134 CPU expert uses/token (35% — 6.4× more CPU work!) because L0..5 and L18..23 had 0 VRAM slots, maybe_swap_hot never ran after prefill, and --tail-skip 5 was hardcoded off (skip_from = 8).

Combining Batch 3's remaining pieces + Batch 4 Part A (dual-pool Q5_0/IQ4_NL VRAM cache covering all 24 layers, --vram-reserve-mib 96, post-prefill burst swap, --tail-skip 5, --freeze-experts, zero-sync GPU ZHA rollback eviction, and partial-prefix parked session reuse) directly attacks Priorities A and C right now. Batch 4 Part B (in the next message after CONTINUE) delivers the full 500K multi-row cached ZHA port (patch6), 64-row cuBLAS-accelerated prefill, and the 2K→500K benchmark ladder.

Part 1: Finishing Batch 3 (Unapplied Pieces Only)
B3-1 (Finish Edit 1): Zero-GPR-Crossing AVX2 IQ3_S (iq3s_load_q2_sign) + COLS = 1..5 + _mm_prefetch

Mechanism: Replaces the 6 Zen 3 Pipe-2 GPR→XMM crossings per ib32 block with direct L1D→XMM loads (_mm_load_ss + SIGN8_LUT + SCALES_I16_YMM), freeing 3 YMM registers so COLS = 1..5 stays spill-free and adding _mm_prefetch on the next superblock.

Anchor (in mod quant, replacing Batch 2's dot_iq3_s_q8_K_1row_c through gemv_1row_cols_cpu):

code
Rust
download
content_copy
expand_less
#[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq3_s_q8_K_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 4],
        out: &mut [f32; 4],
    ) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let grid = IQ3S_GRID.as_ptr();
        let mask1 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mask2 = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
        );
        let one8 = _mm256_set1_epi8(1);
        let mut acc = [_mm256_setzero_ps(); 4];

        for i in 0..nb {
            let wp = w_row.add(i * 110);
            let dw = *lut.add(ptr::read_unaligned(wp as *const u16).to_le() as usize);
            let yoff = i * 292;
            let mut si = [_mm256_setzero_si256(); 4];
            for ib32 in 0..8 {
                let qs = wp.add(2 + ib32 * 8);
                let qh = *wp.add(66 + ib32) as usize;
                let g0 = (*grid.add(*qs.add(0) as usize | ((qh << 8) & 256)) as u64)
                    | ((*grid.add(*qs.add(1) as usize | ((qh << 7) & 256)) as u64) << 32);
                let g1 = (*grid.add(*qs.add(2) as usize | ((qh << 6) & 256)) as u64)
                    | ((*grid.add(*qs.add(3) as usize | ((qh << 5) & 256)) as u64) << 32);
                let g2 = (*grid.add(*qs.add(4) as usize | ((qh << 4) & 256)) as u64)
                    | ((*grid.add(*qs.add(5) as usize | ((qh << 3) & 256)) as u64) << 32);
                let g3 = (*grid.add(*qs.add(6) as usize | ((qh << 2) & 256)) as u64)
                    | ((*grid.add(*qs.add(7) as usize | ((qh << 1) & 256)) as u64) << 32);
                let q2 = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);
                let signs32 = ptr::read_unaligned(wp.add(74 + ib32 * 4) as *const i32);
                let s_neg = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(signs32), mask1), mask2),
                    mask2,
                );
                let s_sign = _mm256_or_si256(s_neg, one8);
                let sc_b = *wp.add(106 + (ib32 >> 1));
                let ls = if (ib32 & 1) == 0 { sc_b & 0xF } else { sc_b >> 4 } as i16;
                let sc_v = _mm256_set1_epi16(2 * ls + 1);
                let q8_off = yoff + 4 + ib32 * 32;
                for m in 0..COLS {
                    let q8 = _mm256_loadu_si256(ys[m].add(q8_off) as *const __m256i);
                    let prod = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8, s_sign));
                    si[m] = _mm256_add_epi32(si[m], _mm256_madd_epi16(prod, sc_v));
                }
            }
            for m in 0..COLS {
                let dy = ptr::read_unaligned(ys[m].add(yoff) as *const f32);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(si[m]), acc[m]);
            }
        }
        for m in 0..COLS {
            out[m] = hsum256_ps(acc[m]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq3_s_q8_K_2row_c1(n: usize, w_base: *const u8, row_bytes: usize, y_q: *const u8, out: &mut [f32; 2]) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let grid = IQ3S_GRID.as_ptr();
        let mask1 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mask2 = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
        );
        let one8 = _mm256_set1_epi8(1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);

        for i in 0..nb {
            let boff = i * 110;
            let yoff = i * 292;
            let dy = ptr::read_unaligned(y_q.add(yoff) as *const f32);
            let q8_base = y_q.add(yoff + 4);
            let wp0 = w0.add(boff);
            let wp1 = w1.add(boff);
            let mut si0 = _mm256_setzero_si256();
            let mut si1 = _mm256_setzero_si256();
            for ib32 in 0..8 {
                let q8 = _mm256_loadu_si256(q8_base.add(ib32 * 32) as *const __m256i);
                macro_rules! step_r {
                    ($wp:expr, $si:expr) => {{
                        let qs = $wp.add(2 + ib32 * 8);
                        let qh = *$wp.add(66 + ib32) as usize;
                        let g0 = (*grid.add(*qs.add(0) as usize | ((qh << 8) & 256)) as u64)
                            | ((*grid.add(*qs.add(1) as usize | ((qh << 7) & 256)) as u64) << 32);
                        let g1 = (*grid.add(*qs.add(2) as usize | ((qh << 6) & 256)) as u64)
                            | ((*grid.add(*qs.add(3) as usize | ((qh << 5) & 256)) as u64) << 32);
                        let g2 = (*grid.add(*qs.add(4) as usize | ((qh << 4) & 256)) as u64)
                            | ((*grid.add(*qs.add(5) as usize | ((qh << 3) & 256)) as u64) << 32);
                        let g3 = (*grid.add(*qs.add(6) as usize | ((qh << 2) & 256)) as u64)
                            | ((*grid.add(*qs.add(7) as usize | ((qh << 1) & 256)) as u64) << 32);
                        let q2 = _mm256_set_epi64x(g3 as i64, g2 as i64, g1 as i64, g0 as i64);
                        let signs32 = ptr::read_unaligned($wp.add(74 + ib32 * 4) as *const i32);
                        let s_neg = _mm256_cmpeq_epi8(
                            _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(signs32), mask1), mask2),
                            mask2,
                        );
                        let s_sign = _mm256_or_si256(s_neg, one8);
                        let sc_b = *$wp.add(106 + (ib32 >> 1));
                        let ls = if (ib32 & 1) == 0 { sc_b & 0xF } else { sc_b >> 4 } as i16;
                        let prod = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8, s_sign));
                        $si = _mm256_add_epi32($si, _mm256_madd_epi16(prod, _mm256_set1_epi16(2 * ls + 1)));
                    }};
                }
                step_r!(wp0, si0);
                step_r!(wp1, si1);
            }
            let d0 = *lut.add(ptr::read_unaligned(wp0 as *const u16).to_le() as usize) * dy;
            let d1 = *lut.add(ptr::read_unaligned(wp1 as *const u16).to_le() as usize) * dy;
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(si0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(si1), acc1);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq4_nl_q8_0_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 4],
        out: &mut [f32; 4],
    ) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let kvals = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];
        for ib in 0..nb {
            let p = w_row.add(ib * 18);
            let dw = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize);
            let q4 = _mm_loadu_si128(p.add(2) as *const __m128i);
            let lo = _mm_shuffle_epi8(kvals, _mm_and_si128(q4, m4));
            let hi = _mm_shuffle_epi8(kvals, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
            let qx = _mm256_set_m128i(hi, lo);
            let ax = _mm256_sign_epi8(qx, qx);
            let yoff = ib * 34;
            for m in 0..COLS {
                let yp = ys[m].add(yoff);
                let dy = *lut.add(ptr::read_unaligned(yp as *const u16).to_le() as usize);
                let qy = _mm256_loadu_si256(yp.add(2) as *const __m256i);
                let dot = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
                let pr = _mm256_madd_epi16(dot, ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(pr), acc[m]);
            }
        }
        for m in 0..COLS {
            out[m] = hsum256_ps(acc[m]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_q5_0_q8_0_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 4],
        out: &mut [f32; 4],
    ) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let m4 = _mm_set1_epi8(0x0F);
        let bias16 = _mm256_set1_epi8(16);
        let ones16 = _mm256_set1_epi16(1);
        let bit_mask = _mm_setr_epi8(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
        );
        let bm = _mm256_set_m128i(bit_mask, bit_mask);
        let shuf0 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mut acc = [_mm256_setzero_ps(); 4];
        for ib in 0..nb {
            let p = w_row.add(ib * 22);
            let dw = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize);
            let qh_u32 = ptr::read_unaligned(p.add(2) as *const i32);
            let q4 = _mm_loadu_si128(p.add(6) as *const __m128i);
            let lo = _mm_and_si128(q4, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(q4, 4), m4);
            let bx = _mm256_set_m128i(hi, lo);
            let qh_v = _mm256_shuffle_epi8(_mm256_set1_epi32(qh_u32), shuf0);
            let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, bm), bm), bias16);
            let qx = _mm256_sub_epi8(_mm256_or_si256(bx, hb), bias16);
            let ax = _mm256_sign_epi8(qx, qx);
            let yoff = ib * 34;
            for m in 0..COLS {
                let yp = ys[m].add(yoff);
                let dy = *lut.add(ptr::read_unaligned(yp as *const u16).to_le() as usize);
                let qy = _mm256_loadu_si256(yp.add(2) as *const __m256i);
                let dot = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
                let pr = _mm256_madd_epi16(dot, ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(pr), acc[m]);
            }
        }
        for m in 0..COLS {
            out[m] = hsum256_ps(acc[m]);
        }
    }

    #[inline(always)]
    pub fn gemv_1row_cols_cpu(
        ty: GgmlType,
        n_in: usize,
        w_row: &[u8],
        ys: &[*const u8],
        qrb: usize,
        out: &mut [f32],
        use_avx2: bool,
    ) {
        let mut off = 0usize;
        while off < ys.len() {
            let take = (ys.len() - off).min(4);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && matches!(ty, GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0) {
                let mut yp = [ptr::null::<u8>(); 4];
                for m in 0..take { yp[m] = ys[off + m]; }
                let mut o4 = [0.0f32; 4];
                unsafe {
                    match (ty, take) {
                        (GgmlType::IQ3_S, 1) => dot_iq3_s_q8_K_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ3_S, 2) => dot_iq3_s_q8_K_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ3_S, 3) => dot_iq3_s_q8_K_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ3_S, _) => dot_iq3_s_q8_K_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ4_NL, 1) => dot_iq4_nl_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ4_NL, 2) => dot_iq4_nl_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ4_NL, 3) => dot_iq4_nl_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::IQ4_NL, _) => dot_iq4_nl_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::Q5_0, 1) => dot_q5_0_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::Q5_0, 2) => dot_q5_0_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::Q5_0, 3) => dot_q5_0_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        (GgmlType::Q5_0, _) => dot_q5_0_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o4),
                        _ => unreachable!(),
                    }
                }
                for m in 0..take { out[off + m] = o4[m]; }
                off += take;
                continue;
            }
            for m in 0..take {
                let ysl = unsafe { std::slice::from_raw_parts(ys[off + m], qrb) };
                out[off + m] = dot_scalar(ty, n_in, w_row, ysl);
            }
            off += take;
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
#[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn iq3s_load_q2_sign(
        wp: *const u8,
        ib32: usize,
        grid: *const u32,
        sign8: *const u64,
        scales_ymm: *const [i16; 16],
    ) -> (__m256i, __m256i, __m256i) {
        let qs = wp.add(2 + ib32 * 8);
        let qh = *wp.add(66 + ib32) as usize;
        let p0 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(0) as usize | ((qh << 8) & 256)) as *const f32));
        let p1 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(1) as usize | ((qh << 7) & 256)) as *const f32));
        let p2 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(2) as usize | ((qh << 6) & 256)) as *const f32));
        let p3 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(3) as usize | ((qh << 5) & 256)) as *const f32));
        let lo = _mm_unpacklo_epi64(_mm_unpacklo_epi32(p0, p1), _mm_unpacklo_epi32(p2, p3));
        let p4 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(4) as usize | ((qh << 4) & 256)) as *const f32));
        let p5 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(5) as usize | ((qh << 3) & 256)) as *const f32));
        let p6 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(6) as usize | ((qh << 2) & 256)) as *const f32));
        let p7 = _mm_castps_si128(_mm_load_ss(grid.add(*qs.add(7) as usize | ((qh << 1) & 256)) as *const f32));
        let hi = _mm_unpacklo_epi64(_mm_unpacklo_epi32(p4, p5), _mm_unpacklo_epi32(p6, p7));
        let q2 = _mm256_set_m128i(hi, lo);

        let sg = wp.add(74 + ib32 * 4);
        let s0 = _mm_loadl_epi64(sign8.add(*sg.add(0) as usize) as *const __m128i);
        let s1 = _mm_loadl_epi64(sign8.add(*sg.add(1) as usize) as *const __m128i);
        let s2 = _mm_loadl_epi64(sign8.add(*sg.add(2) as usize) as *const __m128i);
        let s3 = _mm_loadl_epi64(sign8.add(*sg.add(3) as usize) as *const __m128i);
        let s_sign = _mm256_set_m128i(_mm_unpacklo_epi64(s2, s3), _mm_unpacklo_epi64(s0, s1));

        let sc_b = *wp.add(106 + (ib32 >> 1));
        let ls = if (ib32 & 1) == 0 { sc_b & 0xF } else { sc_b >> 4 } as usize;
        let sc_v = _mm256_loadu_si256((*scales_ymm.add(ls)).as_ptr() as *const __m256i);
        (q2, s_sign, sc_v)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq3_s_q8_K_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 5],
        out: &mut [f32; 5],
    ) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let (sign8, scales_ymm) = iq3_luts();
        let grid = IQ3S_GRID.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 5];
        for i in 0..nb {
            let wp = w_row.add(i * 110);
            if i + 1 < nb {
                _mm_prefetch(wp.add(110) as *const i8, _MM_HINT_T0);
                _mm_prefetch(wp.add(174) as *const i8, _MM_HINT_T0);
            }
            let dw = *lut.add(ptr::read_unaligned(wp as *const u16).to_le() as usize);
            let yoff = i * 292;
            let mut si = [_mm256_setzero_si256(); 5];
            for ib32 in 0..8 {
                let (q2, s_sign, sc_v) = iq3s_load_q2_sign(wp, ib32, grid, sign8, scales_ymm);
                let q8_off = yoff + 4 + ib32 * 32;
                for m in 0..COLS {
                    let q8 = _mm256_loadu_si256(ys[m].add(q8_off) as *const __m256i);
                    let prod = _mm256_maddubs_epi16(q2, _mm256_sign_epi8(q8, s_sign));
                    si[m] = _mm256_add_epi32(si[m], _mm256_madd_epi16(prod, sc_v));
                }
            }
            for m in 0..COLS {
                let dy = ptr::read_unaligned(ys[m].add(yoff) as *const f32);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(si[m]), acc[m]);
            }
        }
        for m in 0..COLS { out[m] = hsum256_ps(acc[m]); }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq3_s_q8_K_2row_c1(n: usize, w_base: *const u8, row_bytes: usize, y_q: *const u8, out: &mut [f32; 2]) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let (sign8, scales_ymm) = iq3_luts();
        let grid = IQ3S_GRID.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let (w0, w1) = (w_base, w_base.add(row_bytes));
        for i in 0..nb {
            let (boff, yoff) = (i * 110, i * 292);
            let dy = ptr::read_unaligned(y_q.add(yoff) as *const f32);
            let q8_base = y_q.add(yoff + 4);
            let (wp0, wp1) = (w0.add(boff), w1.add(boff));
            if i + 1 < nb {
                _mm_prefetch(wp0.add(110) as *const i8, _MM_HINT_T0);
                _mm_prefetch(wp1.add(110) as *const i8, _MM_HINT_T0);
            }
            let (mut si0, mut si1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for ib32 in 0..8 {
                let q8 = _mm256_loadu_si256(q8_base.add(ib32 * 32) as *const __m256i);
                let (q2_0, s0, sc0) = iq3s_load_q2_sign(wp0, ib32, grid, sign8, scales_ymm);
                si0 = _mm256_add_epi32(si0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2_0, _mm256_sign_epi8(q8, s0)), sc0));
                let (q2_1, s1, sc1) = iq3s_load_q2_sign(wp1, ib32, grid, sign8, scales_ymm);
                si1 = _mm256_add_epi32(si1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(q8, s1)), sc1));
            }
            let d0 = *lut.add(ptr::read_unaligned(wp0 as *const u16).to_le() as usize) * dy;
            let d1 = *lut.add(ptr::read_unaligned(wp1 as *const u16).to_le() as usize) * dy;
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(si0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(si1), acc1);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_iq4_nl_q8_0_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 5],
        out: &mut [f32; 5],
    ) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let kvals = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 5];
        for ib in 0..nb {
            let p = w_row.add(ib * 18);
            let dw = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize);
            let q4 = _mm_loadu_si128(p.add(2) as *const __m128i);
            let lo = _mm_shuffle_epi8(kvals, _mm_and_si128(q4, m4));
            let hi = _mm_shuffle_epi8(kvals, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
            let qx = _mm256_set_m128i(hi, lo);
            let ax = _mm256_sign_epi8(qx, qx);
            let yoff = ib * 34;
            for m in 0..COLS {
                let yp = ys[m].add(yoff);
                let dy = *lut.add(ptr::read_unaligned(yp as *const u16).to_le() as usize);
                let qy = _mm256_loadu_si256(yp.add(2) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(pr), acc[m]);
            }
        }
        for m in 0..COLS { out[m] = hsum256_ps(acc[m]); }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_q5_0_q8_0_1row_c<const COLS: usize>(
        n: usize,
        w_row: *const u8,
        ys: &[*const u8; 5],
        out: &mut [f32; 5],
    ) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let m4 = _mm_set1_epi8(0x0F);
        let bias16 = _mm256_set1_epi8(16);
        let ones16 = _mm256_set1_epi16(1);
        let bit_mask = _mm_setr_epi8(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
        );
        let bm = _mm256_set_m128i(bit_mask, bit_mask);
        let shuf0 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mut acc = [_mm256_setzero_ps(); 5];
        for ib in 0..nb {
            let p = w_row.add(ib * 22);
            let dw = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize);
            let qh_u32 = ptr::read_unaligned(p.add(2) as *const i32);
            let q4 = _mm_loadu_si128(p.add(6) as *const __m128i);
            let bx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q4, 4), m4), _mm_and_si128(q4, m4));
            let qh_v = _mm256_shuffle_epi8(_mm256_set1_epi32(qh_u32), shuf0);
            let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, bm), bm), bias16);
            let qx = _mm256_sub_epi8(_mm256_or_si256(bx, hb), bias16);
            let ax = _mm256_sign_epi8(qx, qx);
            let yoff = ib * 34;
            for m in 0..COLS {
                let yp = ys[m].add(yoff);
                let dy = *lut.add(ptr::read_unaligned(yp as *const u16).to_le() as usize);
                let qy = _mm256_loadu_si256(yp.add(2) as *const __m256i);
                let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx)), ones16);
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(pr), acc[m]);
            }
        }
        for m in 0..COLS { out[m] = hsum256_ps(acc[m]); }
    }

    #[inline(always)]
    pub fn gemv_1row_cols_cpu(
        ty: GgmlType,
        n_in: usize,
        w_row: &[u8],
        ys: &[*const u8],
        qrb: usize,
        out: &mut [f32],
        use_avx2: bool,
    ) {
        let mut off = 0usize;
        while off < ys.len() {
            let take = (ys.len() - off).min(5);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && matches!(ty, GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q5_0) {
                let mut yp = [ptr::null::<u8>(); 5];
                for m in 0..take { yp[m] = ys[off + m]; }
                let mut o5 = [0.0f32; 5];
                unsafe {
                    match (ty, take) {
                        (GgmlType::IQ3_S, 1) => dot_iq3_s_q8_K_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 2) => dot_iq3_s_q8_K_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 3) => dot_iq3_s_q8_K_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, 4) => dot_iq3_s_q8_K_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ3_S, _) => dot_iq3_s_q8_K_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 1) => dot_iq4_nl_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 2) => dot_iq4_nl_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 3) => dot_iq4_nl_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, 4) => dot_iq4_nl_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::IQ4_NL, _) => dot_iq4_nl_q8_0_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 1) => dot_q5_0_q8_0_1row_c::<1>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 2) => dot_q5_0_q8_0_1row_c::<2>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 3) => dot_q5_0_q8_0_1row_c::<3>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, 4) => dot_q5_0_q8_0_1row_c::<4>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        (GgmlType::Q5_0, _) => dot_q5_0_q8_0_1row_c::<5>(n_in, w_row.as_ptr(), &yp, &mut o5),
                        _ => unreachable!(),
                    }
                }
                for m in 0..take { out[off + m] = o5[m]; }
                off += take;
                continue;
            }
            for m in 0..take {
                let ysl = unsafe { std::slice::from_raw_parts(ys[off + m], qrb) };
                out[off + m] = dot_scalar(ty, n_in, w_row, ysl);
            }
            off += take;
        }
    }
B3-2 (Finish Edit 3): Fused ink_control3_gate_rms_q8_kernel (Full + SWA + FFN, -96 Launches/Pass) + Coalesced route_rows_ring + self_test_cpu Multi-Col Check

Mechanism: Eliminates 96 separate rms_norm launches (~1 ms WDDM launch tax) and 96 d_cur_buf VRAM roundtrips per forward pass, and bursts bell->e/w/row across 64 threads over PCIe.

Anchor (in mod cuda_src -> CtrlKernelArgs):

code
Rust
download
content_copy
expand_less
pub count: i32,
        pub n_embd: i32,
        pub rank: i32,
        pub bf16: i32,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub count: i32,
        pub n_embd: i32,
        pub rank: i32,
        pub bf16: i32,
        pub norm_w: [u64; 3],
        pub norm_out: [u64; 3],
        pub q8_out: [u64; 3],
        pub eps: f32,
        pub pad: i32,
    }

Anchor (in CUDA_KERNEL_INKLING -> CtrlKernelArgs):

code
Cuda
download
content_copy
expand_less
int count;
    int n_embd;
    int rank;
    int bf16;
};

Replacement:

code
Cuda
download
content_copy
expand_less
int count;
    int n_embd;
    int rank;
    int bf16;
    uint64_t norm_w[3];
    uint64_t norm_out[3];
    uint64_t q8_out[3];
    float eps;
    int pad;
};

Anchor (in CUDA_KERNEL_INKLING, end of ink_control3_gate_kernel):

code
Cuda
download
content_copy
expand_less
((float*)(uintptr_t)c.out[j])[row + i] = cv[j] - tanhf(fsum) * cv[j] + tanhf(gsum) * mv[j];
    }
}

Replacement:

code
Cuda
download
content_copy
expand_less
((float*)(uintptr_t)c.out[j])[row + i] = cv[j] - tanhf(fsum) * cv[j] + tanhf(gsum) * mv[j];
    }
}

extern "C" __global__ void __launch_bounds__(256)
ink_control3_gate_rms_q8_kernel(CtrlKernelArgs c) {
    __shared__ float s_ch[64], part[8];
    int j = (int)blockIdx.x, r = (int)blockIdx.y, tid = (int)threadIdx.x;
    if (j >= c.count) return;
    if (tid < c.rank) s_ch[tid] = ((const float*)(uintptr_t)c.ch[j])[(size_t)r * c.rank + tid];
    __syncthreads();
    size_t row = (size_t)r * c.n_embd;
    const float* cur_p = (const float*)(uintptr_t)c.cur[j] + row;
    const float* msg_p = (const float*)(uintptr_t)c.msg[j] + row;
    const uint8_t* gw = (const uint8_t*)(uintptr_t)c.w_gain[j];
    const uint8_t* fw = (const uint8_t*)(uintptr_t)c.w_forget[j];
    const float* nw = (const float*)(uintptr_t)c.norm_w[j];
    float* nout = (float*)(uintptr_t)c.norm_out[j];
    Q81Block* q8 = c.q8_out[j] ? ((Q81Block*)(uintptr_t)c.q8_out[j] + (size_t)r * (c.n_embd >> 5)) : nullptr;
    if (c.n_embd == 2304) {
        float val[9], ss = 0.0f;
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float cv = cur_p[i], mv = msg_p[i], gsum = 0.0f, fsum = 0.0f;
            for (int k = 0; k < c.rank; ++k) {
                float ck = s_ch[k];
                size_t idx = (size_t)k * 2304 + i;
                gsum += ctrl_wval(gw, idx, c.bf16) * ck;
                fsum += ctrl_wval(fw, idx, c.bf16) * ck;
            }
            float v = cv - tanhf(fsum) * cv + tanhf(gsum) * mv;
            val[e] = v; ss += v * v;
        }
        float sc = rsqrtf(block_sum(ss, part) / 2304.0f + c.eps);
#pragma unroll
        for (int e = 0; e < 9; ++e) {
            int i = e * 256 + tid;
            float y = val[e] * sc * (nw ? nw[i] : 1.0f);
            if (nout) nout[row + i] = y;
            if (q8) q8_1_put_warp(q8, i, y);
        }
    } else {
        float* tmp_out = (float*)(uintptr_t)c.out[j] + row;
        float ss = 0.0f;
        for (int i = tid; i < c.n_embd; i += 256) {
            float cv = cur_p[i], mv = msg_p[i], gsum = 0.0f, fsum = 0.0f;
            for (int k = 0; k < c.rank; ++k) {
                float ck = s_ch[k];
                size_t idx = (size_t)k * c.n_embd + i;
                gsum += ctrl_wval(gw, idx, c.bf16) * ck;
                fsum += ctrl_wval(fw, idx, c.bf16) * ck;
            }
            float v = cv - tanhf(fsum) * cv + tanhf(gsum) * mv;
            tmp_out[i] = v; ss += v * v;
        }
        float sc = rsqrtf(block_sum(ss, part) / (float)c.n_embd + c.eps);
        for (int i = tid; i < c.n_embd; i += 256) {
            float y = tmp_out[i] * sc * (nw ? nw[i] : 1.0f);
            if (nout) nout[row + i] = y;
            if (q8) q8_1_put_warp(q8, i, y);
        }
    }
}

Anchor (in CUDA_KERNEL_INKLING -> route_rows_ring_kernel):

code
Cuda
download
content_copy
expand_less
__shared__ int jobs;
    if (tid == 0) {
        int j = 0;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < n_used && j < 64; ++k) {
                int id = ids[r * n_used + k];
                if (id >= 0 && id < n_expert && slots[id] == 0 && k < skip_from) {
                    bell->e[j] = id;
                    bell->w[j] = w[r * n_used + k];
                    bell->row[j] = (int16_t)r;
                    ++j;
                }
            }
        }
        jobs = j;
    }
    __syncthreads();
    if (jobs == 0) {
        if (tid == 0) seq[1] = 0;
        return;
    }

Replacement:

code
Cuda
download
content_copy
expand_less
__shared__ int jobs;
    __shared__ int32_t se[64];
    __shared__ float sw[64];
    __shared__ int16_t sr[64];
    if (tid == 0) {
        int j = 0;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < n_used && j < 64; ++k) {
                int id = ids[r * n_used + k];
                if (id >= 0 && id < n_expert && slots[id] == 0 && k < skip_from) {
                    se[j] = id; sw[j] = w[r * n_used + k]; sr[j] = (int16_t)r;
                    ++j;
                }
            }
        }
        jobs = j;
    }
    __syncthreads();
    if (jobs == 0) {
        if (tid == 0) seq[1] = 0;
        return;
    }
    if (tid < jobs) {
        bell->e[tid] = se[tid];
        bell->w[tid] = sw[tid];
        bell->row[tid] = sr[tid];
    }

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub ink_ctrl_down: CuFunction,
        pub ink_control3_gate: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub ink_ctrl_down: CuFunction,
        pub ink_control3_gate: CuFunction,
        pub ink_control3_gate_rms_q8: CuFunction,

Anchor:

code
Rust
download
content_copy
expand_less
ink_ctrl_down: get_fn("ink_ctrl_down_kernel")?,
                ink_control3_gate: get_fn("ink_control3_gate_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
ink_ctrl_down: get_fn("ink_ctrl_down_kernel")?,
                ink_control3_gate: get_fn("ink_control3_gate_kernel")?,
                ink_control3_gate_rms_q8: get_fn("ink_control3_gate_rms_q8_kernel")?,

Anchor (in eval_rows — Full + SWA attention loop controllers):

code
Rust
download
content_copy
expand_less
let mut cargs = CtrlKernelArgs {
                            cur: [outs[0], outs[1], outs[2]],
                            msg: [self.scratch.d_loop_msg[ci][0].ptr, self.scratch.d_loop_msg[ci][1].ptr, self.scratch.d_loop_msg[ci][2].ptr],
                            w_down: [lq.down.gpu.ptr, lk.down.gpu.ptr, lv.down.gpu.ptr],
                            w_gain: [lq.gain.gpu.ptr, lk.gain.gpu.ptr, lv.gain.gpu.ptr],
                            w_forget: [lq.forget.gpu.ptr, lk.forget.gpu.ptr, lv.forget.gpu.ptr],
                            ch: [self.scratch.d_ch[0].ptr, self.scratch.d_ch[1].ptr, self.scratch.d_ch[2].ptr],
                            out: [self.scratch.d_cur_buf[0].ptr, self.scratch.d_cur_buf[1].ptr, self.scratch.d_cur_buf[2].ptr],
                            count: 3,
                            n_embd: n_embd as i32,
                            rank: self.spec.gate_rank as i32,
                            bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                        };
                        self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, ((3 * self.spec.gate_rank) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        self.kernels.launch(&self.cu, self.kernels.ink_control3_gate, (((n_embd + 255) / 256) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        let qn = lw.attn_q_inp_norm.as_ref().unwrap().gpu.ptr;
                        let kn = lw.attn_k_inp_norm.as_ref().unwrap().gpu.ptr;
                        let vn = lw.attn_v_inp_norm.as_ref().unwrap().gpu.ptr;
                        self.launch_rms_norm(cargs.out[0], qn, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows)?;
                        self.launch_rms_norm(cargs.out[1], kn, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_q8[1].ptr, n_embd, rows)?;
                        self.launch_rms_norm(cargs.out[2], vn, self.scratch.d_x_norm[2].ptr, self.scratch.d_x_q8[2].ptr, n_embd, rows)?;
                    }
                } else {
                    // SWA layer with attn_res_query [2304] (1 state mix)
                    let arq = lw.attn_res_query.as_ref().unwrap();
                    let aw = lw.attn_norm.as_ref().unwrap().gpu.ptr;
                    if pass == 0 {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], aw, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, rows)?;
                    } else {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], 0, 0, 0, rows)?;
                        let ci = il - self.spec.loop_start;
                        let lq = lw.loop_q.as_ref().unwrap();
                        let lk = lw.loop_k.as_ref().unwrap();
                        let lv = lw.loop_v.as_ref().unwrap();
                        let s0 = self.scratch.d_mix_out[0].ptr;
                        let mut cargs = CtrlKernelArgs {
                            cur: [s0, s0, s0],
                            msg: [self.scratch.d_loop_msg[ci][0].ptr, self.scratch.d_loop_msg[ci][1].ptr, self.scratch.d_loop_msg[ci][2].ptr],
                            w_down: [lq.down.gpu.ptr, lk.down.gpu.ptr, lv.down.gpu.ptr],
                            w_gain: [lq.gain.gpu.ptr, lk.gain.gpu.ptr, lv.gain.gpu.ptr],
                            w_forget: [lq.forget.gpu.ptr, lk.forget.gpu.ptr, lv.forget.gpu.ptr],
                            ch: [self.scratch.d_ch[0].ptr, self.scratch.d_ch[1].ptr, self.scratch.d_ch[2].ptr],
                            out: [self.scratch.d_cur_buf[0].ptr, self.scratch.d_cur_buf[1].ptr, self.scratch.d_cur_buf[2].ptr],
                            count: 3,
                            n_embd: n_embd as i32,
                            rank: self.spec.gate_rank as i32,
                            bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                        };
                        self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, ((3 * self.spec.gate_rank) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        self.kernels.launch(&self.cu, self.kernels.ink_control3_gate, (((n_embd + 255) / 256) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        for j in 0..3 {
                            self.launch_rms_norm(cargs.out[j], aw, self.scratch.d_x_norm[j].ptr, self.scratch.d_x_q8[j].ptr, n_embd, rows)?;
                        }
                    }

Replacement:

code
Rust
download
content_copy
expand_less
let qn = lw.attn_q_inp_norm.as_ref().unwrap().gpu.ptr;
                        let kn = lw.attn_k_inp_norm.as_ref().unwrap().gpu.ptr;
                        let vn = lw.attn_v_inp_norm.as_ref().unwrap().gpu.ptr;
                        let mut cargs = CtrlKernelArgs {
                            cur: [outs[0], outs[1], outs[2]],
                            msg: [self.scratch.d_loop_msg[ci][0].ptr, self.scratch.d_loop_msg[ci][1].ptr, self.scratch.d_loop_msg[ci][2].ptr],
                            w_down: [lq.down.gpu.ptr, lk.down.gpu.ptr, lv.down.gpu.ptr],
                            w_gain: [lq.gain.gpu.ptr, lk.gain.gpu.ptr, lv.gain.gpu.ptr],
                            w_forget: [lq.forget.gpu.ptr, lk.forget.gpu.ptr, lv.forget.gpu.ptr],
                            ch: [self.scratch.d_ch[0].ptr, self.scratch.d_ch[1].ptr, self.scratch.d_ch[2].ptr],
                            out: [self.scratch.d_cur_buf[0].ptr, self.scratch.d_cur_buf[1].ptr, self.scratch.d_cur_buf[2].ptr],
                            count: 3, n_embd: n_embd as i32, rank: self.spec.gate_rank as i32,
                            bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                            norm_w: [qn, kn, vn],
                            norm_out: [self.scratch.d_x_norm[0].ptr, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_norm[2].ptr],
                            q8_out: [self.scratch.d_x_q8[0].ptr, self.scratch.d_x_q8[1].ptr, self.scratch.d_x_q8[2].ptr],
                            eps: self.spec.eps, pad: 0,
                        };
                        self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, ((3 * self.spec.gate_rank) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        self.kernels.launch(&self.cu, self.kernels.ink_control3_gate_rms_q8, (3, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    }
                } else {
                    let arq = lw.attn_res_query.as_ref().unwrap();
                    let aw = lw.attn_norm.as_ref().unwrap().gpu.ptr;
                    if pass == 0 {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], aw, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, rows)?;
                    } else {
                        self.launch_mix(&cur_states, arq.gpu.ptr, &[self.scratch.d_mix_out[0].ptr], 0, 0, 0, rows)?;
                        let ci = il - self.spec.loop_start;
                        let lq = lw.loop_q.as_ref().unwrap();
                        let lk = lw.loop_k.as_ref().unwrap();
                        let lv = lw.loop_v.as_ref().unwrap();
                        let s0 = self.scratch.d_mix_out[0].ptr;
                        let mut cargs = CtrlKernelArgs {
                            cur: [s0, s0, s0],
                            msg: [self.scratch.d_loop_msg[ci][0].ptr, self.scratch.d_loop_msg[ci][1].ptr, self.scratch.d_loop_msg[ci][2].ptr],
                            w_down: [lq.down.gpu.ptr, lk.down.gpu.ptr, lv.down.gpu.ptr],
                            w_gain: [lq.gain.gpu.ptr, lk.gain.gpu.ptr, lv.gain.gpu.ptr],
                            w_forget: [lq.forget.gpu.ptr, lk.forget.gpu.ptr, lv.forget.gpu.ptr],
                            ch: [self.scratch.d_ch[0].ptr, self.scratch.d_ch[1].ptr, self.scratch.d_ch[2].ptr],
                            out: [self.scratch.d_cur_buf[0].ptr, self.scratch.d_cur_buf[1].ptr, self.scratch.d_cur_buf[2].ptr],
                            count: 3, n_embd: n_embd as i32, rank: self.spec.gate_rank as i32,
                            bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                            norm_w: [aw, aw, aw],
                            norm_out: [self.scratch.d_x_norm[0].ptr, self.scratch.d_x_norm[1].ptr, self.scratch.d_x_norm[2].ptr],
                            q8_out: [self.scratch.d_x_q8[0].ptr, self.scratch.d_x_q8[1].ptr, self.scratch.d_x_q8[2].ptr],
                            eps: self.spec.eps, pad: 0,
                        };
                        self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, ((3 * self.spec.gate_rank) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                        self.kernels.launch(&self.cu, self.kernels.ink_control3_gate_rms_q8, (3, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    }

Anchor (in eval_rows — FFN loop controller):

code
Rust
download
content_copy
expand_less
let mut cargs = CtrlKernelArgs {
                        cur: [self.scratch.d_mix_out[0].ptr, 0, 0],
                        msg: [self.scratch.d_loop_msg[ci][3].ptr, 0, 0],
                        w_down: [lf.down.gpu.ptr, 0, 0],
                        w_gain: [lf.gain.gpu.ptr, 0, 0],
                        w_forget: [lf.forget.gpu.ptr, 0, 0],
                        ch: [self.scratch.d_ch[0].ptr, 0, 0],
                        out: [self.scratch.d_cur_buf[0].ptr, 0, 0],
                        count: 1,
                        n_embd: n_embd as i32,
                        rank: self.spec.gate_rank as i32,
                        bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                    };
                    self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, (self.spec.gate_rank as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    self.kernels.launch(&self.cu, self.kernels.ink_control3_gate, (((n_embd + 255) / 256) as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    self.launch_rms_norm(cargs.out[0], lw.ffn_norm.gpu.ptr, self.scratch.d_x_norm[0].ptr, self.scratch.d_x_q8[0].ptr, n_embd, rows)?;

Replacement:

code
Rust
download
content_copy
expand_less
let mut cargs = CtrlKernelArgs {
                        cur: [self.scratch.d_mix_out[0].ptr, 0, 0],
                        msg: [self.scratch.d_loop_msg[ci][3].ptr, 0, 0],
                        w_down: [lf.down.gpu.ptr, 0, 0],
                        w_gain: [lf.gain.gpu.ptr, 0, 0],
                        w_forget: [lf.forget.gpu.ptr, 0, 0],
                        ch: [self.scratch.d_ch[0].ptr, 0, 0],
                        out: [self.scratch.d_cur_buf[0].ptr, 0, 0],
                        count: 1, n_embd: n_embd as i32, rank: self.spec.gate_rank as i32,
                        bf16: if self.opts.loop_bf16 { 1 } else { 0 },
                        norm_w: [lw.ffn_norm.gpu.ptr, 0, 0],
                        norm_out: [self.scratch.d_x_norm[0].ptr, 0, 0],
                        q8_out: [self.scratch.d_x_q8[0].ptr, 0, 0],
                        eps: self.spec.eps, pad: 0,
                    };
                    self.kernels.launch(&self.cu, self.kernels.ink_ctrl_down, (self.spec.gate_rank as u32, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;
                    self.kernels.launch(&self.cu, self.kernels.ink_control3_gate_rms_q8, (1, rows as u32, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut cargs)])?;

Anchor (in self_test_cpu — add multi-col AVX2 parity check):

code
Rust
download
content_copy
expand_less
assert!(max_diff < 1e-4, "{} SIMD vs scalar mismatch {}", tname, max_diff);
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
assert!(max_diff < 1e-4, "{} SIMD vs scalar mismatch {}", tname, max_diff);
            if matches!(ti.ty, quant::GgmlType::IQ3_S | quant::GgmlType::IQ4_NL | quant::GgmlType::Q5_0) {
                let ys = [act.as_ptr(); 5];
                let mut o5 = [0.0f32; 5];
                let mut o2 = [0.0f32; 2];
                quant::gemv_1row_cols_cpu(ti.ty, n_in, &raw[..rb], &ys, act.len(), &mut o5, true);
                quant::gemv_2rows_col1_cpu(ti.ty, n_in, &raw[..2 * rb], rb, &act, &mut o2, true);
                for m in 0..5 {
                    assert!((o5[m] - simd_out[0]).abs() < 1e-4, "{} 1row_cols[{}] mismatch", tname, m);
                }
                assert!((o2[0] - simd_out[0]).abs() < 1e-4 && (o2[1] - simd_out[1]).abs() < 1e-4, "{} 2row_c1 mismatch", tname);
            }
        }
    }
Part 2: Batch 4A — Dual-Pool All-24-Layer Hot-Expert Cache + Reserve 96 + Tail-Skip + Zero-Sync ZHA Rollback & Partial-Prefix Parked KV Reuse
B4-1 (~15–22 ms/tok expected gain!): Dual-Pool Q5_0+IQ4_NL VRAM Expert Cache Across All 24 Layers + --vram-reserve-mib 96 + Post-Prefill Hot-Expert Burst Swap + --tail-skip 5 + --freeze-experts

Mechanism: Ports PolyStrata's two highest-impact decode levers (patch7 reserve 96 + dynamic Zipf caching across all 24 layers + STRATA_ROUTE_TAIL_SKIP=5): allocates a small Q5_0-sized slot sub-pool so hot L0..5 experts live in VRAM alongside IQ4_NL slots for L6..23, runs a post-prefill swap burst + active decode warm-up swaps (dropping CPU picks from ~134 → ~20–25/tok), and skips non-resident rank 6–8 tail experts unless --tail-skip 8 or --freeze-experts is set.

Anchor (in RunOptions struct & Default):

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
                vram_reserve_mib: 192,
                threads: 11,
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
        pub tail_skip: usize,
        pub freeze_experts: bool,
        pub prefill_batch: usize,
    }

    impl Default for RunOptions {
        fn default() -> Self {
            Self {
                kv_fmt: KvFmt::Q8_0,
                max_context: 4096,
                attn_requant: None,
                loop_bf16: false,
                vram_reserve_mib: 96,
                threads: 11,
                zha_pool: 320,
                zha_max_sel: 64,
                gpu_experts_limit: None,
                expert_swaps: true,
                session_reuse: true,
                park_mib: 1024,
                checkpoints: 8,
                ckpt_every: 2048,
                msg_state_mode: 0,
                draft_model: None,
                draft_conf: 0.0,
                max_draft: 7,
                profile: false,
                tail_skip: 5,
                freeze_experts: false,
                prefill_batch: 64,
            }
        }
    }

Anchor (in HybridMoECache struct — add slot_cap: Vec<usize>):

code
Rust
download
content_copy
expand_less
pub slot_pools: Vec<GpuAlloc>,
        pub slot_addrs: Vec<u64>,
        pub slot_stride: usize,

Replacement:

code
Rust
download
content_copy
expand_less
pub slot_pools: Vec<GpuAlloc>,
        pub slot_addrs: Vec<u64>,
        pub slot_cap: Vec<usize>,
        pub slot_stride: usize,

Anchor (in HybridMoECache::new — dual-pool allocation & balanced 24-layer initial seeding):

code
Rust
download
content_copy
expand_less
let free = cu.free_vram();
            let reserve = opts.vram_reserve_mib << 20;
            let avail_for_exps = free.saturating_sub(reserve);
            let total_possible = avail_for_exps / slot_stride;
            let total_model_exps = spec.n_layer * spec.n_expert;
            let mut n_slots0 = opts
                .gpu_experts_limit
                .unwrap_or(total_possible)
                .min(total_possible)
                .min(total_model_exps);
            let slot_pool0 = loop {
                match GpuAlloc::new(cu, n_slots0.max(1) * slot_stride) {
                    Ok(p) => break p,
                    Err(_) if n_slots0 > 64 => {
                        n_slots0 = n_slots0.saturating_sub(64);
                    }
                    Err(e) => return Err(e),
                }
            };
            let mut slot_pools = vec![slot_pool0];
            let mut n_slots = n_slots0;
            // On Windows WDDM, the first large cuMemAlloc often evicts idle desktop pages and reveals more free VRAM.
            if opts.gpu_experts_limit.is_none() && n_slots < total_model_exps {
                let free2 = cu.free_vram();
                if free2 > reserve + (256 << 20) {
                    let mut n_extra = ((free2 - reserve) / slot_stride).min(total_model_exps - n_slots);
                    while n_extra >= 16 {
                        match GpuAlloc::new(cu, n_extra * slot_stride) {
                            Ok(p2) => {
                                n_slots += n_extra;
                                slot_pools.push(p2);
                                break;
                            }
                            Err(_) if n_extra > 64 => {
                                n_extra = n_extra.saturating_sub(64);
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
            let mut slot_addrs = Vec::with_capacity(n_slots);
            let mut rem_slots = n_slots;
            for pool in &slot_pools {
                let cap = (pool.bytes / slot_stride).min(rem_slots);
                for s in 0..cap {
                    slot_addrs.push(pool.ptr + (s * slot_stride) as u64);
                }
                rem_slots -= cap;
            }

            eprintln!(
                "[strata8gb] MoE planner: avail={:.1} MiB (after={:.1} MiB), reserve={} MiB, slot_stride={:.2} MiB -> allocated {} slots across {} pool(s)",
                free as f64 / (1u64 << 20) as f64,
                cu.free_vram() as f64 / (1u64 << 20) as f64,
                opts.vram_reserve_mib,
                slot_stride as f64 / (1u64 << 20) as f64,
                n_slots,
                slot_pools.len()
            );
            let mut resident = vec![vec![-1i32; spec.n_expert]; spec.n_layer];
            let mut h_gu_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut h_dn_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut slot_meta = Vec::with_capacity(n_slots);
            let mut layer_gpu_count = vec![0usize; spec.n_layer];
            let swap_pin = PinnedAlloc::new(cu, max_stride)?;
            let prof = Arc::new(BellProfile::new());

            // Sequential per-layer order (core loop 6..18 first, visited 3x per token, then prologue/coda)
            let mut layer_order = Vec::with_capacity(spec.n_layer);
            for il in spec.loop_start..spec.loop_end {
                layer_order.push(il);
            }
            for il in (0..spec.loop_start).rev() {
                layer_order.push(il);
            }
            for il in spec.loop_end..spec.n_layer {
                layer_order.push(il);
            }

            let mut cur_slot = 0usize;
            'fill_core_rr: for e in 0..spec.n_expert {
                for &il in &layer_order[..(spec.loop_end - spec.loop_start)] {
                    if cur_slot >= n_slots {
                        break 'fill_core_rr;
                    }
                    let lw = &layers[il];
                    let p_gu = slot_addrs[cur_slot];
                    let p_dn = p_gu + lw.gu_exp_bytes as u64;
                    let gu_b = unsafe { std::slice::from_raw_parts((lw.gu_host_ptr as *const u8).add(e * lw.gu_exp_bytes), lw.gu_exp_bytes) };
                    let dn_b = unsafe { std::slice::from_raw_parts((lw.dn_host_ptr as *const u8).add(e * lw.dn_exp_bytes), lw.dn_exp_bytes) };
                    cu.htod_async(p_gu, gu_b, cu.st_main)?;
                    cu.htod_async(p_dn, dn_b, cu.st_main)?;
                    resident[il][e] = cur_slot as i32;
                    h_gu_slots[il][e] = p_gu;
                    h_dn_slots[il][e] = p_dn;
                    slot_meta.push(ExpertSlotMeta {
                        layer: il as i32,
                        expert: e as i32,
                        gu_off: cur_slot * slot_stride,
                        dn_off: cur_slot * slot_stride + lw.gu_exp_bytes,
                    });
                    layer_gpu_count[il] += 1;
                    cur_slot += 1;
                }
                if (e & 15) == 15 {
                    cu.sync()?;
                }
            }
            'fill_outer_rr: for e in 0..spec.n_expert {
                for &il in &layer_order[(spec.loop_end - spec.loop_start)..] {
                    if cur_slot >= n_slots {
                        break 'fill_outer_rr;
                    }
                    let lw = &layers[il];
                    if lw.gu_exp_bytes + lw.dn_exp_bytes > slot_stride { continue; }
                    let p_gu = slot_addrs[cur_slot];
                    let p_dn = p_gu + lw.gu_exp_bytes as u64;
                    let gu_b = unsafe { std::slice::from_raw_parts((lw.gu_host_ptr as *const u8).add(e * lw.gu_exp_bytes), lw.gu_exp_bytes) };
                    let dn_b = unsafe { std::slice::from_raw_parts((lw.dn_host_ptr as *const u8).add(e * lw.dn_exp_bytes), lw.dn_exp_bytes) };
                    cu.htod_async(p_gu, gu_b, cu.st_main)?;
                    cu.htod_async(p_dn, dn_b, cu.st_main)?;
                    resident[il][e] = cur_slot as i32;
                    h_gu_slots[il][e] = p_gu;
                    h_dn_slots[il][e] = p_dn;
                    slot_meta.push(ExpertSlotMeta {
                        layer: il as i32,
                        expert: e as i32,
                        gu_off: cur_slot * slot_stride,
                        dn_off: cur_slot * slot_stride + lw.gu_exp_bytes,
                    });
                    layer_gpu_count[il] += 1;
                    cur_slot += 1;
                }
                if (e & 15) == 15 {
                    cu.sync()?;
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
let free = cu.free_vram();
            let reserve = opts.vram_reserve_mib.max(64) << 20;
            let avail_for_exps = free.saturating_sub(reserve);
            let total_model_exps = spec.n_layer * spec.n_expert;
            let big_layers: Vec<usize> = (0..spec.n_layer)
                .filter(|&il| layers[il].gu_exp_bytes + layers[il].dn_exp_bytes > slot_stride)
                .collect();
            let small_outer: Vec<usize> = (0..spec.n_layer)
                .filter(|&il| (il < spec.loop_start || il >= spec.loop_end) && layers[il].gu_exp_bytes + layers[il].dn_exp_bytes <= slot_stride)
                .collect();
            let max_cap_total = opts.gpu_experts_limit.unwrap_or(total_model_exps).min(total_model_exps);

            // Reserve dedicated large (Q5_0) slots for hot experts in L0..5 (~36/layer), rest in tight IQ4_NL slots.
            let mut n_big = if !big_layers.is_empty() && max_stride > slot_stride {
                (big_layers.len() * 36).min(avail_for_exps / max_stride / 4).min(max_cap_total)
            } else {
                0
            };
            let mut slot_pools: Vec<GpuAlloc> = Vec::new();
            let mut slot_addrs: Vec<u64> = Vec::new();
            let mut slot_cap: Vec<usize> = Vec::new();
            if n_big > 0 {
                while n_big >= 16 {
                    if let Ok(p) = GpuAlloc::new(cu, n_big * max_stride) {
                        for s in 0..n_big {
                            slot_addrs.push(p.ptr + (s * max_stride) as u64);
                            slot_cap.push(max_stride);
                        }
                        slot_pools.push(p);
                        break;
                    }
                    n_big = n_big.saturating_sub(16);
                }
            }
            let n_big_alloc = slot_addrs.len();
            let free_after_big = cu.free_vram();
            let rem_cap = max_cap_total.saturating_sub(n_big_alloc);
            let mut n_small = (free_after_big.saturating_sub(reserve) / slot_stride).min(rem_cap);
            while n_small >= 16 {
                match GpuAlloc::new(cu, n_small * slot_stride) {
                    Ok(p) => {
                        for s in 0..n_small {
                            slot_addrs.push(p.ptr + (s * slot_stride) as u64);
                            slot_cap.push(slot_stride);
                        }
                        slot_pools.push(p);
                        break;
                    }
                    Err(_) if n_small > 64 => n_small = n_small.saturating_sub(64),
                    Err(e) => if slot_addrs.is_empty() { return Err(e); } else { break; },
                }
            }
            // WDDM second-pass reclaim after first big alloc evicts idle desktop pages
            if opts.gpu_experts_limit.is_none() && slot_addrs.len() < total_model_exps {
                let free2 = cu.free_vram();
                if free2 > reserve + (128 << 20) {
                    let mut n_extra = ((free2 - reserve) / slot_stride).min(total_model_exps - slot_addrs.len());
                    while n_extra >= 16 {
                        if let Ok(p2) = GpuAlloc::new(cu, n_extra * slot_stride) {
                            for s in 0..n_extra {
                                slot_addrs.push(p2.ptr + (s * slot_stride) as u64);
                                slot_cap.push(slot_stride);
                            }
                            slot_pools.push(p2);
                            break;
                        }
                        n_extra = n_extra.saturating_sub(32);
                    }
                }
            }
            let n_slots = slot_addrs.len();
            eprintln!(
                "[strata8gb] MoE planner: avail={:.1} MiB (after={:.1} MiB), reserve={} MiB -> {} slots ({} big @{:.2} MiB + {} tight @{:.2} MiB)",
                free as f64 / (1u64 << 20) as f64,
                cu.free_vram() as f64 / (1u64 << 20) as f64,
                opts.vram_reserve_mib,
                n_slots,
                n_big_alloc,
                max_stride as f64 / (1u64 << 20) as f64,
                n_slots - n_big_alloc,
                slot_stride as f64 / (1u64 << 20) as f64
            );
            let mut resident = vec![vec![-1i32; spec.n_expert]; spec.n_layer];
            let mut h_gu_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut h_dn_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut slot_meta = vec![ExpertSlotMeta { layer: -1, expert: -1, gu_off: 0, dn_off: 0 }; n_slots];
            let mut layer_gpu_count = vec![0usize; spec.n_layer];
            let swap_pin = PinnedAlloc::new(cu, max_stride)?;
            let prof = Arc::new(BellProfile::new());

            let mut seed_slot = |si: usize, il: usize, e: usize| -> Result<(), String> {
                let lw = &layers[il];
                let p_gu = slot_addrs[si];
                let p_dn = p_gu + lw.gu_exp_bytes as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((lw.gu_host_ptr as *const u8).add(e * lw.gu_exp_bytes), lw.gu_exp_bytes) };
                let dn_b = unsafe { std::slice::from_raw_parts((lw.dn_host_ptr as *const u8).add(e * lw.dn_exp_bytes), lw.dn_exp_bytes) };
                cu.htod_async(p_gu, gu_b, cu.st_main)?;
                cu.htod_async(p_dn, dn_b, cu.st_main)?;
                resident[il][e] = si as i32;
                h_gu_slots[il][e] = p_gu;
                h_dn_slots[il][e] = p_dn;
                slot_meta[si] = ExpertSlotMeta { layer: il as i32, expert: e as i32, gu_off: 0, dn_off: lw.gu_exp_bytes };
                layer_gpu_count[il] += 1;
                Ok(())
            };

            // 1) Seed big slots round-robin across L0..5 (Q5_0 layers)
            let mut cur_big = 0usize;
            'seed_big: for e in 0..spec.n_expert {
                for &il in &big_layers {
                    if cur_big >= n_big_alloc { break 'seed_big; }
                    seed_slot(cur_big, il, e)?;
                    cur_big += 1;
                }
                if (e & 15) == 15 { cu.sync()?; }
            }
            // 2) Seed ~36 slots/layer across L18..23 (IQ4_NL outer), then ALL remaining tight slots across L6..17 (core)
            let mut cur_small = n_big_alloc;
            let outer_target = (small_outer.len() * 36).min((n_slots - n_big_alloc) / 4);
            let outer_end = n_big_alloc + outer_target;
            'seed_outer: for e in 0..spec.n_expert {
                for &il in &small_outer {
                    if cur_small >= outer_end { break 'seed_outer; }
                    seed_slot(cur_small, il, e)?;
                    cur_small += 1;
                }
                if (e & 15) == 15 { cu.sync()?; }
            }
            'seed_core: for e in 0..spec.n_expert {
                for il in spec.loop_start..spec.loop_end {
                    if cur_small >= n_slots { break 'seed_core; }
                    seed_slot(cur_small, il, e)?;
                    cur_small += 1;
                }
                if (e & 15) == 15 { cu.sync()?; }
            }
            // Any leftover slots (if > 1536 tight slots): top up small_outer
            'seed_rest: for e in 0..spec.n_expert {
                for &il in &small_outer {
                    if cur_small >= n_slots { break 'seed_rest; }
                    if resident[il][e] >= 0 { continue; }
                    seed_slot(cur_small, il, e)?;
                    cur_small += 1;
                }
                if (e & 15) == 15 { cu.sync()?; }
            }
            let cur_slot = cur_big + (cur_small - n_big_alloc);

Anchor (in HybridMoECache::new return Ok(Self { ... })):

code
Rust
download
content_copy
expand_less
Ok(Self {
                slot_pools,
                slot_addrs,
                slot_stride,

Replacement:

code
Rust
download
content_copy
expand_less
Ok(Self {
                slot_pools,
                slot_addrs,
                slot_cap,
                slot_stride,

Anchor (in HybridMoECache::maybe_swap_hot — capacity-aware dual-pool swaps + lower warm-up threshold so Zipf hot experts in all 24 layers enter VRAM immediately):

code
Rust
download
content_copy
expand_less
let mut swaps = 0usize;
            let mut dirty = vec![false; spec.n_layer];
            for _ in 0..max_swaps {
                let mut best_u = -1i64;
                let mut best_loc = (0usize, 0usize);
                for il in 0..spec.n_layer {
                    if layers[il].gu_exp_bytes + layers[il].dn_exp_bytes > self.slot_stride { continue; }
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
                if best_u <= 4 {
                    break;
                }
                let mut cold_u = i64::MAX;
                let mut cold_slot = usize::MAX;
                for (si, m) in self.slot_meta.iter().enumerate() {
                    if m.layer >= 0 {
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
                if cold_slot == usize::MAX || best_u < cold_u.saturating_mul(2).max(6) {
                    break;
                }

Replacement:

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

Anchor (in eval_rows — wire --tail-skip into route_rows_ring's skip_from):

code
Rust
download
content_copy
expand_less
let (mut p_ids, mut p_rw, mut p_sl, mut sf_i, mut ly_i, mut p_xm2, mut p_hxp, mut ne_m) =
                        (self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_gu_slots[il].ptr, self.spec.n_used as i32, il as i32, self.scratch.d_x_norm[0].ptr, self.moe.hx_pin.dev, n_embd as i32);

Replacement:

code
Rust
download
content_copy
expand_less
let skip_from = if self.opts.tail_skip == 0 || self.opts.tail_skip > self.spec.n_used {
                        self.spec.n_used as i32
                    } else {
                        self.opts.tail_skip as i32
                    };
                    let (mut p_ids, mut p_rw, mut p_sl, mut sf_i, mut ly_i, mut p_xm2, mut p_hxp, mut ne_m) =
                        (self.scratch.d_moe_ids.ptr, self.scratch.d_moe_w.ptr, self.moe.d_gu_slots[il].ptr, skip_from, il as i32, self.scratch.d_x_norm[0].ptr, self.moe.hx_pin.dev, n_embd as i32);

Anchor (in prefill_prompt — run post-prefill hot-expert swap burst so decode starts warm across all 24 layers!):

code
Rust
download
content_copy
expand_less
let end_ck = self.capture_checkpoint(self.pos)?;
            self.sessions.active_ckpts.push(end_ck);
            while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                self.sessions.active_ckpts.remove(0);
            }
            Ok(reused)

Replacement:

code
Rust
download
content_copy
expand_less
let end_ck = self.capture_checkpoint(self.pos)?;
            self.sessions.active_ckpts.push(end_ck);
            while self.sessions.active_ckpts.len() > self.sessions.max_ckpts {
                self.sessions.active_ckpts.remove(0);
            }
            if self.opts.expert_swaps && !self.opts.freeze_experts {
                let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 96);
            }
            Ok(reused)

Anchor (in generate_tokens — respect --freeze-experts and allow faster warm-up swaps in both spec & AR branches):

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && (step_idx & 15) == 15 {
                            let tsw = Instant::now();
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 4);
                            if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                        }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1200 && (step_idx & 1) == 1) || (step_idx & 15) == 15) {
                            let tsw = Instant::now();
                            let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 12);
                            if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                        }

Anchor (second swap check in generate_tokens, AR branch):

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && (step_idx & 15) == 15 {
                    let tsw = Instant::now();
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 4);
                    if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                }

Replacement:

code
Rust
download
content_copy
expand_less
if self.opts.expert_swaps && !self.opts.freeze_experts && ((self.moe.total_swaps < 1200 && (step_idx & 3) == 3) || (step_idx & 15) == 15) {
                    let tsw = Instant::now();
                    let _ = self.moe.maybe_swap_hot(&self.cu, &self.spec, &self.layers, 8);
                    if self.prof_active { self.prof.swap_ms += tsw.elapsed().as_secs_f64() * 1000.0; }
                }

Anchor (in server::print_usage + parse_cli — add --tail-skip, --freeze-experts, --prefill-batch):

code
Rust
download
content_copy
expand_less
"--gpu-experts" => cfg.run_opts.gpu_experts_limit = Some(next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --gpu-experts")?),
                "--no-expert-swaps" => cfg.run_opts.expert_swaps = false,

Replacement:

code
Rust
download
content_copy
expand_less
"--gpu-experts" => cfg.run_opts.gpu_experts_limit = Some(next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --gpu-experts")?),
                "--no-expert-swaps" | "--freeze-experts" => { cfg.run_opts.expert_swaps = false; cfg.run_opts.freeze_experts = true; }
                "--tail-skip" => cfg.run_opts.tail_skip = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --tail-skip")?,
                "--prefill-batch" => cfg.run_opts.prefill_batch = next_val(args, &mut i, a)?.parse().map_err(|_| "Bad --prefill-batch")?,
B4-2 (Priority A — KV Cache Reuse & Zero-Sync Rollback): GPU zha_cache_evict_from_kernel + Preserve Prompt Checkpoint + Partial-Prefix Parked Session Matching

Mechanism: Ports patch6 Bug #2 (zha_cache_evict_from_kernel runs on GPU in < 2 µs with zero host sync and is a complete no-op when speculative rollback stays inside the current 64-token chunk), pins the base/prompt checkpoint so multi-turn chats don't evict it, and allows parked sessions to hit partial prefixes via stored checkpoints instead of demanding a 100% exact prefix match.

Anchor (in CUDA_KERNEL_ZHA_DF2, right before // ---- DFlash2 Drafter Kernels):

code
Cuda
download
content_copy
expand_less
// ---- DFlash2 Drafter Kernels (SM80+ INT8 MMA Tensor Core + BF16 KV Ring + Top-K Selection) ----

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void zha_cache_evict_from_kernel(
    int32_t* __restrict__ owner, int32_t* __restrict__ cmap,
    int n_kv, int P, int max_chunks, int from_chunk) {
    int g = (int)blockIdx.y;
    int s = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_kv || s >= P) return;
    int32_t* own = owner + (size_t)g * P;
    int32_t c = own[s];
    if (c >= from_chunk) {
        own[s] = -1;
        if (c < max_chunks) cmap[(size_t)g * max_chunks + c] = -1;
    }
}

// ---- DFlash2 Drafter Kernels (SM80+ INT8 MMA Tensor Core + BF16 KV Ring + Top-K Selection) ----

Anchor (in CudaKernels struct & compile):

code
Rust
download
content_copy
expand_less
pub zha_pool_fill: CuFunction,
        pub zha_attend_exact_dec: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub zha_pool_fill: CuFunction,
        pub zha_attend_exact_dec: CuFunction,
        pub zha_cache_evict_from: CuFunction,

Anchor:

code
Rust
download
content_copy
expand_less
zha_pool_fill: get_fn("zha_pool_fill_kernel")?,
                zha_attend_exact_dec: get_fn("zha_attend_exact_dec_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
zha_pool_fill: get_fn("zha_pool_fill_kernel")?,
                zha_attend_exact_dec: get_fn("zha_attend_exact_dec_kernel")?,
                zha_cache_evict_from: get_fn("zha_cache_evict_from_kernel")?,

Anchor (in ZhaLayerCache::evict_from and its two call sites in restore_checkpoint & rewind_speculative):

code
Rust
download
content_copy
expand_less
pub fn evict_from(&mut self, cu: &CuContextState, new_pos: usize, n_kv: usize) -> Result<(), String> {
            let new_chunks = new_pos / self.csz;
            if new_chunks >= self.built_chunks {
                return Ok(());
            }
            let mut cmap = vec![0i32; n_kv * self.max_chunks];
            let mut owner = vec![0i32; n_kv * self.pool_chunks];
            cu.dtoh(unsafe { std::slice::from_raw_parts_mut(cmap.as_mut_ptr() as *mut u8, cmap.len() * 4) }, self.d_cmap.ptr)?;
            cu.dtoh(unsafe { std::slice::from_raw_parts_mut(owner.as_mut_ptr() as *mut u8, owner.len() * 4) }, self.d_owner.ptr)?;
            for g in 0..n_kv {
                for c in new_chunks..self.built_chunks {
                    cmap[g * self.max_chunks + c] = -1;
                }
                for s in 0..self.pool_chunks {
                    let c = owner[g * self.pool_chunks + s];
                    if c >= new_chunks as i32 {
                        owner[g * self.pool_chunks + s] = -1;
                    }
                }
            }
            cu.htod(self.d_cmap.ptr, unsafe { std::slice::from_raw_parts(cmap.as_ptr() as *const u8, cmap.len() * 4) })?;
            cu.htod(self.d_owner.ptr, unsafe { std::slice::from_raw_parts(owner.as_ptr() as *const u8, owner.len() * 4) })?;
            self.built_chunks = new_chunks;
            Ok(())
        }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn evict_from(&mut self, cu: &CuContextState, kernels: &CudaKernels, new_pos: usize, n_kv: usize) -> Result<(), String> {
            let new_chunks = new_pos / self.csz;
            if new_chunks >= self.built_chunks {
                return Ok(());
            }
            if new_chunks == 0 {
                return self.reset(cu);
            }
            let (mut pow, mut pcm, mut nkv_i, mut p_i, mut mc_i, mut fc_i) = (
                self.d_owner.ptr, self.d_cmap.ptr,
                n_kv as i32, self.pool_chunks as i32, self.max_chunks as i32, new_chunks as i32,
            );
            kernels.launch(
                cu,
                kernels.zha_cache_evict_from,
                (((self.pool_chunks + 255) / 256) as u32, n_kv as u32, 1),
                (256, 1, 1),
                0,
                cu.st_main,
                &mut [cptr(&mut pow), cptr(&mut pcm), cptr(&mut nkv_i), cptr(&mut p_i), cptr(&mut mc_i), cptr(&mut fc_i)],
            )?;
            self.built_chunks = new_chunks;
            Ok(())
        }

Anchor (in restore_checkpoint & rewind_speculative — pass &self.kernels to evict_from):

code
Rust
download
content_copy
expand_less
VisitKv::Zha(z) => {
                        z.evict_from(&self.cu, pos, self.spec.n_kv)?;

Replacement:

code
Rust
download
content_copy
expand_less
VisitKv::Zha(z) => {
                        z.evict_from(&self.cu, &self.kernels, pos, self.spec.n_kv)?;

Anchor (in rewind_speculative):

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                if let VisitKv::Zha(z) = kv {
                    z.evict_from(&self.cu, new_pos, self.spec.n_kv)?;
                }
            }

Replacement:

code
Rust
download
content_copy
expand_less
for kv in &mut self.kvs {
                if let VisitKv::Zha(z) = kv {
                    z.evict_from(&self.cu, &self.kernels, new_pos, self.spec.n_kv)?;
                }
            }

Anchor (in ParkedSession, park_current, unpark_session, and resume_prefix — keep multi-checkpoint history in parked sessions for partial-prefix KV reuse):

code
Rust
download
content_copy
expand_less
#[derive(Clone)]
    pub struct ParkedSession {
        pub tokens: Vec<i32>,
        pub ckpt: Checkpoint,
        pub full_k: Vec<Vec<u8>>, // 8 full visits, [0..ckpt.pos]
        pub full_v: Vec<Vec<u8>>,
        pub last_used: u64,
        pub bytes: usize,
    }

Replacement:

code
Rust
download
content_copy
expand_less
#[derive(Clone)]
    pub struct ParkedSession {
        pub tokens: Vec<i32>,
        pub ckpts: Vec<Checkpoint>,
        pub full_k: Vec<Vec<u8>>, // 8 full visits, [0..tokens.len()]
        pub full_v: Vec<Vec<u8>>,
        pub last_used: u64,
        pub bytes: usize,
    }

Anchor (in park_current and unpark_session):

code
Rust
download
content_copy
expand_less
if bytes <= self.sessions.max_park_bytes {
                self.sessions.parked.push(ParkedSession {
                    tokens: tokens[..ckpt.pos].to_vec(),
                    ckpt,
                    full_k,
                    full_v,
                    last_used: stamp,
                    bytes,
                });
            }
            Ok(())
        }

        pub fn unpark_session(&mut self, idx: usize) -> Result<(), String> {
            let mut sess = self.sessions.parked.remove(idx);
            self.sessions.clock += 1;
            sess.last_used = self.sessions.clock;
            let pos = sess.ckpt.pos;
            let n_kv = self.spec.n_kv;
            let hd = self.spec.head_dim;
            let mut fi = 0usize;
            for kv in &mut self.kvs {
                match kv {
                    VisitKv::FullDense { k, v, .. } => {
                        self.cu.htod(k.ptr, &sess.full_k[fi])?;
                        self.cu.htod(v.ptr, &sess.full_v[fi])?;
                        fi += 1;
                    }
                    VisitKv::Zha(z) => {
                        let cb = pos * n_kv * (hd / 2);
                        let sb = pos * n_kv * 4 * 2;
                        z.h_lkc.as_mut_slice()[..cb].copy_from_slice(&sess.full_k[fi][..cb]);
                        z.h_lks.as_mut_slice()[..sb].copy_from_slice(&sess.full_k[fi][cb..cb + sb]);
                        z.h_lvc.as_mut_slice()[..cb].copy_from_slice(&sess.full_v[fi][..cb]);
                        z.h_lvs.as_mut_slice()[..sb].copy_from_slice(&sess.full_v[fi][cb..cb + sb]);
                        z.reset(&self.cu)?;
                        let n_chunks = pos / z.csz;
                        if n_chunks > 0 {
                            let (mut plkc, mut plks, mut plvc, mut plvs, mut pre, mut pkhc, mut pkhs, mut pvhc, mut pvhs, mut pbh) =
                                (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_refs.ptr, z.d_khc.ptr, z.d_khs.ptr, z.d_vhc.ptr, z.d_vhs.ptr, z.d_bhat.ptr);
                            let (mut nkv_i, mut hd_i, mut c_i, mut r_i, mut c0_i, mut nc_i, mut mc_i) =
                                (n_kv as i32, hd as i32, z.csz as i32, z.rcnt as i32, 0i32, n_chunks as i32, z.max_chunks as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_build_chunk,
                                (n_chunks as u32, n_kv as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut pre),
                                    cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pvhc), cptr(&mut pvhs), cptr(&mut pbh),
                                    cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut c_i), cptr(&mut r_i), cptr(&mut c0_i), cptr(&mut nc_i), cptr(&mut mc_i),
                                ],
                            )?;
                            z.built_chunks = n_chunks;
                        }
                        fi += 1;
                    }
                    _ => {}
                }
            }
            self.restore_checkpoint(&sess.ckpt)?;
            self.sessions.active_tokens = sess.tokens;
            self.sessions.active_ckpts = vec![sess.ckpt];
            Ok(())
        }

Replacement:

code
Rust
download
content_copy
expand_less
if bytes <= self.sessions.max_park_bytes {
                let mut ckpts = self.sessions.active_ckpts.clone();
                if ckpts.last().map(|c| c.pos) != Some(ckpt.pos) {
                    ckpts.push(ckpt.clone());
                }
                self.sessions.parked.push(ParkedSession {
                    tokens: tokens[..ckpt.pos].to_vec(),
                    ckpts,
                    full_k,
                    full_v,
                    last_used: stamp,
                    bytes,
                });
            }
            Ok(())
        }

        pub fn unpark_session(&mut self, idx: usize, target_pos: usize) -> Result<usize, String> {
            let mut sess = self.sessions.parked.remove(idx);
            self.sessions.clock += 1;
            sess.last_used = self.sessions.clock;
            let chosen_ck = sess
                .ckpts
                .iter()
                .rfind(|c| c.pos <= target_pos)
                .or_else(|| sess.ckpts.last())
                .ok_or("Parked session missing checkpoint")?
                .clone();
            let pos = chosen_ck.pos;
            let full_pos = sess.tokens.len();
            let n_kv = self.spec.n_kv;
            let hd = self.spec.head_dim;
            let mut fi = 0usize;
            for kv in &mut self.kvs {
                match kv {
                    VisitKv::FullDense { k, v, k_rb, v_rb, .. } => {
                        self.cu.htod(k.ptr, &sess.full_k[fi][..pos * *k_rb])?;
                        self.cu.htod(v.ptr, &sess.full_v[fi][..pos * *v_rb])?;
                        fi += 1;
                    }
                    VisitKv::Zha(z) => {
                        let cb_full = full_pos * n_kv * (hd / 2);
                        let cb = pos * n_kv * (hd / 2);
                        let sb = pos * n_kv * 4 * 2;
                        z.h_lkc.as_mut_slice()[..cb].copy_from_slice(&sess.full_k[fi][..cb]);
                        z.h_lks.as_mut_slice()[..sb].copy_from_slice(&sess.full_k[fi][cb_full..cb_full + sb]);
                        z.h_lvc.as_mut_slice()[..cb].copy_from_slice(&sess.full_v[fi][..cb]);
                        z.h_lvs.as_mut_slice()[..sb].copy_from_slice(&sess.full_v[fi][cb_full..cb_full + sb]);
                        z.reset(&self.cu)?;
                        let n_chunks = pos / z.csz;
                        if n_chunks > 0 {
                            let (mut plkc, mut plks, mut plvc, mut plvs, mut pre, mut pkhc, mut pkhs, mut pvhc, mut pvhs, mut pbh) =
                                (z.h_lkc.dev, z.h_lks.dev, z.h_lvc.dev, z.h_lvs.dev, z.d_refs.ptr, z.d_khc.ptr, z.d_khs.ptr, z.d_vhc.ptr, z.d_vhs.ptr, z.d_bhat.ptr);
                            let (mut nkv_i, mut hd_i, mut c_i, mut r_i, mut c0_i, mut nc_i, mut mc_i) =
                                (n_kv as i32, hd as i32, z.csz as i32, z.rcnt as i32, 0i32, n_chunks as i32, z.max_chunks as i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.zha_build_chunk,
                                (n_chunks as u32, n_kv as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut plkc), cptr(&mut plks), cptr(&mut plvc), cptr(&mut plvs), cptr(&mut pre),
                                    cptr(&mut pkhc), cptr(&mut pkhs), cptr(&mut pvhc), cptr(&mut pvhs), cptr(&mut pbh),
                                    cptr(&mut nkv_i), cptr(&mut hd_i), cptr(&mut c_i), cptr(&mut r_i), cptr(&mut c0_i), cptr(&mut nc_i), cptr(&mut mc_i),
                                ],
                            )?;
                            z.built_chunks = n_chunks;
                        }
                        fi += 1;
                    }
                    _ => {}
                }
            }
            self.restore_checkpoint(&chosen_ck)?;
            self.sessions.active_tokens = sess.tokens[..pos].to_vec();
            self.sessions.active_ckpts = sess.ckpts.into_iter().filter(|c| c.pos <= pos).collect();
            Ok(pos)
        }

Anchor (in resume_prefix — match best parked checkpoint <= common_prefix instead of exact end-only match, and update build_kv_status_json for ckpts):

code
Rust
download
content_copy
expand_less
// Check parked sessions for a longer match
            let mut best_park = None;
            let mut best_len = 0usize;
            for (i, ps) in self.sessions.parked.iter().enumerate() {
                let c = KvSessionStore::common_prefix(&ps.tokens, prompt).min(max_match);
                if c == ps.ckpt.pos && c > best_len {
                    best_len = c;
                    best_park = Some(i);
                }
            }
            if let Some(pi) = best_park {
                let old_toks = self.sessions.active_tokens.clone();
                self.park_current(&old_toks)?;
                self.unpark_session(pi)?;
                self.sessions.prefix_hits += 1;
                self.sessions.prefix_tokens_saved += best_len;
                return Ok(best_len);
            }

Replacement:

code
Rust
download
content_copy
expand_less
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

Anchor (in server::build_kv_status_json — update p.ckpt.pos to p.ckpts.last()):

code
Rust
download
content_copy
expand_less
("pos".to_string(), json::Val::Num(p.ckpt.pos as f64)),

Replacement:

code
Rust
download
content_copy
expand_less
("pos".to_string(), json::Val::Num(p.ckpts.last().map(|c| c.pos).unwrap_or(0) as f64)),

CONTINUE (Next message: Batch 4B — full 500K-ready multi-row cached ZHA port of patch6 (P=320, max_chunks=8192, parallel histogram pick_select_dec_multi, tail_dec_multi, exact_dec_multi), 64-row cuBLAS FP16 + batched CPU/GPU prefill, and the 2K / 32K / 128K / 500K benchmark ladder.)

thumb_up
thumb_down