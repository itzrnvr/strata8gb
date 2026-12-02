edit
more_vert

The --profile breakdown nailed the entire gap down to the millisecond:

CPU IQ3_S gu is 35.89 ms/tok (with DF2) and 31.55 ms/tok (without DF2) — 5× slower than DDR5 bandwidth. Two causes: (1) our Batch 1 loop still called gemv_4rows_cpu inside for m in 0..gl, re-decoding IQ3S_GRID + signs 5,486 times instead of 2,123 times; (2) dot_iq3_s_q8_K_x4_avx2 holds ~20 live YMM values on 16-register AVX2, spilling si[0..4] and acc[0..4] to stack every iteration; (3) 8 threads underutilize Zen 3+ SMT latency hiding for IQ3S_GRID lookups (the C++ engine uses 11).

GPU moe_gpu is 11.06 ms/tok (only ~65 GB/s on a 384 GB/s RTX 3070 Ti!). c_iq3s_grid[512] lives in __constant__ memory, which on NVIDIA sm_86 serializes up to 32-way whenever warp lanes read divergent indices — plus moe_ids_mmvq_kernel still runs NCOLS = 1 without GPU expert grouping across verify rows.

DF2 prefill regression (1981 → 3957 ms): Your decode feed is only 0.12 ms/tok, so feed_context_dev itself isn't 2 seconds; the +2 s on the first --use-df2 run right after cargo build is almost certainly cold Windows standby-RAM page faults on the ~2 GB of uncached CPU experts touched during prefill (warmed by the time the non-DF2 run executed), though Edit 4 also eliminates pageable Vec DtoH allocations in feed_context_dev.

Overlap check: On core layers, moe_gpu (11.06) + bell_wait (37.15) = 48.21 ms/tok vs CPU Bell MoE 46.50 ms/tok — GPU/CPU overlap is already working on core layers (all moe_gpu hides behind CPU). Outer layers (g=0) stay unoverlapped by design because t_cpu / t_gpu ≈ 10×, so moving slots off 3×-visited core layers to 1×-visited outer layers would strictly increase total CPU time. Crushing CPU MoE from 46.5 → ~15 ms/tok and moe_gpu from 11.1 → ~1.5 ms/tok drops total decode straight into the ~19–22 ms/tok (45–52 tok/s) zone.

Batch 2 Speed Edits (Ranked by Measured Cost)
Edit 1 (~25–30 ms/tok expected gain): True Multi-Column Decode-Once AVX2 CPU Kernels (IQ3_S, IQ4_NL, Q5_0), Zero YMM Spills, vpsignb, & 11 Default Threads

Mechanism: Decodes each weight row (IQ3S_GRID via 64-bit packs + vpsignb 1-cycle sign, or IQ4_NL/Q5_0 nibbles) once across up to 4 tokens sharing the same expert using const COLS generics (≤16 live YMM registers, zero stack spills), adds a spill-free 2-row kernel for gl == 1, and restores 11 default threads so Zen 3+ SMT hides table-lookup latency.

Anchor (in RunOptions::default()):

code
Rust
download
content_copy
expand_less
vram_reserve_mib: 384,
                threads: 8,

Replacement:

code
Rust
download
content_copy
expand_less
vram_reserve_mib: 384,
                threads: 11,

Anchor (in mod quant, right before pub fn gemv_rows_cpu):

code
Rust
download
content_copy
expand_less
#[inline(always)]
    pub fn gemv_4rows_cpu(ty: GgmlType, n_in: usize, w4: &[u8], rb: usize, y_q: &[u8], out4: &mut [f32; 4], use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                match ty {
                    GgmlType::IQ3_S => { dot_iq3_s_q8_K_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    GgmlType::IQ4_NL => { dot_iq4_nl_q8_0_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    GgmlType::Q5_0 => { dot_q5_0_q8_0_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    _ => {}
                }
            }
        }
        let _ = use_avx2;
        for k in 0..4 {
            out4[k] = dot_scalar(ty, n_in, &w4[k * rb..(k + 1) * rb], y_q);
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

    #[inline(always)]
    pub fn gemv_2rows_col1_cpu(ty: GgmlType, n_in: usize, w2: &[u8], rb: usize, y_q: &[u8], out2: &mut [f32; 2], use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && ty == GgmlType::IQ3_S {
            unsafe { dot_iq3_s_q8_K_2row_c1(n_in, w2.as_ptr(), rb, y_q.as_ptr(), out2); }
            return;
        }
        let _ = use_avx2;
        out2[0] = dot_scalar(ty, n_in, &w2[..rb], y_q);
        out2[1] = dot_scalar(ty, n_in, &w2[rb..2 * rb], y_q);
    }

    #[inline(always)]
    pub fn gemv_4rows_cpu(ty: GgmlType, n_in: usize, w4: &[u8], rb: usize, y_q: &[u8], out4: &mut [f32; 4], use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                match ty {
                    GgmlType::IQ3_S => { dot_iq3_s_q8_K_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    GgmlType::IQ4_NL => { dot_iq4_nl_q8_0_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    GgmlType::Q5_0 => { dot_q5_0_q8_0_x4_avx2(n_in, out4, w4.as_ptr(), rb, y_q.as_ptr()); return; }
                    _ => {}
                }
            }
        }
        let _ = use_avx2;
        for k in 0..4 {
            out4[k] = dot_scalar(ty, n_in, &w4[k * rb..(k + 1) * rb], y_q);
        }
    }

Anchor (in HybridMoECache::new -> bell_handle Barrier 1 & Barrier 2):

code
Rust
download
content_copy
expand_less
let ha = unsafe { std::slice::from_raw_parts_mut(h_all_addr as *mut f32, nj * n_ff) };
                        let aqa = unsafe { std::slice::from_raw_parts_mut(aq_all_addr as *mut u8, nj * qrb_dn) };
                        let mut g4 = [0.0f32; 4];
                        let mut u4 = [0.0f32; 4];
                        for u in 0..n_uniq {
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                            let mut rr = r0;
                            while rr < r1 {
                                let gw = &gu_sl[rr * rb_gu_row..(rr + 4) * rb_gu_row];
                                let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 4) * rb_gu_row];
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    let row = rows_arr[j] as usize;
                                    let xq_r = &xq_ref[row * qrb_in..(row + 1) * qrb_in];
                                    quant::gemv_4rows_cpu(gu_ty, n_embd, gw, rb_gu_row, xq_r, &mut g4, use_avx2);
                                    quant::gemv_4rows_cpu(gu_ty, n_embd, uw, rb_gu_row, xq_r, &mut u4, use_avx2);
                                    let dst = &mut ha[j * n_ff + rr..j * n_ff + rr + 4];
                                    dst[0] = quant::situ(g4[0], u4[0], situ_beta, situ_lb);
                                    dst[1] = quant::situ(g4[1], u4[1], situ_beta, situ_lb);
                                    dst[2] = quant::situ(g4[2], u4[2], situ_beta, situ_lb);
                                    dst[3] = quant::situ(g4[3], u4[3], situ_beta, situ_lb);
                                }
                                rr += 4;
                            }
                            if dn_is_q8_0 {
                                let q0 = (r0 / 32) * 34;
                                let q1 = (r1 / 32) * 34;
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    quant::quantize_row_q8_0(
                                        &ha[j * n_ff + r0..j * n_ff + r1],
                                        &mut aqa[j * qrb_dn + q0..j * qrb_dn + q1],
                                    );
                                }
                            }
                        }
                    });
                    let gu_us = t_gu.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let t_q1 = if do_p { Some(Instant::now()) } else { None };
                    if !dn_is_q8_0 {
                        for j in 0..nj {
                            quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                        }
                    }
                    let q_dn_us = t_q1.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    // Barrier 2: Grouped 4-row L1D-strip down projection on stack (zero heap allocs, cache-line aligned)
                    let t_dn = if do_p { Some(Instant::now()) } else { None };
                    let rb_dn_row = dn_ty.row_bytes(n_ff);
                    pool.run(|tid, nt| {
                        let b16 = n_embd / 16;
                        let r0 = (tid * b16 / nt) * 16;
                        let r1 = if tid + 1 == nt { n_embd } else { ((tid + 1) * b16 / nt) * 16 };
                        if r0 >= r1 {
                            return;
                        }
                        let aqa = unsafe { std::slice::from_raw_parts(aq_all_addr as *const u8, nj * qrb_dn) };
                        let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr_mut as *mut f32, nr * n_embd) };
                        let mut d4 = [0.0f32; 4];
                        for u in 0..n_uniq {
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                            let mut rr = r0;
                            while rr < r1 {
                                let dw = &dn_sl[rr * rb_dn_row..(rr + 4) * rb_dn_row];
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    let wgt = wgts[j];
                                    let row = rows_arr[j] as usize;
                                    let aq_sl = &aqa[j * qrb_dn..(j + 1) * qrb_dn];
                                    quant::gemv_4rows_cpu(dn_ty, n_ff, dw, rb_dn_row, aq_sl, &mut d4, use_avx2);
                                    let dst = &mut hy_m[row * n_embd + rr..row * n_embd + rr + 4];
                                    dst[0] += wgt * d4[0];
                                    dst[1] += wgt * d4[1];
                                    dst[2] += wgt * d4[2];
                                    dst[3] += wgt * d4[3];
                                }
                                rr += 4;
                            }
                        }
                    });

Replacement:

code
Rust
download
content_copy
expand_less
let ha = unsafe { std::slice::from_raw_parts_mut(h_all_addr as *mut f32, nj * n_ff) };
                        let aqa = unsafe { std::slice::from_raw_parts_mut(aq_all_addr as *mut u8, nj * qrb_dn) };
                        let mut g2 = [0.0f32; 2];
                        let mut u2 = [0.0f32; 2];
                        let mut g_col = [0.0f32; 8];
                        let mut u_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        for u in 0..n_uniq {
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                            if gl == 1 {
                                let j = grp_jobs[u][0];
                                let row = rows_arr[j] as usize;
                                let xq_r = &xq_ref[row * qrb_in..(row + 1) * qrb_in];
                                let mut rr = r0;
                                while rr < r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 2) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 2) * rb_gu_row];
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, gw, rb_gu_row, xq_r, &mut g2, use_avx2);
                                    quant::gemv_2rows_col1_cpu(gu_ty, n_embd, uw, rb_gu_row, xq_r, &mut u2, use_avx2);
                                    ha[j * n_ff + rr] = quant::situ(g2[0], u2[0], situ_beta, situ_lb);
                                    ha[j * n_ff + rr + 1] = quant::situ(g2[1], u2[1], situ_beta, situ_lb);
                                    rr += 2;
                                }
                            } else {
                                for m in 0..gl {
                                    let row = rows_arr[grp_jobs[u][m]] as usize;
                                    ys[m] = xq_ref[row * qrb_in..].as_ptr();
                                }
                                for rr in r0..r1 {
                                    let gw = &gu_sl[rr * rb_gu_row..(rr + 1) * rb_gu_row];
                                    let uw = &gu_sl[(n_ff + rr) * rb_gu_row..(n_ff + rr + 1) * rb_gu_row];
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, gw, &ys[..gl], qrb_in, &mut g_col[..gl], use_avx2);
                                    quant::gemv_1row_cols_cpu(gu_ty, n_embd, uw, &ys[..gl], qrb_in, &mut u_col[..gl], use_avx2);
                                    for m in 0..gl {
                                        ha[grp_jobs[u][m] * n_ff + rr] = quant::situ(g_col[m], u_col[m], situ_beta, situ_lb);
                                    }
                                }
                            }
                            if dn_is_q8_0 {
                                let q0 = (r0 / 32) * 34;
                                let q1 = (r1 / 32) * 34;
                                for m in 0..gl {
                                    let j = grp_jobs[u][m];
                                    quant::quantize_row_q8_0(
                                        &ha[j * n_ff + r0..j * n_ff + r1],
                                        &mut aqa[j * qrb_dn + q0..j * qrb_dn + q1],
                                    );
                                }
                            }
                        }
                    });
                    let gu_us = t_gu.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let t_q1 = if do_p { Some(Instant::now()) } else { None };
                    if !dn_is_q8_0 {
                        for j in 0..nj {
                            quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                        }
                    }
                    let q_dn_us = t_q1.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    // Barrier 2: Decode-once multi-col down projection (zero heap allocs, cache-line aligned)
                    let t_dn = if do_p { Some(Instant::now()) } else { None };
                    let rb_dn_row = dn_ty.row_bytes(n_ff);
                    pool.run(|tid, nt| {
                        let b16 = n_embd / 16;
                        let r0 = (tid * b16 / nt) * 16;
                        let r1 = if tid + 1 == nt { n_embd } else { ((tid + 1) * b16 / nt) * 16 };
                        if r0 >= r1 {
                            return;
                        }
                        let aqa = unsafe { std::slice::from_raw_parts(aq_all_addr as *const u8, nj * qrb_dn) };
                        let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr_mut as *mut f32, nr * n_embd) };
                        let mut d4 = [0.0f32; 4];
                        let mut d_col = [0.0f32; 8];
                        let mut ys = [ptr::null::<u8>(); 8];
                        for u in 0..n_uniq {
                            let eid = uniq_e[u];
                            let gl = grp_len[u];
                            let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                            if gl == 1 {
                                let j = grp_jobs[u][0];
                                let wgt = wgts[j];
                                let row = rows_arr[j] as usize;
                                let aq_sl = &aqa[j * qrb_dn..(j + 1) * qrb_dn];
                                let mut rr = r0;
                                while rr < r1 {
                                    let dw = &dn_sl[rr * rb_dn_row..(rr + 4) * rb_dn_row];
                                    quant::gemv_4rows_cpu(dn_ty, n_ff, dw, rb_dn_row, aq_sl, &mut d4, use_avx2);
                                    let dst = &mut hy_m[row * n_embd + rr..row * n_embd + rr + 4];
                                    dst[0] += wgt * d4[0];
                                    dst[1] += wgt * d4[1];
                                    dst[2] += wgt * d4[2];
                                    dst[3] += wgt * d4[3];
                                    rr += 4;
                                }
                            } else {
                                for m in 0..gl {
                                    ys[m] = aqa[grp_jobs[u][m] * qrb_dn..].as_ptr();
                                }
                                for rr in r0..r1 {
                                    let dw = &dn_sl[rr * rb_dn_row..(rr + 1) * rb_dn_row];
                                    quant::gemv_1row_cols_cpu(dn_ty, n_ff, dw, &ys[..gl], qrb_dn, &mut d_col[..gl], use_avx2);
                                    for m in 0..gl {
                                        let j = grp_jobs[u][m];
                                        hy_m[rows_arr[j] as usize * n_embd + rr] += wgts[j] * d_col[m];
                                    }
                                }
                            }
                        }
                    });
Edit 2 (~8–9 ms/tok GPU moe_gpu gain): Eliminate __constant__ c_iq3s_grid 32-Way Warp Serialization (__shared__ s_iq3s[512] / __ldg) + GPU Expert Grouping for rows > 1

Mechanism: Moves iq3s_grid (2 KB) and iq2s_grid (8 KB) out of broadcast-only __constant__ memory into __device__ memory preloaded into per-block __shared__ uint32_t s_iq3s[512] (eliminating 32-way warp replay stalls on sm_86), and adds a 1-block moe_group_gpu_kernel + moe_grouped_mmvq_kernel so multi-row verify/prefill reads each resident GPU expert from VRAM once across all rows sharing it.

Anchor (in CUDA_KERNEL_COMMON):

code
Cuda
download
content_copy
expand_less
__constant__ uint32_t c_iq3s_grid[512];
__constant__ uint64_t c_iq2s_grid[1024];
__constant__ __align__(16) int8_t c_kvalues_iq4nl[16];
__constant__ __align__(16) int8_t c_kvalues_fp4[16];

Replacement:

code
Cuda
download
content_copy
expand_less
__device__ uint32_t d_iq3s_grid[512];
__device__ uint64_t d_iq2s_grid[1024];
__constant__ __align__(16) int8_t c_kvalues_iq4nl[16];
__constant__ __align__(16) int8_t c_kvalues_fp4[16];

Anchor (in CUDA_KERNEL_COMMON -> dot_iq3_s_q8_1_call and dot_iq2_s_q8_1_call):

code
Cuda
download
content_copy
expand_less
uint32_t g0 = c_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        uint32_t g1 = c_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];

Replacement:

code
Cuda
download
content_copy
expand_less
uint32_t g0 = __ldg(&d_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)]);
        uint32_t g1 = __ldg(&d_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

Anchor:

code
Cuda
download
content_copy
expand_less
const int* gp = (const int*)(&c_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);

Replacement:

code
Cuda
download
content_copy
expand_less
uint64_t gv = __ldg(&d_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);
        const int* gp = (const int*)&gv;

Anchor (in dequant_to_f16_kernel):

code
Cuda
download
content_copy
expand_less
uint32_t g = c_iq3s_grid[idx];

Replacement:

code
Cuda
download
content_copy
expand_less
uint32_t g = __ldg(&d_iq3s_grid[idx]);

Anchor (in embed_lookup_kernel — IQ3_S and IQ2_S branches):

code
Cuda
download
content_copy
expand_less
float mag = (float)((c_iq3s_grid[idx] >> (8 * (k & 3))) & 0xFF);

Replacement:

code
Cuda
download
content_copy
expand_less
float mag = (float)((__ldg(&d_iq3s_grid[idx]) >> (8 * (k & 3))) & 0xFF);

Anchor:

code
Cuda
download
content_copy
expand_less
float mag = (float)((c_iq2s_grid[idx] >> (8 * k)) & 0xFF);

Replacement:

code
Cuda
download
content_copy
expand_less
float mag = (float)((__ldg(&d_iq2s_grid[idx]) >> (8 * k)) & 0xFF);

Anchor (in CUDA_KERNEL_MMVQ — mmvq_compute_row_t signature + IQ3_S/IQ2_S lookups + mmvq_kernel / mmvq_mixed_kernel / moe_ids_mmvq_kernel):

code
Cuda
download
content_copy
expand_less
template <int NCOLS>
__device__ __forceinline__ void mmvq_compute_row_t(
    int ty, const void* __restrict__ w_row, const void* __restrict__ x_act,
    int n_in, float acc[NCOLS]) {

Replacement:

code
Cuda
download
content_copy
expand_less
template <int NCOLS>
__device__ __forceinline__ void mmvq_compute_row_t(
    int ty, const void* __restrict__ w_row, const void* __restrict__ x_act,
    int n_in, float acc[NCOLS], const uint32_t* __restrict__ iq3s_tbl) {

Anchor (inside mmvq_compute_row_t ty == 21 and ty == 22):

code
Cuda
download
content_copy
expand_less
uint32_t g0 = c_iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t g1 = c_iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];

Replacement:

code
Cuda
download
content_copy
expand_less
uint32_t g0 = iq3s_tbl[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t g1 = iq3s_tbl[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];

Anchor:

code
Cuda
download
content_copy
expand_less
const int* gp = (const int*)(&c_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);

Replacement:

code
Cuda
download
content_copy
expand_less
uint64_t gv = __ldg(&d_iq2s_grid[qs[l0 >> 1] | ((qh << (8 - l0)) & 0x300)]);
                const int* gp = (const int*)&gv;

Anchor (right after mmvq_compute_row_t, through end of moe_ids_mmvq_kernel):

code
Cuda
download
content_copy
expand_less
template <int NCOLS>
__device__ __forceinline__ void mmvq_finish_row_t(
    int ty, const void* w_row, const void* x_act, float* y, int n_in, int n_out, int row) {
    float acc[NCOLS];
    mmvq_compute_row_t<NCOLS>(ty, w_row, x_act, n_in, acc);
    int lane = (int)threadIdx.x & 31;
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float s = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_kernel(int ty, const void* __restrict__ w, const void* __restrict__ x_act,
            float* __restrict__ y, int n_in, int n_out, int ncols) {
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)w + (size_t)row * type_row_bytes_dev(ty, n_in);
    switch (ncols) {
        case 1: mmvq_finish_row_t<1>(ty, w_row, x_act, y, n_in, n_out, row); break;
        case 2: mmvq_finish_row_t<2>(ty, w_row, x_act, y, n_in, n_out, row); break;
        case 3: mmvq_finish_row_t<3>(ty, w_row, x_act, y, n_in, n_out, row); break;
        case 4: mmvq_finish_row_t<4>(ty, w_row, x_act, y, n_in, n_out, row); break;
        case 5: mmvq_finish_row_t<5>(ty, w_row, x_act, y, n_in, n_out, row); break;
        case 6: mmvq_finish_row_t<6>(ty, w_row, x_act, y, n_in, n_out, row); break;
        case 7: mmvq_finish_row_t<7>(ty, w_row, x_act, y, n_in, n_out, row); break;
        default: mmvq_finish_row_t<8>(ty, w_row, x_act, y, n_in, n_out, row); break;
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

extern "C" __global__ void __launch_bounds__(128)
mmvq_mixed_kernel(MixedMatDesc d, const Q81Block* __restrict__ x_q8, int n_in, int ncols) {
    int gx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gx >= d.first[d.count]) return;
    int j = 0;
    while (j + 1 < d.count && gx >= d.first[j + 1]) ++j;
    int row = gx - d.first[j];
    int n_out = d.first[j + 1] - d.first[j];
    int ty = d.ty[j];
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)d.w[j] + (size_t)row * type_row_bytes_dev(ty, n_in);
    float* y = (float*)(uintptr_t)d.y[j];
    switch (ncols) {
        case 1: mmvq_finish_row_t<1>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        case 2: mmvq_finish_row_t<2>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        case 3: mmvq_finish_row_t<3>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        case 4: mmvq_finish_row_t<4>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        case 5: mmvq_finish_row_t<5>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        case 6: mmvq_finish_row_t<6>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        case 7: mmvq_finish_row_t<7>(ty, w_row, x_q8, y, n_in, n_out, row); break;
        default: mmvq_finish_row_t<8>(ty, w_row, x_q8, y, n_in, n_out, row); break;
    }
}

extern "C" __global__ void __launch_bounds__(128)
moe_ids_mmvq_kernel(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
                    const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                    int x_every, int count, int n_in, int n_out, int n_expert, int zero_miss) {
    int slot_idx = (int)blockIdx.y;
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (slot_idx >= count || row >= n_out) return;
    int lane = (int)threadIdx.x & 31;
    int eid = ids[slot_idx];
    const void* wp = (eid >= 0 && eid < n_expert) ? (const void*)(uintptr_t)slots[eid] : nullptr;
    if (!wp) {
        if (zero_miss && lane == 0) y[(size_t)slot_idx * n_out + row] = 0.0f;
        return;
    }
    const Q81Block* xr = x_q8 + (size_t)(slot_idx / x_every) * (n_in >> 5);
    const uint8_t* w_row = (const uint8_t*)wp + (size_t)row * type_row_bytes_dev(ty, n_in);
    float acc[1];
    mmvq_compute_row_t<1>(ty, w_row, xr, n_in, acc);
    float s = warp_sum(acc[0]);
    if (lane == 0) y[(size_t)slot_idx * n_out + row] = s;
}

Replacement:

code
Cuda
download
content_copy
expand_less
template <int NCOLS>
__device__ __forceinline__ void mmvq_finish_row_t(
    int ty, const void* w_row, const void* x_act, float* y, int n_in, int n_out, int row,
    const uint32_t* iq3s_tbl) {
    float acc[NCOLS];
    mmvq_compute_row_t<NCOLS>(ty, w_row, x_act, n_in, acc, iq3s_tbl);
    int lane = (int)threadIdx.x & 31;
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float s = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
mmvq_kernel(int ty, const void* __restrict__ w, const void* __restrict__ x_act,
            float* __restrict__ y, int n_in, int n_out, int ncols) {
    __shared__ uint32_t s_iq3s[512];
    if (ty == 21) {
        for (int i = (int)threadIdx.x; i < 512; i += 128) s_iq3s[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)w + (size_t)row * type_row_bytes_dev(ty, n_in);
    const uint32_t* tbl = (ty == 21) ? s_iq3s : d_iq3s_grid;
    switch (ncols) {
        case 1: mmvq_finish_row_t<1>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 2: mmvq_finish_row_t<2>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 3: mmvq_finish_row_t<3>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 4: mmvq_finish_row_t<4>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 5: mmvq_finish_row_t<5>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 6: mmvq_finish_row_t<6>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        case 7: mmvq_finish_row_t<7>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
        default: mmvq_finish_row_t<8>(ty, w_row, x_act, y, n_in, n_out, row, tbl); break;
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

extern "C" __global__ void __launch_bounds__(128)
mmvq_mixed_kernel(MixedMatDesc d, const Q81Block* __restrict__ x_q8, int n_in, int ncols) {
    int gx = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (gx >= d.first[d.count]) return;
    int j = 0;
    while (j + 1 < d.count && gx >= d.first[j + 1]) ++j;
    int row = gx - d.first[j];
    int n_out = d.first[j + 1] - d.first[j];
    int ty = d.ty[j];
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)d.w[j] + (size_t)row * type_row_bytes_dev(ty, n_in);
    float* y = (float*)(uintptr_t)d.y[j];
    switch (ncols) {
        case 1: mmvq_finish_row_t<1>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 2: mmvq_finish_row_t<2>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 3: mmvq_finish_row_t<3>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 4: mmvq_finish_row_t<4>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 5: mmvq_finish_row_t<5>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 6: mmvq_finish_row_t<6>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        case 7: mmvq_finish_row_t<7>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
        default: mmvq_finish_row_t<8>(ty, w_row, x_q8, y, n_in, n_out, row, d_iq3s_grid); break;
    }
}

extern "C" __global__ void __launch_bounds__(128)
moe_ids_mmvq_kernel(int ty, const uint64_t* __restrict__ slots, const int32_t* __restrict__ ids,
                    const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                    int x_every, int count, int n_in, int n_out, int n_expert, int zero_miss) {
    int slot_idx = (int)blockIdx.y;
    if (slot_idx >= count) return;
    int eid = ids[slot_idx];
    const void* wp = (eid >= 0 && eid < n_expert) ? (const void*)(uintptr_t)slots[eid] : nullptr;
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    int lane = (int)threadIdx.x & 31;
    if (!wp) {
        if (zero_miss && row < n_out && lane == 0) y[(size_t)slot_idx * n_out + row] = 0.0f;
        return;
    }
    __shared__ uint32_t s_iq3s[512];
    if (ty == 21) {
        for (int i = (int)threadIdx.x; i < 512; i += 128) s_iq3s[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    if (row >= n_out) return;
    const Q81Block* xr = x_q8 + (size_t)(slot_idx / x_every) * (n_in >> 5);
    const uint8_t* w_row = (const uint8_t*)wp + (size_t)row * type_row_bytes_dev(ty, n_in);
    float acc[1];
    mmvq_compute_row_t<1>(ty, w_row, xr, n_in, acc, (ty == 21) ? s_iq3s : d_iq3s_grid);
    float s = warp_sum(acc[0]);
    if (lane == 0) y[(size_t)slot_idx * n_out + row] = s;
}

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

template <int NCOLS>
__device__ __forceinline__ void moe_grouped_finish_t(
    int ty, const void* __restrict__ w_row, const Q81Block* __restrict__ x_q8,
    float* __restrict__ y, int n_in, int n_out, int row,
    const int32_t* __restrict__ x_idx, const int32_t* __restrict__ y_idx,
    const uint32_t* __restrict__ iq3s_tbl) {
    const int lane = (int)threadIdx.x & 31;
    const int x_stride_b = n_in >> 5;
    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    if (ty == 21) {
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
                uint32_t g0 = iq3s_tbl[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
                uint32_t g1 = iq3s_tbl[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
                uint8_t sb = sg[l0 >> 1];
                int s0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0cu) << 21), 0u);
                int s1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xc0u) << 17), 0u);
                g_dec[l0 + 0] = __vsub4((int)g0 ^ s0, s0);
                g_dec[l0 + 1] = __vsub4((int)g1 ^ s1, s1);
            }
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* yc = x_q8 + (size_t)x_idx[c] * x_stride_b + kbx * 8 + ib32;
                const int* q8 = (const int*)yc->qs;
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi = __dp4a(g_dec[k], q8[k], sumi);
                acc[c] += dw_ls * f16_to_f32(yc->d) * (float)sumi;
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
                const Q81Block* yc = x_q8 + (size_t)x_idx[c] * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(v0.x, q8[iqs], 0);
                sumi = __dp4a(v0.y, q8[iqs + 4], sumi);
                sumi = __dp4a(v1.x, q8[iqs + 1], sumi);
                sumi = __dp4a(v1.y, q8[iqs + 5], sumi);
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
                const Q81Block* yc = x_q8 + (size_t)x_idx[c] * x_stride_b + kbx;
                const int* q8 = (const int*)yc->qs;
                int sumi = __dp4a(vi0_0, q8[iqs], 0);
                sumi = __dp4a(vi1_0, q8[iqs + 4], sumi);
                sumi = __dp4a(vi0_1, q8[iqs + 1], sumi);
                sumi = __dp4a(vi1_1, q8[iqs + 5], sumi);
                acc[c] += dw * f16_to_f32(yc->d) * (float)sumi;
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            float a1[1];
            mmvq_compute_row_t<1>(ty, w_row, x_q8 + (size_t)x_idx[c] * x_stride_b, n_in, a1, iq3s_tbl);
            acc[c] = a1[0];
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        float s = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)y_idx[c] * n_out + row] = s;
    }
}

extern "C" __global__ void __launch_bounds__(128)
moe_grouped_mmvq_kernel(int ty, const uint64_t* __restrict__ slots, const MoeGpuGroups* __restrict__ grp,
                        const Q81Block* __restrict__ x_q8, float* __restrict__ y,
                        int n_in, int n_out, int is_down) {
    int g = (int)blockIdx.y;
    if (g >= grp->n_groups) return;
    __shared__ uint32_t s_iq3s[512];
    if (ty == 21) {
        for (int i = (int)threadIdx.x; i < 512; i += 128) s_iq3s[i] = __ldg(&d_iq3s_grid[i]);
        __syncthreads();
    }
    int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* w_row = (const uint8_t*)(uintptr_t)slots[grp->eid[g]] + (size_t)row * type_row_bytes_dev(ty, n_in);
    const int32_t* x_idx = is_down ? grp->slot[g] : grp->row[g];
    const int32_t* y_idx = grp->slot[g];
    const uint32_t* tbl = (ty == 21) ? s_iq3s : d_iq3s_grid;
    switch (grp->cnt[g]) {
        case 1: moe_grouped_finish_t<1>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 2: moe_grouped_finish_t<2>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 3: moe_grouped_finish_t<3>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 4: moe_grouped_finish_t<4>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 5: moe_grouped_finish_t<5>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 6: moe_grouped_finish_t<6>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        case 7: moe_grouped_finish_t<7>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
        default: moe_grouped_finish_t<8>(ty, w_row, x_q8, y, n_in, n_out, row, x_idx, y_idx, tbl); break;
    }
}
Edit 3 (~1.5–4 ms/tok gain): Fuse ink_mul_sigmoid_q8_1_kernel + Throttle WDDM kick() + Wire GPU MoE Grouping + Pinned df2.feed_context_dev

Mechanism: Fuses ink_mul_sigmoid + quantize_q8_1 (eliminating 48 kernel launches and 48 VRAM write/re-read trips of d_attn_o), reduces WDDM cuStreamQuery flushes from 48 to 13 per pass while still kicking layer 0 immediately, dispatches moe_grouped_mmvq whenever rows > 1 (eliminating 2.58× duplicate GPU expert reads), and replaces per-call pageable Vec DtoH staging in df2.feed_context_dev with reusable pinned buffers.

Anchor (in CUDA_KERNEL_INKLING, right after ink_mul_sigmoid_kernel):

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void ink_mul_sigmoid_kernel(float* __restrict__ x, const float* __restrict__ gate, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

Replacement:

code
Cuda
download
content_copy
expand_less
extern "C" __global__ void ink_mul_sigmoid_kernel(float* __restrict__ x, const float* __restrict__ gate, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

extern "C" __global__ void ink_mul_sigmoid_q8_1_kernel(
    const float* __restrict__ x, const float* __restrict__ gate,
    Q81Block* __restrict__ y, int n_in, int rows) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, warps = (int)blockDim.x >> 5;
    int n_blk = n_in >> 5;
    const float* xr = x + (size_t)r * n_in;
    const float* gr = gate + (size_t)r * n_in;
    Q81Block* yr = y + (size_t)r * n_blk;
    for (int bi = warp; bi < n_blk; bi += warps) {
        int idx = bi * 32 + lane;
        float v = xr[idx] / (1.0f + expf(-gr[idx]));
        q8_1_put_warp(yr, idx, v);
    }
}

Anchor (in CudaKernels struct + compile):

code
Rust
download
content_copy
expand_less
pub mmvq: CuFunction,
        pub mmvq_mixed: CuFunction,
        pub moe_ids_mmvq: CuFunction,
        pub embed_lookup: CuFunction,
        pub ink_mix: CuFunction,
        pub ink_ctrl_down: CuFunction,
        pub ink_control3_gate: CuFunction,
        pub ink_qkv_win: CuFunction,
        pub ink_mul_sigmoid: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub mmvq: CuFunction,
        pub mmvq_mixed: CuFunction,
        pub moe_ids_mmvq: CuFunction,
        pub moe_group_gpu: CuFunction,
        pub moe_grouped_mmvq: CuFunction,
        pub embed_lookup: CuFunction,
        pub ink_mix: CuFunction,
        pub ink_ctrl_down: CuFunction,
        pub ink_control3_gate: CuFunction,
        pub ink_qkv_win: CuFunction,
        pub ink_mul_sigmoid: CuFunction,
        pub ink_mul_sigmoid_q8_1: CuFunction,

Anchor (in CudaKernels::compile):

code
Rust
download
content_copy
expand_less
set_const("c_iq3s_grid", iq3_b)?;
            set_const("c_iq2s_grid", iq2_b)?;
            set_const("c_kvalues_iq4nl", iq4_b)?;
            set_const("c_kvalues_fp4", fp4_b)?;

            Ok(Self {
                module,
                quantize_q8_1: get_fn("quantize_q8_1_kernel")?,
                rms_norm: get_fn("rms_norm_kernel")?,
                situ_rows: get_fn("situ_rows_kernel")?,
                f32_to_f16: get_fn("f32_to_f16_kernel")?,
                dequant_to_f16: get_fn("dequant_to_f16_kernel")?,
                mmvq: get_fn("mmvq_kernel")?,
                mmvq_mixed: get_fn("mmvq_mixed_kernel")?,
                moe_ids_mmvq: get_fn("moe_ids_mmvq_kernel")?,
                embed_lookup: get_fn("embed_lookup_kernel")?,
                ink_mix: get_fn("ink_mix_kernel")?,
                ink_ctrl_down: get_fn("ink_ctrl_down_kernel")?,
                ink_control3_gate: get_fn("ink_control3_gate_kernel")?,
                ink_qkv_win: get_fn("ink_qkv_win_kernel")?,
                ink_mul_sigmoid: get_fn("ink_mul_sigmoid_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
set_const("d_iq3s_grid", iq3_b)?;
            set_const("d_iq2s_grid", iq2_b)?;
            set_const("c_kvalues_iq4nl", iq4_b)?;
            set_const("c_kvalues_fp4", fp4_b)?;

            Ok(Self {
                module,
                quantize_q8_1: get_fn("quantize_q8_1_kernel")?,
                rms_norm: get_fn("rms_norm_kernel")?,
                situ_rows: get_fn("situ_rows_kernel")?,
                f32_to_f16: get_fn("f32_to_f16_kernel")?,
                dequant_to_f16: get_fn("dequant_to_f16_kernel")?,
                mmvq: get_fn("mmvq_kernel")?,
                mmvq_mixed: get_fn("mmvq_mixed_kernel")?,
                moe_ids_mmvq: get_fn("moe_ids_mmvq_kernel")?,
                moe_group_gpu: get_fn("moe_group_gpu_kernel")?,
                moe_grouped_mmvq: get_fn("moe_grouped_mmvq_kernel")?,
                embed_lookup: get_fn("embed_lookup_kernel")?,
                ink_mix: get_fn("ink_mix_kernel")?,
                ink_ctrl_down: get_fn("ink_ctrl_down_kernel")?,
                ink_control3_gate: get_fn("ink_control3_gate_kernel")?,
                ink_qkv_win: get_fn("ink_qkv_win_kernel")?,
                ink_mul_sigmoid: get_fn("ink_mul_sigmoid_kernel")?,
                ink_mul_sigmoid_q8_1: get_fn("ink_mul_sigmoid_q8_1_kernel")?,

Anchor (in EngineScratch struct & InklingEngine::new):

code
Rust
download
content_copy
expand_less
pub d_moe_ids: GpuAlloc,
        pub d_moe_w: GpuAlloc,

Replacement:

code
Rust
download
content_copy
expand_less
pub d_moe_ids: GpuAlloc,
        pub d_moe_w: GpuAlloc,
        pub d_moe_groups: GpuAlloc,

Anchor:

code
Rust
download
content_copy
expand_less
d_moe_ids: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_moe_w: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,

Replacement:

code
Rust
download
content_copy
expand_less
d_moe_ids: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_moe_w: GpuAlloc::zero(&cu, max_rows * spec.n_used * 4)?,
                d_moe_groups: GpuAlloc::zero(&cu, 8192)?,

Anchor (in eval_rows — step 5 fused ink_mul_sigmoid_q8_1):

code
Rust
download
content_copy
expand_less
// 5) Gate * Sigmoid, attn_output projection, attn_post_conv -> update r_ / push bl_[il/6]
                {
                    let n_tot = rows * n_head * dim;
                    let (mut px, mut pg, mut pn) = (self.scratch.d_attn_o.ptr, self.scratch.d_gate.ptr, n_tot);
                    self.kernels.launch(&self.cu, self.kernels.ink_mul_sigmoid, (((n_tot + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pg), cptr(&mut pn)])?;
                }
                {
                    let (mut px, mut pq, mut ni, mut nr) = (self.scratch.d_attn_o.ptr, self.scratch.d_x_q8[0].ptr, (n_head * dim) as i32, rows as i32);
                    self.kernels.launch(&self.cu, self.kernels.quantize_q8_1, (rows as u32, 1, 1), (256, 1, 1), 0, self.cu.st_main, &mut [cptr(&mut px), cptr(&mut pq), cptr(&mut ni), cptr(&mut nr)])?;
                    self.launch_mmvq(&lw.attn_output, self.scratch.d_x_q8[0].ptr, self.scratch.d_delta.ptr, rows)?;
                }

Replacement:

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

Anchor (in eval_rows — throttled kick() + grouped GPU MoE when rows > 1):

code
Rust
download
content_copy
expand_less
self.cu.kick();
                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 3];
                    self.cu.record_event(ev)?;
                }
                let count_i = (rows * self.spec.n_used) as i32;
                let has_gpu_exps = self.moe.layer_gpu_count[il] > 0;
                {
                    if has_gpu_exps {
                        let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_0) =
                            (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, self.spec.n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, self.spec.n_expert as i32, 0i32);
                        self.kernels.launch(
                            &self.cu,
                            self.kernels.moe_ids_mmvq,
                            (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
                            (128, 1, 1),
                            0,
                            self.cu.st_main,
                            &mut [
                                cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy),
                                cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_0),
                            ],
                        )?;
                        let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                            (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                        self.kernels.launch(
                            &self.cu,
                            self.kernels.situ_rows,
                            (1, count_i as u32, 1),
                            (256, 1, 1),
                            0,
                            self.cu.st_main,
                            &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
                        )?;
                        let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_1) =
                            (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, self.spec.n_expert as i32, 1i32);
                        self.kernels.launch(
                            &self.cu,
                            self.kernels.moe_ids_mmvq,
                            (((n_embd + 3) / 4) as u32, count_i as u32, 1),
                            (128, 1, 1),
                            0,
                            self.cu.st_main,
                            &mut [
                                cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                                cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_1),
                            ],
                        )?;
                    }

Replacement:

code
Rust
download
content_copy
expand_less
if v_idx == 0 || (v_idx & 3) == 3 {
                    self.cu.kick();
                }
                if do_prof {
                    let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 3];
                    self.cu.record_event(ev)?;
                }
                let count_i = (rows * self.spec.n_used) as i32;
                let has_gpu_exps = self.moe.layer_gpu_count[il] > 0;
                {
                    if has_gpu_exps {
                        if rows > 1 {
                            let (mut p_gs0, mut p_id0, mut xe0, mut cnt0, mut nex0, mut p_grp) =
                                (self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.spec.n_used as i32, count_i, self.spec.n_expert as i32, self.scratch.d_moe_groups.ptr);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_group_gpu,
                                (1, 1, 1),
                                (32, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut p_gs0), cptr(&mut p_id0), cptr(&mut xe0), cptr(&mut cnt0), cptr(&mut nex0), cptr(&mut p_grp)],
                            )?;
                            let (mut t_gu, mut p_gs, mut p_g1, mut p_x2, mut p_gy, mut nin_gu, mut nout_gu, mut is_dn0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, n_embd as i32, (2 * n_ff) as i32, 0i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_grouped_mmvq,
                                (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_g1), cptr(&mut p_x2), cptr(&mut p_gy), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut is_dn0)],
                            )?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.situ_rows,
                                (1, count_i as u32, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
                            )?;
                            self.cu.memset_zero_async(self.scratch.d_moe_dn_y.ptr, (count_i as usize) * n_embd * 4, self.cu.st_main)?;
                            let (mut t_dn, mut p_ds, mut p_g2, mut p_sq8_2, mut p_dy, mut nin_dn, mut nout_dn, mut is_dn1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_groups.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, n_ff as i32, n_embd as i32, 1i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_grouped_mmvq,
                                (((n_embd + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_g2), cptr(&mut p_sq8_2), cptr(&mut p_dy), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut is_dn1)],
                            )?;
                        } else {
                            let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_0) =
                                (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, self.spec.n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, self.spec.n_expert as i32, 0i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_ids_mmvq,
                                (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy),
                                    cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_0),
                                ],
                            )?;
                            let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
                                (self.scratch.d_moe_gu_y.ptr, 0u64, self.scratch.d_moe_situ_q8.ptr, n_ff as i32, count_i, self.spec.situ_beta, self.spec.situ_lb);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.situ_rows,
                                (1, count_i as u32, 1),
                                (256, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
                            )?;
                            let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_1) =
                                (lw.dn_ty as i32, self.moe.d_dn_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_moe_situ_q8.ptr, self.scratch.d_moe_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, self.spec.n_expert as i32, 1i32);
                            self.kernels.launch(
                                &self.cu,
                                self.kernels.moe_ids_mmvq,
                                (((n_embd + 3) / 4) as u32, count_i as u32, 1),
                                (128, 1, 1),
                                0,
                                self.cu.st_main,
                                &mut [
                                    cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                                    cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_1),
                                ],
                            )?;
                        }
                    }
Edit 4 (DF2 prefill/feed hygiene): Reusable Pinned Staging Buffers in Dflash2Drafter::feed_context_dev

Mechanism: Replaces per-call heap-allocated pageable Vecs in feed_context_dev with small reusable pinned buffers (h_xq_pin, h_xd_pin) so DtoH copies don't stall WDDM staging on prefill or decode.

Anchor (in Dflash2Drafter struct):

code
Rust
download
content_copy
expand_less
pub pred_cb: PinnedAlloc,
        pub succ_cb: PinnedAlloc,

Replacement:

code
Rust
download
content_copy
expand_less
pub pred_cb: PinnedAlloc,
        pub succ_cb: PinnedAlloc,
        pub h_xq_pin: PinnedAlloc,
        pub h_xd_pin: PinnedAlloc,

Anchor (in Dflash2Drafter::load right after succ_cb.as_mut_slice().copy_from_slice(succ_bytes);):

code
Rust
download
content_copy
expand_less
pred_cb.as_mut_slice().copy_from_slice(pred_bytes);
            succ_cb.as_mut_slice().copy_from_slice(succ_bytes);

Replacement:

code
Rust
download
content_copy
expand_less
pred_cb.as_mut_slice().copy_from_slice(pred_bytes);
            succ_cb.as_mut_slice().copy_from_slice(succ_bytes);
            let h_xq_pin = PinnedAlloc::new(cu, (n_embd / 32) * 8 * 32)?;
            let h_xd_pin = PinnedAlloc::new(cu, (n_embd / 32) * 8 * 4)?;

Anchor (in Dflash2Drafter::load Ok(Self { ... })):

code
Rust
download
content_copy
expand_less
pred_cb,
                succ_cb,

Replacement:

code
Rust
download
content_copy
expand_less
pred_cb,
                succ_cb,
                h_xq_pin,
                h_xd_pin,

Anchor (in Dflash2Drafter::feed_context_dev):

code
Rust
download
content_copy
expand_less
let mut off = 0usize;
            let mut hq_buf = vec![0u8; nb * 8 * 32];
            let mut hd_buf = vec![0.0f32; nb * 8];

            while off < rows {

Replacement:

code
Rust
download
content_copy
expand_less
let mut off = 0usize;

            while off < rows {

Anchor (in Dflash2Drafter::feed_context_dev):

code
Rust
download
content_copy
expand_less
self.record_kv(cu, kernels, cur_pos, chunk)?;
                cu.dtoh_async(&mut hq_buf, self.d_xqc.ptr, cu.st_main)?;
                cu.dtoh_async(unsafe { std::slice::from_raw_parts_mut(hd_buf.as_mut_ptr() as *mut u8, hd_buf.len() * 4) }, self.d_xdc.ptr, cu.st_main)?;
                cu.sync()?;

                // Append to dense host log at cur_pos (trimming if overwritten/rewound)
                if cur_pos < self.log_pos_start || cur_pos > self.log_pos_start + (self.log_d.len() / nb) {
                    if self.log_d.is_empty() || cur_pos < self.log_pos_start {
                        self.log_pos_start = cur_pos;
                        self.log_q.clear();
                        self.log_d.clear();
                    }
                }
                let rel = cur_pos - self.log_pos_start;
                self.log_q.resize((rel + chunk) * self.n_embd, 0);
                self.log_d.resize((rel + chunk) * nb, 0.0);
                for r in 0..chunk {
                    let dst_r = rel + r;
                    let dst_q = &mut self.log_q[dst_r * self.n_embd..(dst_r + 1) * self.n_embd];
                    let dst_d = &mut self.log_d[dst_r * nb..(dst_r + 1) * nb];
                    for blk in 0..nb {
                        dst_q[blk * 32..(blk + 1) * 32].copy_from_slice(&hq_buf[(blk * 8 + r) * 32..(blk * 8 + r + 1) * 32]);
                        dst_d[blk] = hd_buf[blk * 8 + r];
                    }
                }

Replacement:

code
Rust
download
content_copy
expand_less
self.record_kv(cu, kernels, cur_pos, chunk)?;
                cu.dtoh_async(&mut self.h_xq_pin.as_mut_slice()[..nb * 8 * 32], self.d_xqc.ptr, cu.st_main)?;
                cu.dtoh_async(&mut self.h_xd_pin.as_mut_slice()[..nb * 8 * 4], self.d_xdc.ptr, cu.st_main)?;
                cu.sync()?;

                if cur_pos < self.log_pos_start || cur_pos > self.log_pos_start + (self.log_d.len() / nb) {
                    if self.log_d.is_empty() || cur_pos < self.log_pos_start {
                        self.log_pos_start = cur_pos;
                        self.log_q.clear();
                        self.log_d.clear();
                    }
                }
                let rel = cur_pos - self.log_pos_start;
                self.log_q.resize((rel + chunk) * self.n_embd, 0);
                self.log_d.resize((rel + chunk) * nb, 0.0);
                let hq_sl = self.h_xq_pin.as_slice();
                let hd_sl = unsafe { std::slice::from_raw_parts(self.h_xd_pin.host as *const f32, nb * 8) };
                for r in 0..chunk {
                    let dst_r = rel + r;
                    let dst_q = &mut self.log_q[dst_r * self.n_embd..(dst_r + 1) * self.n_embd];
                    let dst_d = &mut self.log_d[dst_r * nb..(dst_r + 1) * nb];
                    for blk in 0..nb {
                        dst_q[blk * 32..(blk + 1) * 32].copy_from_slice(&hq_sl[(blk * 8 + r) * 32..(blk * 8 + r + 1) * 32]);
                        dst_d[blk] = hd_sl[blk * 8 + r];
                    }
                }
Batch 2 Summary

Edit 1 (CPU MoE, ~25–30 ms/tok): True decode-once multi-column (const COLS 1..4) AVX2 kernels for IQ3_S, IQ4_NL, Q5_0 (zero YMM register spills, vpsignb 1-cycle sign, 64-bit grid packs) + spill-free 2-row IQ3_S for gl==1 + 11 default threads.

Edit 2 (GPU MoE, ~8–9 ms/tok): Move iq3s_grid out of serialized __constant__ memory into __shared__ s_iq3s[512] / __ldg, plus GPU-side expert grouping (moe_group_gpu + moe_grouped_mmvq) for rows > 1.

Edit 3 & 4 (Launch/DF2, ~1.5–4 ms/tok): Fuse ink_mul_sigmoid_q8_1_kernel (48 fewer launches), throttle WDDM kick() to visit 0 + every 4th visit, and use reusable pinned buffers in df2.feed_context_dev.

Expected total: --use-df2 decode should jump from 18.86 tok/s (~53 ms/tok) into the ~40–52 tok/s (~19–25 ms/tok) range, and warm prefill should drop below 1 s. Please run --self-test-cpu, --self-test-cuda, and a warm --profile run (run twice if right after compiling so Windows standby RAM is warm) and paste the numbers back!

thumb_up
thumb_down