more_vert
Dependency & Overlap Analysis (Why bell_wait Was 31.3 ms/tok)

Let's be exact about the dataflow in Inkling 2 so we don't chase impossible overlap or corrupt residuals:

Why Layer L CPU MoE cannot overlap Layer L attention or Layer L+1 attention: Layer L's router (ffn_gate_inp) and MoE input (x_norm) depend strictly on Layer L's attention output r_after_attn, and Layer L+1's attn_res_query mixes r_after_ffn (which includes Layer L's CPU MoE contribution). Pipelining CPU MoE one visit behind would feed stale residuals into Layer L+1 and break both exactness and DFlash2 acceptance.

Why strata-poly hits 45.4 tok/s (22.0 ms/tok) with exact within-layer overlap: Look at our Batch 2 profile numbers: total non-CPU GPU work is already only 8.34 ms/tok (attn_proj+mix 3.16 + attn_kern 0.18 + moe_gpu 3.24 + post_conv 0.12 + logits 0.41 + DF2 1.23), and moe_gpu already overlaps 2.36 ms/tok of CPU work on core layers (bell_wait 31.33 + moe_gpu 3.24 = 34.57 vs CPU 33.69 → handoff/router overhead is only 0.88 ms/tok). You physically cannot hide 33.7 ms/tok of CPU work under 8.3 ms/tok of GPU work — strata-poly's 22.0 ms/tok comes from having ~20 ms/tok CPU work overlapped with moe_gpu (~3 ms/tok) + ~4.5 ms/tok non-overlapped GPU (~17.5 + 4.5 = 22.0 ms/tok).

Where our remaining ~13.4 ms/tok CPU gap lives (3 huge concrete bugs we just found in Batch 2):

Static 36/11 barrier imbalance + SMT stragglers (~4–6 ms/tok): Barrier 1 split n_ff/32 = 36 blocks across 11 threads statically (3 threads got 128 rows while 8 got 96 rows — +33% work), AND on an 8C/16T CPU, 6 of 11 threads share 3 SMT cores (~0.65× speed) while 5 run solo. When an SMT thread gets 128 rows, every barrier waits ~2× for the slowest straggler!

6 GPR→XMM Port-2 stalls per ib32 block in IQ3_S (~5–7 ms/tok): _mm256_set_epi64x, _mm256_set1_epi32(signs32), and _mm256_set1_epi16(2*ls+1) all cross GPR→XMM on Zen 3's single 0.5/cycle Pipe 2. Replacing them with direct L1D→XMM loads (_mm_load_ss + SIGN8_LUT 2 KB + SCALES_I16_YMM 512 B) eliminates all 6 domain crossings, frees 3 YMM registers (allowing COLS = 1..5 with zero spills), and lets us add _mm_prefetch.

375 MiB of wasted VRAM in HybridMoECache (~4.5–5.5 ms/tok): slot_stride padded all 1,130 core IQ3_S/IQ4_NL slots (3.60 MiB) up to L0..5's Q5_0 size (3.92 MiB), wasting 332 KB/slot (+104 free core GPU experts!). Combined with lowering vram_reserve_mib from 384 → 192 (+53 more slots), core residency jumps from 73.4% → ~83.7%, cutting core CPU misses by ~38% for free.

Batch 3 Speed Edits (Ranked by Expected ms/tok Gain)
Edit 1 (~8–12 ms/tok expected gain): Dynamic Atomic Work-Stealing in bell_handle + Zero-GPR-Crossing AVX2 IQ3_S (SIGN8_LUT, SCALES_I16_YMM, Direct L1→XMM Loads, COLS = 1..5, _mm_prefetch)

Mechanism: Replaces static 36/11 thread partitioning with fine-grained AtomicUsize work-stealing (32-row tiles) so solo physical cores automatically absorb extra tiles instead of stalling on SMT stragglers, and eliminates all 6 Zen 3 Pipe-2 GPR→XMM crossings per IQ3_S ib32 block while extending register-resident column batching to COLS = 1..5.

Anchor (in mod quant, right after f16_lut_ptr):

code
Rust
download
content_copy
expand_less
#[inline(always)]
    pub fn f16_lut_ptr() -> *const f32 {
        F16_LUT_INIT.call_once(|| unsafe {
            let p = ptr::addr_of_mut!(F16_LUT) as *mut f32;
            for i in 0..65536usize {
                *p.add(i) = f16_to_f32(i as u16);
            }
        });
        ptr::addr_of!(F16_LUT) as *const f32
    }

Replacement:

code
Rust
download
content_copy
expand_less
#[inline(always)]
    pub fn f16_lut_ptr() -> *const f32 {
        F16_LUT_INIT.call_once(|| unsafe {
            let p = ptr::addr_of_mut!(F16_LUT) as *mut f32;
            for i in 0..65536usize {
                *p.add(i) = f16_to_f32(i as u16);
            }
        });
        ptr::addr_of!(F16_LUT) as *const f32
    }

    static IQ3_LUT_INIT: std::sync::Once = std::sync::Once::new();
    static mut SIGN8_LUT: [u64; 256] = [0; 256];
    static mut SCALES_I16_YMM: [[i16; 16]; 16] = [[0; 16]; 16];

    #[inline(always)]
    pub fn iq3_luts() -> (*const u64, *const [i16; 16]) {
        IQ3_LUT_INIT.call_once(|| unsafe {
            let sp = ptr::addr_of_mut!(SIGN8_LUT) as *mut u64;
            for b in 0..256usize {
                let mut v = 0u64;
                for k in 0..8usize {
                    let byte: u8 = if ((b >> k) & 1) != 0 { 0xFF } else { 0x01 };
                    v |= (byte as u64) << (k * 8);
                }
                *sp.add(b) = v;
            }
            let scp = ptr::addr_of_mut!(SCALES_I16_YMM) as *mut [i16; 16];
            for ls in 0..16usize {
                let s = (2 * ls + 1) as i16;
                *scp.add(ls) = [s; 16];
            }
        });
        (ptr::addr_of!(SIGN8_LUT) as *const u64, ptr::addr_of!(SCALES_I16_YMM) as *const [i16; 16])
    }

Anchor (in mod quant — replace dot_iq3_s_q8_K_1row_c, dot_iq3_s_q8_K_2row_c1, dot_iq4_nl_q8_0_1row_c, dot_q5_0_q8_0_1row_c, and gemv_1row_cols_cpu):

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
        for m in
thumb_up
thumb_down