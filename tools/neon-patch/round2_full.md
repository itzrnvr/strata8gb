edit
more_vert

Continuing directly from int kbx = t >> inside Edit 1's Replacement:

code
Cuda
download
content_copy
expand_less
int kbx = t >> 5, iqs = t & 31;
            const uint8_t* b = (const uint8_t*)w_row + (size_t)kbx * 210;
            const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
            const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
            const int vh_shift = 2 * ((iqs % 16) / 8);
            int vl = ld_i32_b2(b + 0, iqs);
            int vh = ld_i32_b2(b + 128, 8 * (iqs / 16) + (iqs % 8)) >> vh_shift;
            const int8_t* scales = (const int8_t*)(b + 192 + scale_offset);
            float dw = f16_to_f32(*(const uint16_t*)(b + 208));
            int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
            int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030), 0x20202020);
            int sc0 = (int)scales[0], sc4 = (int)scales[4];
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const Q81Block* y0 = x_q8 + (size_t)c * x_stride_b + kbx * 8 + bq8_offset;
                const Q81Block* y1 = y0 + 2;
                int u0 = ((const int*)y0->qs)[iqs & 7];
                int u1 = ((const int*)y1->qs)[iqs & 7];
                acc[c] += dw * (f16_to_f32(y0->d) * (float)(__dp4a(vi0, u0, 0) * sc0)
                              + f16_to_f32(y1->d) * (float)(__dp4a(vi1, u1, 0) * sc4));
            }
        }
    }
}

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
Edit 1B — Update host launch sites for 4 rows / 128-thread block (draft_block, launch_mmvq, launch_mmvq_mixed, self_test_cuda)

Mechanism: Matches every mmvq / mmvq_mixed / moe_ids_mmvq launch grid to ((n_out + 3) / 4) blocks of 128 threads (4 warps/block = 1 warp/row).

Anchor (in Dflash2Drafter::draft_block):

code
Rust
download
content_copy
expand_less
let (mut ty_i, mut wp, mut xp, mut yp, mut ni2, mut no2, mut nc2) =
                    (output_w.ty as i32, output_w.gpu.ptr, self.d_hq8.ptr, d_logits_shared, output_w.n_in as i32, output_w.n_out as i32, ndraft as i32);
                kernels.launch(cu, kernels.mmvq, (output_w.n_out as u32, 1, 1), (256, 1, 1), 0, cu.st_main, &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni2), cptr(&mut no2), cptr(&mut nc2)])?;

Replacement:

code
Rust
download
content_copy
expand_less
let (mut ty_i, mut wp, mut xp, mut yp, mut ni2, mut no2, mut nc2) =
                    (output_w.ty as i32, output_w.gpu.ptr, self.d_hq8.ptr, d_logits_shared, output_w.n_in as i32, output_w.n_out as i32, ndraft as i32);
                kernels.launch(cu, kernels.mmvq, (((output_w.n_out + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, cu.st_main, &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni2), cptr(&mut no2), cptr(&mut nc2)])?;

Anchor (in InklingEngine::launch_mmvq & launch_mmvq_mixed):

code
Rust
download
content_copy
expand_less
fn launch_mmvq(&self, w: &DenseMat, x_act: CuDevPtr, y: CuDevPtr, rows: usize) -> Result<(), String> {
            let (mut ty_i, mut wp, mut xp, mut yp, mut ni, mut no, mut nc) =
                (w.ty as i32, w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq,
                (w.n_out as u32, 1, 1),
                (256, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
            )
        }

        fn launch_mmvq_mixed(&self, mats: &[(&DenseMat, CuDevPtr)], x_q8: CuDevPtr, n_in: usize, rows: usize) -> Result<(), String> {
            let mut d = MixedMatDesc { w: [0; 8], y: [0; 8], first: [0; 9], ty: [0; 8], count: mats.len() as i32, pad: 0 };
            let mut tot = 0i32;
            for (i, (m, y_ptr)) in mats.iter().enumerate().take(8) {
                d.w[i] = m.gpu.ptr;
                d.y[i] = *y_ptr;
                d.first[i] = tot;
                d.ty[i] = m.ty as i32;
                tot += m.n_out as i32;
            }
            d.first[mats.len()] = tot;
            let (mut xp, mut ni, mut nc) = (x_q8, n_in as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq_mixed,
                (tot as u32, 1, 1),
                (256, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni), cptr(&mut nc)],
            )
        }

Replacement:

code
Rust
download
content_copy
expand_less
fn launch_mmvq(&self, w: &DenseMat, x_act: CuDevPtr, y: CuDevPtr, rows: usize) -> Result<(), String> {
            let (mut ty_i, mut wp, mut xp, mut yp, mut ni, mut no, mut nc) =
                (w.ty as i32, w.gpu.ptr, x_act, y, w.n_in as i32, w.n_out as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq,
                (((w.n_out + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
            )
        }

        fn launch_mmvq_mixed(&self, mats: &[(&DenseMat, CuDevPtr)], x_q8: CuDevPtr, n_in: usize, rows: usize) -> Result<(), String> {
            let mut d = MixedMatDesc { w: [0; 8], y: [0; 8], first: [0; 9], ty: [0; 8], count: mats.len() as i32, pad: 0 };
            let mut tot = 0i32;
            for (i, (m, y_ptr)) in mats.iter().enumerate().take(8) {
                d.w[i] = m.gpu.ptr;
                d.y[i] = *y_ptr;
                d.first[i] = tot;
                d.ty[i] = m.ty as i32;
                tot += m.n_out as i32;
            }
            d.first[mats.len()] = tot;
            let (mut xp, mut ni, mut nc) = (x_q8, n_in as i32, rows as i32);
            self.kernels.launch(
                &self.cu,
                self.kernels.mmvq_mixed,
                (((tot + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                0,
                self.cu.st_main,
                &mut [cptr(&mut d), cptr(&mut xp), cptr(&mut ni), cptr(&mut nc)],
            )
        }

Anchor (in self_test_cuda — mmvq):

code
Rust
download
content_copy
expand_less
k.launch(
            &cu,
            k.mmvq,
            (slice_rows as u32, 1, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
        )?;

Replacement:

code
Rust
download
content_copy
expand_less
k.launch(
            &cu,
            k.mmvq,
            (((slice_rows + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut ty_i), cptr(&mut wp), cptr(&mut xp), cptr(&mut yp), cptr(&mut ni), cptr(&mut no), cptr(&mut nc)],
        )?;

Anchor (in self_test_cuda — both moe_ids_mmvq calls):

code
Rust
download
content_copy
expand_less
k.launch(
            &cu,
            k.moe_ids_mmvq,
            ((2 * n_ff) as u32, count_i as u32, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy),
                cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_1),
            ],
        )?;
        let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
            (d_gu_y.ptr, 0u64, d_sy.ptr, n_ff as i32, count_i, 4.0f32, 25.0f32);
        k.launch(
            &cu,
            k.situ_rows,
            (1, count_i as u32, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
        )?;
        let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_0) =
            (ti_dn.ty as i32, d_dn_slots.ptr, d_ids.ptr, d_sy.ptr, d_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, n_expert as i32, 1i32);
        k.launch(
            &cu,
            k.moe_ids_mmvq,
            (n_embd as u32, count_i as u32, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_0),
            ],
        )?;

Replacement:

code
Rust
download
content_copy
expand_less
k.launch(
            &cu,
            k.moe_ids_mmvq,
            (((2 * n_ff + 3) / 4) as u32, count_i as u32, 1),
            (128, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut t_gu), cptr(&mut p_gs), cptr(&mut p_id2), cptr(&mut p_x2), cptr(&mut p_gy),
                cptr(&mut xe_1), cptr(&mut cnt_1), cptr(&mut nin_gu), cptr(&mut nout_gu), cptr(&mut nex_i), cptr(&mut zm_1),
            ],
        )?;
        let (mut p_gy2, mut p_no, mut p_sq8, mut nff_i, mut cnt_2, mut b_s, mut lb_s) =
            (d_gu_y.ptr, 0u64, d_sy.ptr, n_ff as i32, count_i, 4.0f32, 25.0f32);
        k.launch(
            &cu,
            k.situ_rows,
            (1, count_i as u32, 1),
            (256, 1, 1),
            0,
            cu.st_main,
            &mut [cptr(&mut p_gy2), cptr(&mut p_no), cptr(&mut p_sq8), cptr(&mut nff_i), cptr(&mut cnt_2), cptr(&mut b_s), cptr(&mut lb_s)],
        )?;
        let (mut t_dn, mut p_ds, mut p_id3, mut p_sq8_2, mut p_dy, mut xe_2, mut cnt_3, mut nin_dn, mut nout_dn, mut nex_2, mut zm_0) =
            (ti_dn.ty as i32, d_dn_slots.ptr, d_ids.ptr, d_sy.ptr, d_dn_y.ptr, 1i32, count_i, n_ff as i32, n_embd as i32, n_expert as i32, 1i32);
        k.launch(
            &cu,
            k.moe_ids_mmvq,
            (((n_embd + 3) / 4) as u32, count_i as u32, 1),
            (128, 1, 1),
            0,
            cu.st_main,
            &mut [
                cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_0),
            ],
        )?;
Edit 2 (~6–12 ms/token expected gain): CPU Bell MoE Worker Overhaul (Expert Deduplication in 4-Row L1D Strips, Zero Worker Heap Allocs, Parallel Q8_0 Quant, Branchless f16 LUT, 250k Spin Wait)

Mechanism: Groups duplicate expert picks across rows = 1..8 and processes 4-row (~3–4 KB) strips so each expert's weights stream from DDR5 once into L1D instead of 2–4×; eliminates 576 per-pass worker vec![] heap allocations, parallelizes Q8_0 quantization inside Barrier 1 while outputs are hot in L1D, replaces branchy software f16_to_f32 in AVX2 inner loops with a 1-load LUT, and keeps WorkerPool threads awake across all 48 visits instead of sleeping on Windows condvars every ~120 µs.

Edit 2A — Fast f16_lut_ptr, faster AVX2 dots, gemv_4rows_cpu, and 250k WorkerPool spin in mod quant

Anchor:

code
Rust
download
content_copy
expand_less
#[inline(always)]
    pub fn bf16_to_f32(h: u16) -> f32 {

Replacement:

code
Rust
download
content_copy
expand_less
static F16_LUT_INIT: std::sync::Once = std::sync::Once::new();
    static mut F16_LUT: [f32; 65536] = [0.0; 65536];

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

    #[inline(always)]
    pub fn bf16_to_f32(h: u16) -> f32 {

Anchor (replace all 3 AVX2 dot functions + add gemv_4rows_cpu):

code
Rust
download
content_copy
expand_less
#[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4_nl_q8_0_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 32;
        let kvals = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for ib in 0..nb {
            let off = ib * 18;
            let yoff = ib * 34;
            let dy = f16_to_f32(rd_u16(std::slice::from_raw_parts(y_q.add(yoff), 2)));
            let qy = _mm256_loadu_si256(y_q.add(yoff + 2) as *const __m256i);

            macro_rules! step_row {
                ($wp:expr, $acc:expr) => {{
                    let p = $wp.add(off);
                    let d = f16_to_f32(rd_u16(std::slice::from_raw_parts(p, 2))) * dy;
                    let q4 = _mm_loadu_si128(p.add(2) as *const __m128i);
                    let lo = _mm_shuffle_epi8(kvals, _mm_and_si128(q4, m4));
                    let hi = _mm_shuffle_epi8(kvals, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
                    let qx = _mm256_set_m128i(hi, lo);
                    let pr = mul_sum_i8_quads_avx2(qx, qy);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(pr), $acc);
                }};
            }
            step_row!(w0, acc0);
            step_row!(w1, acc1);
            step_row!(w2, acc2);
            step_row!(w3, acc3);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5_0_q8_0_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 32;
        let m4 = _mm_set1_epi8(0x0F);
        let bias16 = _mm256_set1_epi8(16);
        let bit_mask = _mm_setr_epi8(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
        );
        let shuf0 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for ib in 0..nb {
            let off = ib * 22;
            let yoff = ib * 34;
            let dy = f16_to_f32(rd_u16(std::slice::from_raw_parts(y_q.add(yoff), 2)));
            let qy = _mm256_loadu_si256(y_q.add(yoff + 2) as *const __m256i);

            macro_rules! step_row {
                ($wp:expr, $acc:expr) => {{
                    let p = $wp.add(off);
                    let d = f16_to_f32(rd_u16(std::slice::from_raw_parts(p, 2))) * dy;
                    let qh_u32 = ptr::read_unaligned(p.add(2) as *const i32);
                    let q4 = _mm_loadu_si128(p.add(6) as *const __m128i);
                    let lo = _mm_and_si128(q4, m4);
                    let hi = _mm_and_si128(_mm_srli_epi16(q4, 4), m4);
                    let bx = _mm256_set_m128i(hi, lo);
                    let qh_v = _mm256_shuffle_epi8(_mm256_set1_epi32(qh_u32), shuf0);
                    let bm = _mm256_set_m128i(bit_mask, bit_mask);
                    let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, bm), bm), _mm256_set1_epi8(16));
                    let qx = _mm256_sub_epi8(_mm256_or_si256(bx, hb), bias16);
                    let pr = mul_sum_i8_quads_avx2(qx, qy);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(pr), $acc);
                }};
            }
            step_row!(w0, acc0);
            step_row!(w1, acc1);
            step_row!(w2, acc2);
            step_row!(w3, acc3);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq3_s_q8_K_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 256;
        let mask1 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mask2 = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
        );
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for i in 0..nb {
            let boff = i * 110;
            let yoff = i * 292;
            let dy = ptr::read_unaligned(y_q.add(yoff) as *const f32);
            let q8_base = y_q.add(yoff + 4);
            let mut si = [_mm256_setzero_si256(); 4];
            let ws = [w0.add(boff), w1.add(boff), w2.add(boff), w3.add(boff)];
            for ib32 in (0..8).step_by(2) {
                let q8_a = _mm256_loadu_si256(q8_base.add(ib32 * 32) as *const __m256i);
                let q8_b = _mm256_loadu_si256(q8_base.add((ib32 + 1) * 32) as *const __m256i);
                for r in 0..4 {
                    let wp = ws[r];
                    let qs = wp.add(2 + ib32 * 8);
                    let qh0 = *wp.add(66 + ib32) as usize;
                    let qh1 = *wp.add(66 + ib32 + 1) as usize;
                    let signs_p = wp.add(74 + ib32 * 4) as *const i32;
                    let sc_b = *wp.add(106 + ib32 / 2);

                    let q2_a = _mm256_set_epi32(
                        IQ3S_GRID[*qs.add(7) as usize | ((qh0 << 1) & 256)] as i32,
                        IQ3S_GRID[*qs.add(6) as usize | ((qh0 << 2) & 256)] as i32,
                        IQ3S_GRID[*qs.add(5) as usize | ((qh0 << 3) & 256)] as i32,
                        IQ3S_GRID[*qs.add(4) as usize | ((qh0 << 4) & 256)] as i32,
                        IQ3S_GRID[*qs.add(3) as usize | ((qh0 << 5) & 256)] as i32,
                        IQ3S_GRID[*qs.add(2) as usize | ((qh0 << 6) & 256)] as i32,
                        IQ3S_GRID[*qs.add(1) as usize | ((qh0 << 7) & 256)] as i32,
                        IQ3S_GRID[*qs.add(0) as usize | ((qh0 << 8) & 256)] as i32,
                    );
                    let q2_b = _mm256_set_epi32(
                        IQ3S_GRID[*qs.add(15) as usize | ((qh1 << 1) & 256)] as i32,
                        IQ3S_GRID[*qs.add(14) as usize | ((qh1 << 2) & 256)] as i32,
                        IQ3S_GRID[*qs.add(13) as usize | ((qh1 << 3) & 256)] as i32,
                        IQ3S_GRID[*qs.add(12) as usize | ((qh1 << 4) & 256)] as i32,
                        IQ3S_GRID[*qs.add(11) as usize | ((qh1 << 5) & 256)] as i32,
                        IQ3S_GRID[*qs.add(10) as usize | ((qh1 << 6) & 256)] as i32,
                        IQ3S_GRID[*qs.add(9) as usize | ((qh1 << 7) & 256)] as i32,
                        IQ3S_GRID[*qs.add(8) as usize | ((qh1 << 8) & 256)] as i32,
                    );
                    let sa = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(ptr::read_unaligned(signs_p)), mask1), mask2),
                        mask2,
                    );
                    let sb = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(ptr::read_unaligned(signs_p.add(1))), mask1), mask2),
                        mask2,
                    );
                    let q8sa = _mm256_sub_epi8(_mm256_xor_si256(sa, q8_a), sa);
                    let q8sb = _mm256_sub_epi8(_mm256_xor_si256(sb, q8_b), sb);
                    let d_a = _mm256_maddubs_epi16(q2_a, q8sa);
                    let d_b = _mm256_maddubs_epi16(q2_b, q8sb);
                    let ls0 = (sc_b & 0xF) as i16;
                    let ls1 = (sc_b >> 4) as i16;
                    let p_a = _mm256_madd_epi16(d_a, _mm256_set1_epi16(2 * ls0 + 1));
                    let p_b = _mm256_madd_epi16(d_b, _mm256_set1_epi16(2 * ls1 + 1));
                    si[r] = _mm256_add_epi32(si[r], _mm256_add_epi32(p_a, p_b));
                }
            }
            for r in 0..4 {
                let d = f16_to_f32(rd_u16(std::slice::from_raw_parts(ws[r], 2))) * dy;
                let a = match r {
                    0 => &mut acc0,
                    1 => &mut acc1,
                    2 => &mut acc2,
                    _ => &mut acc3,
                };
                *a = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(si[r]), *a);
            }
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    pub fn gemv_rows_cpu(ty: GgmlType, n_in: usize, n_out: usize, w: &[u8], y_q: &[u8], out: &mut [f32]) {

Replacement:

code
Rust
download
content_copy
expand_less
#[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq4_nl_q8_0_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let kvals = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for ib in 0..nb {
            let off = ib * 18;
            let yoff = ib * 34;
            let dy = *lut.add(ptr::read_unaligned(y_q.add(yoff) as *const u16).to_le() as usize);
            let qy = _mm256_loadu_si256(y_q.add(yoff + 2) as *const __m256i);

            macro_rules! step_row {
                ($wp:expr, $acc:expr) => {{
                    let p = $wp.add(off);
                    let d = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize) * dy;
                    let q4 = _mm_loadu_si128(p.add(2) as *const __m128i);
                    let lo = _mm_shuffle_epi8(kvals, _mm_and_si128(q4, m4));
                    let hi = _mm_shuffle_epi8(kvals, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
                    let qx = _mm256_set_m128i(hi, lo);
                    let pr = mul_sum_i8_quads_avx2(qx, qy);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(pr), $acc);
                }};
            }
            step_row!(w0, acc0);
            step_row!(w1, acc1);
            step_row!(w2, acc2);
            step_row!(w3, acc3);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q5_0_q8_0_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 32;
        let lut = f16_lut_ptr();
        let m4 = _mm_set1_epi8(0x0F);
        let bias16 = _mm256_set1_epi8(16);
        let bit_mask = _mm_setr_epi8(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, -128i8,
        );
        let bm = _mm256_set_m128i(bit_mask, bit_mask);
        let shuf0 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for ib in 0..nb {
            let off = ib * 22;
            let yoff = ib * 34;
            let dy = *lut.add(ptr::read_unaligned(y_q.add(yoff) as *const u16).to_le() as usize);
            let qy = _mm256_loadu_si256(y_q.add(yoff + 2) as *const __m256i);

            macro_rules! step_row {
                ($wp:expr, $acc:expr) => {{
                    let p = $wp.add(off);
                    let d = *lut.add(ptr::read_unaligned(p as *const u16).to_le() as usize) * dy;
                    let qh_u32 = ptr::read_unaligned(p.add(2) as *const i32);
                    let q4 = _mm_loadu_si128(p.add(6) as *const __m128i);
                    let lo = _mm_and_si128(q4, m4);
                    let hi = _mm_and_si128(_mm_srli_epi16(q4, 4), m4);
                    let bx = _mm256_set_m128i(hi, lo);
                    let qh_v = _mm256_shuffle_epi8(_mm256_set1_epi32(qh_u32), shuf0);
                    let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, bm), bm), bias16);
                    let qx = _mm256_sub_epi8(_mm256_or_si256(bx, hb), bias16);
                    let pr = mul_sum_i8_quads_avx2(qx, qy);
                    $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(pr), $acc);
                }};
            }
            step_row!(w0, acc0);
            step_row!(w1, acc1);
            step_row!(w2, acc2);
            step_row!(w3, acc3);
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_iq3_s_q8_K_x4_avx2(n: usize, out: &mut [f32; 4], w_base: *const u8, row_bytes: usize, y_q: *const u8) {
        let nb = n / 256;
        let lut = f16_lut_ptr();
        let mask1 = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        );
        let mask2 = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
            1,2,4,8,16,32,64,-128i8, 1,2,4,8,16,32,64,-128i8,
        );
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let w0 = w_base;
        let w1 = w_base.add(row_bytes);
        let w2 = w_base.add(row_bytes * 2);
        let w3 = w_base.add(row_bytes * 3);

        for i in 0..nb {
            let boff = i * 110;
            let yoff = i * 292;
            let dy = ptr::read_unaligned(y_q.add(yoff) as *const f32);
            let q8_base = y_q.add(yoff + 4);
            let mut si = [_mm256_setzero_si256(); 4];
            let ws = [w0.add(boff), w1.add(boff), w2.add(boff), w3.add(boff)];
            for ib32 in (0..8).step_by(2) {
                let q8_a = _mm256_loadu_si256(q8_base.add(ib32 * 32) as *const __m256i);
                let q8_b = _mm256_loadu_si256(q8_base.add((ib32 + 1) * 32) as *const __m256i);
                for r in 0..4 {
                    let wp = ws[r];
                    let qs = wp.add(2 + ib32 * 8);
                    let qh0 = *wp.add(66 + ib32) as usize;
                    let qh1 = *wp.add(66 + ib32 + 1) as usize;
                    let signs_p = wp.add(74 + ib32 * 4) as *const i32;
                    let sc_b = *wp.add(106 + ib32 / 2);

                    let q2_a = _mm256_set_epi32(
                        IQ3S_GRID[*qs.add(7) as usize | ((qh0 << 1) & 256)] as i32,
                        IQ3S_GRID[*qs.add(6) as usize | ((qh0 << 2) & 256)] as i32,
                        IQ3S_GRID[*qs.add(5) as usize | ((qh0 << 3) & 256)] as i32,
                        IQ3S_GRID[*qs.add(4) as usize | ((qh0 << 4) & 256)] as i32,
                        IQ3S_GRID[*qs.add(3) as usize | ((qh0 << 5) & 256)] as i32,
                        IQ3S_GRID[*qs.add(2) as usize | ((qh0 << 6) & 256)] as i32,
                        IQ3S_GRID[*qs.add(1) as usize | ((qh0 << 7) & 256)] as i32,
                        IQ3S_GRID[*qs.add(0) as usize | ((qh0 << 8) & 256)] as i32,
                    );
                    let q2_b = _mm256_set_epi32(
                        IQ3S_GRID[*qs.add(15) as usize | ((qh1 << 1) & 256)] as i32,
                        IQ3S_GRID[*qs.add(14) as usize | ((qh1 << 2) & 256)] as i32,
                        IQ3S_GRID[*qs.add(13) as usize | ((qh1 << 3) & 256)] as i32,
                        IQ3S_GRID[*qs.add(12) as usize | ((qh1 << 4) & 256)] as i32,
                        IQ3S_GRID[*qs.add(11) as usize | ((qh1 << 5) & 256)] as i32,
                        IQ3S_GRID[*qs.add(10) as usize | ((qh1 << 6) & 256)] as i32,
                        IQ3S_GRID[*qs.add(9) as usize | ((qh1 << 7) & 256)] as i32,
                        IQ3S_GRID[*qs.add(8) as usize | ((qh1 << 8) & 256)] as i32,
                    );
                    let sa = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(ptr::read_unaligned(signs_p)), mask1), mask2),
                        mask2,
                    );
                    let sb = _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(ptr::read_unaligned(signs_p.add(1))), mask1), mask2),
                        mask2,
                    );
                    let q8sa = _mm256_sub_epi8(_mm256_xor_si256(sa, q8_a), sa);
                    let q8sb = _mm256_sub_epi8(_mm256_xor_si256(sb, q8_b), sb);
                    let d_a = _mm256_maddubs_epi16(q2_a, q8sa);
                    let d_b = _mm256_maddubs_epi16(q2_b, q8sb);
                    let ls0 = (sc_b & 0xF) as i16;
                    let ls1 = (sc_b >> 4) as i16;
                    let p_a = _mm256_madd_epi16(d_a, _mm256_set1_epi16(2 * ls0 + 1));
                    let p_b = _mm256_madd_epi16(d_b, _mm256_set1_epi16(2 * ls1 + 1));
                    si[r] = _mm256_add_epi32(si[r], _mm256_add_epi32(p_a, p_b));
                }
            }
            for r in 0..4 {
                let d = *lut.add(ptr::read_unaligned(ws[r] as *const u16).to_le() as usize) * dy;
                let a = match r {
                    0 => &mut acc0,
                    1 => &mut acc1,
                    2 => &mut acc2,
                    _ => &mut acc3,
                };
                *a = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(si[r]), *a);
            }
        }
        out[0] = hsum256_ps(acc0);
        out[1] = hsum256_ps(acc1);
        out[2] = hsum256_ps(acc2);
        out[3] = hsum256_ps(acc3);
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

    pub fn gemv_rows_cpu(ty: GgmlType, n_in: usize, n_out: usize, w: &[u8], y_q: &[u8], out: &mut [f32]) {

Anchor (in WorkerPool::new):

code
Rust
download
content_copy
expand_less
if cur == last_seq {
                            for _ in 0..8000 {
                                std::hint::spin_loop();
                                cur = s.seq.load(AtomicOrd::Acquire);
                                if cur != last_seq || s.stop.load(AtomicOrd::Acquire) {
                                    break;
                                }
                            }
                        }

Replacement:

code
Rust
download
content_copy
expand_less
if cur == last_seq {
                            for _ in 0..250_000 {
                                std::hint::spin_loop();
                                cur = s.seq.load(AtomicOrd::Acquire);
                                if cur != last_seq || s.stop.load(AtomicOrd::Acquire) {
                                    break;
                                }
                            }
                        }
Edit 2B — Expert-grouped 4-row L1D-strip Bell worker + layer_gpu_count + swap_pin + BellProfile in HybridMoECache

Anchor:

code
Rust
download
content_copy
expand_less
pub slot_meta: Vec<ExpertSlotMeta>,
        pub bell_pin: PinnedAlloc,
        pub hx_pin: PinnedAlloc,
        pub hy_pin: PinnedAlloc,
        pub d_seq: GpuAlloc,
        pub stop_flag: Arc<AtomicBool>,
        pub bell_handle: Option<std::thread::JoinHandle<()>>,
        pub total_swaps: usize,
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub slot_meta: Vec<ExpertSlotMeta>,
        pub layer_gpu_count: Vec<usize>,
        pub swap_pin: PinnedAlloc,
        pub bell_pin: PinnedAlloc,
        pub hx_pin: PinnedAlloc,
        pub hy_pin: PinnedAlloc,
        pub d_seq: GpuAlloc,
        pub prof: Arc<BellProfile>,
        pub stop_flag: Arc<AtomicBool>,
        pub bell_handle: Option<std::thread::JoinHandle<()>>,
        pub total_swaps: usize,
    }

Anchor (inside HybridMoECache::new, slot placement + Bell thread):

code
Rust
download
content_copy
expand_less
let mut resident = vec![vec![-1i32; spec.n_expert]; spec.n_layer];
            let mut h_gu_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut h_dn_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut slot_meta = Vec::with_capacity(n_slots);

            // Sequential per-layer order (core loop 6..18 first, visited 3x per token, then prologue/coda),
            // reading experts 0..127 contiguously inside each layer for sequential SSD throughput!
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
            // Fill core layers 6..18 evenly (round-robin e=0..127 across all 12 core layers, ~82% per layer),
            // then outer layers 0..6 and 18..24 if extra slots remain.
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
                    cur_slot += 1;
                }
                if (e & 15) == 15 {
                    cu.sync()?;
                }
            }
            cu.sync()?;
            for il in 0..spec.n_layer {
                let gu_b = unsafe { std::slice::from_raw_parts(h_gu_slots[il].as_ptr() as *const u8, spec.n_expert * 8) };
                let dn_b = unsafe { std::slice::from_raw_parts(h_dn_slots[il].as_ptr() as *const u8, spec.n_expert * 8) };
                cu.htod_async(d_gu_slots[il].ptr, gu_b, cu.st_main)?;
                cu.htod_async(d_dn_slots[il].ptr, dn_b, cu.st_main)?;
            }
            cu.sync()?;

            // Start live host Bell thread using AVX2+FMA WorkerPool
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop_flag);
            let bell_addr = bell_pin.host as usize;
            let hx_addr = hx_pin.host as usize;
            let hy_addr = hy_pin.host as usize;
            let n_embd = spec.n_embd;
            let n_ff = spec.n_ff;
            let situ_beta = spec.situ_beta;
            let situ_lb = spec.situ_lb;
            let n_threads = opts.threads.max(1);
            let layer_descs: Vec<(usize, usize, GgmlType, usize, GgmlType)> = layers
                .iter()
                .map(|l| (l.gu_host_ptr, l.gu_exp_bytes, l.gu_ty, l.dn_host_ptr, l.dn_ty))
                .collect();
            let dn_sizes: Vec<usize> = layers.iter().map(|l| l.dn_exp_bytes).collect();

            let bell_handle = Some(std::thread::spawn(move || {
                let pool = WorkerPool::new(n_threads);
                let bell = unsafe { &mut *(bell_addr as *mut ExpertBell) };
                let hx = unsafe { std::slice::from_raw_parts(hx_addr as *const f32, 8 * n_embd) };
                let hy = unsafe { std::slice::from_raw_parts_mut(hy_addr as *mut f32, 8 * n_embd) };
                let mut xq_buf = vec![0u8; 8 * GgmlType::Q8_K.row_bytes(n_embd).max(n_embd * 4)];
                let qrb_dn_max = GgmlType::Q8_0.row_bytes(n_ff).max(n_ff * 4);
                let mut aq_all = vec![0u8; 64 * qrb_dn_max];
                let mut h_all = vec![0.0f32; 64 * n_ff];
                let mut gu_tmp = vec![0.0f32; 64 * 2 * n_ff];
                let mut last = 0u32;
                let mut idle_spins = 0u32;

                while !stop_c.load(AtomicOrd::Acquire) {
                    let r = unsafe { ptr::read_volatile(&bell.ring) };
                    if r == last {
                        idle_spins += 1;
                        if idle_spins < 8000 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                        continue;
                    }
                    idle_spins = 0;
                    last = r;
                    std::sync::atomic::fence(AtomicOrd::Acquire);

                    let il = bell.layer as usize;
                    let nj = (bell.n as usize).min(64);
                    let nr = bell.rows as usize;
                    if il >= layer_descs.len() || nr == 0 || nr > 8 || nj == 0 {
                        std::sync::atomic::fence(AtomicOrd::Release);
                        unsafe { ptr::write_volatile(&mut bell.ack, r) };
                        continue;
                    }
                    let (gu_base, gu_bytes, gu_ty, dn_base, dn_ty) = layer_descs[il];
                    let dn_bytes = dn_sizes[il];
                    let qrb_in = gu_ty.q8_act_type().row_bytes(n_embd);
                    let qrb_dn = dn_ty.q8_act_type().row_bytes(n_ff);

                    for rr in 0..nr {
                        quant::quantize_for_type(gu_ty, &hx[rr * n_embd..(rr + 1) * n_embd], &mut xq_buf[rr * qrb_in..(rr + 1) * qrb_in]);
                    }
                    hy[..nr * n_embd].fill(0.0);

                    let eids = &bell.e[..nj];
                    let wgts = &bell.w[..nj];
                    let rows_arr = &bell.row[..nj];
                    let h_all_addr = h_all.as_mut_ptr() as usize;
                    let gu_tmp_addr = gu_tmp.as_mut_ptr() as usize;
                    let aq_all_addr = aq_all.as_mut_ptr() as usize;
                    let hy_addr_mut = hy.as_mut_ptr() as usize;
                    let xq_ref = &xq_buf[..nr * qrb_in];
                    let rb_gu_row = gu_ty.row_bytes(n_embd);

                    // Barrier 1: All nj gate_up + SiTU across disjoint row blocks [r0..r1) of n_ff (x4-aligned!)
                    pool.run(|tid, nt| {
                        let b4 = n_ff / 4;
                        let r0 = (tid * b4 / nt) * 4;
                        let r1 = if tid + 1 == nt { n_ff } else { ((tid + 1) * b4 / nt) * 4 };
                        if r0 >= r1 {
                            return;
                        }
                        let ha = unsafe { std::slice::from_raw_parts_mut(h_all_addr as *mut f32, nj * n_ff) };
                        let gt = unsafe { std::slice::from_raw_parts_mut(gu_tmp_addr as *mut f32, nj * 2 * n_ff) };
                        for j in 0..nj {
                            let eid = eids[j] as usize;
                            let row = rows_arr[j] as usize;
                            let gu_sl = unsafe { std::slice::from_raw_parts((gu_base as *const u8).add(eid * gu_bytes), gu_bytes) };
                            let xq_r = &xq_ref[row * qrb_in..(row + 1) * qrb_in];
                            let dst_j = &mut gt[j * 2 * n_ff..(j + 1) * 2 * n_ff];
                            quant::gemv_rows_cpu(gu_ty, n_embd, r1 - r0, &gu_sl[r0 * rb_gu_row..r1 * rb_gu_row], xq_r, &mut dst_j[r0..r1]);
                            quant::gemv_rows_cpu(gu_ty, n_embd, r1 - r0, &gu_sl[(n_ff + r0) * rb_gu_row..(n_ff + r1) * rb_gu_row], xq_r, &mut dst_j[n_ff + r0..n_ff + r1]);
                            for i in r0..r1 {
                                ha[j * n_ff + i] = quant::situ(dst_j[i], dst_j[n_ff + i], situ_beta, situ_lb);
                            }
                        }
                    });

                    // Barrier 2: Quantize h_all[j] + compute all nj down GEMVs accumulated directly into hy[row, r0..r1)!
                    // Quantize across threads or fast loop, wait: quantize on main thread takes < 15 us, OR inside pool by j!
                    for j in 0..nj {
                        quant::quantize_for_type(dn_ty, &h_all[j * n_ff..(j + 1) * n_ff], &mut aq_all[j * qrb_dn..(j + 1) * qrb_dn]);
                    }
                    let rb_dn_row = dn_ty.row_bytes(n_ff);
                    pool.run(|tid, nt| {
                        let b4 = n_embd / 4;
                        let r0 = (tid * b4 / nt) * 4;
                        let r1 = if tid + 1 == nt { n_embd } else { ((tid + 1) * b4 / nt) * 4 };
                        if r0 >= r1 {
                            return;
                        }
                        let aqa = unsafe { std::slice::from_raw_parts(aq_all_addr as *const u8, nj * qrb_dn) };
                        let hy_m = unsafe { std::slice::from_raw_parts_mut(hy_addr_mut as *mut f32, nr * n_embd) };
                        let mut local = [0.0f32; 512]; // r1 - r0 <= 2304; chunked or Vec? Use slice on stack up to 2304!
                        let mut dn_buf = vec![0.0f32; r1 - r0];
                        let _ = &mut local;
                        for j in 0..nj {
                            let eid = eids[j] as usize;
                            let wgt = wgts[j];
                            let row = rows_arr[j] as usize;
                            let dn_sl = unsafe { std::slice::from_raw_parts((dn_base as *const u8).add(eid * dn_bytes), dn_bytes) };
                            let aq_sl = &aqa[j * qrb_dn..(j + 1) * qrb_dn];
                            quant::gemv_rows_cpu(dn_ty, n_ff, r1 - r0, &dn_sl[r0 * rb_dn_row..r1 * rb_dn_row], aq_sl, &mut dn_buf);
                            let dst = &mut hy_m[row * n_embd + r0..row * n_embd + r1];
                            for k in 0..(r1 - r0) {
                                dst[k] += wgt * dn_buf[k];
                            }
                        }
                    });

                    std::sync::atomic::fence(AtomicOrd::Release);
                    unsafe { ptr::write_volatile(&mut bell.ack, r) };
                }
            }));

            Ok(Self {
                slot_pools,
                slot_addrs,
                slot_stride,
                max_slots: n_slots,
                assigned_slots: cur_slot,
                resident,
                h_gu_slots,
                h_dn_slots,
                d_gu_slots,
                d_dn_slots,
                d_uses,
                slot_meta,
                bell_pin,
                hx_pin,
                hy_pin,
                d_seq,
                stop_flag,
                bell_handle,
                total_swaps: 0,
            })

Replacement:

code
Rust
download
content_copy
expand_less
let mut resident = vec![vec![-1i32; spec.n_expert]; spec.n_layer];
            let mut h_gu_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut h_dn_slots = vec![vec![0u64; spec.n_expert]; spec.n_layer];
            let mut slot_meta = Vec::with_capacity(n_slots);
            let mut layer_gpu_count = vec![0usize; spec.n_layer];
            let swap_pin = PinnedAlloc::new(cu, slot_stride)?;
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
            cu.sync()?;
            for il in 0..spec.n_layer {
                let gu_b = unsafe { std::slice::from_raw_parts(h_gu_slots[il].as_ptr() as *const u8, spec.n_expert * 8) };
                let dn_b = unsafe { std::slice::from_raw_parts(h_dn_slots[il].as_ptr() as *const u8, spec.n_expert * 8) };
                cu.htod_async(d_gu_slots[il].ptr, gu_b, cu.st_main)?;
                cu.htod_async(d_dn_slots[il].ptr, dn_b, cu.st_main)?;
            }
            cu.sync()?;

            // Start live host Bell thread using AVX2+FMA WorkerPool
            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop_flag);
            let prof_c = Arc::clone(&prof);
            let bell_addr = bell_pin.host as usize;
            let hx_addr = hx_pin.host as usize;
            let hy_addr = hy_pin.host as usize;
            let n_embd = spec.n_embd;
            let n_ff = spec.n_ff;
            let situ_beta = spec.situ_beta;
            let situ_lb = spec.situ_lb;
            let n_threads = opts.threads.max(1);
            let layer_descs: Vec<(usize, usize, GgmlType, usize, GgmlType)> = layers
                .iter()
                .map(|l| (l.gu_host_ptr, l.gu_exp_bytes, l.gu_ty, l.dn_host_ptr, l.dn_ty))
                .collect();
            let dn_sizes: Vec<usize> = layers.iter().map(|l| l.dn_exp_bytes).collect();

            let bell_handle = Some(std::thread::spawn(move || {
                let _ = quant::f16_lut_ptr();
                #[cfg(target_arch = "x86_64")]
                let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2 = false;

                let pool = WorkerPool::new(n_threads);
                let bell = unsafe { &mut *(bell_addr as *mut ExpertBell) };
                let hx = unsafe { std::slice::from_raw_parts(hx_addr as *const f32, 8 * n_embd) };
                let hy = unsafe { std::slice::from_raw_parts_mut(hy_addr as *mut f32, 8 * n_embd) };
                let mut xq_buf = vec![0u8; 8 * GgmlType::Q8_K.row_bytes(n_embd).max(n_embd * 4)];
                let qrb_dn_max = GgmlType::Q8_K.row_bytes(n_ff).max(GgmlType::Q8_0.row_bytes(n_ff)).max(n_ff * 4);
                let mut aq_all = vec![0u8; 64 * qrb_dn_max];
                let mut h_all = vec![0.0f32; 64 * n_ff];
                let mut last = 0u32;
                let mut idle_spins = 0u32;

                while !stop_c.load(AtomicOrd::Acquire) {
                    let r = unsafe { ptr::read_volatile(&bell.ring) };
                    if r == last {
                        idle_spins += 1;
                        if idle_spins < 250_000 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                        continue;
                    }
                    idle_spins = 0;
                    last = r;
                    std::sync::atomic::fence(AtomicOrd::Acquire);

                    let do_p = prof_c.active.load(AtomicOrd::Relaxed);
                    let t_all = if do_p { Some(Instant::now()) } else { None };

                    let il = bell.layer as usize;
                    let nj = (bell.n as usize).min(64);
                    let nr = bell.rows as usize;
                    if il >= layer_descs.len() || nr == 0 || nr > 8 || nj == 0 {
                        std::sync::atomic::fence(AtomicOrd::Release);
                        unsafe { ptr::write_volatile(&mut bell.ack, r) };
                        continue;
                    }
                    let (gu_base, gu_bytes, gu_ty, dn_base, dn_ty) = layer_descs[il];
                    let dn_bytes = dn_sizes[il];
                    let qrb_in = gu_ty.q8_act_type().row_bytes(n_embd);
                    let qrb_dn = dn_ty.q8_act_type().row_bytes(n_ff);
                    let dn_is_q8_0 = dn_ty.q8_act_type() == GgmlType::Q8_0 && (n_ff % 32 == 0);

                    let t_q0 = if do_p { Some(Instant::now()) } else { None };
                    for rr in 0..nr {
                        quant::quantize_for_type(gu_ty, &hx[rr * n_embd..(rr + 1) * n_embd], &mut xq_buf[rr * qrb_in..(rr + 1) * qrb_in]);
                    }
                    hy[..nr * n_embd].fill(0.0);
                    let q_in_us = t_q0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    let eids = &bell.e[..nj];
                    let wgts = &bell.w[..nj];
                    let rows_arr = &bell.row[..nj];

                    // Group duplicate expert picks across rows so each 4-row weight strip streams once from DDR5 into L1D
                    let mut uniq_e = [0usize; 64];
                    let mut grp_len = [0usize; 64];
                    let mut grp_jobs = [[0usize; 8]; 64];
                    let mut n_uniq = 0usize;
                    for j in 0..nj {
                        let eid = eids[j] as usize;
                        let mut found = None;
                        for u in 0..n_uniq {
                            if uniq_e[u] == eid {
                                found = Some(u);
                                break;
                            }
                        }
                        let u = match found {
                            Some(u) => u,
                            None => {
                                let u = n_uniq;
                                uniq_e[u] = eid;
                                n_uniq += 1;
                                u
                            }
                        };
                        let gl = grp_len[u];
                        if gl < 8 {
                            grp_jobs[u][gl] = j;
                            grp_len[u] = gl + 1;
                        }
                    }

                    let h_all_addr = h_all.as_mut_ptr() as usize;
                    let aq_all_addr = aq_all.as_mut_ptr() as usize;
                    let hy_addr_mut = hy.as_mut_ptr() as usize;
                    let xq_ref = &xq_buf[..nr * qrb_in];
                    let rb_gu_row = gu_ty.row_bytes(n_embd);

                    // Barrier 1: Grouped 4-row L1D-strip gate_up + SiTU + in-place parallel Q8_0 quant
                    let t_gu = if do_p { Some(Instant::now()) } else { None };
                    pool.run(|tid, nt| {
                        let b32 = n_ff / 32;
                        let r0 = (tid * b32 / nt) * 32;
                        let r1 = if tid + 1 == nt { n_ff } else { ((tid + 1) * b32 / nt) * 32 };
                        if r0 >= r1 {
                            return;
                        }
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
                    let dn_us = t_dn.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);

                    if let Some(ta) = t_all {
                        prof_c.total_us.fetch_add(ta.elapsed().as_micros() as u64, AtomicOrd::Relaxed);
                        prof_c.gu_us.fetch_add(gu_us, AtomicOrd::Relaxed);
                        prof_c.quant_us.fetch_add(q_in_us + q_dn_us, AtomicOrd::Relaxed);
                        prof_c.dn_us.fetch_add(dn_us, AtomicOrd::Relaxed);
                        prof_c.rings.fetch_add(1, AtomicOrd::Relaxed);
                        prof_c.jobs.fetch_add(nj as u64, AtomicOrd::Relaxed);
                        prof_c.unique_experts.fetch_add(n_uniq as u64, AtomicOrd::Relaxed);
                    }

                    std::sync::atomic::fence(AtomicOrd::Release);
                    unsafe { ptr::write_volatile(&mut bell.ack, r) };
                }
            }));

            Ok(Self {
                slot_pools,
                slot_addrs,
                slot_stride,
                max_slots: n_slots,
                assigned_slots: cur_slot,
                resident,
                h_gu_slots,
                h_dn_slots,
                d_gu_slots,
                d_dn_slots,
                d_uses,
                slot_meta,
                layer_gpu_count,
                swap_pin,
                bell_pin,
                hx_pin,
                hy_pin,
                d_seq,
                prof,
                stop_flag,
                bell_handle,
                total_swaps: 0,
            })
Edit 3 (~3–6 ms/token expected gain): Skip Empty GPU MoE Launches on Outer Layers + Immediate WDDM Doorbell Kick + Coalesced ink_control3_gate + Pinned Batched maybe_swap_hot

Mechanism: Skips launching 144 empty MoE/SiTU kernels on the 12 zero-GPU-slot outer layers, immediately kicks Windows WDDM after every route_rows_ring so the CPU bell starts without batching delay, transposes loop controller gain/forget matrices at load time for 100% coalesced GPU warp reads (32× fewer L1 cache lines), and stages hot expert swaps through pinned memory with a single batched stream sync.

Edit 3A — Allow bell_sum_add_kernel to handle moe_out == nullptr when layer_gpu_count[il] == 0

Anchor:

code
Cuda
download
content_copy
expand_less
const float* xr = moe_out + (size_t)r * n_used * n;
        const float* wr = w + (size_t)r * n_used;
        float t = 0.0f;
        for (int k = 0; k < n_used; ++k) t += wr[k] * xr[(size_t)k * n + i];
        acc[idx] = (s != 0u && hy) ? (t + *(volatile const float*)(hy + idx)) : t;

Replacement:

code
Cuda
download
content_copy
expand_less
float t = 0.0f;
        if (moe_out) {
            const float* xr = moe_out + (size_t)r * n_used * n;
            const float* wr = w + (size_t)r * n_used;
            for (int k = 0; k < n_used; ++k) t += wr[k] * xr[(size_t)k * n + i];
        }
        acc[idx] = (s != 0u && hy) ? (t + *(volatile const float*)(hy + idx)) : t;
Edit 3B — Skip empty GPU MoE launches, WDDM kick(), new 4-row MoE grids, and --profile events b+3, b+4, b+5 in eval_rows

Anchor:

code
Rust
download
content_copy
expand_less
let count_i = (rows * self.spec.n_used) as i32;
                {
                    let (mut t_gu, mut p_gs, mut p_id2, mut p_x2, mut p_gy, mut xe_1, mut cnt_1, mut nin_gu, mut nout_gu, mut nex_i, mut zm_0) =
                        (lw.gu_ty as i32, self.moe.d_gu_slots[il].ptr, self.scratch.d_moe_ids.ptr, self.scratch.d_x_q8[0].ptr, self.scratch.d_moe_gu_y.ptr, self.spec.n_used as i32, count_i, n_embd as i32, (2 * n_ff) as i32, self.spec.n_expert as i32, 0i32);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.moe_ids_mmvq,
                        ((2 * n_ff) as u32, count_i as u32, 1),
                        (256, 1, 1),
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
                        (n_embd as u32, count_i as u32, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut t_dn), cptr(&mut p_ds), cptr(&mut p_id3), cptr(&mut p_sq8_2), cptr(&mut p_dy),
                            cptr(&mut xe_2), cptr(&mut cnt_3), cptr(&mut nin_dn), cptr(&mut nout_dn), cptr(&mut nex_2), cptr(&mut zm_1),
                        ],
                    )?;
                    let (mut p_dy2, mut p_rw2, mut p_acc, mut ne_a, mut nu_a, mut nr_a, mut p_bl2, mut p_sq2, mut p_hy2) =
                        (self.scratch.d_moe_dn_y.ptr, self.scratch.d_moe_w.ptr, self.scratch.d_delta.ptr, n_embd as i32, self.spec.n_used as i32, rows as i32, self.moe.bell_pin.dev, self.moe.d_seq.ptr, self.moe.hy_pin.dev);
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.bell_sum_add,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut p_dy2), cptr(&mut p_rw2), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a),
                            cptr(&mut nr_a), cptr(&mut p_bl2), cptr(&mut p_sq2), cptr(&mut p_hy2),
                        ],
                    )?;
                }

Replacement:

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
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 4];
                        self.cu.record_event(ev)?;
                    }
                    let (mut p_dy2, mut p_rw2, mut p_acc, mut ne_a, mut nu_a, mut nr_a, mut p_bl2, mut p_sq2, mut p_hy2) = (
                        if has_gpu_exps { self.scratch.d_moe_dn_y.ptr } else { 0u64 },
                        self.scratch.d_moe_w.ptr,
                        self.scratch.d_delta.ptr,
                        n_embd as i32,
                        self.spec.n_used as i32,
                        rows as i32,
                        self.moe.bell_pin.dev,
                        self.moe.d_seq.ptr,
                        self.moe.hy_pin.dev,
                    );
                    self.kernels.launch(
                        &self.cu,
                        self.kernels.bell_sum_add,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        self.cu.st_main,
                        &mut [
                            cptr(&mut p_dy2), cptr(&mut p_rw2), cptr(&mut p_acc), cptr(&mut ne_a), cptr(&mut nu_a),
                            cptr(&mut nr_a), cptr(&mut p_bl2), cptr(&mut p_sq2), cptr(&mut p_hy2),
                        ],
                    )?;
                    if do_prof {
                        let ev = self.prof_events.as_ref().unwrap().evs[v_idx * 6 + 5];
                        self.cu.record_event(ev)?;
                    }
                }
Edit 3C — Transpose loop controller gain/forget weights on load for coalesced reads in ink_control3_gate_kernel

Anchor (in CUDA_KERNEL_INKLING -> ink_control3_gate_kernel):

code
Cuda
download
content_copy
expand_less
for (int j = 0; j < c.count; ++j) {
        const float* ch = (const float*)(uintptr_t)c.ch[j] + (size_t)r * c.rank;
        const uint8_t* gw = (const uint8_t*)(uintptr_t)c.w_gain[j] + (size_t)i * c.rank * elem;
        const uint8_t* fw = (const uint8_t*)(uintptr_t)c.w_forget[j] + (size_t)i * c.rank * elem;
        float gsum = 0.0f, fsum = 0.0f;
        for (int k = 0; k < c.rank; ++k) {
            float ck = ch[k];
            gsum += ctrl_wval(gw, k, c.bf16) * ck;
            fsum += ctrl_wval(fw, k, c.bf16) * ck;
        }
        ((float*)(uintptr_t)c.out[j])[row + i] = cv[j] - tanhf(fsum) * cv[j] + tanhf(gsum) * mv[j];
    }

Replacement:

code
Cuda
download
content_copy
expand_less
(void)elem;
    for (int j = 0; j < c.count; ++j) {
        const float* ch = (const float*)(uintptr_t)c.ch[j] + (size_t)r * c.rank;
        const uint8_t* gw = (const uint8_t*)(uintptr_t)c.w_gain[j];
        const uint8_t* fw = (const uint8_t*)(uintptr_t)c.w_forget[j];
        float gsum = 0.0f, fsum = 0.0f;
        for (int k = 0; k < c.rank; ++k) {
            float ck = ch[k];
            size_t idx = (size_t)k * c.n_embd + i;
            gsum += ctrl_wval(gw, idx, c.bf16) * ck;
            fsum += ctrl_wval(fw, idx, c.bf16) * ck;
        }
        ((float*)(uintptr_t)c.out[j])[row + i] = cv[j] - tanhf(fsum) * cv[j] + tanhf(gsum) * mv[j];
    }

Anchor (add DenseMat::load_transposed right after DenseMat::try_load):

code
Rust
download
content_copy
expand_less
pub fn try_load(
            cu: &CuContextState,
            g: &GgufFile,
            name: &str,
            requant_to: Option<GgmlType>,
            to_bf16: bool,
        ) -> Result<Option<Self>, String> {
            if g.by_name.contains_key(name) {
                Ok(Some(Self::load(cu, g, name, requant_to, to_bf16)?))
            } else {
                Ok(None)
            }
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
pub fn try_load(
            cu: &CuContextState,
            g: &GgufFile,
            name: &str,
            requant_to: Option<GgmlType>,
            to_bf16: bool,
        ) -> Result<Option<Self>, String> {
            if g.by_name.contains_key(name) {
                Ok(Some(Self::load(cu, g, name, requant_to, to_bf16)?))
            } else {
                Ok(None)
            }
        }

        pub fn load_transposed(
            cu: &CuContextState,
            g: &GgufFile,
            name: &str,
            to_bf16: bool,
        ) -> Result<Self, String> {
            let (ti, raw) = g.tensor_bytes(name).ok_or_else(|| format!("Missing tensor {}", name))?;
            let n_in = ti.dims[0];
            let nel: usize = ti.dims.iter().product();
            let n_out = nel / n_in;
            let mut src_f32 = vec![0.0f32; nel];
            let rb = ti.ty.row_bytes(n_in);
            for r in 0..n_out {
                quant::dequant_row(ti.ty, &raw[r * rb..(r + 1) * rb], &mut src_f32[r * n_in..(r + 1) * n_in]);
            }
            if to_bf16 {
                let mut bf = vec![0u16; nel];
                for r in 0..n_out {
                    for k in 0..n_in {
                        bf[k * n_out + r] = quant::f32_to_bf16(src_f32[r * n_in + k]);
                    }
                }
                let bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, nel * 2) };
                Ok(Self { gpu: GpuAlloc::from_bytes(cu, bytes)?, ty: GgmlType::BF16, n_in: n_out, n_out: n_in })
            } else {
                let mut t_f32 = vec![0.0f32; nel];
                for r in 0..n_out {
                    for k in 0..n_in {
                        t_f32[k * n_out + r] = src_f32[r * n_in + k];
                    }
                }
                let bytes = unsafe { std::slice::from_raw_parts(t_f32.as_ptr() as *const u8, nel * 4) };
                Ok(Self { gpu: GpuAlloc::from_bytes(cu, bytes)?, ty: GgmlType::F32, n_in: n_out, n_out: n_in })
            }
        }
    }

Anchor (in InklingEngine::new -> load_ctrl):

code
Rust
download
content_copy
expand_less
let load_ctrl = |which: &str| -> Result<Option<LoopCtrlMats>, String> {
                    if il >= spec.loop_start && il < spec.loop_end {
                        Ok(Some(LoopCtrlMats {
                            down: DenseMat::load(&cu, &gguf, &p(&format!("loop_{}_ctrl_down.weight", which)), None, opts.loop_bf16)?,
                            gain: DenseMat::load(&cu, &gguf, &p(&format!("loop_{}_ctrl_gain.weight", which)), None, opts.loop_bf16)?,
                            forget: DenseMat::load(&cu, &gguf, &p(&format!("loop_{}_ctrl_forget.weight", which)), None, opts.loop_bf16)?,
                        }))
                    } else {
                        Ok(None)
                    }
                };

Replacement:

code
Rust
download
content_copy
expand_less
let load_ctrl = |which: &str| -> Result<Option<LoopCtrlMats>, String> {
                    if il >= spec.loop_start && il < spec.loop_end {
                        Ok(Some(LoopCtrlMats {
                            down: DenseMat::load(&cu, &gguf, &p(&format!("loop_{}_ctrl_down.weight", which)), None, opts.loop_bf16)?,
                            gain: DenseMat::load_transposed(&cu, &gguf, &p(&format!("loop_{}_ctrl_gain.weight", which)), opts.loop_bf16)?,
                            forget: DenseMat::load_transposed(&cu, &gguf, &p(&format!("loop_{}_ctrl_forget.weight", which)), opts.loop_bf16)?,
                        }))
                    } else {
                        Ok(None)
                    }
                };
Edit 3D — Pinned staging, layer_gpu_count tracking, and single batched sync in maybe_swap_hot

Anchor:

code
Rust
download
content_copy
expand_less
let mut swaps = 0usize;
            for _ in 0..max_swaps {
                // Find hottest uncached expert weighted by loop multiplicity (3x for core)
                let mut best_u = -1i64;
                let mut best_loc = (0usize, 0usize);
                for il in 0..spec.n_layer {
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
                // Find coldest cached slot weighted similarly (with 2x hysteresis)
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

                let (nil, ne) = best_loc;
                let oil = self.slot_meta[cold_slot].layer as usize;
                let oe = self.slot_meta[cold_slot].expert as usize;

                let p_gu = self.slot_addrs[cold_slot];
                let p_dn = p_gu + layers[nil].gu_exp_bytes as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((layers[nil].gu_host_ptr as *const u8).add(ne * layers[nil].gu_exp_bytes), layers[nil].gu_exp_bytes) };
                let dn_b = unsafe { std::slice::from_raw_parts((layers[nil].dn_host_ptr as *const u8).add(ne * layers[nil].dn_exp_bytes), layers[nil].dn_exp_bytes) };

                cu.htod_async(p_gu, gu_b, cu.st_swap)?;
                cu.htod_async(p_dn, dn_b, cu.st_swap)?;
                cu.sync_swap()?;

                self.resident[oil][oe] = -1;
                self.h_gu_slots[oil][oe] = 0;
                self.h_dn_slots[oil][oe] = 0;
                self.resident[nil][ne] = cold_slot as i32;
                self.h_gu_slots[nil][ne] = p_gu;
                self.h_dn_slots[nil][ne] = p_dn;
                self.slot_meta[cold_slot] = ExpertSlotMeta {
                    layer: nil as i32,
                    expert: ne as i32,
                    gu_off: cold_slot * self.slot_stride,
                    dn_off: cold_slot * self.slot_stride + layers[nil].gu_exp_bytes,
                };

                for dirty_il in [oil, nil] {
                    cu.htod(self.d_gu_slots[dirty_il].ptr, unsafe {
                        std::slice::from_raw_parts(self.h_gu_slots[dirty_il].as_ptr() as *const u8, spec.n_expert * 8)
                    })?;
                    cu.htod(self.d_dn_slots[dirty_il].ptr, unsafe {
                        std::slice::from_raw_parts(self.h_dn_slots[dirty_il].as_ptr() as *const u8, spec.n_expert * 8)
                    })?;
                }
                swaps += 1;
                self.total_swaps += 1;
            }
            Ok(swaps)

Replacement:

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

                let (nil, ne) = best_loc;
                let oil = self.slot_meta[cold_slot].layer as usize;
                let oe = self.slot_meta[cold_slot].expert as usize;

                let p_gu = self.slot_addrs[cold_slot];
                let gu_len = layers[nil].gu_exp_bytes;
                let dn_len = layers[nil].dn_exp_bytes;
                let p_dn = p_gu + gu_len as u64;
                let gu_b = unsafe { std::slice::from_raw_parts((layers[nil].gu_host_ptr as *const u8).add(ne * gu_len), gu_len) };
                let dn_b = unsafe { std::slice::from_raw_parts((layers[nil].dn_host_ptr as *const u8).add(ne * dn_len), dn_len) };
                {
                    let stage = self.swap_pin.as_mut_slice();
                    stage[..gu_len].copy_from_slice(gu_b);
                    stage[gu_len..gu_len + dn_len].copy_from_slice(dn_b);
                }
                let stage_ro = self.swap_pin.as_slice();
                cu.htod_async(p_gu, &stage_ro[..gu_len], cu.st_swap)?;
                cu.htod_async(p_dn, &stage_ro[gu_len..gu_len + dn_len], cu.st_swap)?;
                cu.sync_swap()?;

                self.resident[oil][oe] = -1;
                self.h_gu_slots[oil][oe] = 0;
                self.h_dn_slots[oil][oe] = 0;
                self.layer_gpu_count[oil] = self.layer_gpu_count[oil].saturating_sub(1);
                self.resident[nil][ne] = cold_slot as i32;
                self.h_gu_slots[nil][ne] = p_gu;
                self.h_dn_slots[nil][ne] = p_dn;
                self.layer_gpu_count[nil] += 1;
                self.slot_meta[cold_slot] = ExpertSlotMeta {
                    layer: nil as i32,
                    expert: ne as i32,
                    gu_off: cold_slot * self.slot_stride,
                    dn_off: cold_slot * self.slot_stride + gu_len,
                };
                dirty[oil] = true;
                dirty[nil] = true;
                swaps += 1;
                self.total_swaps += 1;
            }
            if swaps > 0 {
                for il in 0..spec.n_layer {
                    if dirty[il] {
                        cu.htod_async(self.d_gu_slots[il].ptr, unsafe {
                            std::slice::from_raw_parts(self.h_gu_slots[il].as_ptr() as *const u8, spec.n_expert * 8)
                        }, cu.st_main)?;
                        cu.htod_async(self.d_dn_slots[il].ptr, unsafe {
                            std::slice::from_raw_parts(self.h_dn_slots[il].as_ptr() as *const u8, spec.n_expert * 8)
                        }, cu.st_main)?;
                    }
                }
                cu.sync()?;
            }
            Ok(swaps)
Next Step: Build, Verify, and Benchmark

Build and verify both self-tests pass (note the PTX disk cache hashes the CUDA source string, so the modified kernels will automatically recompile once):

strata8gb --self-test-cpu

strata8gb --self-test-cuda

Run your fixed benchmark with --profile (both with and without --use-df2 if you benchmark both) and paste back the --profile output (including the [strata8gb] --profile layers: ... line). That breakdown will tell us immediately whether Batch 2 should target GPU-side MoE expert-grouping, CPU quant/SiTU/missing-AVX2 types, df2_feed/drafter overlap, or ink_mix/attn_proj kernel fusion.