more_vert
Part (A) — Complete --kv q4_0 (Ampere sm_86 Vectorized 4-Bit KV Cache)

Mechanism: Adds KvFmt::Q4_0 = 4 storing both K and V as symmetric 4-bit planar blocks (576 B/row vs 1,088 B/row for Q8_0 — halving KV VRAM and doubling effective attention bandwidth), vectorizes 4-bit reads in load_kv_elem to a single aligned 16-bit load per lane (uint16_t), wires --kv q4_0 into CLI/usage, and adds a Q4_0 parity check to --self-test-cuda.

Anchor (in CUDA_KERNEL_INKLING -> store_kv_head):

code
Cuda
download
content_copy
expand_less
} else if (kv_fmt == 3 && is_v) { // K8V4 V-cache: 4-bit codes
        __syncthreads();
        size_t rb = (size_t)n_kv * (dim >> 1) + (size_t)n_kv * (dim >> 5) * 2;
        uint8_t* row = (uint8_t*)cache + (size_t)cell * rb;
        uint8_t* codes = row + (size_t)h * (dim >> 1);
        uint16_t* scales = (uint16_t*)(row + (size_t)n_kv * (dim >> 1));
        int lane = tid & 31;
        for (int i = tid; i < dim; i += (int)blockDim.x) {
            float x = v[i], a = warp_max(fabsf(x));
            float d = a > 0.0f ? a / 7.0f : 1.0f, inv = 1.0f / d;
            int q = min(14, max(0, (int)roundf(x * inv) + 7));
            int qn = __shfl_down_sync(0xffffffffu, q, 1);
            if ((lane & 1) == 0) codes[i >> 1] = (uint8_t)(q | (qn << 4));
            if (lane == 0) scales[((size_t)h * dim + i) >> 5] = f32_to_f16(d);
        }

Replacement:

code
Cuda
download
content_copy
expand_less
} else if (kv_fmt == 4 || (kv_fmt == 3 && is_v)) { // Q4_0 (K&V) or K8V4 V-cache: symmetric 4-bit codes
        __syncthreads();
        size_t rb = (size_t)n_kv * (dim >> 1) + (size_t)n_kv * (dim >> 5) * 2;
        uint8_t* row = (uint8_t*)cache + (size_t)cell * rb;
        uint8_t* codes = row + (size_t)h * (dim >> 1);
        uint16_t* scales = (uint16_t*)(row + (size_t)n_kv * (dim >> 1));
        int lane = tid & 31;
        for (int i = tid; i < dim; i += (int)blockDim.x) {
            float x = v[i], a = warp_max(fabsf(x));
            float d = a > 0.0f ? a / 7.0f : 1.0f, inv = 1.0f / d;
            int q = min(14, max(0, (int)roundf(x * inv) + 7));
            int qn = __shfl_down_sync(0xffffffffu, q, 1);
            if ((lane & 1) == 0) codes[i >> 1] = (uint8_t)(q | (qn << 4));
            if (lane == 0) scales[((size_t)h * dim + i) >> 5] = f32_to_f16(d);
        }

Anchor (in CUDA_KERNEL_INKLING -> load_kv_elem):

code
Cuda
download
content_copy
expand_less
} else if (kv_fmt == 3 && is_v) {
        size_t rb = (size_t)n_kv * (dim >> 1) + (size_t)n_kv * (dim >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        size_t at = (size_t)g * dim + lane * 4;
        float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * (dim >> 1)))[at >> 5]);
        const uint8_t* p = r + (at >> 1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint8_t byte = p[c >> 1];
            int q = (c & 1) ? (byte >> 4) : (byte & 0xF);
            out[c] = (float)(q - 7) * d;
        }

Replacement:

code
Cuda
download
content_copy
expand_less
} else if (kv_fmt == 4 || (kv_fmt == 3 && is_v)) {
        size_t rb = (size_t)n_kv * (dim >> 1) + (size_t)n_kv * (dim >> 5) * 2;
        const uint8_t* r = (const uint8_t*)cache + (size_t)row * rb;
        size_t at = (size_t)g * dim + lane * 4;
        float d = f16_to_f32(((const uint16_t*)(r + (size_t)n_kv * (dim >> 1)))[at >> 5]);
        uint16_t w4 = *(const uint16_t*)(r + (at >> 1));
        out[0] = (float)((int)(w4 & 0xFu) - 7) * d;
        out[1] = (float)((int)((w4 >> 4) & 0xFu) - 7) * d;
        out[2] = (float)((int)((w4 >> 8) & 0xFu) - 7) * d;
        out[3] = (float)((int)((w4 >> 12) & 0xFu) - 7) * d;

Anchor (in mod engine -> KvFmt):

code
Rust
download
content_copy
expand_less
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum KvFmt {
        Fp16 = 0,
        Fp8 = 1,
        Q8_0 = 2,
        K8V4 = 3,
    }

    impl KvFmt {
        pub fn parse(s: &str) -> Result<Self, String> {
            match s.trim().to_ascii_lowercase().as_str() {
                "fp16" | "f16" => Ok(Self::Fp16),
                "fp8" | "f8" | "e4m3" => Ok(Self::Fp8),
                "q8" | "q8_0" => Ok(Self::Q8_0),
                "k8v4" => Ok(Self::K8V4),
                _ => Err(format!("Unknown --kv format '{}' (expected fp16, fp8, q8_0, or k8v4)", s)),
            }
        }
        pub fn name(self) -> &'static str {
            match self {
                Self::Fp16 => "fp16",
                Self::Fp8 => "fp8",
                Self::Q8_0 => "q8_0",
                Self::K8V4 => "k8v4",
            }
        }
        pub fn k_row_bytes(self, n_kv: usize, dim: usize) -> usize {
            match self {
                Self::Fp16 => n_kv * dim * 2,
                Self::Fp8 => n_kv * dim + n_kv * 4,
                Self::Q8_0 | Self::K8V4 => n_kv * dim + n_kv * (dim >> 5) * 2,
            }
        }
        pub fn v_row_bytes(self, n_kv: usize, dim: usize) -> usize {
            match self {
                Self::Fp16 => n_kv * dim * 2,
                Self::Fp8 => n_kv * dim + n_kv * 4,
                Self::Q8_0 => n_kv * dim + n_kv * (dim >> 5) * 2,
                Self::K8V4 => n_kv * (dim >> 1) + n_kv * (dim >> 5) * 2,
            }
        }
    }

Replacement:

code
Rust
download
content_copy
expand_less
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum KvFmt {
        Fp16 = 0,
        Fp8 = 1,
        Q8_0 = 2,
        K8V4 = 3,
        Q4_0 = 4,
    }

    impl KvFmt {
        pub fn parse(s: &str) -> Result<Self, String> {
            match s.trim().to_ascii_lowercase().as_str() {
                "fp16" | "f16" => Ok(Self::Fp16),
                "fp8" | "f8" | "e4m3" => Ok(Self::Fp8),
                "q8" | "q8_0" => Ok(Self::Q8_0),
                "k8v4" => Ok(Self::K8V4),
                "q4" | "q4_0" => Ok(Self::Q4_0),
                _ => Err(format!("Unknown --kv format '{}' (expected fp16, fp8, q8_0, k8v4, or q4_0)", s)),
            }
        }
        pub fn name(self) -> &'static str {
            match self {
                Self::Fp16 => "fp16",
                Self::Fp8 => "fp8",
                Self::Q8_0 => "q8_0",
                Self::K8V4 => "k8v4",
                Self::Q4_0 => "q4_0",
            }
        }
        pub fn k_row_bytes(self, n_kv: usize, dim: usize) -> usize {
            match self {
                Self::Fp16 => n_kv * dim * 2,
                Self::Fp8 => n_kv * dim + n_kv * 4,
                Self::Q8_0 | Self::K8V4 => n_kv * dim + n_kv * (dim >> 5) * 2,
                Self::Q4_0 => n_kv * (dim >> 1) + n_kv * (dim >> 5) * 2,
            }
        }
        pub fn v_row_bytes(self, n_kv: usize, dim: usize) -> usize {
            match self {
                Self::Fp16 => n_kv * dim * 2,
                Self::Fp8 => n_kv * dim + n_kv * 4,
                Self::Q8_0 => n_kv * dim + n_kv * (dim >> 5) * 2,
                Self::K8V4 | Self::Q4_0 => n_kv * (dim >> 1) + n_kv * (dim >> 5) * 2,
            }
        }
    }

Anchor (in self_test_cuda — add Q4_0 verification to ink_qkv_win + ink_flash_exact test loop):

code
Rust
download
content_copy
expand_less
for (kv_fmt, fname, tol) in [(0, "FP16", 2e-3), (1, "FP8", 0.08), (2, "Q8_0", 0.02), (3, "K8V4", 0.10)] {
            let ring = 64usize;
            let k_rb = match kv_fmt {
                0 => n_kv * dim * 2,
                1 => n_kv * dim + n_kv * 4,
                _ => n_kv * dim + n_kv * (dim / 32) * 2,
            };
            let v_rb = match kv_fmt {
                3 => n_kv * (dim / 2) + n_kv * (dim / 32) * 2,
                _ => k_rb,
            };

Replacement:

code
Rust
download
content_copy
expand_less
for (kv_fmt, fname, tol) in [(0, "FP16", 2e-3), (1, "FP8", 0.08), (2, "Q8_0", 0.02), (3, "K8V4", 0.10), (4, "Q4_0", 0.12)] {
            let ring = 64usize;
            let k_rb = match kv_fmt {
                0 => n_kv * dim * 2,
                1 => n_kv * dim + n_kv * 4,
                4 => n_kv * (dim / 2) + n_kv * (dim / 32) * 2,
                _ => n_kv * dim + n_kv * (dim / 32) * 2,
            };
            let v_rb = match kv_fmt {
                3 | 4 => n_kv * (dim / 2) + n_kv * (dim / 32) * 2,
                _ => k_rb,
            };

Anchor (in server::print_usage):

code
Rust
download
content_copy
expand_less
\x20 --kv <fp16|fp8|q8_0|k8v4>   KV cache format (default q8_0)\n\

Replacement:

code
Rust
download
content_copy
expand_less
\x20 --kv <fp16|fp8|q8_0|k8v4|q4_0>  KV cache format (default q8_0)\n\
Part (B1) — BasinKV 1M-Context Host/NVMe Offload: CUDA Megakernels + Win32 NVMe Backing File

Architecture (BasinKV / OasisKV ported natively for 1,048,576 tokens on 8 GB VRAM + 31 GB RAM + optional NVMe):

Host KV compression (WHT-INT4): Randomized orthonormal 128-point in-warp Walsh-Hadamard transform + symmetric 4-bit quant (68 B/vector = 8.50 GiB for 1M tokens across all 8 full-attention visits; optional Win32 NVMe file spills blocks beyond --basin-host-mib)[1][2].

GPU block index (1M addressing = 16,384 blocks of 64 tokens): Selectable --basin-index quest (Shrunk-Box INT8 alpha = 0.25) or --basin-index sphere (72 B/block WHT-INT4 centroid + FP32 scale + 2× FP16 subspace radii r_lo, r_hi = 72 MiB total VRAM at 1M tokens!)[3][4].

Fixed static GPU working-set slab: [n_kv, W_blocks, 64] in Q8_0/Q4_0 (~34 MiB total VRAM for W = 2048 tokens/head across all 8 visits!), populated asynchronously over PCIe UVA on st_swap with 1-hop successor (b + 1) co-fetch and cache stickiness[1][3].

B1-1: Win32 Random-Access NVMe Spill File Helper in mod win

Mechanism: Adds a minimal zero-crate Win32 NvmeStore (using std::fs::OpenOptions + seek/read_exact/write_all on Windows) so BasinKV can spill cold blocks past --basin-host-mib to NVMe without external crates.

Anchor (at end of mod win, right before // SECTION 2):

code
Rust
download
content_copy
expand_less
}
        }
    }
}

// =====================================================================================================================
// SECTION 2: CUDA Driver API + NVRTC + cuBLAS Dynamic Loader + Disk PTX Cache (NO CUDA GRAPHS)

Replacement:

code
Rust
download
content_copy
expand_less
}
        }
    }

    pub struct NvmeStore {
        file: File,
        block_bytes: usize,
    }
    impl NvmeStore {
        pub fn create(path: &Path, block_bytes: usize) -> Result<Self, String> {
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
                .map_err(|e| format!("NVMe store open {}: {}", path.display(), e))?;
            Ok(Self { file, block_bytes })
        }
        pub fn write_block(&mut self, idx: usize, data: &[u8]) -> Result<(), String> {
            use std::io::{Seek, SeekFrom};
            let off = (idx as u64) * (self.block_bytes as u64);
            self.file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            self.file.write_all(data).map_err(|e| e.to_string())
        }
        pub fn read_block(&mut self, idx: usize, dst: &mut [u8]) -> Result<(), String> {
            use std::io::{Seek, SeekFrom};
            let off = (idx as u64) * (self.block_bytes as u64);
            self.file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            self.file.read_exact(dst).map_err(|e| e.to_string())
        }
    }
}

// =====================================================================================================================
// SECTION 2: CUDA Driver API + NVRTC + cuBLAS Dynamic Loader + Disk PTX Cache (NO CUDA GRAPHS)
B1-2: BasinKV CUDA Megakernel Suite (wht128_warp, basin_store_wht4, basin_build_index, basin_score_select, basin_promote_wht4, basin_attend_slab)

Mechanism: Six self-contained sm_86 kernels implementing BasinKV's complete 1M-context pipeline: in-warp randomized 128-pt WHT-INT4 host offload (68 B/vec), dual Quest Shrunk-Box INT8 (alpha=0.25) + 72 B/block SphereIndex builder, parallel GPU block scorer with top-K + b+1 successor co-fetch & stickiness, async PCIe UVA block promoter (dequant + inverse-WHT into static GPU Q8_0/Q4_0 slab on st_swap), and multi-row exact attention over the fixed-shape GPU slab + recent ring.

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
// ---- BasinKV 1M-Context Host/NVMe Offload Megakernels (WHT-INT4 + Quest/Sphere Index + Static GPU Slab) ----

__device__ __forceinline__ void wht_rademacher(float v[4], int lane) {
    uint32_t m = 0x6A09E667u ^ ((uint32_t)lane * 0x9E3779B9u);
    if (m & 1u) v[0] = -v[0];
    if (m & 2u) v[1] = -v[1];
    if (m & 4u) v[2] = -v[2];
    if (m & 8u) v[3] = -v[3];
}

__device__ __forceinline__ void wht128_warp(float v[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        int hi = lane & step;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float o = __shfl_xor_sync(0xffffffffu, v[c], step);
            v[c] = hi ? (o - v[c]) : (v[c] + o);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) v[c] *= 0.0883883476f; // 1 / sqrt(128)
}

// Store K/V rows [pos0..pos0+rows) into pinned host WHT-INT4 (68 B/vec = 64B nibbles + 4B f32 scale)
extern "C" __global__ void __launch_bounds__(128)
basin_store_wht4_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    uint8_t* __restrict__ h_kc, float* __restrict__ h_ks,
    uint8_t* __restrict__ h_vc, float* __restrict__ h_vs,
    int n_kv, long long pos0, int rows, long long host_cap_toks) {
    // 1 warp per (row, kv_head): blockDim.x = 128 (4 warps)
    int w_global = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    int total = rows * n_kv;
    if (w_global >= total) return;
    int r = w_global / n_kv, g = w_global % n_kv, lane = (int)threadIdx.x & 31;
    long long pos = pos0 + r;
    if (pos >= host_cap_toks) return;
    size_t dst_vec = (size_t)pos * n_kv + g;

    const float* kp = k + ((size_t)r * n_kv + g) * 128 + lane * 4;
    float kv[4] = { kp[0], kp[1], kp[2], kp[3] };
    wht_rademacher(kv, lane);
    wht128_warp(kv, lane);
    float ka = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
    ka = warp_max(ka);
    float kd = ka > 0.0f ? (ka / 7.0f) : 0.0f, kinv = kd > 0.0f ? (1.0f / kd) : 0.0f;
    uint16_t kw = (uint16_t)(
        (min(14, max(0, (int)roundf(kv[0] * kinv) + 7)) << 0) |
        (min(14, max(0, (int)roundf(kv[1] * kinv) + 7)) << 4) |
        (min(14, max(0, (int)roundf(kv[2] * kinv) + 7)) << 8) |
        (min(14, max(0, (int)roundf(kv[3] * kinv) + 7)) << 12));
    *(uint16_t*)(h_kc + dst_vec * 64 + lane * 2) = kw;
    if (lane == 0) h_ks[dst_vec] = kd;

    const float* vp = v + ((size_t)r * n_kv + g) * 128 + lane * 4;
    float vv[4] = { vp[0], vp[1], vp[2], vp[3] };
    wht_rademacher(vv, lane);
    wht128_warp(vv, lane);
    float va = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
    va = warp_max(va);
    float vd = va > 0.0f ? (va / 7.0f) : 0.0f, vinv = vd > 0.0f ? (1.0f / vd) : 0.0f;
    uint16_t vw = (uint16_t)(
        (min(14, max(0, (int)roundf(vv[0] * vinv) + 7)) << 0) |
        (min(14, max(0, (int)roundf(vv[1] * vinv) + 7)) << 4) |
        (min(14, max(0, (int)roundf(vv[2] * vinv) + 7)) << 8) |
        (min(14, max(0, (int)roundf(vv[3] * vinv) + 7)) << 12));
    *(uint16_t*)(h_vc + dst_vec * 64 + lane * 2) = vw;
    if (lane == 0) h_vs[dst_vec] = vd;
}

// Build GPU block index for blocks [b0..b0+n_blks) of C=64 tokens:
// index_mode==0: SphereIndex (72 B/blk: 64B WHT-INT4 centroid + f32 scale + 2x fp16 radii r_lo, r_hi)
// index_mode==1: Quest Shrunk-Box INT8 (260 B/blk: 128B qmin + 128B qmax + f32 scale)
extern "C" __global__ void __launch_bounds__(32)
basin_build_index_kernel(
    const uint8_t* __restrict__ h_kc, const float* __restrict__ h_ks,
    uint8_t* __restrict__ d_idx,
    int n_kv, int B, int b0, int n_blks, int max_blks, int index_mode) {
    int blk = b0 + (int)blockIdx.x;
    int g = (int)blockIdx.y;
    if ((int)blockIdx.x >= n_blks || g >= n_kv) return;
    int lane = (int)threadIdx.x & 31;
    long long pos0 = (long long)blk * B;

    if (index_mode == 0) { // SphereIndex (72 B/blk in WHT space — keys ALREADY WHT-rotated in h_kc!)
        float cen[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int t = 0; t < B; ++t) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            float d = h_ks[vid];
            uint16_t w = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            cen[0] += (float)((int)(w & 15u) - 7) * d;
            cen[1] += (float)((int)((w >> 4) & 15u) - 7) * d;
            cen[2] += (float)((int)((w >> 8) & 15u) - 7) * d;
            cen[3] += (float)((int)((w >> 12) & 15u) - 7) * d;
        }
        float inv_b = 1.0f / (float)B;
        cen[0] *= inv_b; cen[1] *= inv_b; cen[2] *= inv_b; cen[3] *= inv_b;
        float r_lo = 0.0f, r_hi = 0.0f;
        for (int t = 0; t < B; ++t) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            float d = h_ks[vid];
            uint16_t w = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            float e0 = (float)((int)(w & 15u) - 7) * d - cen[0];
            float e1 = (float)((int)((w >> 4) & 15u) - 7) * d - cen[1];
            float e2 = (float)((int)((w >> 8) & 15u) - 7) * d - cen[2];
            float e3 = (float)((int)((w >> 12) & 15u) - 7) * d - cen[3];
            float ss = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            float s_lo = warp_sum(lane < 16 ? ss : 0.0f);
            float s_hi = warp_sum(lane >= 16 ? ss : 0.0f);
            r_lo = fmaxf(r_lo, sqrtf(s_lo));
            r_hi = fmaxf(r_hi, sqrtf(s_hi));
        }
        float ca = warp_max(fmaxf(fmaxf(fabsf(cen[0]), fabsf(cen[1])), fmaxf(fabsf(cen[2]), fabsf(cen[3]))));
        float cd = ca > 0.0f ? (ca / 7.0f) : 0.0f, cinv = cd > 0.0f ? (1.0f / cd) : 0.0f;
        uint16_t cw = (uint16_t)(
            (min(14, max(0, (int)roundf(cen[0] * cinv) + 7)) << 0) |
            (min(14, max(0, (int)roundf(cen[1] * cinv) + 7)) << 4) |
            (min(14, max(0, (int)roundf(cen[2] * cinv) + 7)) << 8) |
            (min(14, max(0, (int)roundf(cen[3] * cinv) + 7)) << 12));
        uint8_t* dst = d_idx + ((size_t)g * max_blks + blk) * 72;
        *(uint16_t*)(dst + lane * 2) = cw;
        if (lane == 0) {
            *(float*)(dst + 64) = cd;
            *(uint16_t*)(dst + 68) = f32_to_f16(r_lo);
            *(uint16_t*)(dst + 70) = f32_to_f16(r_hi);
        }
    } else { // Quest Shrunk-Box INT8 (260 B/blk in original key space -> inverse-WHT each token once)
        float mn[4] = { INFINITY, INFINITY, INFINITY, INFINITY };
        float mx[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        for (int t = 0; t < B; ++t) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            float d = h_ks[vid];
            uint16_t w = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            float kv[4] = {
                (float)((int)(w & 15u) - 7) * d, (float)((int)((w >> 4) & 15u) - 7) * d,
                (float)((int)((w >> 8) & 15u) - 7) * d, (float)((int)((w >> 12) & 15u) - 7) * d,
            };
            wht128_warp(kv, lane);
            wht_rademacher(kv, lane);
            for (int c = 0; c < 4; ++c) { mn[c] = fminf(mn[c], kv[c]); mx[c] = fmaxf(mx[c], kv[c]); }
        }
        float am = 0.0f;
        for (int c = 0; c < 4; ++c) am = fmaxf(am, fmaxf(fabsf(mn[c]), fabsf(mx[c])));
        am = warp_max(am);
        float sd = am > 0.0f ? (am / 127.0f) : 0.0f, sinv = sd > 0.0f ? (1.0f / sd) : 0.0f;
        uint8_t* dst = d_idx + ((size_t)g * max_blks + blk) * 260;
        for (int c = 0; c < 4; ++c) {
            ((int8_t*)dst)[lane * 4 + c] = (int8_t)roundf(mn[c] * sinv);
            ((int8_t*)(dst + 128))[lane * 4 + c] = (int8_t)roundf(mx[c] * sinv);
        }
        if (lane == 0) *(float*)(dst + 256) = sd;
    }
}

// Score ALL evicted blocks (up to 16,384 = 1M context!) across rows (1..8) & GQA heads, pick top-K + 1-hop b+1 co-fetch!
extern "C" __global__ void __launch_bounds__(256)
basin_score_blocks_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ d_idx,
    const int32_t* __restrict__ cmap,
    int n_head, int n_kv, int rows, int n_blks, int max_blks,
    int index_mode, float q_scale, float alpha, float stick,
    float* __restrict__ d_scores) {
    // Grid: (ceil(n_blks / 8), n_kv), Block: 256 (8 warps = 8 blocks/CTA)
    int g = (int)blockIdx.y;
    int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    int blk = (int)blockIdx.x * 8 + warp;
    if (g >= n_kv || blk >= n_blks) return;
    int per = n_head / n_kv;

    float best = -INFINITY;
    if (index_mode == 0) { // SphereIndex (72 B/blk)
        const uint8_t* p = d_idx + ((size_t)g * max_blks + blk) * 72;
        uint16_t cw = *(const uint16_t*)(p + lane * 2);
        float cd = *(const float*)(p + 64);
        float r_lo = f16_to_f32(*(const uint16_t*)(p + 68));
        float r_hi = f16_to_f32(*(const uint16_t*)(p + 70));
        float cv[4] = {
            (float)((int)(cw & 15u) - 7) * cd, (float)((int)((cw >> 4) & 15u) - 7) * cd,
            (float)((int)((cw >> 8) & 15u) - 7) * cd, (float)((int)((cw >> 12) & 15u) - 7) * cd,
        };
        for (int t = 0; t < rows; ++t) {
            for (int hp = 0; hp < per; ++hp) {
                const float* qp = q + ((size_t)t * n_head + (size_t)g * per + hp) * 128 + lane * 4;
                float qv[4] = { qp[0] * q_scale, qp[1] * q_scale, qp[2] * q_scale, qp[3] * q_scale };
                wht_rademacher(qv, lane);
                wht128_warp(qv, lane);
                float dot = warp_sum(qv[0] * cv[0] + qv[1] * cv[1] + qv[2] * cv[2] + qv[3] * cv[3]);
                float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
                float n_lo = sqrtf(warp_sum(lane < 16 ? qss : 0.0f));
                float n_hi = sqrtf(warp_sum(lane >= 16 ? qss : 0.0f));
                best = fmaxf(best, dot + 0.15f * (n_lo * r_lo + n_hi * r_hi));
            }
        }
    } else { // Quest Shrunk-Box INT8 (alpha = 0.25)
        const uint8_t* p = d_idx + ((size_t)g * max_blks + blk) * 260;
        float sd = *(const float*)(p + 256);
        uint32_t umin = *(const uint32_t*)(p + lane * 4);
        uint32_t umax = *(const uint32_t*)(p + 128 + lane * 4);
        float cen[4], half[4];
        float shrink = 0.5f * (1.0f - alpha);
        for (int c = 0; c < 4; ++c) {
            float lo = (float)(int8_t)((umin >> (8 * c)) & 0xffu) * sd;
            float hi = (float)(int8_t)((umax >> (8 * c)) & 0xffu) * sd;
            cen[c] = 0.5f * (lo + hi);
            half[c] = (hi - lo) * shrink;
        }
        for (int t = 0; t < rows; ++t) {
            for (int hp = 0; hp < per; ++hp) {
                const float* qp = q + ((size_t)t * n_head + (size_t)g * per + hp) * 128 + lane * 4;
                float s = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    float qv = qp[c] * q_scale;
                    s += qv * cen[c] + fabsf(qv) * half[c];
                }
                best = fmaxf(best, warp_sum(s));
            }
        }
    }
    if (lane == 0) {
        if (cmap[(size_t)g * max_blks + blk] >= 0) best += stick;
        d_scores[(size_t)g * max_blks + blk] = best;
    }
}

// Select top-K blocks per KV head + best-effort 1-hop successor (b+1) co-fetch, guaranteed <= W_blocks!
extern "C" __global__ void __launch_bounds__(256)
basin_select_topk_kernel(
    float* __restrict__ d_scores,
    int n_kv, int n_blks, int max_blks, int top_k, int w_blocks,
    int32_t* __restrict__ sel_ids, int32_t* __restrict__ sel_cnt) {
    int g = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (g >= n_kv) return;
    float* sc = d_scores + (size_t)g * max_blks;
    int32_t* out = sel_ids + (size_t)g * w_blocks;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int cnt;
    if (tid == 0) {
        cnt = 0;
        if (n_blks > 0) { out[cnt++] = 0; sc[0] = -INFINITY; } // always pin sink block 0
    }
    __syncthreads();
    int target_main = min(top_k, min(w_blocks, n_blks));
    while (cnt < target_main) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int b = tid; b < n_blks; b += 256)
            if (sc[b] > bv || (sc[b] == bv && b < bi)) { bv = sc[b]; bi = b; }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = -INFINITY; int fi = -1;
            for (int w = 0; w < 8; ++w)
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv = wv[w]; fi = wi[w]; }
            if (fi < 0 || fv == -INFINITY) { cnt = target_main; }
            else {
                out[cnt++] = fi;
                sc[fi] = -INFINITY;
                // 1-hop successor co-fetch (BasinKV b+1 prefetch when budget allows!)
                if (fi + 1 < n_blks && cnt < target_main && sc[fi + 1] > -INFINITY) {
                    out[cnt++] = fi + 1;
                    sc[fi + 1] = -INFINITY;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) sel_cnt[g] = min(cnt, w_blocks);
}

// Clock-evict cold slab slots & promote missed WHT-INT4 host blocks -> inverse-WHT -> static GPU Q8_0/Q4_0 slab!
extern "C" __global__ void __launch_bounds__(128)
basin_promote_wht4_kernel(
    const uint8_t* __restrict__ h_kc, const float* __restrict__ h_ks,
    const uint8_t* __restrict__ h_vc, const float* __restrict__ h_vs,
    int32_t* __restrict__ cmap, int32_t* __restrict__ owner, int32_t* __restrict__ hand,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    void* __restrict__ slab_k, void* __restrict__ slab_v,
    int n_kv, int B, int w_blocks, int max_blks, int slab_fmt) {
    int g = (int)blockIdx.x;
    if (g >= n_kv) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int cnt = sel_cnt[g];
    __shared__ int miss_b[128], miss_s[128], n_miss;
    if (tid == 0) {
        int nm = 0, hnd = hand[g];
        for (int k = 0; k < cnt && nm < 128; ++k) {
            int b = sel_ids[(size_t)g * w_blocks + k];
            if (cmap[(size_t)g * max_blks + b] < 0) {
                while (owner[(size_t)g * w_blocks + hnd] >= 0) {
                    int old_b = owner[(size_t)g * w_blocks + hnd];
                    int keep = 0;
                    for (int m = 0; m < cnt; ++m) if (sel_ids[(size_t)g * w_blocks + m] == old_b) { keep = 1; break; }
                    if (!keep) {
                        cmap[(size_t)g * max_blks + old_b] = -1;
                        owner[(size_t)g * w_blocks + hnd] = -1;
                        break;
                    }
                    hnd = (hnd + 1) % w_blocks;
                }
                int slot = hnd;
                owner[(size_t)g * w_blocks + slot] = b;
                cmap[(size_t)g * max_blks + b] = slot;
                miss_b[nm] = b; miss_s[nm] = slot; ++nm;
                hnd = (hnd + 1) % w_blocks;
            }
        }
        hand[g] = hnd;
        n_miss = nm;
    }
    __syncthreads();
    int nm = n_miss;
    size_t tok_k_b = (slab_fmt == 4) ? 72 : 136; // 64+8 for Q4_0, 128+8 for Q8_0
    size_t tok_v_b = (slab_fmt == 4 || slab_fmt == 3) ? 72 : 136;
    for (int m = 0; m < nm; ++m) {
        int b = miss_b[m], s = miss_s[m];
        long long pos0 = (long long)b * B;
        for (int t = warp; t < B; t += 4) {
            size_t vid = (size_t)(pos0 + t) * n_kv + g;
            size_t dst_tok = ((size_t)g * w_blocks + s) * B + t;
            // K: load WHT-INT4 over PCIe UVA -> inverse WHT -> quantize into static GPU slab
            float kd = h_ks[vid];
            uint16_t kw = *(const uint16_t*)(h_kc + vid * 64 + lane * 2);
            float kv[4] = {
                (float)((int)(kw & 15u) - 7) * kd, (float)((int)((kw >> 4) & 15u) - 7) * kd,
                (float)((int)((kw >> 8) & 15u) - 7) * kd, (float)((int)((kw >> 12) & 15u) - 7) * kd,
            };
            wht128_warp(kv, lane);
            wht_rademacher(kv, lane);
            uint8_t* dst_k = (uint8_t*)slab_k + dst_tok * tok_k_b;
            // Group of 8 lanes = 32 dims (1 Q8_0 or Q4_0 sub-block!)
            float ka = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 1));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 2));
            ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, 4));
            if (slab_fmt == 4) {
                float d = ka > 0.0f ? (ka / 7.0f) : 1.0f, inv = 1.0f / d;
                uint16_t q4 = (uint16_t)(
                    (min(14, max(0, (int)roundf(kv[0] * inv) + 7)) << 0) |
                    (min(14, max(0, (int)roundf(kv[1] * inv) + 7)) << 4) |
                    (min(14, max(0, (int)roundf(kv[2] * inv) + 7)) << 8) |
                    (min(14, max(0, (int)roundf(kv[3] * inv) + 7)) << 12));
                *(uint16_t*)(dst_k + lane * 2) = q4;
                if ((lane & 7) == 0) ((uint16_t*)(dst_k + 64))[lane >> 3] = f32_to_f16(d);
            } else {
                float d = ka / 127.0f, inv = d != 0.0f ? (1.0f / d) : 0.0f;
                int8_t* pk = (int8_t*)dst_k + lane * 4;
                pk[0] = (int8_t)roundf(kv[0] * inv); pk[1] = (int8_t)roundf(kv[1] * inv);
                pk[2] = (int8_t)roundf(kv[2] * inv); pk[3] = (int8_t)roundf(kv[3] * inv);
                if ((lane & 7) == 0) ((uint16_t*)(dst_k + 128))[lane >> 3] = f32_to_f16(d);
            }
            // V: identical inverse WHT -> static GPU slab
            float vd = h_vs[vid];
            uint16_t vw = *(const uint16_t*)(h_vc + vid * 64 + lane * 2);
            float vv[4] = {
                (float)((int)(vw & 15u) - 7) * vd, (float)((int)((vw >> 4) & 15u) - 7) * vd,
                (float)((int)((vw >> 8) & 15u) - 7) * vd, (float)((int)((vw >> 12) & 15u) - 7) * vd,
            };
            wht128_warp(vv, lane);
            wht_rademacher(vv, lane);
            uint8_t* dst_v = (uint8_t*)slab_v + dst_tok * tok_v_b;
            float va = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 1));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 2));
            va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, 4));
            if (slab_fmt == 4 || slab_fmt == 3) {
                float d = va > 0.0f ? (va / 7.0f) : 1.0f, inv = 1.0f / d;
                uint16_t q4 = (uint16_t)(
                    (min(14, max(0, (int)roundf(vv[0] * inv) + 7)) << 0) |
                    (min(14, max(0, (int)roundf(vv[1] * inv) + 7)) << 4) |
                    (min(14, max(0, (int)roundf(vv[2] * inv) + 7)) << 8) |
                    (min(14, max(0, (int)roundf(vv[3] * inv) + 7)) << 12));
                *(uint16_t*)(dst_v + lane * 2) = q4;
                if ((lane & 7) == 0) ((uint16_t*)(dst_v + 64))[lane >> 3] = f32_to_f16(d);
            } else {
                float d = va / 127.0f, inv = d != 0.0f ? (1.0f / d) : 0.0f;
                int8_t* pv = (int8_t*)dst_v + lane * 4;
                pv[0] = (int8_t)roundf(vv[0] * inv); pv[1] = (int8_t)roundf(vv[1] * inv);
                pv[2] = (int8_t)roundf(vv[2] * inv); pv[3] = (int8_t)roundf(vv[3] * inv);
                if ((lane & 7) == 0) ((uint16_t*)(dst_v + 128))[lane >> 3] = f32_to_f16(d);
            }
        }
    }
}

// Multi-row exact attention over static GPU BasinKV slab + recent ring (flat O(W) cost from 2K to 1M tokens!)
extern "C" __global__ void __launch_bounds__(128)
basin_attend_slab_kernel(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const float* __restrict__ rel_bias,
    const uint8_t* __restrict__ slab_k, const uint8_t* __restrict__ slab_v, int slab_fmt,
    const void* __restrict__ recent_k, const void* __restrict__ recent_v, int ring_slots, int ring_fmt,
    const int32_t* __restrict__ cmap, const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ sel_cnt,
    float* __restrict__ out,
    int n_head, int n_kv, int dim, int n_rel, int extent, int B, int w_blocks, int n_blks, int max_blks,
    float q_scale, long long pos0, int rows) {
    int h = (int)blockIdx.x, t_row = (int)blockIdx.y;
    if (h >= n_head || t_row >= rows) return;
    int g = h / (n_head / n_kv);
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    long long pos = pos0 + t_row;

    float ql[4], rl = 0.0f;
    const float* qp = q + ((size_t)t_row * n_head + h) * dim;
    const float* rp = r + ((size_t)t_row * n_head + h) * n_rel;
    float sk = sink[(size_t)t_row * n_head + h];
    for (int k = 0; k < 4; ++k) ql[k] = qp[lane * 4 + k] * q_scale;
    if (lane < n_rel) rl = rp[lane];

    float m_w = 0.0f, l_w = (warp == 0) ? 1.0f : 0.0f; // Inkling virtual sink 0.0
    float o_w[4] = { 0.f, 0.f, 0.f, 0.f };
    size_t tok_k_b = (slab_fmt == 4) ? 72 : 136;
    size_t tok_v_b = (slab_fmt == 4 || slab_fmt == 3) ? 72 : 136;

    int cnt = sel_cnt[g];
    for (int m = 0; m < cnt; ++m) {
        int bid = sel_ids[(size_t)g * w_blocks + m];
        int slot = cmap[(size_t)g * max_blks + bid];
        if (slot < 0) continue;
        for (int t = warp; t < B; t += 4) {
            long long kp = (long long)bid * B + t;
            if (kp > pos) continue;
            size_t tok_idx = ((size_t)g * w_blocks + slot) * B + t;
            const uint8_t* pk = slab_k + tok_idx * tok_k_b;
            const uint8_t* pv = slab_v + tok_idx * tok_v_b;
            float kv[4], vv[4];
            if (slab_fmt == 4) {
                float dk = f16_to_f32(((const uint16_t*)(pk + 64))[lane >> 3]);
                uint16_t wk = *(const uint16_t*)(pk + lane * 2);
                kv[0] = (float)((int)(wk & 15u) - 7) * dk; kv[1] = (float)((int)((wk >> 4) & 15u) - 7) * dk;
                kv[2] = (float)((int)((wk >> 8) & 15u) - 7) * dk; kv[3] = (float)((int)((wk >> 12) & 15u) - 7) * dk;
            } else {
                float dk = f16_to_f32(((const uint16_t*)(pk + 128))[lane >> 3]);
                uint32_t uk = *(const uint32_t*)(pk + lane * 4);
                kv[0] = (float)(int8_t)(uk & 0xffu) * dk; kv[1] = (float)(int8_t)((uk >> 8) & 0xffu) * dk;
                kv[2] = (float)(int8_t)((uk >> 16) & 0xffu) * dk; kv[3] = (float)(int8_t)(uk >> 24) * dk;
            }
            if (slab_fmt == 4 || slab_fmt == 3) {
                float dv = f16_to_f32(((const uint16_t*)(pv + 64))[lane >> 3]);
                uint16_t wv = *(const uint16_t*)(pv + lane * 2);
                vv[0] = (float)((int)(wv & 15u) - 7) * dv; vv[1] = (float)((int)((wv >> 4) & 15u) - 7) * dv;
                vv[2] = (float)((int)((wv >> 8) & 15u) - 7) * dv; vv[3] = (float)((int)((wv >> 12) & 15u) - 7) * dv;
            } else {
                float dv = f16_to_f32(((const uint16_t*)(pv + 128))[lane >> 3]);
                uint32_t uv = *(const uint32_t*)(pv + lane * 4);
                vv[0] = (float)(int8_t)(uv & 0xffu) * dv; vv[1] = (float)(int8_t)((uv >> 8) & 0xffu) * dv;
                vv[2] = (float)(int8_t)((uv >> 16) & 0xffu) * dv; vv[3] = (float)(int8_t)(uv >> 24) * dv;
            }
            long long dist = pos - kp;
            float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
            float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
            float mn = fmaxf(m_w, sc), corr = expf(m_w - mn), pw = expf(sc - mn);
            l_w = l_w * corr + pw;
            for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + pw * vv[k];
            m_w = mn;
        }
    }

    long long tail_lo = (long long)n_blks * B;
    int n_tail = (pos >= tail_lo) ? (int)(pos - tail_lo + 1) : 0;
    for (int t = warp; t < n_tail; t += 4) {
        long long kp = tail_lo + t;
        long long rcell = kp % ring_slots;
        float kv[4], vv[4];
        load_kv_elem(recent_k, ring_fmt, rcell, n_kv, dim, g, lane, 0, kv);
        load_kv_elem(recent_v, ring_fmt, rcell, n_kv, dim, g, lane, 1, vv);
        long long dist = pos - kp;
        float rb = (lane < n_rel && dist < extent) ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;
        float sc = warp_sum(ql[0] * kv[0] + ql[1] * kv[1] + ql[2] * kv[2] + ql[3] * kv[3] + rb * rl) - sk;
        float mn = fmaxf(m_w, sc), corr = expf(m_w - mn), pw = expf(sc - mn);
        l_w = l_w * corr + pw;
        for (int k = 0; k < 4; ++k) o_w[k] = o_w[k] * corr + pw * vv[k];
        m_w = mn;
    }

    __shared__ float wm[4], wl[4], wo[4][128];
    if (lane == 0) { wm[warp] = m_w; wl[warp] = l_w; }
    for (int k = 0; k < 4; ++k) wo[warp][lane * 4 + k] = o_w[k];
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float c0 = expf(wm[0] - m_all), c1 = expf(wm[1] - m_all), c2 = expf(wm[2] - m_all), c3 = expf(wm[3] - m_all);
        float inv_l = 1.0f / (wl[0] * c0 + wl[1] * c1 + wl[2] * c2 + wl[3] * c3);
        float* op = out + ((size_t)t_row * n_head + h) * dim;
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            op[d] = (wo[0][d] * c0 + wo[1][d] * c1 + wo[2][d] * c2 + wo[3][d] * c3) * inv_l;
        }
    }
}

// ---- DFlash2 Drafter Kernels (SM80+ INT8 MMA Tensor Core + BF16 KV Ring + Top-K Selection) ----

Anchor (in CudaKernels struct & compile — register the 5 BasinKV kernels; zha_cache_evict_from is reused directly for BasinKV rollback eviction!):

code
Rust
download
content_copy
expand_less
pub zha_tail_dec_multi: CuFunction,
        pub zha_exact_dec_multi: CuFunction,

Replacement:

code
Rust
download
content_copy
expand_less
pub zha_tail_dec_multi: CuFunction,
        pub zha_exact_dec_multi: CuFunction,
        pub basin_store_wht4: CuFunction,
        pub basin_build_index: CuFunction,
        pub basin_score_blocks: CuFunction,
        pub basin_select_topk: CuFunction,
        pub basin_promote_wht4: CuFunction,
        pub basin_attend_slab: CuFunction,

Anchor (in CudaKernels::compile):

code
Rust
download
content_copy
expand_less
zha_tail_dec_multi: get_fn("zha_tail_dec_multi_kernel")?,
                zha_exact_dec_multi: get_fn("zha_exact_dec_multi_kernel")?,

Replacement:

code
Rust
download
content_copy
expand_less
zha_tail_dec_multi: get_fn("zha_tail_dec_multi_kernel")?,
                zha_exact_dec_multi: get_fn("zha_exact_dec_multi_kernel")?,
                basin_store_wht4: get_fn("basin_store_wht4_kernel")?,
                basin_build_index: get_fn("basin_build_index_kernel")?,
                basin_score_blocks: get_fn("basin_score_blocks_kernel")?,
                basin_select_topk: get_fn("basin_select_topk_kernel")?,
                basin_promote_wht4: get_fn("basin_promote_wht4_kernel")?,
                basin_attend_slab: get_fn("basin_attend_slab_kernel")?,

CONTINUE (Next message: Part (B2) — BasinLayerCache + VisitKv::Basin + NVMe spill/reload + eval_rows / checkpoint / CLI --basinkv wiring + BasinKV self_test_cuda + 32K / 128K / 250K / 500K / 1M CLI benchmark ladder commands.)

Sources
help

github.com
github.com
zellige.ai
zellige.ai
Google Search Suggestions
Display of Search Suggestions is required when using Grounding with Google Search. Learn more
"zellige-ai/basinkv" OR "BasinKV" quest sphere WHT-INT4
thumb_up
thumb_down