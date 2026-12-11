#!/usr/bin/env python3
"""Apply the mma8 expert-GEMM kernel family to src/qwen4.rs (strata8gb, issue 81).

Every anchor must occur exactly once; the script aborts without writing otherwise.
usage: python3 patch1_mma8.py <path/to/qwen4.rs>
"""
import os, sys, pathlib

src_path = pathlib.Path(sys.argv[1])
here = pathlib.Path(__file__).resolve().parent
s = src_path.read_text()
cu = (here / os.environ.get("MMA8_SRC", "mma8.cu.txt")).read_text()   # MMA8_SRC: another schedule of the same family
assert "//@STAGE" not in cu and '"#' not in cu, "the CUDA text must not end the Rust raw string"


def once(text, anchor):
    n = text.count(anchor)
    assert n == 1, f"anchor found {n} times: {anchor[:90]!r}"
    return text.index(anchor)


def insert_before(text, anchor, addition):
    i = once(text, anchor)
    return text[:i] + addition + text[i:]


def insert_after(text, anchor, addition):
    i = once(text, anchor)
    j = i + len(anchor)
    return text[:j] + addition + text[j:]


# 1. the CUDA kernels, right before the mma3s entry point
s = insert_before(s, 'extern "C" __global__ void __launch_bounds__(256) q4_moe_mma3s(int ty, const uint64_t* __restrict__ slots,',
                  cu.lstrip("\n") + "\n")

# 2. function handles
kernels = ["s23", "s12", "s13", "sd23", "sd12", "sd13", "p23", "p12", "p13"]
fields = "".join(f"moe_mma8{k}: usize, " for k in kernels)
gets = "".join(f'moe_mma8{k}: get("q4_moe_mma8{k}")?, ' for k in kernels)
s = insert_after(s, "struct Fns {\n", "    " + fields + "\n")
s = insert_after(s, '            hc_up_mix2: get("q4_hc_up_mix2")?,', gets)

helper = '''
// v8 expert GEMM (see q4_moe_mma8_body): handles by weight type. 23 = IQ4_XS, 12 = Q4_K, 13 = Q5_K (GGML type numbers).
impl Fns {
    fn mma8_silu(&self, ty: i32, direct: bool) -> Option<usize> {
        match (ty, direct) {
            (23, false) => Some(self.moe_mma8s23), (12, false) => Some(self.moe_mma8s12), (13, false) => Some(self.moe_mma8s13),
            (23, true) => Some(self.moe_mma8sd23), (12, true) => Some(self.moe_mma8sd12), (13, true) => Some(self.moe_mma8sd13),
            _ => None,
        }
    }
    fn mma8_plain(&self, ty: i32) -> Option<usize> {
        match ty { 23 => Some(self.moe_mma8p23), 12 => Some(self.moe_mma8p12), 13 => Some(self.moe_mma8p13), _ => None }
    }
}
'''
s = insert_before(s, "\nimpl GdnConvState {", helper)

# 3. the switch, next to the other prefill switches
s = insert_after(s, '        let fuse_silu = ne % 64 == 0 && ff % 64 == 0 && envv("QWEN4_NO_SILUFUSE").is_none();',
                 '\n        let mma8_on = envv("QWEN4_MMA8").is_some();   // v8 expert GEMM (bit-identical schedule change)')

# 4. fused silu path
route_silu = '''                                if let Some(f8) = r.f.mma8_silu(ty as i32, direct_x).filter(|_| mma8_on) {
                                    let (mut a9, mut a10, mut a0z, mut a6z) = (if direct_x { d_perm } else { 0u64 }, if direct_x { pairs as i32 } else { 0i32 }, 0u64, 0i32);
                                    if direct_x { a4 = mq8_all; }
                                    self.rl(f8, ((ff / 64) as u32, ny as u32, nz as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a0z), cp(&mut a5), cp(&mut a6), cp(&mut a6z), cp(&mut a7), cp(&mut a8), cp(&mut a9), cp(&mut a10)]);
                                } else
'''
tuple_s = "                                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7, mut a8) = (ty as i32, slots, st_, cn, xg_all, aq_all, ff as i32, ne as i32, tl);\n"
i = once(s, tuple_s)
j = i + len(tuple_s)
assert s.startswith("                                if direct_x {", j), "unexpected text after the mma_s tuple"
s = s[:j] + route_silu + s[j:]

# 5. f32 path (down projection and the checks)
route_plain = '''                                if mma8_on { if let Some(f8) = r.f.mma8_plain(ty as i32).filter(|_| kk % 128 == 0) {
                                    let (mut yy, mut ni, mut zq, mut zf, mut z9, mut z10) = (y, nn as i32, 0u64, 0i32, 0u64, 0i32);
                                    self.rl(f8, (((nn + 127) / 128) as u32, ny as u32, nz as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut yy), cp(&mut zq), cp(&mut zf), cp(&mut ni), cp(&mut a7), cp(&mut a8), cp(&mut z9), cp(&mut z10)]);
                                    return;
                                } }
'''
s = insert_before(s, "                                let fk = if kk % 64 == 0 && envv(\"QWEN4_MMA2\").is_none() { r.f.moe_mma3 } else { r.f.moe_mma2 };", route_plain)

# 6. bench: resource report, timing, bit-for-bit comparison with mma3
i = once(s, '("moe_mma5", r.f.moe_mma5)] {')
s = s[:i] + '("moe_mma5", r.f.moe_mma5), ("mma8s23", r.f.moe_mma8s23), ("mma8s12", r.f.moe_mma8s12), ("mma8p23", r.f.moe_mma8p23), ("mma8p12", r.f.moe_mma8p12), ("mma8p13", r.f.moe_mma8p13)] {' + s[i + len('("moe_mma5", r.f.moe_mma5)] {'):]
bench_time = '''            if let Some(f8) = r.f.mma8_plain(ty) {
                let us = time(&|| {
                    let (mut a1, mut a2, mut a3, mut a4, mut a5, mut zq, mut zf, mut a6, mut a7, mut z8, mut z9, mut z10) = (sl, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, 0u64, 0i32, nn as i32, kk as i32, 0u64, 0u64, 0i32);
                    self.rl(f8, (((nn + 127) / 128) as u32, (rows / 64) as u32, ex as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut zq), cp(&mut zf), cp(&mut a6), cp(&mut a7), cp(&mut z8), cp(&mut z9), cp(&mut z10)]);
                });
                eprintln!("[benchgemm] experts {} {}x{} M {} ty {}: {:14} {:8.1} us {:6.1} TOPS", name, nn, kk, m, ty, "mma8", us, 2.0 * (nn * kk * m) as f64 / (us as f64 * 1e6));
            }
'''
s = insert_before(s, "            // mma6 against mma3 on the same inputs (random activations)", bench_time)
bench_cmp = '''                    if let Some(f8) = r.f.mma8_plain(ty) {
                        let (mut a1, mut a2, mut a3, mut a4, mut a5, mut zq, mut zf, mut a6, mut a7, mut z8, mut z9, mut z10) = (sl, dint.ptr, dint.ptr + (ex * 4) as u64, xe.ptr, ye.ptr, 0u64, 0i32, nn as i32, kk as i32, 0u64, 0u64, 0i32);
                        self.rl(f8, (((nn + 127) / 128) as u32, (rows / 64) as u32, ex as u32), 256, &mut [cp(&mut a1), cp(&mut a2), cp(&mut a3), cp(&mut a4), cp(&mut a5), cp(&mut zq), cp(&mut zf), cp(&mut a6), cp(&mut a7), cp(&mut z8), cp(&mut z9), cp(&mut z10)]);
                        g.cu.sync()?;
                        let mut b = vec![0u8; m * nn * 4];
                        g.cu.dtoh(&mut b, ye.ptr)?;
                        let y8: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        let (mut diff, mut maxd) = (0usize, 0f32);
                        for i in 0..y3.len() { if y3[i].to_bits() != y8[i].to_bits() { diff += 1; } maxd = maxd.max((y3[i] - y8[i]).abs()); }
                        eprintln!("[benchgemm] experts {} mma8 vs mma3: {} of {} values differ, max |diff| {:e}", name, diff, y3.len(), maxd);
                    }
'''
s = insert_after(s, '                eprintln!("[benchgemm] experts {} mma6 vs mma3: {} of {} values differ, max |diff| {:e} (max |y| {:e})", name, diff, y3.len(), maxd, maxa);\n', bench_cmp)


# 7. shared-memory carveout: up to 47.6 KB of static shared memory per block (Q5_K) needs the full 100 KB carveout for
#    two 256-thread blocks per SM
carve = """        // v8 expert GEMMs hold up to 47.6 KB of static shared memory per block: ask for the whole shared-memory carveout
        // so two blocks fit on an SM. QWEN4_NO_CARVEOUT leaves the driver default (bench switch).
        {
            let co = |fh: usize| unsafe { (cu.api.cu_func_set_attribute)(fh as crate::cu::CuFunction, 9, 100) };
            for fh in [%s] { if envv("QWEN4_NO_CARVEOUT").is_none() { let _ = co(fh); } }
            if envv("QWEN4_CARVEOUT_OLD").is_some() {
                for fh in [f.moe_mma3, f.moe_mma3_ldm, f.moe_mma3s, f.moe_mma3s_ldm, f.gemm_q8r_i8v2, f.gemm_q8r_i8v2_ldm] { let _ = co(fh); }
            }
        }
"""
i = s.index("        let f = Fns {")
j = s.index("\n        };", i) + len("\n        };")
s = s[:j] + "\n" + (carve % ", ".join("f.moe_mma8" + k for k in kernels)) + s[j:]

src_path.write_text(s)
print("patch1_mma8 applied:", src_path, len(s.splitlines()), "lines")
