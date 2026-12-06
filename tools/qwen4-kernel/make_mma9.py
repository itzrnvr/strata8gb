#!/usr/bin/env python3
"""Write mma9.cu.txt from mma8.cu.txt: the same arithmetic, a new schedule. Weights by ordinary loads into registers
(two stages of lead), unpacked from registers into a double-buffered int8 tile; one barrier per stage; the raw-weight
ring in shared memory is gone. Everything that does not change is taken verbatim from the old file."""
import pathlib
here = pathlib.Path(__file__).resolve().parent
old = (here / "mma8.cu.txt").read_text()

def seg(a, b):
    i = old.index(a)
    j = old.index(b, i)
    return old[i:j]

helpers = seg("#ifdef Q4_KBENCH_TIMING\n__device__ unsigned long long q4_tprof", "// Shared memory of one block.")
# the bench-only L1-cached 16-byte copy of the old schedule (measured slower than the engine's q4_cpa16) is not used here
i = helpers.index("// a 16-byte copy through L1 (cp.async.ca)")
j = helpers.index("// both halves of a packed pair of f16 to f32")
helpers = helpers[:i] + helpers[j:]
a = "// Raw layouts in the shared rings, per weight row:"
assert helpers.count(a) == 1
helpers = helpers.replace(a, "// Raw layouts, per weight row (the header in its shared ring, the packed bytes in registers):")
head = seg("    int e, t0;\n", "    // A CTA reuses this tile's token IDs")
xcopy = seg("    // A CTA reuses this tile's token IDs", "    // The packed bytes of stage st go to ring slot st % 3.")
addr = seg("    // Shared addresses of this lane, hoisted.", "    // Prologue, three commit groups")
a = "&dps[MIN ? (wn * 32 + tig * 2) : ((wn * 32 >> 1) + tig)][0]"
assert addr.count(a) == 1
addr = addr.replace(a, "&dps[0][MIN ? (wn * 32 + tig * 2) : ((wn * 32 >> 1) + tig)][0]")   # [buffer][row]
compute = seg("        const unsigned xb = xbase + bi * (XBUF * 4) + xrow;", "#ifdef Q4_KBENCH_TIMING\n        unsigned long long tc = clock64(), t4c = tp4;")
issue_line = "                if (II && seg == 2 * np + nt2) issue();\n"
assert compute.count(issue_line) == 1
compute = compute.replace(issue_line, "")
# the int8 tile and its scales are double-buffered now: the compute reads the buffer of the current stage
assert compute.count("wbase +") == 1 and compute.count("dbase +") == 3, (compute.count("wbase +"), compute.count("dbase +"))
compute = compute.replace("wbase +", "wb +").replace("dbase +", "db +")
epilogue = seg("    // nothing reads the rings any more", "#define Q4_MMA8_ENTRY7")
a = "    // nothing reads the rings any more, but the copies of the last stages may still be in flight:"
assert epilogue.count(a) == 1
epilogue = epilogue.replace(a, "    // nothing reads the X slots and the header ring any more, but their copies may still be in flight:")

new = r'''// ---- expert GEMM v8, schedule of 6 Dec. The per-output arithmetic and its operation order are those of mma3 / mma3s,
// so the results are bit-identical; only the schedule differs.
//
// Why (kbench: per-warp clocks and Nsight Compute counters on this card): a global read needs about 2500 cycles to land
// when every SM is busy, and one k stage (two 32-weight blocks) takes about 1500 cycles to compute. mma3 asks for the
// next stage's data one stage ahead, so every stage waits. Here
//   X tile        a three-slot ring filled by cp.async; the copy for stage st + 2 is issued in stage st
//   weights       16 bytes per thread and stage, read by an ordinary load two stages ahead and unpacked from registers
//                 into the int8 tile one stage ahead (two buffers of 4 registers: one stage of lead is not enough for a
//                 2500-cycle read); the int8 tile and its scales are double-buffered
//   block header  one header serves four stages: a two-slot ring filled by cp.async, issued at least two stages before use
// One barrier per stage, and one cp.async commit group per stage (the X tile, and a header every fourth stage);
// `wait_group 1` leaves only the newest group in flight.
// cp.async is not used for the weights: the profiler counts a cp.async whose lanes copy different rows as 8 to 11 L1
// sector events per lane whatever its size (4,089 per block and stage for 4 KB), which saturated the L1 and made every
// later shared access of the stage stall; an ordinary load of the same bytes costs 1 to 2.
//
// Tile: 64 token rows x 128 output columns, 8 warps (2 x 4), each warp 32 rows x 32 columns = 2 x 4 m16n8 tiles.
// Shared rows are 64 bytes; the 16-byte chunk c of row r is stored at chunk index c ^ ((r >> 1) & 3), which keeps the
// ldmatrix reads conflict-free.
// Needs an even number of 32-weight blocks per row, whole block groups (a multiple of 8), and at least 3 stages.
''' + helpers + r'''// Shared memory of one block. After the main loop every member is dead and the fused-silu epilogue uses the whole
// array as its 64 x 64 float scratch.
//   Xs   [3 slots][72 rows][16 int]: rows 0..63 hold one stage's 64 int8 of a token row; rows 64..71 the stage's
//        (d, s) headers, word (r, j) at 1024 + 32 * (r >> 4) + 4 * (r & 7) + 2 * ((r >> 3) & 1) + j, so the four
//        words a lane needs (token rows grp and grp + 8, k blocks 0 and 1) are one 16-byte load
//   Ws   [2 buffers][128 rows][16 int]: the int8 of one stage (two 32-weight blocks), double-buffered
//   dps  the scales of the same stage, double-buffered: with a min term (Q4_K, Q5_K) [d(j0) d(j1) m(j0) m(j1)] per
//        row, else (IQ4_XS) [d(j0,r0) d(j1,r0) d(j0,r1) d(j1,r1)] per row pair
//   rh   [2 slots] the block-group header, 8 / 16 / 48 bytes per row (IQ4_XS / Q4_K / Q5_K)
template <int DPS, int HB> struct Q4M8Live {
    __align__(16) int Xs[3][72][16];
    __align__(16) int Ws[2][128][16];
    __align__(16) float dps[2][DPS][4];
    __align__(16) uint8_t rh[2][128][HB];
};
template <int DPS, int HB> union Q4M8Sh { Q4M8Live<DPS, HB> s; __align__(16) float ub[64 * 64]; };
template <int TY, bool SILU, bool DIRECT, bool PX = false, bool PW = false, bool NS = false>
__device__ __forceinline__ void q4_moe_mma8_body(const uint64_t* __restrict__ slots, const int* __restrict__ seg_start,
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, Q81Block* __restrict__ AQ,
        int ff, int N, int K, const int* __restrict__ tiles, const int* __restrict__ perm, int pairs) {
    enum { MIN = TY != 23, G = TY == 23 ? 136 : (TY == 12 ? 144 : 176),
           HB = TY == 23 ? 8 : (TY == 12 ? 16 : 48),
           DPS = MIN ? 128 : 64, XBUF = 72 * 16 };   // the min term applies to Q4_K and Q5_K, as in mma3
    __shared__ __align__(16) Q4M8Sh<DPS, HB> sh;
    auto& Xs = sh.s.Xs; auto& Ws = sh.s.Ws; auto& dps = sh.s.dps; auto& rh = sh.s.rh;
''' + head + xcopy + r'''    // The 16 bytes this thread unpacks one stage later: block (2 * st + wj) of row wr. IQ4_XS: the block's own 16
    // bytes (8-byte aligned only, so two 8-byte loads); Q4_K / Q5_K: this thread's half of the block pair's 32 bytes.
    // Two registers: `near` holds the bytes of stage st + 1 when stage st starts, `far` those of stage st + 2 (a read
    // is always two stages ahead of its unpack: one stage is not enough for a read that needs about 2500 cycles).
    int4 rn, rf;
    auto wq_load = [&](int st, int4& out) {
        if (wv) {
            const uint8_t* q = wrow + (size_t)(st >> 2) * G;
            if (TY == 23) {
                q += 8 + ((st * 2 + wj) & 7) * 16;
                int2 a = *(const int2*)q, c = *(const int2*)(q + 8);
                out = make_int4(a.x, a.y, c.x, c.y);
            } else {
                out = *(const int4*)(q + (TY == 12 ? 16 : 48) + 32 * (st & 3) + 16 * wj);
            }
        } else {
            out = make_int4(0, 0, 0, 0);
        }
    };
    // The header of block group g (its four stages are 4g .. 4g + 3), read by the unpack of those stages: cp.async
    // into ring slot g & 1, one 8- or 16-byte copy per row by the first thread of the row (Q5_K: three).
    auto wh_fetch = [&](int g) {
        if (wv && wj == 0) {
            const uint8_t* b = wrow + (size_t)g * G;
            uint8_t* h = &rh[g & 1][wr][0];
            if (TY == 23) q4_cpa8(h, b, true); else q4_cpa16(h, b, true);
            if (TY == 13) { q4_cpa16(h + 16, b + 16, true); q4_cpa16(h + 32, b + 32, true); }
        }
    };
    // Unpack the stage whose bytes are in `in` into buffer ss & 1 of the int8 tile and the scale slots.
    auto wstore = [&](int ss, const int4& in) {
        int w8[8], r[16], h[4]; float pdw = 0.f, pmw = 0.f;
        // the other k block of a Q4_K / Q5_K row is in the partner lane's bytes: the even block is the low nibbles of
        // both halves of the pair, the odd block the high nibbles, so both threads need both halves
        int4 oth;
        oth.x = __shfl_xor_sync(0xffffffffu, in.x, 1); oth.y = __shfl_xor_sync(0xffffffffu, in.y, 1);
        oth.z = __shfl_xor_sync(0xffffffffu, in.z, 1); oth.w = __shfl_xor_sync(0xffffffffu, in.w, 1);
        if (wv) {
            const uint8_t* hb = &rh[(ss >> 2) & 1][wr][0];
            if (TY == 23) {
                r[0] = in.x; r[1] = in.y; r[2] = in.z; r[3] = in.w;
                int2 y = *(const int2*)hb; h[0] = y.x; h[1] = y.y;
            } else {
                int4 lo = wj ? oth : in, hi = wj ? in : oth;
                r[0] = lo.x; r[1] = lo.y; r[2] = lo.z; r[3] = lo.w; r[4] = hi.x; r[5] = hi.y; r[6] = hi.z; r[7] = hi.w;
                int4 y = *(const int4*)hb; h[0] = y.x; h[1] = y.y; h[2] = y.z; h[3] = y.w;
                if (TY == 13) {
                    int4 a = *(const int4*)(hb + 16), c = *(const int4*)(hb + 32);
                    r[8] = a.x; r[9] = a.y; r[10] = a.z; r[11] = a.w; r[12] = c.x; r[13] = c.y; r[14] = c.z; r[15] = c.w;
                }
            }
            kq_unpack8_r<TY>(r, ss * 2 + wj, w8); kq_dm_r<TY>(h, ss * 2 + wj, pdw, pmw);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) w8[q] = 0;
        }
        const int swz = (wr >> 1) & 3;           // the row's chunk swizzle
        int* wsr = Ws[ss & 1][wr];
        *(int4*)&wsr[4 * ((2 * wj) ^ swz)] = make_int4(w8[0], w8[1], w8[2], w8[3]);
        *(int4*)&wsr[4 * ((2 * wj + 1) ^ swz)] = make_int4(w8[4], w8[5], w8[6], w8[7]);
        if (MIN) { dps[ss & 1][wr][wj] = pdw; dps[ss & 1][wr][2 + wj] = pmw; }
        else dps[ss & 1][wr >> 1][2 * (wr & 1) + wj] = pdw;
#ifdef Q4_KBENCH_DEBUG
        if (tid < 2 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && ss == 0)
            printf("wstore ss %d kb %d tid %d: r %08x %08x %08x %08x h %08x %08x | w8 %08x %08x %08x %08x %08x %08x %08x %08x d %.6g m %.6g\n",
                   ss, ss * 2 + wj, tid, r[0], r[1], r[2], r[3], h[0], h[1], w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], w8[6], w8[7], pdw, pmw);
#endif
    };
''' + addr + r'''    // Prologue, three commit groups (the first block group's header; X(0); X(1)), and the packed bytes of stages 0, 1
    // and 2 read into registers (a read's latency is met here once per block). After the first wait everything stage 0
    // computes with has landed.
    if (!PW) wh_fetch(0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (!PX) xload(&Xs[0][0][0]);
    asm volatile("cp.async.commit_group;\n" ::);
    if (!PX) xload(&Xs[1][0][0]);
    asm volatile("cp.async.commit_group;\n" ::);
    int4 rfirst;
    if (!PW) wq_load(0, rfirst);
    if (!PX || !PW) asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();
    if (!PW) { wstore(0, rfirst); if (nst > 1) wq_load(1, rn); if (nst > 2) wq_load(2, rf); }
    int bi = 0;                                  // X slot of the current stage
    for (int st = 0; st < nst; ++st) {
#ifdef Q4_KBENCH_TIMING
        unsigned long long ta = clock64();
#endif
        // X(st) was copied two stages ago and the block header that the unpack below reads was issued at least two
        // stages ago; the group committed last stage may still be in flight. The barrier releases the X slot that
        // stage st - 1 has finished reading, and publishes the int8 tile of stage st, written before the previous
        // barrier.
        if (!PX || !PW) asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
#ifdef Q4_KBENCH_TIMING
        unsigned long long tb = clock64();
#endif
        // The bytes of stage st + 1 (read two stages ago) go to the tile buffer that stage st - 1 has finished
        // reading. Then the two registers shift: `near` takes the bytes of stage st + 2 it had as `far`, and `far`
        // reads the bytes of stage st + 3 (two stages ahead of their own unpack, with the compute below in between).
        if (!PW && st + 1 < nst) wstore(st + 1, rn);
#ifdef Q4_KBENCH_TIMING
        unsigned long long tu = clock64();
#endif
        if (!PW && st + 2 < nst) rn = rf;
        if (!PW && st + 3 < nst) wq_load(st + 3, rf);
        // the int8 tile and its scales of the current stage's buffer
        const unsigned wb = wbase + (unsigned)(st & 1) * (128 * 16 * 4), db = dbase + (unsigned)(st & 1) * (DPS * 16);
''' + compute + r'''#ifdef Q4_KBENCH_TIMING
        unsigned long long tc = clock64();
#endif
        // One commit group with the X tile of stage st + 2 (the slot that stage st - 1 has just finished reading)
        // and the block header of the group that starts at stage st + 4 (its slot held the header of the group before
        // the previous one, last read by the unpack of stage st - 1).
        if (!PX && st + 2 < nst) { xdst = &Xs[bi == 0 ? 2 : bi - 1][0][0]; xword(0); xword(1); xword(2); xword(3); xhead(); }
        if (!PW && st + 4 < nst && (st & 3) == 0) wh_fetch((st + 4) >> 2);
        asm volatile("cp.async.commit_group;\n" ::);
        bi = bi == 2 ? 0 : bi + 1;
#ifdef Q4_KBENCH_TIMING
        // wait | unpack | compute | issue (the copies of this stage), all per stage; tp5 is the unpack again
        { unsigned long long td = clock64(); tp0 += tb - ta; tp2 += tu - tb; tp1 += tc - tu; tp4 += td - tc; tp3 += td - ta; tp5 += tu - tb; tn++; }
#endif
    }
''' + epilogue + r'''#define Q4_MMA8_ENTRY6(NAME, TY, SILU, DIRECT, PX, PW, NS) \
extern "C" __global__ void __launch_bounds__(256, 2) NAME(const uint64_t* __restrict__ slots, const int* __restrict__ seg_start, \
        const int* __restrict__ seg_cnt, const Q81Block* __restrict__ X, float* __restrict__ Y, Q81Block* __restrict__ AQ, \
        int ff, int nn, int K, const int* __restrict__ tiles, const int* __restrict__ perm, int pairs) { \
    q4_moe_mma8_body<TY, SILU, DIRECT, PX, PW, NS>(slots, seg_start, seg_cnt, X, Y, AQ, ff, nn, K, tiles, perm, pairs); }
#define Q4_MMA8_ENTRY(NAME, TY, SILU, DIRECT) Q4_MMA8_ENTRY6(NAME, TY, SILU, DIRECT, false, false, false)
Q4_MMA8_ENTRY(q4_moe_mma8s23, 23, true, false)
Q4_MMA8_ENTRY(q4_moe_mma8s12, 12, true, false)
Q4_MMA8_ENTRY(q4_moe_mma8s13, 13, true, false)
Q4_MMA8_ENTRY(q4_moe_mma8sd23, 23, true, true)
Q4_MMA8_ENTRY(q4_moe_mma8sd12, 12, true, true)
Q4_MMA8_ENTRY(q4_moe_mma8sd13, 13, true, true)
Q4_MMA8_ENTRY(q4_moe_mma8p23, 23, false, false)
Q4_MMA8_ENTRY(q4_moe_mma8p12, 12, false, false)
Q4_MMA8_ENTRY(q4_moe_mma8p13, 13, false, false)
#ifdef Q4_KBENCH
// ablation entries, standalone kernel bench only: PX = X tile preloaded once, PW = weights preloaded once, NS = no scaling
Q4_MMA8_ENTRY6(q4_moe_mma8x23, 23, false, false, true, false, false)
Q4_MMA8_ENTRY6(q4_moe_mma8y23, 23, false, false, false, true, false)
Q4_MMA8_ENTRY6(q4_moe_mma8z23, 23, false, false, true, true, false)
Q4_MMA8_ENTRY6(q4_moe_mma8n23, 23, false, false, false, false, true)
Q4_MMA8_ENTRY6(q4_moe_mma8w23, 23, false, false, true, true, true)
Q4_MMA8_ENTRY6(q4_moe_mma8t23, 23, false, false, false, false, false)
Q4_MMA8_ENTRY6(q4_moe_mma8x12, 12, false, false, true, false, false)
Q4_MMA8_ENTRY6(q4_moe_mma8y12, 12, false, false, false, true, false)
Q4_MMA8_ENTRY6(q4_moe_mma8z12, 12, false, false, true, true, false)
Q4_MMA8_ENTRY6(q4_moe_mma8n12, 12, false, false, false, false, true)
Q4_MMA8_ENTRY6(q4_moe_mma8w12, 12, false, false, true, true, true)
Q4_MMA8_ENTRY6(q4_moe_mma8t12, 12, false, false, false, false, false)
Q4_MMA8_ENTRY6(q4_moe_mma8x13, 13, false, false, true, false, false)
Q4_MMA8_ENTRY6(q4_moe_mma8y13, 13, false, false, false, true, false)
Q4_MMA8_ENTRY6(q4_moe_mma8z13, 13, false, false, true, true, false)
Q4_MMA8_ENTRY6(q4_moe_mma8n13, 13, false, false, false, false, true)
Q4_MMA8_ENTRY6(q4_moe_mma8w13, 13, false, false, true, true, true)
Q4_MMA8_ENTRY6(q4_moe_mma8t13, 13, false, false, false, false, false)
Q4_MMA8_ENTRY6(q4_moe_mma8b23, 23, false, false, true, true, false)
#endif
'''
assert '"#' not in new and "//@STAGE" not in new
tail = new.split("* (DPS * 16);\n")[1]
for bad in ("raw[", "rq[", "&rq", "qs1", "II ", "WC_"):
    assert bad not in new, bad
assert "dbase +" not in tail and "wbase +" not in tail
(here / "mma9.cu.txt").write_text(new)
print("mma9.cu.txt:", len(new.splitlines()), "lines; braces", new.count("{") - new.count("}"), "; leftovers:", [k for k in ("rq[", "WC_", "II ", "qs1", "KB)", "q4_cpa16ca", "seg ==") if k in new])
