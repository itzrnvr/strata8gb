// Host run of the engine's recurrent kernels, for the commit of a verify window (QWEN4_COMMIT): the README of this
// folder says how it is built and run. No GPU here, so a CUDA block is emulated with one OS thread a CUDA thread:
// __syncthreads() is a barrier over the block, a warp shuffle an exchange over the warp's 32 lanes, and the blocks of a
// grid run one at a time (a __shared__ array is one block's). The kernel text is the engine's own, cut out verbatim by
// extract.py: the worktree's (kernels_new.inc) and the base branch's (kernels_old.inc).
// The float functions are the host's, so nothing here says what the card computes bit for bit. It says whether the
// kernels' logic does what the commit needs, and whether nsnap >= 0 runs as the base's text did.
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define __launch_bounds__(...)
struct Dim3 { int x, y, z; };
static thread_local Dim3 t_threadIdx{0, 0, 0}, t_blockIdx{0, 0, 0}, t_blockDim{0, 0, 0};
#define threadIdx t_threadIdx
#define blockIdx t_blockIdx
#define blockDim t_blockDim
static thread_local std::barrier<>* t_bar = nullptr;
struct Warp { std::barrier<> bar{32}; uint64_t x[32]; };
static thread_local Warp* t_warp = nullptr;
static inline void __syncthreads() { t_bar->arrive_and_wait(); }
template <class T> static inline T __shfl_xor_sync(unsigned mask, T v, int lane) {
    (void)mask;
    Warp& w = *t_warp;
    const int l = t_threadIdx.x & 31;
    std::memcpy(&w.x[l], &v, sizeof(v) <= 4 ? 4 : 8);
    w.bar.arrive_and_wait();
    T r;
    std::memcpy(&r, &w.x[l ^ (lane & 31)], sizeof(v) <= 4 ? 4 : 8);
    w.bar.arrive_and_wait();
    return r;
}
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float __fmul_rn(float a, float b) { return a * b; }           // the fused one-row kernel only: compiled, never run here
static inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }

struct Q81Block;   // the definition follows, from the engine's common source
static inline void q8_1_put_warp(Q81Block*, int, float) { std::fprintf(stderr, "oq8 written: the runs pass nullptr\n"); std::abort(); }

#include "common.inc"
#include "kernels_new.inc"
#include "kernels_old.inc"

template <class F>
static void launch(int grid, int block, F f) {
    for (int b = 0; b < grid; ++b) {
        std::barrier<> bar(block);
        std::vector<Warp> warps((block + 31) / 32);
        std::vector<std::thread> ts;
        ts.reserve(block);
        for (int t = 0; t < block; ++t) {
            ts.emplace_back([&, t] {
                t_threadIdx = {t, 0, 0};
                t_blockIdx = {b, 0, 0};
                t_blockDim = {block, 1, 1};
                t_bar = &bar;
                t_warp = &warps[t / 32];
                f();
            });
        }
        for (auto& x : ts) x.join();
    }
}

// ---- the launches as the engine makes them (qwen4.rs: rl_gdn_conv, rl_gdn_rec, r_ple, commit_rows) ----------------------
using ConvFn = void (*)(const float*, int, float*, const float*, float*, int, int, int, float, float*, int);
using RecFn = void (*)(const float*, const float*, int, const float*, int, const float*, const float*, const float*, float*, float*, int, int, int, int, int, float, Q81Block*, float*, int);
using PleFn = void (*)(float*, const float*, const float*, const float*, const float*, const float*, float*, int, int, int, int, int, float, float*, int);

static void run_conv(ConvFn k, const float* qkvz, int nq, float* st, const float* w, float* co, int ch, int T, int nk, int d, float eps, float* snap, int nsnap) {
    launch(ch / d, d, [&] { k(qkvz, nq, st, w, co, ch, T, 2 * nk, eps, snap, nsnap); });
}
static void run_rec(RecFn k, const float* co, const float* qkvz, int nq, const float* dt, const float* A, const float* norm, float* S, float* o, int T,
                    int nk, int nv, int d, int ch, float eps, float* snap, int nsnap) {
    launch(nv, 4 * d, [&] { k(co, qkvz, nq, qkvz + nq - 2 * nv, nq, dt, A, norm, S, o, T, nk, nv, d, ch, eps, nullptr, snap, nsnap); });
}
static void run_ple(PleFn k, float* res, const float* value, const float* pg, const float* pmv, const float* ncv, const float* w, float* hist,
                    int ne, int hc, int K, int dil, int T, float eps, float* snap, int nsnap) {
    launch((ne * hc + 255) / 256, 256, [&] { k(res, value, pg, pmv, ncv, w, hist, ne, hc, K, dil, T, eps, snap, nsnap); });
}

// ---- checks -------------------------------------------------------------------------------------------------------------
static int g_fail = 0, g_checks = 0;
static bool same(const std::string& what, const std::vector<float>& a, const std::vector<float>& b, size_t n = 0) {
    n = n ? n : a.size();
    if (a.size() < n || b.size() < n) {
        std::printf("  FAIL %s: sizes %zu and %zu < %zu\n", what.c_str(), a.size(), b.size(), n);
        ++g_fail;
        return false;
    }
    size_t nd = 0;
    for (size_t i = 0; i < n; ++i) if (std::memcmp(&a[i], &b[i], 4) != 0) ++nd;
    ++g_checks;
    if (nd) {
        size_t first = 0;
        while (std::memcmp(&a[first], &b[first], 4) == 0) ++first;
        std::printf("  FAIL %s: %zu of %zu values differ, the first at %zu (%.9g against %.9g)\n", what.c_str(), nd, n, first, (double)a[first], (double)b[first]);
        ++g_fail;
        return false;
    }
    return true;
}

template <class Rng>
static std::vector<float> rnd(Rng& g, size_t n, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// One GDN layer: the conv state [3][ch] and the recurrent state [nv][d][d] through T rows, as a verify window does.
static void gdn_test(int nk, int nv, int d, int T, unsigned seed) {
    const int ch = d * (2 * nk + nv), nq = ch + nv * d + 2 * nv;
    const float eps = 1e-6f;
    std::mt19937 g(seed);
    const size_t n_st = 3 * ch, n_s = (size_t)nv * d * d;
    std::vector<float> st0 = rnd(g, n_st, 0.f, 1.f), s0 = rnd(g, n_s, 0.f, 0.5f), w = rnd(g, 4 * ch, 0.f, 0.5f), qkvz = rnd(g, (size_t)T * nq, 0.f, 1.f),
                        dt = rnd(g, nv, 0.f, 1.f), norm = rnd(g, d, 1.f, 0.1f);
    std::vector<float> A(nv);
    { std::normal_distribution<float> e(0.f, 1.f); for (auto& a : A) a = -(0.02f + std::exp(e(g))); }
    using V = std::vector<float>;
    // the two kernels as r_gdn launches them: the conv, then the recurrence over the conv's output
    auto run = [&](ConvFn conv, RecFn rec, int t, int nsnap, int slots, const V& st_in, const V& s_in,
                   V& st, V& s, V& co, V& o, V& snap_st, V& snap_s) {
        st = st_in; s = s_in;
        co.assign((size_t)t * ch, 0.f); o.assign((size_t)t * nv * d, 0.f);
        snap_st.assign(slots * n_st, -7.f); snap_s.assign(slots * n_s, -7.f);
        run_conv(conv, qkvz.data(), nq, st.data(), w.data(), co.data(), ch, t, nk, d, eps, slots ? snap_st.data() : nullptr, nsnap);
        run_rec(rec, co.data(), qkvz.data(), nq, dt.data(), A.data(), norm.data(), s.data(), o.data(), t, nk, nv, d, ch, eps, slots ? snap_s.data() : nullptr, nsnap);
    };
    V st, s, co, o, ss, sS, st2, s2, co2, o2, ss2, sS2;
    std::printf("GDN layer nk %d nv %d d %d (ch %d, nq %d), window of %d rows\n", nk, nv, d, ch, nq, T);
    // the state after row c is what the base kernels leave after c + 1 rows from the initial state
    std::vector<V> ref_st(T), ref_s(T), ref_co(T), ref_o(T);
    for (int c = 0; c < T; ++c) {
        run(q4_gdn_conv_l2_old, q4_gdn_rec2_old, c + 1, 0, 0, st0, s0, st, s, co, o, ss, sS);
        ref_st[c] = st; ref_s[c] = s; ref_co[c] = co; ref_o[c] = o;
    }
    // the base's own snapshots: slot c is the state after row c (issue #120), which is what a rollback restores
    run(q4_gdn_conv_l2_old, q4_gdn_rec2_old, T, T, T, st0, s0, st, s, co, o, ss, sS);
    for (int c = 0; c < T; ++c) {
        same("base: conv snapshot slot c = the state after row c", std::vector<float>(ss.begin() + c * n_st, ss.begin() + (c + 1) * n_st), ref_st[c]);
        same("base: recurrent snapshot slot c = the state after row c", std::vector<float>(sS.begin() + c * n_s, sS.begin() + (c + 1) * n_s), ref_s[c]);
    }
    // nsnap >= 0 (the switch off): the worktree's kernels give the base's bytes, snapshots included
    for (int nsnap : {0, 1, 3, T}) {
        if (nsnap > T) continue;
        run(q4_gdn_conv_l2_old, q4_gdn_rec2_old, T, nsnap, nsnap, st0, s0, st, s, co, o, ss, sS);
        run(q4_gdn_conv_l2, q4_gdn_rec2, T, nsnap, nsnap, st0, s0, st2, s2, co2, o2, ss2, sS2);
        const std::string tag = "nsnap " + std::to_string(nsnap) + ": ";
        const bool ok = same(tag + "conv output", co2, co) & same(tag + "layer output", o2, o) & same(tag + "conv state", st2, st)
                      & same(tag + "recurrent state", s2, s) & same(tag + "conv snapshots", ss2, ss) & same(tag + "recurrent snapshots", sS2, sS);
        std::printf("  nsnap %d against the base kernels: %s\n", nsnap, ok ? "the same bytes in the outputs, the states and the snapshots" : "DIFFERENT");
    }
    // nsnap < 0 (QWEN4_COMMIT): slot 0 is the state before the window; the window's own state is untouched by it
    run(q4_gdn_conv_l2_old, q4_gdn_rec2_old, T, 0, 0, st0, s0, st, s, co, o, ss, sS);
    run(q4_gdn_conv_l2, q4_gdn_rec2, T, -1, 1, st0, s0, st2, s2, co2, o2, ss2, sS2);
    same("commit window: conv snapshot slot 0 = the state before the window", ss2, st0);
    same("commit window: recurrent snapshot slot 0 = the state before the window", sS2, s0);
    same("commit window: the outputs are the base kernels'", co2, co);
    same("commit window: the layer output is the base kernels'", o2, o);
    same("commit window: the state after the window is the state after the last row", st2, ref_st[T - 1]);
    same("commit window: the recurrent state after the window is the state after the last row", s2, ref_s[T - 1]);
    std::printf("  nsnap -1: slot 0 is the state before the window; the window's outputs and final state are the base kernels'\n");
    // the commit: keep rows, all of them or fewer. Fewer: slot 0 back into the live state, then rows 0..keep again
    // (rl_gdn_conv and rl_gdn_rec with nsnap 0): the state is the pass's own after row keep - 1
    const char* mut = std::getenv("EMU_MUT");   // mutate.py: the commit's own two mistakes
    const bool norestore = mut && !std::strcmp(mut, "norestore"), row1 = mut && !std::strcmp(mut, "row1");
    for (int keep = 1; keep <= T; ++keep) {
        if (keep == T) {
            same("commit of all " + std::to_string(T) + " rows: nothing to do, the live state is already theirs", st2, ref_st[T - 1]);
            continue;
        }
        V cst = norestore ? st2 : V(ss2.begin(), ss2.begin() + n_st), cs = norestore ? s2 : V(sS2.begin(), sS2.begin() + n_s), cco, cout;
        cco.assign((size_t)(keep + 1) * ch, 0.f); cout.assign((size_t)(keep + 1) * nv * d, 0.f);
        const float* qk1 = qkvz.data() + (row1 ? nq : 0);
        const int t1 = keep + (row1 ? 1 : 0);
        run_conv(q4_gdn_conv_l2, qk1, nq, cst.data(), w.data(), cco.data(), ch, t1, nk, d, eps, nullptr, 0);
        run_rec(q4_gdn_rec2, cco.data(), qk1, nq, dt.data(), A.data(), norm.data(), cs.data(), cout.data(), t1, nk, nv, d, ch, eps, nullptr, 0);
        const std::string tag = "commit " + std::to_string(keep) + " of " + std::to_string(T) + ": ";
        const bool ok = same(tag + "conv state = the pass's after row keep - 1", cst, ref_st[keep - 1])
                      & same(tag + "recurrent state = the pass's after row keep - 1", cs, ref_s[keep - 1])
                      & same(tag + "conv output rows = the pass's", cco, ref_co[keep - 1], (size_t)keep * ch)
                      & same(tag + "layer output rows = the pass's", cout, ref_o[keep - 1], (size_t)keep * nv * d);
        std::printf("  keep %d of %d rows: %s\n", keep, T, ok ? "the state after the replay is the pass's own state after row keep - 1, bit for bit" : "DIFFERENT");
    }
}

// The PLE history [H][ne * hc] through T rows; H = (K - 1) * dil. The kernel also adds to the residual, which the
// commit's replay sends to scratch: only the history is compared there.
static void ple_test(int ne, int hc, int K, int dil, int T, unsigned seed) {
    const int hcd = ne * hc, H = (K - 1) * dil;
    const float eps = 1e-6f;
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::vector<float> hist0 = rnd(g, (size_t)H * hcd, 0.f, 1.f), value = rnd(g, (size_t)T * ne, 0.f, 1.f), pg(T * hc), pmv(T), ncv = rnd(g, hcd, 1.f, 0.1f),
                        w = rnd(g, (size_t)hcd * K, 0.f, 0.3f), res0 = rnd(g, (size_t)T * hcd, 0.f, 1.f);
    for (auto& x : pg) x = u01(g);
    for (auto& x : pmv) x = 0.1f + u01(g);
    using V = std::vector<float>;
    auto run = [&](PleFn k, int t, int nsnap, int slots, const V& hist_in, V& hist, V& res, V& snap) {
        hist = hist_in; res = V(res0.begin(), res0.begin() + (size_t)t * hcd); snap.assign((size_t)std::max(slots, 1) * H * hcd, -7.f);
        run_ple(k, res.data(), value.data(), pg.data(), pmv.data(), ncv.data(), w.data(), hist.data(), ne, hc, K, dil, t, eps, slots ? snap.data() : nullptr, nsnap);
    };
    V hist, res, snap, hist2, res2, snap2;
    std::printf("PLE ne %d hc %d K %d dil %d (history %d rows of %d), window of %d rows\n", ne, hc, K, dil, H, hcd, T);
    std::vector<V> ref_hist(T), ref_res(T);
    for (int c = 0; c < T; ++c) { run(q4_ple_apply_old, c + 1, 0, 0, hist0, hist, res, snap); ref_hist[c] = hist; ref_res[c] = res; }
    run(q4_ple_apply_old, T, T, T, hist0, hist, res, snap);
    for (int c = 0; c < T; ++c) same("base: PLE snapshot slot c = the history after row c", V(snap.begin() + c * H * hcd, snap.begin() + (c + 1) * H * hcd), ref_hist[c]);
    for (int nsnap : {0, 1, T - 1, T}) {
        run(q4_ple_apply_old, T, nsnap, nsnap, hist0, hist, res, snap);
        run(q4_ple_apply, T, nsnap, nsnap, hist0, hist2, res2, snap2);
        const std::string tag = "PLE nsnap " + std::to_string(nsnap) + ": ";
        const bool ok = same(tag + "residual", res2, res) & same(tag + "history", hist2, hist) & same(tag + "snapshots", snap2, snap);
        std::printf("  nsnap %d against the base kernel: %s\n", nsnap, ok ? "the same bytes in the residual, the history and the snapshots" : "DIFFERENT");
    }
    run(q4_ple_apply_old, T, 0, 0, hist0, hist, res, snap);
    run(q4_ple_apply, T, -1, 1, hist0, hist2, res2, snap2);
    same("commit window: PLE snapshot slot 0 = the history before the window", snap2, hist0);
    same("commit window: the PLE residual is the base kernel's", res2, res);
    same("commit window: the PLE history after the window is the history after the last row", hist2, ref_hist[T - 1]);
    std::printf("  nsnap -1: slot 0 is the history before the window; the window's residual and final history are the base kernel's\n");
    const char* mut = std::getenv("EMU_MUT");
    for (int keep = 1; keep < T; ++keep) {
        V h = (mut && !std::strcmp(mut, "norestore")) ? hist2 : V(snap2.begin(), snap2.begin() + (size_t)H * hcd), r((size_t)(keep + 1) * hcd, 123.f), none;
        const int t1 = keep + ((mut && !std::strcmp(mut, "row1")) ? 1 : 0);
        run(q4_ple_apply, t1, 0, 0, h, h, r, none);
        const std::string tag = "commit " + std::to_string(keep) + " of " + std::to_string(T) + ": ";
        const bool ok = same(tag + "PLE history = the pass's after row keep - 1", h, ref_hist[keep - 1]);
        std::printf("  keep %d of %d rows: %s\n", keep, T, ok ? "the PLE history after the replay is the pass's own after row keep - 1" : "DIFFERENT");
    }
}

int main(int argc, char** argv) {
    // a small shape (fast) and the shapes of every window; then this model's GDN shape (16 key heads, 32 value heads)
    // and its PLE width. "quick": two windows of the small shape only (the mutation runs)
    const bool quick = argc > 1 && !std::strcmp(argv[1], "quick");
    for (int T = 2; T <= (quick ? 3 : 8); ++T) gdn_test(2, 3, 128, T, 11u + T);
    for (int T : {2, 5, 8}) {
        if (quick && T != 2) continue;
        ple_test(64, 4, 4, 3, T, 101u + T);
    }
    if (!quick) {
        gdn_test(16, 32, 128, 8, 77u);
        ple_test(2048, 4, 4, 3, 8, 78u);
    }
    std::printf("%s: %d comparisons, %d failed\n", g_fail ? "FAILURES" : "ALL THE SAME", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
