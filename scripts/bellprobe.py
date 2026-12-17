# Issue: why CUDA driver calls from the bell thread froze the engine (17 Dec 2026).
# Reproduces the engine's situation without the model: a kernel on a non-blocking stream M spins on a flag (as the
# combine q4_moe_post_norm_hb waits for the bell's ack, 32 blocks x 1024 threads), the main thread waits on M with
# cuStreamSynchronize (as Cu::sync), and a second thread ("bell") makes driver calls, then raises the flag.
# Each scenario runs in its own process (hard timeout), the spinner gives up after 1 s as the engine's wait does.
# A driver call that lasts ~1000 ms means it waited for the spinning kernel: that is the deadlock (the engine's wait then
# ends late and the engine fails). Usage: python bellprobe.py            (all scenarios)
#                                          python bellprobe.py one NAME MODE
import ctypes as C, sys, time, threading, subprocess, json, os

SCEN = ["host_flag", "copy_pinned_sync", "copy_pinned_poll", "copy_pinned_ev", "copy_pinned_fresh_dst",
        "copy_reg_sync", "copy_reg_fresh_sync", "copy_pageable_sync", "devflag_copy", "kernel_poke",
        "nobind_copy", "memset_async", "copy_pinned_nosync"]
MODES = ["sync", "poll"]
SPIN_NS = 1_000_000_000

PTX = r"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry spin(.param .u64 pflag, .param .u32 want, .param .u64 pout, .param .u64 limit)
{
 .reg .pred %p<4>; .reg .b32 %r<8>; .reg .b64 %rd<10>;
 ld.param.u64 %rd1, [pflag]; ld.param.u32 %r2, [want]; ld.param.u64 %rd2, [pout]; ld.param.u64 %rd6, [limit];
 mov.u32 %r1, %tid.x;
 setp.ne.u32 %p1, %r1, 0;
 @%p1 bra WAIT;
 mov.u64 %rd3, %globaltimer;
LOOP:
 ld.volatile.global.u32 %r3, [%rd1];
 setp.eq.u32 %p2, %r3, %r2;
 @%p2 bra HIT;
 nanosleep.u32 500;
 mov.u64 %rd4, %globaltimer;
 sub.u64 %rd5, %rd4, %rd3;
 setp.gt.u64 %p2, %rd5, %rd6;
 @%p2 bra MISS;
 bra.uni LOOP;
HIT:
 mov.u64 %rd4, %globaltimer;
 sub.u64 %rd5, %rd4, %rd3;
 mov.u32 %r4, 1;
 bra.uni REC;
MISS:
 mov.u32 %r4, 0;
REC:
 mov.u32 %r5, %ctaid.x;
 setp.ne.u32 %p3, %r5, 0;
 @%p3 bra WAIT;
 st.volatile.global.u64 [%rd2], %rd5;
 st.volatile.global.u32 [%rd2+8], %r4;
WAIT:
 bar.sync 0;
 ret;
}
.visible .entry poke(.param .u64 p, .param .u32 v)
{
 .reg .b32 %r<2>; .reg .b64 %rd<2>;
 ld.param.u64 %rd1, [p]; ld.param.u32 %r1, [v];
 st.volatile.global.u32 [%rd1], %r1;
 membar.sys;
 ret;
}
"""


def one(name, mode):
    cu = C.WinDLL("nvcuda.dll")
    k32 = C.WinDLL("kernel32")
    def ck(r, w):
        if r != 0: raise RuntimeError(f"{w}: CUresult {r}")
    for fn, args in [("cuMemAlloc_v2", [C.POINTER(C.c_uint64), C.c_size_t]),
                     ("cuMemAllocHost_v2", [C.POINTER(C.c_void_p), C.c_size_t]),
                     ("cuMemHostGetDevicePointer_v2", [C.POINTER(C.c_uint64), C.c_void_p, C.c_uint]),
                     ("cuMemHostRegister_v2", [C.c_void_p, C.c_size_t, C.c_uint]),
                     ("cuMemcpyHtoDAsync_v2", [C.c_uint64, C.c_void_p, C.c_size_t, C.c_void_p]),
                     ("cuMemcpyDtoH_v2", [C.c_void_p, C.c_uint64, C.c_size_t]),
                     ("cuMemcpyDtoHAsync_v2", [C.c_void_p, C.c_uint64, C.c_size_t, C.c_void_p]),
                     ("cuMemsetD32Async", [C.c_uint64, C.c_uint, C.c_size_t, C.c_void_p]),
                     ("cuStreamSynchronize", [C.c_void_p]), ("cuStreamQuery", [C.c_void_p]),
                     ("cuEventRecord", [C.c_void_p, C.c_void_p]), ("cuEventQuery", [C.c_void_p]),
                     ("cuCtxSetCurrent", [C.c_void_p]), ("cuStreamWaitEvent", [C.c_void_p, C.c_void_p, C.c_uint]),
                     ("cuLaunchKernel", [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                         C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p])]:
        getattr(cu, fn).argtypes = args
    k32.VirtualAlloc.restype = C.c_void_p
    k32.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, C.c_uint, C.c_uint]
    ck(cu.cuInit(0), "init")
    dev = C.c_int(); ck(cu.cuDeviceGet(C.byref(dev), 0), "dev")
    ctx = C.c_void_p(); ck(cu.cuCtxCreate_v2(C.byref(ctx), 0, dev), "ctx")  # as the engine: flags 0 (sched auto)
    mod = C.c_void_p(); ck(cu.cuModuleLoadData(C.byref(mod), C.c_char_p(PTX.encode())), "ptx")
    f_spin = C.c_void_p(); ck(cu.cuModuleGetFunction(C.byref(f_spin), mod, b"spin"), "spin")
    f_poke = C.c_void_p(); ck(cu.cuModuleGetFunction(C.byref(f_poke), mod, b"poke"), "poke")
    M = C.c_void_p(); S = C.c_void_p(); P = C.c_void_p()
    # behindK / pokeK: a stream P whose head waits for an event behind the spinner (as st_swap's promotion copy waits for
    # ev_evict), then K other streams, then the bell's stream S. CUDA maps streams onto a few hardware queues; once S
    # shares P's queue, S's work sits behind P's wait.
    K = int(name[6:]) if name.startswith("behind") else int(name[4:]) if name.startswith("poke") and name[4:].isdigit() else -1
    ck(cu.cuStreamCreate(C.byref(M), 1), "M")
    if K >= 0: ck(cu.cuStreamCreate(C.byref(P), 1), "P")
    dummies = []
    for _ in range(max(K, 0)):
        d_ = C.c_void_p(); ck(cu.cuStreamCreate(C.byref(d_), 1), "dummy"); dummies.append(d_)
    ck(cu.cuStreamCreate(C.byref(S), 1), "S")  # all non-blocking
    ev = C.c_void_p(); ck(cu.cuEventCreate(C.byref(ev), 2), "ev")
    MB = 1 << 20; N = 2 * MB  # about one expert
    # pinned flag + result (mapped: cuMemAllocHost is portable+mapped under UVA)
    hf = C.c_void_p(); ck(cu.cuMemAllocHost_v2(C.byref(hf), 64), "hflag")
    C.memset(hf, 0, 64)
    hf_dev = C.c_uint64(); ck(cu.cuMemHostGetDevicePointer_v2(C.byref(hf_dev), hf, 0), "hflag dev")
    hsrc = C.c_void_p(); ck(cu.cuMemAllocHost_v2(C.byref(hsrc), N), "pinned src")
    dst = C.c_uint64(); ck(cu.cuMemAlloc_v2(C.byref(dst), N), "dst")
    dflag = C.c_uint64(); ck(cu.cuMemAlloc_v2(C.byref(dflag), 64), "dflag")
    res = C.c_uint64(); ck(cu.cuMemAlloc_v2(C.byref(res), 64), "res")
    # touch dst/dflag once (resident, as cache slots in the engine), except where the scenario wants a fresh one
    ck(cu.cuMemcpyHtoDAsync_v2(dst.value, hsrc, N, M), "touch"); ck(cu.cuMemsetD32Async(dflag.value, 0, 16, M), "z")
    ck(cu.cuMemsetD32Async(res.value, 0, 16, M), "z2"); ck(cu.cuStreamSynchronize(M), "touch sync")
    dst2 = C.c_uint64(); ck(cu.cuMemAlloc_v2(C.byref(dst2), N), "fresh dst")
    reg = None
    if name.startswith("copy_reg"):
        reg = k32.VirtualAlloc(None, 64 * MB, 0x3000, 0x04)
        C.memset(reg, 7, 64 * MB)
        ck(cu.cuMemHostRegister_v2(C.c_void_p(reg), 64 * MB, 0x08 | 0x02), "register")  # as the model mapping
        if name == "copy_reg_sync":  # used once before (the engine's v1/v2 never had: ring 40 was the first copy)
            ck(cu.cuMemcpyHtoDAsync_v2(dst.value, C.c_void_p(reg), N, M), "reg warm"); ck(cu.cuStreamSynchronize(M), "s")
    pageable = (C.c_uint8 * N)()

    def launch(f, grid, block, args):
        arr = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
        return cu.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, M if f is f_spin else S, arr, None)

    want = C.c_uint(5)
    flag_dev = dflag if name == "devflag_copy" else hf_dev
    a_flag = C.c_uint64(flag_dev.value); a_res = C.c_uint64(res.value); a_lim = C.c_uint64(SPIN_NS)
    calls = []; state = {"stage": "start"}

    def timed(label, fn):
        state["stage"] = label
        t = time.perf_counter(); r = fn(); calls.append((label, round((time.perf_counter() - t) * 1e3, 2), r))
        return r

    def bell():
        if name != "nobind_copy":
            timed("cuCtxSetCurrent", lambda: cu.cuCtxSetCurrent(ctx))
        time.sleep(0.05)  # the spinner is running by now
        hflag = C.cast(hf, C.POINTER(C.c_uint32))
        if name == "host_flag":
            pass
        elif name in ("copy_pinned_sync", "copy_pinned_poll", "copy_pinned_ev", "copy_pinned_nosync", "nobind_copy",
                      "copy_pinned_fresh_dst", "copy_reg_sync", "copy_reg_fresh_sync", "copy_pageable_sync"):
            src = {"copy_reg_sync": C.c_void_p(reg), "copy_reg_fresh_sync": C.c_void_p(reg),
                   "copy_pageable_sync": C.cast(pageable, C.c_void_p)}.get(name, hsrc)
            d = dst2 if name == "copy_pinned_fresh_dst" else dst
            timed("cuMemcpyHtoDAsync", lambda: cu.cuMemcpyHtoDAsync_v2(d.value, src, N, S))
            if name == "copy_pinned_poll":
                def poll():
                    t = time.perf_counter()
                    while time.perf_counter() - t < 1.5:
                        r = cu.cuStreamQuery(S)
                        if r != 600: return r  # 600 = not ready
                    return -1
                timed("cuStreamQuery loop", poll)
            elif name == "copy_pinned_ev":
                timed("cuEventRecord", lambda: cu.cuEventRecord(ev, S))
                def evpoll():
                    t = time.perf_counter()
                    while time.perf_counter() - t < 1.5:
                        r = cu.cuEventQuery(ev)
                        if r != 600: return r
                    return -1
                timed("cuEventQuery loop", evpoll)
            elif name == "copy_pinned_nosync":
                timed("cuStreamQuery once", lambda: cu.cuStreamQuery(S))
            else:
                timed("cuStreamSynchronize(S)", lambda: cu.cuStreamSynchronize(S))
        elif name == "devflag_copy":  # the split v2 form: the flag itself goes by the copy engine, then a flush
            hflag[4] = 5
            src = C.c_void_p(hf.value + 16)
            timed("cuMemcpyHtoDAsync flag", lambda: cu.cuMemcpyHtoDAsync_v2(dflag.value, src, 4, S))
            timed("cuStreamQuery flush", lambda: cu.cuStreamQuery(S))
            state["stage"] = "done"; return
        elif name.startswith("mainq"):
            if name.endswith("_belldtoh"):
                timed("cuMemcpyDtoHAsync", lambda: cu.cuMemcpyDtoHAsync_v2(C.c_void_p(hsrc.value + N // 2), dst.value, 65536, S))
            else:
                timed("cuMemcpyHtoDAsync", lambda: cu.cuMemcpyHtoDAsync_v2(dst.value, hsrc, 65536, S))
            timed("cuStreamSynchronize(S)", lambda: cu.cuStreamSynchronize(S))
        elif name.startswith("behind"):
            timed("cuMemcpyHtoDAsync", lambda: cu.cuMemcpyHtoDAsync_v2(dst.value, hsrc, N, S))
            timed("cuStreamSynchronize(S)", lambda: cu.cuStreamSynchronize(S))
        elif name == "kernel_poke" or name.startswith("poke"):  # a kernel of another stream writes the flag (needs free SMs)
            p = C.c_uint64(hf_dev.value); v = C.c_uint(5)
            timed("cuLaunchKernel poke", lambda: launch(f_poke, 1, 32, [p, v]))
            timed("cuStreamQuery flush", lambda: cu.cuStreamQuery(S))
            state["stage"] = "done"; return
        elif name == "memset_async":
            timed("cuMemsetD32Async", lambda: cu.cuMemsetD32Async(dst.value, 1, 1024, S))
            timed("cuStreamSynchronize(S)", lambda: cu.cuStreamSynchronize(S))
        hflag[0] = 5  # the ack
        state["stage"] = "done"

    r = launch(f_spin, 32, 1024, [a_flag, want, a_res, a_lim]); ck(r, "spin launch")
    hback = (C.c_uint8 * N)()
    if name.startswith("mainq"):  # the main thread queues more on M behind the spinner (stream order, no event)
        kind = name.split("_")[1]
        if kind == "htod": ck(cu.cuMemcpyHtoDAsync_v2(dst2.value, hsrc, N, M), "M htod")
        elif kind == "dtoh": ck(cu.cuMemcpyDtoHAsync_v2(hsrc, dst2.value, 4096, M), "M dtoh")  # pinned destination
        elif kind == "dtohsmall": ck(cu.cuMemcpyDtoHAsync_v2(hsrc, dst2.value, 8, M), "M dtoh small")
        elif kind == "kernel":
            pp = C.c_uint64(dst2.value); vv = C.c_uint(1); arr = (C.c_void_p * 2)(C.cast(C.pointer(pp), C.c_void_p), C.cast(C.pointer(vv), C.c_void_p))
            ck(cu.cuLaunchKernel(f_poke, 1, 1, 1, 32, 1, 1, 0, M, arr, None), "M kernel")
        cu.cuStreamQuery(M)
    if K >= 0:  # P: wait for the end of the spinner, then a copy (the promotion pattern)
        E = C.c_void_p(); ck(cu.cuEventCreate(C.byref(E), 2), "E"); ck(cu.cuEventRecord(E, M), "E rec")
        ck(cu.cuStreamWaitEvent(P, E, 0), "P wait"); ck(cu.cuMemcpyHtoDAsync_v2(dst2.value, hsrc, N, P), "P copy")
        cu.cuStreamQuery(P)
    th = threading.Thread(target=bell, daemon=True)
    t0 = time.perf_counter(); th.start()
    if mode == "sync":
        r_main = cu.cuStreamSynchronize(M)
    else:
        while True:
            r_main = cu.cuStreamQuery(M)
            if r_main != 600: break
            time.sleep(0.0002)
    t_main = (time.perf_counter() - t0) * 1e3
    th.join(3.0)
    out = (C.c_uint32 * 4)()
    cu.cuMemcpyDtoH_v2(C.cast(out, C.c_void_p), res.value, 16)
    spin_ms = (out[0] | (out[1] << 32)) / 1e6
    print(json.dumps({"scen": name, "mode": mode, "seen": int(out[2]), "spin_ms": round(spin_ms, 2),
                      "main_ms": round(t_main, 1), "bell": state["stage"], "calls": calls}))
    sys.stdout.flush()
    os._exit(0)  # never wait on a stuck thread


SCEN3 = ["mainq_htod", "mainq_dtoh", "mainq_dtohsmall", "mainq_kernel", "mainq_dtoh_belldtoh", "mainq_htod_belldtoh"]
SCEN2 = [f"behind{k}" for k in (0, 1, 2, 3, 4, 6, 7, 8, 15, 16)] + [f"poke{k}" for k in (0, 1, 3, 7)]

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "set3":
        MODES[:] = ["sync"]; sys.argv[1:] = SCEN3
    if len(sys.argv) > 1 and sys.argv[1] == "set2":
        MODES[:] = ["sync"]; sys.argv[1:] = SCEN2
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        one(sys.argv[2], sys.argv[3]); sys.exit(0)
    only = sys.argv[1:] or SCEN
    for mode in MODES:
        for s in only:
            try:
                p = subprocess.run([sys.executable, __file__, "one", s, mode], capture_output=True, text=True, timeout=8)
                line = (p.stdout.strip().splitlines() or ["no output: " + p.stderr.strip()[-300:]])[-1]
            except subprocess.TimeoutExpired:
                line = json.dumps({"scen": s, "mode": mode, "HUNG": "process did not finish in 8 s"})
            print(line); sys.stdout.flush()
