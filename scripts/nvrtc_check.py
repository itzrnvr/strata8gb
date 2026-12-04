#!/usr/bin/env python3
"""CPU-only compile check for strata8gb's CUDA source.

Reproduces CudaKernels::compile without a GPU: the four raw strings of src/main.rs are joined exactly as
src/main.rs joins them, compiled to PTX by NVRTC with the engine's two options, then to machine code by the
toolkit's ptxas, which is the step the driver runs inside cuModuleLoadData.  It also checks that every kernel
CudaKernels::compile asks for (get_fn) is in the PTX.

It loads nvrtc64_120_0.dll and runs ptxas.exe.  It never loads nvcuda.dll, creates no context and launches
nothing, so it is safe while the card is off limits and needs no model file.

The driver carries its own ptxas, which is not necessarily this toolkit's, so a clean run here proves the
NVRTC stage exactly and the ptxas stage closely.

usage: python -I nvrtc_check.py --out DIR --src NAME=PATH [--src NAME=PATH ...] [--base NAME] [--arch 86]
                                                      [--kernels a,b,c] [--no-ptxas]
"""
import argparse
import ctypes
import os
import re
import subprocess
import sys
import time

NAMES = ("CUDA_KERNEL_COMMON", "CUDA_KERNEL_MMVQ", "CUDA_KERNEL_INKLING", "CUDA_KERNEL_ZHA_DF2")
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
GET_FN = re.compile(r'get_fn\("([A-Za-z0-9_]+)"\)')
ENTRY = re.compile(r"\.visible \.entry ([A-Za-z0-9_]+)\(")
PARAM = re.compile(r"_param_(\d+)")
STATIC_SMEM = re.compile(r"\.shared \.align \d+ \.[a-z0-9]+ [^\[\n]+\[(0x[0-9a-fA-F]+|\d+)\]")


def extract(path):
    """The engine's full_src: COMMON \\n MMVQ \\n INKLING \\n ZHA_DF2, each a raw string taken up to its first `"#`."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        rs = f.read()
    parts = []
    for n in NAMES:
        key = 'pub const %s: &str = r#"' % n
        hits = rs.count(key)
        if hits != 1:
            sys.exit("%s: anchor %s found %d times" % (path, n, hits))
        a = rs.index(key) + len(key)
        parts.append(rs[a:rs.index('"#', a)])
    get_fn = sorted(set(GET_FN.findall(rs)))
    return "\n".join(parts), get_fn, [len(p) for p in parts]


def find_tool(name):
    cands = []
    cp = os.environ.get("CUDA_PATH")
    if cp:
        cands.append(os.path.join(cp, "bin", name))
    cands.append(os.path.join(CUDA_BIN, name))
    cands.append(name)
    for c in cands:
        if c == name or os.path.isfile(c):
            return c
    sys.exit("%s not found (CUDA_PATH, %s, PATH)" % (name, CUDA_BIN))


class Nvrtc:
    def __init__(self, dll):
        self.lib = ctypes.CDLL(dll)
        c = ctypes
        L = self.lib
        L.nvrtcVersion.argtypes = [c.POINTER(c.c_int), c.POINTER(c.c_int)]
        L.nvrtcCreateProgram.argtypes = [c.POINTER(c.c_void_p), c.c_char_p, c.c_char_p, c.c_int, c.c_void_p, c.c_void_p]
        L.nvrtcCompileProgram.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_char_p)]
        L.nvrtcGetPTXSize.argtypes = [c.c_void_p, c.POINTER(c.c_size_t)]
        L.nvrtcGetPTX.argtypes = [c.c_void_p, c.c_void_p]
        L.nvrtcGetProgramLogSize.argtypes = [c.c_void_p, c.POINTER(c.c_size_t)]
        L.nvrtcGetProgramLog.argtypes = [c.c_void_p, c.c_void_p]
        L.nvrtcDestroyProgram.argtypes = [c.POINTER(c.c_void_p)]

    def version(self):
        c = ctypes
        a, b = c.c_int(), c.c_int()
        self.lib.nvrtcVersion(c.byref(a), c.byref(b))
        return "%d.%d" % (a.value, b.value)

    def compile(self, src, opts):
        c = ctypes
        prog = c.c_void_p()
        rc = self.lib.nvrtcCreateProgram(c.byref(prog), src.encode("utf-8"), b"strata8gb_all.cu", 0, None, None)
        if rc != 0:
            return rc, "nvrtcCreateProgram failed: %d" % rc, None
        arr = (c.c_char_p * len(opts))(*[o.encode("ascii") for o in opts])
        rc = self.lib.nvrtcCompileProgram(prog, len(opts), arr)
        sz = c.c_size_t()
        self.lib.nvrtcGetProgramLogSize(prog, c.byref(sz))
        buf = c.create_string_buffer(sz.value)
        self.lib.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode("utf-8", "replace")
        ptx = None
        if rc == 0:
            self.lib.nvrtcGetPTXSize(prog, c.byref(sz))
            buf = c.create_string_buffer(sz.value)
            self.lib.nvrtcGetPTX(prog, buf)
            ptx = buf.raw
        self.lib.nvrtcDestroyProgram(c.byref(prog))
        return rc, log, ptx


def ptx_entries(ptx):
    """name -> (param count, static shared bytes), from the PTX text."""
    text = ptx.decode("utf-8", "replace")
    out = {}
    hits = list(ENTRY.finditer(text))
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        head_end = text.find(")", m.end())
        body = text[m.end():head_end]
        idx = [int(x) for x in PARAM.findall(body)]
        smem = sum(int(s, 0) for s in STATIC_SMEM.findall(text[m.start():end]))
        out[m.group(1)] = (max(idx) + 1 if idx else 0, smem)
    return out


def run_ptxas(ptx_path, cubin_path, arch):
    exe = find_tool("ptxas.exe")
    r = subprocess.run([exe, "-arch=sm_%s" % arch, "-v", ptx_path, "-o", cubin_path], capture_output=True, text=True)
    info = {}
    cur = None
    for line in (r.stdout + "\n" + r.stderr).splitlines():
        s = line.strip()
        if "Compiling entry function" in s:
            name = s.split("'")[1].strip("_")
            info[name] = {"regs": None, "spill_st": None, "spill_ld": None, "stack": None}
            cur = name
        elif cur is not None:
            m = re.search(r"Used (\d+) registers", s)
            if m:
                info[cur]["regs"] = int(m.group(1))
            m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", s)
            if m:
                info[cur]["stack"], info[cur]["spill_st"], info[cur]["spill_ld"] = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return r.returncode, (r.stdout + "\n" + r.stderr).strip(), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--base")
    ap.add_argument("--arch", default="86")
    ap.add_argument("--kernels", default="")
    ap.add_argument("--no-ptxas", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dll = find_tool("nvrtc64_120_0.dll")
    nv = Nvrtc(dll)
    print("nvrtc %s  (%s)" % (nv.version(), dll))
    print("no GPU here: nvcuda.dll is not loaded, no context is created, nothing is launched")

    base_entries = None
    failed = False
    for spec in a.src:
        name, path = spec.split("=", 1)
        print("\n=== %s  (%s)" % (name, path))
        src, get_fn, sizes = extract(path)
        print("source: %s = %d chars (%s)" % (" + ".join(n.split("_")[-1] for n in NAMES), len(src), ", ".join(str(s) for s in sizes)))
        opts = ["--gpu-architecture=compute_%s" % a.arch, "--fmad=true"]
        t0 = time.time()
        rc, log, ptx = nv.compile(src, opts)
        print("NVRTC %s in %.1f s, options %s" % ("OK" if rc == 0 else "FAILED (%d)" % rc, time.time() - t0, " ".join(opts)))
        warn = [l for l in log.splitlines() if l.strip()]
        if warn:
            shown = warn if rc != 0 else warn[:40]
            for l in shown:
                print("  " + l)
            if len(warn) > len(shown):
                print("  ... %d more log lines" % (len(warn) - len(shown)))
        if rc != 0:
            failed = True
            continue
        ptx_path = os.path.join(a.out, name + ".ptx")
        with open(ptx_path, "wb") as f:
            f.write(ptx)
        ent = ptx_entries(ptx)
        missing = [k for k in get_fn if k not in ent]
        print("PTX: %d bytes, %d entries; get_fn asks for %d kernels, missing: %s" % (len(ptx), len(ent), len(get_fn), missing if missing else "none"))
        if missing:
            failed = True
        if a.no_ptxas:
            continue
        rc2, out, info = run_ptxas(ptx_path, os.path.join(a.out, name + ".cubin"), a.arch)
        print("ptxas %s" % ("OK" if rc2 == 0 else "FAILED"))
        if rc2 != 0:
            failed = True
            print(out[-6000:])
            continue
        if base_entries is None and a.base == name:
            base_entries = ent
        keys = [k for k in a.kernels.split(",") if k]
        if base_entries is not None and name != a.base:
            show = sorted(k for k in ent if k not in base_entries)
            print("entries not in %s: %d" % (a.base, len(show)))
        else:
            show = sorted(ent)
        print("%-40s %5s %6s %9s %6s %6s %6s" % ("kernel", "params", "regs", "stat smem", "stack", "sp st", "sp ld"))
        for k in show:
            if keys and not any(x in k for x in keys):
                continue
            p, sm = ent[k]
            i = info.get(k, {})
            print("%-40s %5d %6s %9d %6s %6s %6s" % (k, p, i.get("regs"), sm, i.get("stack"), i.get("spill_st"), i.get("spill_ld")))
        spills = sorted(k for k, i in info.items() if (i["spill_st"] or 0) > 0 or (i["spill_ld"] or 0) > 0)
        print("kernels with spills: %d of %d%s" % (len(spills), len(info), (": " + ", ".join("%s(%s/%s)" % (k, info[k]["spill_st"], info[k]["spill_ld"]) for k in spills)) if spills else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
