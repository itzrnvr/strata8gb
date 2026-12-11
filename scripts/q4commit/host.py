#!/usr/bin/env python3
"""The host run of the recurrent kernels (README.md of this folder).

  host.py check  <engine worktree> [--quick] [--base <ref>]   cut the kernel text out of the worktree, build emu.cpp, run
  host.py mutate <engine worktree> [--base <ref>]              plant one defect at a time (in the kernel text, or in the
                                                              commit's own steps through EMU_MUT) and count what fails
The build goes to a scratch folder: nothing is written into the worktree."""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
CXX = "clang++"
FLAGS = ["-std=c++20", "-O2", "-pthread", "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-bitwise-instead-of-logical"]


def workdir():
    d = os.path.join(os.environ.get("TMPDIR", "/tmp"), "q4commit_host")
    os.makedirs(d, exist_ok=True)
    return d


def build(wt, base, out):
    r = subprocess.run(["python3", f"{here}/extract.py", wt, out] + (["--base", base] if base else []), capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    return r.stdout


def compile(out):
    r = subprocess.run([CXX] + FLAGS + ["-I", out, f"{here}/emu.cpp", "-o", f"{out}/emu"], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-3000:])
    if "error" in r.stderr:
        sys.exit(r.stderr[-3000:])


def args():
    a = sys.argv[2:]
    base = a[a.index("--base") + 1] if "--base" in a else None
    return a[0], base, "--quick" in a


def check(wt, base, quick):
    out = workdir()
    print(build(wt, base, out), end="")
    compile(out)
    r = subprocess.run([f"{out}/emu"] + (["quick"] if quick else []), capture_output=True, text=True)
    print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    return r.returncode


# (name, exact text in the worktree's kernel lines, what replaces it). None = the block is deleted.
NOREC = ("    if (snap != nullptr && nsnap < 0) {   // a commit window (QWEN4_COMMIT): slot 0 is the state before the first row\n"
         "#pragma unroll\n"
         "        for (int ii = 0; ii < 32; ++ii) snap[(size_t)h * d * d + (size_t)(i0 + ii) * d + j] = sr[ii];\n"
         "    }\n")
KERNEL = [
    ("conv: no state before the window written", "    if (snap != nullptr && nsnap < 0) { snap[i] = s0; snap[ch + i] = s1; snap[2 * ch + i] = s2; }\n", None),
    ("conv: the three history planes in the wrong order", "{ snap[i] = s0; snap[ch + i] = s1; snap[2 * ch + i] = s2; }", "{ snap[i] = s2; snap[ch + i] = s1; snap[2 * ch + i] = s0; }"),
    ("recurrence: no state before the window written", NOREC, None),
    ("recurrence: the slot's row stride is wrong", "snap[(size_t)h * d * d + (size_t)(i0 + ii) * d + j] = sr[ii];", "snap[(size_t)h * d * d + (size_t)(i0 + ii) * (d - 1) + j] = sr[ii];"),
    ("recurrence: slot 0 takes the state after the first row", None, "after_row0"),
    ("PLE: no history before the window written", "    if (snap != nullptr && nsnap < 0) for (int f = 0; f < H; ++f) snap[(size_t)f * hcd + chn] = hist[(size_t)f * hcd + chn];\n", None),
    ("PLE: the history rows reversed", "snap[(size_t)f * hcd + chn] = hist[(size_t)f * hcd + chn];", "snap[(size_t)(H - 1 - f) * hcd + chn] = hist[(size_t)f * hcd + chn];"),
    ("switch off, conv: another epsilon in the norm", "if (l2) { float ss = block_sum(a * a, part); a *= rsqrtf(ss + eps); }", "if (l2) { float ss = block_sum(a * a, part); a *= rsqrtf(ss + 2 * eps); }"),
    ("switch off, recurrence: another decay", "float decay = expf(q4_softplus(ba[c * nba + nv + h] + dt[h]) * A[h]);", "float decay = expf(q4_softplus(ba[c * nba + nv + h] + dt[h]) * A[h]) * 1.0001f;"),
    ("switch off, recurrence: the per-row snapshot one row late", "if (snap != nullptr && c < nsnap) snap[(size_t)(c * nv + h) * d * d", "if (snap != nullptr && c + 1 < nsnap) snap[(size_t)(c * nv + h) * d * d"),
    ("switch off, PLE: another gate", "float gated = value[(size_t)c * ne + i] * g;", "float gated = value[(size_t)c * ne + i] * (g * 1.0001f);"),
]
STEPS = [("the commit keeps the window's final state (no restore)", "norestore"), ("the commit replays from row 1", "row1")]


def after_row0(s):
    # the snapshot written after the first row instead of the state before the window, at the end of that row's pass
    assert s.count(NOREC) == 1
    s = s.replace(NOREC, "")
    a = "        __syncthreads();\n    }\n#pragma unroll\n    for (int ii = 0; ii < 32; ++ii) Sh[(size_t)(i0 + ii) * d + j] = sr[ii];"
    assert s.count(a) == 1
    b = ("        __syncthreads();\n        if (snap != nullptr && nsnap < 0 && c == 0) { for (int ii = 0; ii < 32; ++ii) snap[(size_t)h * d * d + (size_t)(i0 + ii) * d + j] = sr[ii]; }\n"
         "    }\n#pragma unroll\n    for (int ii = 0; ii < 32; ++ii) Sh[(size_t)(i0 + ii) * d + j] = sr[ii];")
    return s.replace(a, b)


def mutate(wt, base, _):
    out = workdir()
    print(build(wt, base, out), end="")
    path = f"{out}/kernels_new.inc"
    src = open(path, encoding="utf-8").read()
    total, unseen = 0, 0
    for name, a, b in KERNEL:
        if b == "after_row0":
            text = after_row0(src)
        else:
            assert src.count(a) == 1, (src.count(a), name)
            text = src.replace(a, b) if b else src.replace(a, "")
        open(path, "w", encoding="utf-8").write(text)
        compile(out)
        r = subprocess.run([f"{out}/emu", "quick"], capture_output=True, text=True)
        fails = [l.strip() for l in r.stdout.splitlines() if "FAIL" in l]
        total += len(fails)
        unseen += not fails
        print(f"{len(fails):4d} comparisons fail: {name}" + ("" if fails else "   <-- NOT SEEN"))
        for l in fails[:2]:
            print("        ", l[:140])
    open(path, "w", encoding="utf-8").write(src)
    compile(out)
    for name, env in STEPS:
        r = subprocess.run([f"{out}/emu", "quick"], capture_output=True, text=True, env=dict(os.environ, EMU_MUT=env))
        fails = [l.strip() for l in r.stdout.splitlines() if "FAIL" in l]
        total += len(fails)
        unseen += not fails
        print(f"{len(fails):4d} comparisons fail: {name}" + ("" if fails else "   <-- NOT SEEN"))
        for l in fails[:2]:
            print("        ", l[:140])
    r = subprocess.run([f"{out}/emu", "quick"], capture_output=True, text=True)
    print("the restored text, quick run:", r.stdout.splitlines()[-1])
    print(f"{len(KERNEL) + len(STEPS)} defects, {unseen} not seen, {total} comparisons failing in all")
    return 1 if unseen else 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("check", "mutate"):
        sys.exit(__doc__)
    wt, base, quick = args()
    sys.exit(check(wt, base, quick) if sys.argv[1] == "check" else mutate(wt, base, quick))
