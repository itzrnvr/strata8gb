#!/usr/bin/env python3
"""Static launch check for strata8gb's src/main.rs (no GPU, no build).

For every `kernels.launch(...)` in the Rust code it names the kernel and counts the elements of the argument
array, and compares that with the number of parameters the kernel declares in the CUDA source.  A mismatch
is a wrong pointer passed to cuLaunchKernel: NVRTC accepts it and the fault appears only at run time.

usage: python3 launch_check.py PATH/TO/src/main.rs [-kernels a,b] [-show]
"""
import argparse
import re
import sys

NAMES = ("CUDA_KERNEL_COMMON", "CUDA_KERNEL_MMVQ", "CUDA_KERNEL_INKLING", "CUDA_KERNEL_ZHA_DF2")
KDEF = re.compile(r'__global__ void\s+(?:__launch_bounds__\([^)]*\)\s*)?([A-Za-z0-9_]+)\s*\(')


def split_top(s, sep=","):
    """Split s on `sep` at bracket depth 0 ((), [], {}), outside string and char literals."""
    out, depth, cur, i, n = [], 0, [], 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            j = i + 1
            while j < n and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == "/" and s[i:i + 2] == "//":
            j = s.find("\n", i)
            j = n if j < 0 else j
            i = j
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def cuda_parts(rs):
    parts = []
    for n in NAMES:
        key = 'pub const %s: &str = r#"' % n
        a = rs.index(key) + len(key)
        parts.append(rs[a:rs.index('"#', a)])
    return parts


def kernel_params(parts):
    """name -> number of declared parameters."""
    out = {}
    for p in parts:
        for m in KDEF.finditer(p):
            i = m.end()
            depth = 1
            while depth > 0:
                if p[i] == "(":
                    depth += 1
                elif p[i] == ")":
                    depth -= 1
                i += 1
            ps = [x for x in split_top(p[m.end():i - 1]) if x.strip()]
            out[m.group(1)] = len(ps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("-kernels", default="")
    ap.add_argument("-show", action="store_true")
    a = ap.parse_args()
    rs = open(a.src, "r", encoding="utf-8", newline="").read()
    kp = kernel_params(cuda_parts(rs))
    # the Rust code proper: the four raw strings blanked out, keeping every offset
    rust = rs
    for p in sorted(cuda_parts(rs), key=len, reverse=True):
        rust = rust.replace(p, "\n" * p.count("\n"), 1)
    want = [k for k in a.kernels.split(",") if k]
    ok = bad = unresolved = 0
    for m in re.finditer(r"\.launch\(", rust):
        i = m.end()
        depth = 1
        while depth > 0:
            if rust[i] == "(":
                depth += 1
            elif rust[i] == ")":
                depth -= 1
            i += 1
        args = split_top(rust[m.end():i - 1])
        line = rust.count("\n", 0, m.start()) + 1
        if len(args) < 7:
            print("line %d: launch with %d arguments, expected 7" % (line, len(args)))
            bad += 1
            continue
        expr = args[1].strip()
        arr = args[6].strip()
        if not arr.startswith("&mut [") and not arr.startswith("&["):
            print("line %d: 7th launch argument is not an array: %s" % (line, arr[:50]))
            bad += 1
            continue
        nargs = len([x for x in split_top(arr[arr.index("[") + 1:arr.rindex("]")]) if x.strip()])
        direct = re.fullmatch(r"[\w\.]+\.([A-Za-z0-9_]+)", expr)
        if direct:
            name, how = direct.group(1), "direct"
        else:
            ctx = rust[max(0, m.start() - 6000):m.start()]
            cands = set(re.findall(r"[\w\.]+\.kernels\.([A-Za-z0-9_]+)", ctx)) | set(re.findall(r"\bk\.([A-Za-z0-9_]+)", ctx))
            # a Rust field drops the suffix: k.ink_qkv_win is ink_qkv_win_kernel
            cands = sorted(set(c if c in kp else c + "_kernel" for c in cands) & set(kp))
            counts = sorted(set(kp[c] for c in cands))
            name, how = expr, "variable: " + (", ".join(cands) if cands else "no candidate")
            if len(counts) != 1:
                unresolved += 1
                print("line %-6d %-34s %s -> args %d, could not decide" % (line, name[:34], how, nargs))
                continue
            expect = counts[0]
            if nargs == expect and not a.show:
                continue
            print("line %-6d %-34s %s -> args %d, all candidates declare %d: %s" % (line, name[:34], how, nargs, expect, "OK" if nargs == expect else "MISMATCH"))
            ok += nargs == expect
            bad += nargs != expect
            continue
        if name not in kp and name + "_kernel" in kp:
            name = name + "_kernel"
        if name not in kp:
            unresolved += 1
            print("line %-6d %-34s not a kernel declared in the CUDA source" % (line, name))
            continue
        expect = kp[name]
        if want and not any(w in name for w in want):
            ok += nargs == expect
            bad += nargs != expect
            continue
        if nargs == expect and not a.show:
            ok += 1
            continue
        print("line %-6d %-34s args %d, declares %d: %s" % (line, name, nargs, expect, "OK" if nargs == expect else "MISMATCH"))
        ok += nargs == expect
        bad += nargs != expect
    print("launches: %d agree, %d MISMATCH, %d undecided; %d kernels declared" % (ok, bad, unresolved, len(kp)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
