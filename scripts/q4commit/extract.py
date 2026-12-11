#!/usr/bin/env python3
"""Cut the recurrent kernels verbatim out of the engine source for the host run (README.md of this folder): no GPU is
needed, so this runs on the control desk.

  kernels_new.inc  the worktree's text
  kernels_old.inc  the base branch's text, its names given the suffix _old (the run compares the two with the switch off)
  common.inc       warp_sum, block_sum and Q81Block from src/main.rs's CUDA_KERNEL_COMMON

usage: extract.py <engine worktree> <out dir> [<base ref, default origin/wt/q4-hybrid8>]
It also prints every line that differs between the two texts: each must be one of the commit's."""
import difflib
import re
import subprocess
import sys

wt, out = sys.argv[1], sys.argv[2]
base = sys.argv[3] if len(sys.argv) > 3 else "origin/wt/q4-hybrid8"
new = open(f"{wt}/src/qwen4.rs", encoding="utf-8").read()
old = subprocess.run(["git", "-C", wt, "show", f"{base}:src/qwen4.rs"], capture_output=True, text=True, check=True).stdout
main = open(f"{wt}/src/main.rs", encoding="utf-8").read()


def between(src, a, b):
    assert src.count(a) == 1, a
    i = src.index(a)
    return src[i:src.index(b, i + len(a))]


def pieces(src):
    qs = between(src, "__device__ __forceinline__ float q4_sigmoid", "// ---- KV cache formats")
    conv = between(src, "extern \"C\" __global__ void q4_gdn_conv_l2(", "// prefill: the same conv + silu + L2 norm")
    rec = between(src, "// gated delta rule v2: 4 threads per value lane",
                  "// GDN recurrence for prefill: CTA = (head, 32 value columns), one warp;")
    ple = between(src, "// PLE: gated value, grouped norm, dilated depthwise causal conv", '"#;')
    return [qs, conv, rec, ple]


def rename(p):
    for name in ("q4_gdn_conv_l2", "q4_gdn_rec2_body", "q4_gdn_rec2", "q4_gdn_conv_rec", "q4_ple_apply"):
        p = re.sub(r"\b" + name + r"\b(?!_old)", name + "_old", p)
    return p


common = between(main, "__device__ __forceinline__ float warp_sum(float v) {", "__device__ __forceinline__ float block_max(")
q81 = between(main, "struct Q81Block {", "__device__ __forceinline__ float q8_1_finite(")

for name, src, is_old in (("kernels_new.inc", new, False), ("kernels_old.inc", old, True)):
    ps = pieces(src)
    # the base's text keeps the worktree's q4_sigmoid and q4_softplus (lines the commit did not touch)
    ps = ps[1:] if is_old else ps
    text = "\n".join(rename(p) if is_old else p for p in ps)
    open(f"{out}/{name}", "w", encoding="utf-8").write(text)
    print(f"{name}: {len(text.splitlines())} lines")
open(f"{out}/common.inc", "w", encoding="utf-8").write(common + "\n" + q81)

a = [l for p in pieces(old) for l in p.splitlines()]
b = [l for p in pieces(new) for l in p.splitlines()]
changed = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
for l in changed:
    print("   ", l[:170])
print(f"changed lines between {base} and the worktree, in the kernels: {len(changed)}")
