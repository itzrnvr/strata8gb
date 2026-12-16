#!/usr/bin/env python3
"""Hard repo rules (17 Dec 2026). Run from the repo root; exits 1 on any violation.

1. Dead code is a compile error: src/main.rs denies dead_code and nothing allows it anywhere.
2. The engine prints the active decode path and every QWEN4_* switch at startup (PATH/SWITCH AUDIT)
   and prints per-feature counters after every server request (FEATURE COUNTERS).
3. Every Studio registry switch has code in src/, and every QWEN4_* string read in src/ is in the registry.
"""
import pathlib
import re
import sys

root = pathlib.Path.cwd()
bad = []

def read(p):
    return (root / p).read_text(encoding="utf-8", errors="replace")

main = read("src/main.rs")
if "#![deny(dead_code)]" not in main:
    bad.append("src/main.rs must carry #![deny(dead_code)]")
if re.search(r"#!\[allow\([^]]*\bdead_code\b", main):
    bad.append("src/main.rs allows dead_code in its crate attributes")
for p in (root / "src").rglob("*.rs"):
    t = p.read_text(encoding="utf-8", errors="replace")
    if re.search(r"#\[allow\([^]]*\bdead_code\b", t):
        bad.append(f"{p.relative_to(root)} has #[allow(dead_code)] (use #[cfg(test)] or #[cfg(not(...))] instead)")

qwen4 = read("src/qwen4.rs")
for needle in ("PATH AUDIT", "SWITCH AUDIT", "FEATURE COUNTERS", "pred_switch_status"):
    if needle not in qwen4:
        bad.append(f"src/qwen4.rs is missing the runtime audit/counter piece {needle!r}")
serve = read("src/qwen4_serve.rs")
if "feature_counters_line" not in serve:
    bad.append("src/qwen4_serve.rs must log/return feature_counters_line() on every request")

reg_text = read("ui/src/lib/qwen4Env.ts")
reg = set(re.findall(r'key:\s*"(QWEN4_[A-Z0-9_]+)"', reg_text))
src_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (root / "src").glob("*.rs"))
missing = sorted(k for k in reg if k not in src_text)
extra = sorted(k for k in set(re.findall(r'"(QWEN4_[A-Z0-9_]+)"', src_text)) if k not in reg)
if missing:
    bad.append(f"registry switches with no code reference: {missing}")
if extra:
    bad.append(f"QWEN4_* read in src but missing from the Studio registry: {extra}")

if bad:
    print("AGENT RULES FAILED:")
    for b in bad:
        print("  -", b)
    sys.exit(1)
print(f"agent rules ok: {len(reg)} registry switches, dead-code denied, runtime audits/counters present")
