"""Apply verified anchor/replacement pairs to main.rs, in order."""
import json
import sys

src_path, pairs_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
pairs = json.load(open(pairs_path))
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
for i, p in enumerate(pairs):
    if i < start:
        continue
    a, r = p["anchor"], p["replacement"]
    n = src.count(a)
    if n < 1:
        print(f"STOP at pair {i} ({p['label'][:60]}): anchor matches {n}")
        sys.exit(1)
    src = src.replace(a, r)
    print(f"applied [{i}] x{n} {p['label'][:70]}")
open(out_path, "w").write(src)
print("wrote", out_path, len(src), "bytes")
