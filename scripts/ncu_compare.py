import csv, collections, sys
a, b = sys.argv[1], sys.argv[2]
def load(path):
    rows = [r for r in csv.reader(open(path, errors="replace")) if len(r) > 8 and r[0].isdigit()]
    hdr = next(r for r in csv.reader(open(path, errors="replace")) if r and r[0] == "ID")
    ki, mi, vi, ui = hdr.index("Kernel Name"), hdr.index("Metric Name"), hdr.index("Metric Value"), hdr.index("Metric Unit")
    agg = collections.OrderedDict()
    for r in rows:
        if r[mi] != "gpu__time_duration.sum":
            continue
        v = float(r[vi].replace(",", ""))
        u = r[ui]
        ms = v / 1000.0 if u in ("us", "usecond") else v / 1e6 if u in ("ns", "nsecond") else v
        k = r[ki]
        for pre in ("void ", "poly::", "kernels::", "(anonymous namespace)::"):
            if k.startswith(pre):
                k = k[len(pre):]
        k = k.replace("<unnamed>::", "")
        import re
        m = re.match(r"([A-Za-z_0-9]+)(<[^>]*>)?", k)
        k = (m.group(1) + (m.group(2) if m.group(2) and len(m.group(2)) < 24 else "")) if m else k[:40]
        a_ = agg.setdefault(k, [0, 0.0])
        a_[0] += 1
        a_[1] += ms
    return agg
A, B = load(a), load(b)
print(f"{'kernel (prefix-stripped)':44} {'OURS n':>7} {'OURS ms':>9} {'REF n':>7} {'REF ms':>9}")
for k, (n, ms) in sorted(A.items(), key=lambda kv: -kv[1][1])[:24]:
    rn, rms = B.get(k, [0, 0.0])
    print(f"{k[:44]:44} {n:>7} {ms:>9.1f} {rn:>7} {rms:>9.1f}")
print("--- reference kernels not in ours (top by time) ---")
for k, (n, ms) in sorted(B.items(), key=lambda kv: -kv[1][1])[:18]:
    if k not in A:
        print(f"{k[:44]:44} {0:>7} {0.0:>9.1f} {n:>7} {ms:>9.1f}")
print("TOTAL ours", round(sum(v[1] for v in A.values()), 1), "ms | reference", round(sum(v[1] for v in B.values()), 1), "ms (locked clock)")
