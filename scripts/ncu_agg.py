import csv, collections, sys
rows = [r for r in csv.reader(open(sys.argv[1], errors="replace")) if len(r) > 8 and r[0].isdigit()]
hdr = next(r for r in csv.reader(open(sys.argv[1], errors="replace")) if r and r[0] == "ID")
ki, mi, vi, ui = hdr.index("Kernel Name"), hdr.index("Metric Name"), hdr.index("Metric Value"), hdr.index("Metric Unit")
agg = collections.OrderedDict()
for r in rows:
    if r[mi] != "gpu__time_duration.sum":
        continue
    v = float(r[vi].replace(",", ""))
    u = r[ui]
    ms = v / 1000.0 if u in ("us", "usecond") else v / 1e6 if u in ("ns", "nsecond") else v
    a = agg.setdefault(r[ki], [0, 0.0])
    a[0] += 1
    a[1] += ms
for k, (n, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]:
    print(f"{k[:44]:44} {n:>5} launches {ms:>9.2f} ms  ({ms / n:.3f} each)")
print("TOTAL", round(sum(v[1] for v in agg.values()), 2), "ms at the profiler's locked clock")
