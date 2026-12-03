import csv, collections, sys
path = sys.argv[1]
rows = [r for r in csv.reader(open(path, errors="replace")) if len(r) > 8 and r[0].isdigit()]
hdr = None
for r in csv.reader(open(path, errors="replace")):
    if r and r[0] == "ID":
        hdr = r
        break
ki = hdr.index("Kernel Name")
mi = hdr.index("Metric Name")
vi = hdr.index("Metric Value")
ui = hdr.index("Metric Unit")
d = collections.OrderedDict()
for r in rows:
    d.setdefault(int(r[0]), {})[r[mi]] = (r[vi], r[ui])
    d[int(r[0])]["kernel"] = r[ki]
tot = 0.0
short = {
    "gpu__time_duration.sum": "ms",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm%",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram%",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occ%",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": "bankconf",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum": "smem_ld_wf",
}
print("id  kernel                 " + "  ".join(f"{v:>10}" for v in short.values()))
for i in sorted(d):
    vals = []
    for m, lab in short.items():
        v = d[i].get(m, ("?", ""))[0].replace(",", "")
        try:
            f = float(v)
        except ValueError:
            f = v
        if m == "gpu__time_duration.sum":
            unit = d[i].get(m, ("", ""))[1]
            if unit in ("us", "usecond"):
                f = f / 1000.0
            elif unit in ("ns", "nsecond"):
                f = f / 1e6
            tot += f
        vals.append(f"{f:>10.2f}" if isinstance(f, float) else f"{f:>10}")
    print(f"{i:<3} {d[i]['kernel'][:22]:22} " + "  ".join(vals))
print("TOTAL attention ms (locked clocks):", round(tot, 2))
