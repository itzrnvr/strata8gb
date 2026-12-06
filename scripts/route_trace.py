#!/usr/bin/env python3
"""The VRAM expert store, from the Qwen4 engine's routing trace: prompt rows and the rows of the decode windows apart.

The trace is what `QWEN4_TRACE=<file>` makes `strata8gb --qwen4` append (src/qwen4_trace.rs): one line a row, a
layer and a pass, `<kind> <pos> <layer> <row> <8 expert ids> <8 hit flags>`, a flag 1 when the expert was in VRAM
when the layer looked the pair up. `kind` is `p` for the row of a prompt chunk (`pos`: the chunk's first token) and
`d` for the row of a decode step (`pos`: the window's position; row 0 is the certain token). The two are never mixed
here: the prompt rows are counted a chunk, the decode rows a row of the window. For a decode row this prints its
pairs, its misses, and the misses no lower row of the same layer and step had (`new`: the pairs an extra check
position makes the engine compute or copy).

Check of the trace itself: on a run with no prompt rows (the prompt took the layer-major prefill, which the two hooks
do not see) whose windows have at most two rows (no MTP, or one draft), every pair of a decode pass is one lookup of
the expert cache, so the decode `all` row is 100 minus the `expert cache: ... hit` line the engine prints at the end
of its log. On three or more rows they count differently (the cache counts an expert once a pass).

usage: python scripts/route_trace.py <trace file> [--from S] [--to S] [--layer L] [--chunks]
"""
import sys

KINDS = ("p", "d")


def read(path, s_from, s_to, only_layer):
    """(step, layer) -> row -> (ids, flags) of the decode steps; chunk -> [position, pairs, misses] of the prompt;
    the position each decode step began at; how many generations share the file; the lines skipped as malformed or torn.

    A pass (a decode step, or a prompt chunk) is a run of lines of one kind and one position whose (layer, row) never
    goes back: the layers of a pass come in a row, the rows of a layer inside it. The positions alone do not identify
    a pass: a server's requests all append to the one file, and the positions of each request start over.
    """
    decode, chunk, first_s, bad, k_of_file = {}, {}, {}, 0, None
    n_pass = dict.fromkeys(KINDS, -1)
    n_lines = dict.fromkeys(KINDS, 0)  # the lines of each kind in the range asked for
    prev, generations = None, 1  # (kind, position, layer, row) of the last line read
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            w = line.split()
            # a line the engine did not finish (stopped before its flush) has no line end
            k = (len(w) - 4) // 2 if len(w) >= 6 and line.endswith("\n") else 0
            if k < 1 or len(w) != 4 + 2 * k or w[0] not in KINDS:
                bad += 1
                continue
            if k_of_file is None:
                k_of_file = k
            if k != k_of_file:  # every row of a model routes to the same number of experts
                bad += 1
                continue
            try:
                s, l, r = int(w[1]), int(w[2]), int(w[3])
                ids, flags = [int(x) for x in w[4:4 + k]], [int(x) for x in w[4 + k:]]
            except ValueError:  # a token that is no number
                bad += 1
                continue
            kind = w[0]
            if prev is None or kind != prev[0] or s != prev[1] or (l, r) < prev[2:]:
                n_pass[kind] += 1
                if kind == "d":
                    first_s[n_pass[kind]] = s
            # the next generation: a prompt after a decode step, or a position that starts over
            if prev is not None and ((kind == "p" and prev[0] == "d") or (kind == prev[0] and s < prev[1])):
                generations += 1
            prev = (kind, s, l, r)
            if s < s_from or s > s_to or (only_layer is not None and l != only_layer):
                continue
            n_lines[kind] += 1
            if kind == "d":
                decode.setdefault((n_pass[kind], l), {})[r] = (ids, flags)
            else:
                c = chunk.setdefault(n_pass[kind], [s, 0, 0])
                c[1] += len(ids)
                c[2] += flags.count(0)
    return decode, chunk, first_s, generations, bad, n_lines


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    s_from, s_to, only_layer, path, per_chunk = 0, 1 << 62, None, None, False
    i = 0
    while i < len(argv):
        if argv[i] == "--from" and i + 1 < len(argv):
            s_from, i = int(argv[i + 1]), i + 2
        elif argv[i] == "--to" and i + 1 < len(argv):
            s_to, i = int(argv[i + 1]), i + 2
        elif argv[i] == "--layer" and i + 1 < len(argv):
            only_layer, i = int(argv[i + 1]), i + 2
        elif argv[i] == "--chunks":
            per_chunk, i = True, i + 1
        elif argv[i].startswith("-"):
            print("unknown option", argv[i])
            return 2
        else:
            path, i = argv[i], i + 1
    if path is None:
        print(__doc__.strip())
        return 2
    decode, chunk, first_s, generations, bad, n_lines = read(path, s_from, s_to, only_layer)
    layers = sorted({l for _, l in decode})
    n_p = sum(c[1] for c in chunk.values())
    if not decode and not chunk:
        print(f"{path}: no trace line in the range asked for" + (f" ({bad} malformed)" if bad else ""))
        return 1
    print(f"{path}: {n_lines['p']:,} prompt row(s) (p) and {n_lines['d']:,} decode row(s) (d); "
          f"{generations} generation(s) share this file"
          + (f"; {bad} line(s) skipped as malformed or torn" if bad else ""))
    # ---- prompt rows: a chunk each; they are never added to the rows of the decode windows
    if chunk:
        pos = [c[0] for c in chunk.values()]
        miss = sum(c[2] for c in chunk.values())
        print(f"prompt rows (p): {n_p:,} pairs in {len(chunk):,} chunk(s) at positions {min(pos)}..{max(pos)}; "
              f"{miss:,} misses ({100.0 * miss / max(n_p, 1):.1f} %)")
        if per_chunk:
            print(f"{'chunk at':>10} {'pairs':>10} {'miss':>9} {'miss %':>8}")
            for c in chunk.values():
                print(f"{c[0]:>10,} {c[1]:>10,} {c[2]:>9,} {100.0 * c[2] / max(c[1], 1):>7.1f}%")
    else:
        print("prompt rows (p): none. A prompt of 2048 tokens or more (256 on the server) takes the layer-major "
              "prefill, which the trace's hooks do not see; QWEN4_NO_LM=1 sends it through the chunks instead.")
    # ---- decode rows: a row of the window each
    if not decode:
        print("decode rows (d): none in the range asked for")
        return 0
    # the steps that have a row in the range asked for: a range can cut a file
    steps = sorted({step for step, _ in decode})
    begins = sorted(first_s[step] for step in steps)
    width = {}  # rows a step: how many steps have a window of that width
    by_row = {}  # row -> [pairs, misses, new misses]
    for (_step, l), rows in decode.items():
        if l == layers[0]:
            width[max(rows) + 1] = width.get(max(rows) + 1, 0) + 1
        missed = set()  # the experts a lower row of this layer and step missed
        for r in sorted(rows):
            ids, flags = rows[r]
            miss = {e for e, h in zip(ids, flags) if h == 0}
            a = by_row.setdefault(r, [0, 0, 0])
            a[0] += len(ids)
            a[1] += len(miss)
            a[2] += len(miss - missed)
            missed |= miss
    print(f"decode rows (d): {len(steps):,} steps (the first at s {begins[0]}, the last at s {begins[-1]}), "
          f"{len(layers)} layer(s) ({layers[0]}..{layers[-1]})" + (" in the range asked for" if (s_from, s_to) != (0, 1 << 62) else ""))
    print("rows a step: " + ", ".join(f"{w} row{'s' if w > 1 else ''} x {n:,} step{'s' if n > 1 else ''}"
                                      for w, n in sorted(width.items())))
    print(f"{'row':>4} {'pairs':>10} {'miss':>9} {'miss %':>8} {'miss/step':>10} {'new/step':>9}")
    for r in sorted(by_row):
        pairs, miss, new = by_row[r]
        # a row takes part in the steps whose window is wider than it: those are its steps
        n = sum(cnt for w, cnt in width.items() if w > r)
        print(f"{r:>4} {pairs:>10,} {miss:>9,} {100.0 * miss / max(pairs, 1):>7.1f}% {miss / max(n, 1):>10.2f} {new / max(n, 1):>9.2f}")
    pairs, miss = (sum(a[i] for a in by_row.values()) for i in (0, 1))
    print(f"{'all':>4} {pairs:>10,} {miss:>9,} {100.0 * miss / max(pairs, 1):>7.1f}%")
    print("new: the row's misses that no lower row of the same layer and step had")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
