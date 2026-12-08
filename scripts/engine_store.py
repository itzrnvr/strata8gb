#!/usr/bin/env python3
"""The expert store of the Qwen4 path of strata8gb, replayed by the engine's own rules (issue #81, the check cost).

This replaces the first simulator (`store_sim.py`), whose model of the store was wrong in three ways. The rules here
were read from `src/qwen4.rs` of `wt/q4-check1`:

  * a wide pass (a prompt chunk on the small-prompt path: more than 8 rows) asks `ExpertCache::slot` for every pair:
    a miss is installed at once into the least recently used slot (`lfu` is off by default), and a later pair of the
    same pass with the same expert finds it.
  * a narrow pass (1 to 8 rows, the hybrid path) asks `peek` for every pair: a hit refreshes the slot's stamp, a miss
    installs nothing. The experts a pass missed are counted once each (`CpuMoe::admit`): an expert is queued when its
    count reaches `QWEN4_PROMOTE_MIN` (4); the count is never reset, and all counts halve every 4096 misses.
  * a queued expert needs a free slot of the promotion ring (8): the least recently used slot that is not reserved is
    taken at once (its old expert stops being a hit from that moment), the copy thread stages the expert, the DMA is
    issued at the next poll and it has landed by the poll after. A poll runs at the start of every trunk layer's pass.
    So an expert asked for in layer l is a hit from layer l + 2 on (the next step's layer 0 and 1 for layers 38, 39).
  * the store is empty when the process loads.

The trace (`QWEN4_TRACE=<file>`) gives every pass in order: `<kind> <pos> <layer> <row> <8 ids> <8 hit flags>`, kind
`p` for a prompt chunk (a wide pass) and `d` for a decode step (a narrow pass). The file holds several requests in
order (a window sends several); each starts with its prompt rows.

Usage:
   engine_store.py <trace> --check                     replay the file as the engine ran it (one store, no warm start)
                                                       and print the engine's hit rate a request beside the replay's,
                                                       then both over the whole file
   engine_store.py <trace> --init MODE [--slots N[,N..]] [--promote-min K] [--ring R] [--us-a-miss U] [--pin P]
        the hit rates of the decode steps, a request and over the file. What the store holds when a request's
        decode starts (--init engine is the default):
          engine   what the requests before it left, then the request's own prompt run over it: the engine today
                   for a prompt under 256 tokens, which gets no warm start
          own      cleared, then the hot experts of the request's own prompt (a replay of the engine's warm start
                   after a long prompt: the most used (layer, expert) pairs of the whole prompt, n_slots - 64 of them)
          prev     `own` plus the hot experts of every earlier request in the file (prompt and answer): a conversation
          global   the hot experts of every request in the file: the best one fixed list can do for this workload
        one store size or a comma-separated list; every size runs every request from the state MODE describes
   --only 4,5,7 counts those requests only, --quiet prints no line a request, --curve adds the hit rate of each block
   of 8 steps, --first N is how many steps of a request count as its start
"""
import argparse
import collections
import heapq


def load(path):
    """the passes of a trace in file order: [(kind, pos, layer, [(row, ids, flags), ...])]"""
    passes, cur, key = [], [], None

    def flush():
        if cur:
            passes.append((key[0], key[1], key[2], list(cur)))
            cur.clear()

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) != 20 or p[0] not in ("d", "p"):
                continue
            k = (p[0], int(p[1]), int(p[2]))
            if k != key:
                flush()
                key = k
            cur.append((int(p[3]), [int(x) for x in p[4:12]], [int(x) for x in p[12:20]]))
    flush()
    return passes


def requests(passes):
    """the passes split where a prompt follows a decode step"""
    out, cur = [], []
    last = None
    for ps in passes:
        if ps[0] == "p" and last == "d":
            out.append(cur)
            cur = []
        cur.append(ps)
        last = ps[0]
    if cur:
        out.append(cur)
    return out


def requests_by_counts(passes, steps):
    """the passes split into requests whose numbers of decode steps are known (the window's results file):
    a request is its prompt passes (none after the layer-major prefill), then `steps[k]` decode steps, then the next"""
    out, i, n = [], 0, len(passes)
    for want in steps:
        cur = []
        while i < n and passes[i][0] == "p":
            cur.append(passes[i])
            i += 1
        seen = 0
        while i < n and passes[i][0] == "d" and seen < want:
            if passes[i][2] == 0:
                seen += 1
            cur.append(passes[i])
            i += 1
        out.append(cur)
    return out, i


def write_request(req, path):
    with open(path, "w", encoding="utf-8") as f:
        for kind, pos, layer, rows in req:
            for row, ids, flags in rows:
                f.write(f"{kind} {pos} {layer} {row} " + " ".join(str(x) for x in ids + flags) + "\n")


class EngineStore:
    """`ExpertCache` and the promotion ring of the hybrid path"""

    def __init__(self, n_slots, promote_min=4, ring=8, halve=4096):
        self.n, self.promote_min, self.halve = n_slots, promote_min, halve
        self.clear()
        self.ring = [None] * ring        # None = free; else [key, slot, state, seq]
        self.seq = 0

    def clear(self):
        self.map, self.owner = {}, [None] * self.n
        self.stamp, self.resv = [0] * self.n, [False] * self.n
        self.heap = [(0, s) for s in range(self.n)]   # lazy: (stamp, slot); an entry is good while the stamp is the slot's
        heapq.heapify(self.heap)
        self.clock, self.hits, self.misses = 0, 0, 0
        self.cnt, self.since_halve = {}, 0
        self.inflight, self.promoted, self.refused = set(), 0, 0
        self.used = 0
        self.pin = set()                    # keys whose slot is never a victim (not in the engine today)

    # ---- slots
    def _set_stamp(self, s, stamp):
        self.stamp[s] = stamp
        heapq.heappush(self.heap, (stamp, s))

    def _victim(self):
        """the least recently used slot that is not reserved (ExpertCache::reserve)"""
        while self.heap:
            st, s = self.heap[0]
            if self.stamp[s] != st:          # an older entry of a slot whose stamp moved
                heapq.heappop(self.heap)
                continue
            if self.resv[s]:                 # reserved for a promotion: never a victim (it comes back on commit)
                heapq.heappop(self.heap)
                continue
            if self.owner[s] in self.pin:     # a protected expert: never a victim
                heapq.heappop(self.heap)
                continue
            return s
        raise RuntimeError("every slot is reserved")

    def install(self, key):
        """ExpertCache::slot on a miss: the expert is a hit from now"""
        s = self._victim()
        old = self.owner[s]
        if old is not None:
            self.map.pop(old, None)      # the engine's HashMap::remove: nothing happens when the key is away
        self.owner[s] = key
        self.map[key] = s
        self._set_stamp(s, self.clock)

    def wide(self, layer, ids):
        """a wide pass of one layer (`r_moe`, the branch that copies): a hit flag a pair"""
        out, done = [], {}
        for e in ids:
            if e in done:
                out.append(True)
                continue
            self.clock += 1
            key = (layer, e)
            if key in self.map:
                self.hits += 1
                self._set_stamp(self.map[key], self.clock)
                h = True
            else:
                self.misses += 1
                self.install(key)
                h = False
            done[e] = h
            out.append(h)
        return out

    # ---- the hybrid path
    def peek(self, key):
        self.clock += 1
        s = self.map.get(key)
        if s is not None:
            self.hits += 1
            self._set_stamp(s, self.clock)
            return True
        self.misses += 1
        return False

    def admit(self, key):
        self.since_halve += 1
        if self.since_halve >= self.halve:
            self.since_halve = 0
            for k in self.cnt:
                self.cnt[k] >>= 1
        c = min(255, self.cnt.get(key, 0) + 1)
        self.cnt[key] = c
        return c >= self.promote_min

    def request(self, key):
        if key in self.inflight:
            return False
        free = next((i for i, e in enumerate(self.ring) if e is None), None)
        if free is None:
            self.refused += 1
            return False
        s = self._victim()                    # ExpertCache::reserve: the old content stops being visible now
        old = self.owner[s]
        if old is not None:
            self.map.pop(old, None)      # the engine's HashMap::remove: nothing happens when the key is away
        self.owner[s] = None
        self.resv[s] = True
        self.seq += 1
        self.ring[free] = [key, s, "copy", self.seq]
        self.inflight.add(key)
        return True

    def poll(self):
        """CpuMoe::poll, at the start of a trunk layer's pass"""
        for e in sorted((e for e in self.ring if e is not None and e[2] == "dma"), key=lambda e: e[3]):
            key, s = e[0], e[1]
            self.clock += 1                  # ExpertCache::commit
            self.resv[s] = False
            self.owner[s] = key
            self.map[key] = s
            self._set_stamp(s, self.clock)
            self.inflight.discard(key)
            self.ring[self.ring.index(e)] = None
            self.promoted += 1
        for e in self.ring:
            if e is not None and e[2] == "copy":
                e[2] = "dma"
                self.seq += 1
                e[3] = self.seq

    def narrow(self, layer, ids):
        """a narrow pass of one layer (`r_moe`, the hybrid branch): a hit flag a pair"""
        self.poll()
        out, missed = [], []
        for e in ids:
            h = self.peek((layer, e))
            out.append(h)
            if not h and e not in missed:
                missed.append(e)
        for e in missed:
            if self.admit((layer, e)):
                self.request((layer, e))
        return out


def hot_list(passes, n):
    """the warm list: the n most used (layer, expert) keys of the passes' pairs; a tie goes to the smaller key
    (the layer, then the expert number), whatever order the pairs came in"""
    count = collections.Counter()
    for kind, _pos, layer, rows in passes:
        for _row, ids, _flags in rows:
            for e in ids:
                count[(layer, e)] += 1
    return [k for k, _c in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))][:n]


def run(passes, st, until=None):
    """replay passes in order; returns per request: [(pass, sim hits a step of [flags]), ...] for decode passes"""
    out = []
    for ps in passes:
        kind, _pos, layer, rows = ps
        if kind == "p":
            st.wide(layer, [e for _r, ids, _f in rows for e in ids])
        else:
            flags = st.narrow(layer, [e for _r, ids, _f in rows for e in ids])
            out.append((ps, flags))
    return out


def step_table(sim):
    """[(pos, pairs, sim misses, engine misses)] a decode step"""
    byl = collections.OrderedDict()
    for (kind, pos, layer, rows), flags in sim:
        d = byl.setdefault(pos, [0, 0, 0])
        d[0] += len(flags)
        d[1] += flags.count(False)
        d[2] += sum(8 - sum(f) for _r, _ids, f in rows)
    return [(pos, v[0], v[1], v[2]) for pos, v in byl.items()]


def warm(st, keys):
    """the warm start: the keys installed in order into an empty store; the slots after them stay free"""
    for key in keys:
        if st.used >= st.n:
            break
        s = st.used
        st.used += 1
        st.clock += 1
        st.owner[s] = key
        st.map[key] = s
        st._set_stamp(s, st.clock)


def distinct_missed(sim):
    """experts a layer a pass that the replay missed, without repeats a layer"""
    dis = 0
    for (kind, pos, layer, rows), flags in sim:
        it = iter(flags)
        seen = set()
        for _row, ids, _f in rows:
            for e in ids:
                if not next(it):
                    seen.add(e)
        dis += len(seen)
    return dis


def curve(t, block=8):
    """the hit rate of successive blocks of steps"""
    out = []
    for i in range(0, len(t), block):
        b = t[i:i + block]
        p = sum(x[1] for x in b) or 1
        out.append(f"{100.0 * (p - sum(x[2] for x in b)) / p:4.1f}")
    return " ".join(out)


def start_state(mode, n, st, i, prompt, reqs, glob, pin):
    """the store as a request's decode starts. `st` is the store of the request before (None for the first)."""
    if mode == "engine":
        # the engine today for a prompt under 256 tokens: the store of the request before, churned by the prompt
        if st is None:
            st = EngineStore(n, PIN_MIN, RING_N)
        run(prompt, st)
    else:
        st = EngineStore(n, PIN_MIN, RING_N)
        if mode == "own":
            warm(st, hot_list(prompt, n - 64))
        elif mode == "prev":
            warm(st, hot_list([ps for rr in reqs[:i] for ps in rr] + prompt, n - 64))
        elif mode == "global":
            warm(st, glob[:n - 64])
    if pin:
        # the protected core: the hottest `pin` experts of the file, in VRAM when the decode starts, never evicted
        st.pin = set(glob[:pin])
        for key in st.pin:
            if key not in st.map:
                st.clock += 1
                st.install(key)
    return st


PIN_MIN, RING_N = 4, 8


def _slots(text):
    """--slots: one store size or a comma-separated list, each a whole number of 1 or more"""
    sizes = []
    for word in str(text).split(","):
        word = word.strip()
        if not word.isdecimal() or int(word) < 1:
            raise argparse.ArgumentTypeError("'{}' is not a number of slots: use a whole number of 1 or more, "
                                             "or a list such as 1703,2400".format(word))
        sizes.append(int(word))
    return sizes


def main():
    global PIN_MIN, RING_N
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--check", action="store_true",
                    help="replay the file as the engine ran it (one store, no warm start) and compare the engine's hit "
                         "rate with the replay's over the decode steps of every request and of the whole file (the "
                         "prompt passes are replayed, since they change the store, but left out of the comparison)")
    ap.add_argument("--init", default="engine", choices=["engine", "own", "prev", "global"])
    ap.add_argument("--slots", type=_slots, default="1703",
                    help="the store size in slots, or a comma-separated list: every size runs every request (default 1703)")
    ap.add_argument("--promote-min", type=int, default=4)
    ap.add_argument("--ring", type=int, default=8)
    ap.add_argument("--pin", type=int, default=0, help="slots that hold the file's hottest experts and are never evicted")
    ap.add_argument("--us-a-miss", type=float, default=78.0,
                    help="microseconds the CPU spends on one distinct expert a layer pass misses (default 78.0: about 78 us "
                         "an expert, measured on the PC on 7 Dec); only the last column is computed from it")
    ap.add_argument("--first", type=int, default=10, help="the first steps of a request that count as its start")
    ap.add_argument("--curve", action="store_true", help="the hit rate of each block of 8 steps, a request")
    ap.add_argument("--only", default=None, help="the requests to count, as 4,5,7 (numbers of the file)")
    ap.add_argument("--quiet", action="store_true", help="no line a request, only the `all` line")
    a = ap.parse_args()
    PIN_MIN, RING_N = a.promote_min, a.ring
    sizes = list(a.slots)
    try:
        passes = load(a.trace)
    except OSError as e:
        ap.error("cannot read the trace file {}: {}".format(a.trace, e.strerror or e))
    reqs = requests(passes)
    if not reqs:
        ap.error("{}: no trace lines (a line is `d` or `p`, a position, a layer, a row, 8 expert ids and 8 hit flags)".format(a.trace))
    only = set(range(len(reqs)))
    if a.only:
        try:
            wanted = [int(x) for x in a.only.split(",")]
        except ValueError:
            wanted = None
        if wanted is None or any(x < 0 or x >= len(reqs) for x in wanted):
            ap.error("--only: the file holds {} requests, numbered 0 to {}: not '{}'".format(len(reqs), len(reqs) - 1, a.only))
        only = set(wanted)
    if not a.check and (a.pin < 0 or a.pin + a.ring >= min(sizes)):
        # every pinned expert holds a slot no promotion may take, and every promotion of the ring holds one while it
        # lands: the ring can still be full from the request before when the next prompt asks for a slot, so with
        # --pin plus --ring at the store size a pass finds no victim (ExpertCache raises "every slot is reserved")
        ap.error("--pin: {} protected slots and a ring of {} against a store of {} slots: --pin plus --ring must stay "
                 "below the smallest store of --slots".format(a.pin, a.ring, min(sizes)))
    glob = hot_list(passes, 10 ** 9)
    if a.check:
        st = None
        print(f"{sizes[0]} slots, promote on the {a.promote_min}-th miss, ring {a.ring}: one store for the whole file, "
              f"empty at the start, no warm start (how the window ran)")
        print("request | decode steps | engine hit % | replay hit % | engine misses a step | replay misses a step | first steps: engine, replay")
        tot = [0, 0, 0, 0]        # decode steps, pairs, engine misses, replay misses
        for i, r in enumerate(reqs):
            st = start_state("engine", sizes[0], st, i, [ps for ps in r if ps[0] == "p"], reqs, glob, 0)
            sim = run([ps for ps in r if ps[0] == "d"], st)
            t = step_table(sim)
            pairs = sum(x[1] for x in t)
            eng = sum(x[3] for x in t)
            rep_ = sum(x[2] for x in t)
            f = t[:a.first]
            fp = sum(x[1] for x in f) or 1
            print(f"{i:7d} | {len(t):12d} | {100.0 * (pairs - eng) / max(1, pairs):12.1f} | {100.0 * (pairs - rep_) / max(1, pairs):12.1f} | "
                  f"{eng / max(1, len(t)):19.1f} | {rep_ / max(1, len(t)):20.1f} | {100.0 * (fp - sum(x[3] for x in f)) / fp:5.1f} %, "
                  f"{100.0 * (fp - sum(x[2] for x in f)) / fp:5.1f} %" + (f" | blocks of 8 steps: {curve(t)}" if a.curve else ""))
            tot = [x + y for x, y in zip(tot, (len(t), pairs, eng, rep_))]
        nst, pairs, eng, rep_ = tot
        gap = 100.0 * (eng - rep_) / max(1, pairs)
        print(f"all     | {nst:12d} | {100.0 * (pairs - eng) / max(1, pairs):12.1f} | {100.0 * (pairs - rep_) / max(1, pairs):12.1f} | "
              f"{eng / max(1, nst):19.1f} | {rep_ / max(1, nst):20.1f} | engine against replay over the file: "
              f"{gap:+.2f} points ({'within' if abs(gap) <= 0.1 else 'more than'} 0.1)")
        print(f"promotions landed {st.promoted}, refused by a full ring or a repeat in flight {st.refused}")
        return
    for n in sizes:
        if not a.quiet:
            print(f"--- {n} slots ({n * 1.90 / 1024:.2f} GB), promote on the {a.promote_min}-th miss, ring {a.ring}, "
                  f"{a.pin} protected; the store at a request's start: {a.init}; a distinct missed expert {a.us_a_miss:.0f} us")
            print("request | rows a step | start hit % | all hit % | missed pairs a step | distinct missed a step | their time a step")
        tot = [0, 0, 0, 0, 0, 0]
        st = None
        for i, r in enumerate(reqs):
            st = start_state(a.init, n, st, i, [ps for ps in r if ps[0] == "p"], reqs, glob, a.pin)
            if i not in only:
                continue
            sim = run([ps for ps in r if ps[0] == "d"], st)
            t = step_table(sim)
            pairs = sum(x[1] for x in t)
            miss = sum(x[2] for x in t)
            dis = distinct_missed(sim)
            f = t[:a.first]
            fp = sum(x[1] for x in f) or 1
            fm = sum(x[2] for x in f)
            v = [fp, fm, pairs, miss, dis, len(t)]
            tot = [x + y for x, y in zip(tot, v)]
            if not a.quiet:
                print(f"{i:7d} | {pairs / 320.0 / max(1, len(t)):11.2f} | {100.0 * (fp - fm) / fp:10.1f} | {100.0 * (pairs - miss) / max(1, pairs):9.1f} | "
                      f"{miss / max(1, len(t)):19.1f} | {dis / max(1, len(t)):25.1f} | {dis / max(1, len(t)) * a.us_a_miss / 1000.0:6.2f} ms"
                      + (f" | blocks of 8 steps: {curve(t)}" if a.curve else ""))
        fp, fm, pairs, miss, dis, nst = tot
        print(f"all     | {pairs / 320.0 / max(1, nst):11.2f} | {100.0 * (fp - fm) / max(1, fp):10.1f} | {100.0 * (pairs - miss) / max(1, pairs):9.1f} | "
              f"{miss / max(1, nst):19.1f} | {dis / max(1, nst):25.1f} | {dis / max(1, nst) * a.us_a_miss / 1000.0:6.2f} ms")


if __name__ == "__main__":
    main()
