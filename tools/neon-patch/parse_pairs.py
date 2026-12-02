"""Parse Neon's anchor/replacement markdown into pairs and check anchors against main.rs."""
import json
import re
import sys

SRC = "/Users/aditiaryan/Documents/research/poly-inkling/strata8gb/main.rs"


def parse(md_path):
    lines = open(md_path).read().split("\n")
    pairs = []
    cur = None  # {'anchor': [...], 'replacement': [...], 'label': str}
    mode = None
    label = ""
    skip_header = 0
    for ln in lines:
        s = ln.strip()
        if s.startswith("Patch ") or s.startswith("Edit ") or s.startswith("Add "):
            label = s
        if s.startswith("Anchor") and s.endswith(":"):
            if cur and cur.get("anchor") and cur.get("replacement"):
                pairs.append(cur)
            cur = {"label": label, "anchor": [], "replacement": []}
            mode = "anchor"
            skip_header = -1
            continue
        if s.startswith("Replacement"):
            mode = "replacement"
            skip_header = -1
            continue
        if mode and cur is not None:
            if skip_header == -1:
                if s == "expand_less":
                    skip_header = 0
                continue
            # stop conditions: next structural line
            if (s.startswith("Anchor") and s.endswith(":")) or s == "Replacement:" or re.match(r"^(Patch |Edit \d|Add |\d\. )", s):
                if cur.get("anchor") and cur.get("replacement"):
                    pairs.append(cur)
                cur = None
                mode = None
                continue
            cur[mode].append(ln)
    if cur and cur.get("anchor") and cur.get("replacement"):
        pairs.append(cur)
    # trim trailing blank lines and UI artifacts
    for p in pairs:
        for k in ("anchor", "replacement"):
            while p[k] and p[k][-1].strip() in ("", "thumb_up", "thumb_down"):
                p[k].pop()
            p[k] = "\n".join(p[k])
    return pairs


def main():
    pairs = parse(sys.argv[1])
    src = open(SRC).read()
    out = []
    for i, p in enumerate(pairs):
        a = p["anchor"]
        n = src.count(a)
        out.append({"i": i, "label": p["label"][:80], "anchor_len": len(a), "matches": n,
                    "repl_len": len(p["replacement"])})
        print(f"[{i}] matches={n} anchor={len(a)}B repl={len(p['replacement'])}B :: {p['label'][:70]}")
        if n != 1:
            # show first line of anchor for debugging
            print("     first line:", a.split("\n")[0][:100])
    json.dump(pairs, open(sys.argv[2], "w"), indent=1)
    print("saved", len(pairs), "pairs ->", sys.argv[2])


if __name__ == "__main__":
    main()
