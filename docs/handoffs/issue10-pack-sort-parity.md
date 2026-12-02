# Issue #10 — parity note: how to prove the packing output is identical (Tier 1, ~15 s)

The pack's contract is the three arrays plus the counts and the two header words. All five are compared.

## 1. Byte-level array diff (exact, and the strongest check)
The branch adds a dump hook that is off unless the env var is set (one `var_os` lookup per layer-chunk):

```
STRATA8GB_PACK_DUMP=/tmp/pk   --ids ids-smoke2k.txt   (any prompt you like, same tokenizer both sides)
```

For every layer-chunk it writes `/tmp/pk.L<layer>.p<pos0>.pack`:
`{picks, res, miss, n_expert} : u32 LE` then `picks × i32 pf_rows`, `picks × f32 pf_wts`, `picks × i32 pf_eid`
(the ranges the pass below actually consumes; the tail of the buffers is stale by design in both binaries).

Do it on master and on this branch, then:
```
for f in /tmp/pk-master/*.pack; do cmp "$f" "/tmp/pk-branch/$(basename "$f")" || echo "DIFF $f"; done
```
No `DIFF` lines = identical picks, identical order, identical weights and expert ids, per layer and chunk.
`res`/`miss` are in the header of each file, so the two segment boundaries are compared too.

## 2. Totals per layer-chunk (no dump needed)
`res_u + miss_u == rows * n_used` is asserted in the launch site; a violation prints
`[strata8gb] pack invariant broken at layer N: res=… miss=… picks=…` on stderr. Tier 1 must print none, and the
profile's `route+pack` line is the only number that should change.

## 3. Text parity (end to end)
`--parity-dump` on the same prompt: the `PARITY_IDS (...)` line must match master token for token, and the
Fibonacci prompt's output must be character-identical. Run it twice on the branch as well: this pack is now
deterministic (no atomics, one warp per expert, ascending pick order), so two runs must agree — a mismatch there
is this issue, not the model.

## 4. If a diff does appear
The layout is `[resident picks | miss picks]`, expert-major ascending inside each segment, ascending pick index
inside each expert. A diff that is only a permutation *within* one expert's run means the emit's cursor logic
moved (it should not: it is off[e] + rank); a diff that moves an expert boundary means the prefix's resident/miss
split disagrees with `gu_slots`.
