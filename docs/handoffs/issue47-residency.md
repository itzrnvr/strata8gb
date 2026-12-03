# Issue #47 — decode residency, iteration 3: S3 (worker: bellworker)

## Decisions
- **The mechanism is one line.** `maybe_swap_hot` picked its rule with
  `let decode_rule = self.warm_margin <= 0 && max_swaps <= 32;` — a *trade budget* standing in for "this is a decode
  call". Iteration 2 made the decode calls pass `64` when S3 was on, so with `STRATA8GB_S3=1` every decode call ran
  the **prefill** rule: `recent` never accumulated (that add is inside `if decode_rule`), the score stayed the
  prefill-soaked cumulative `d_uses` count, and a slot was taken at `coldest + 1` instead of `2 × coldest + 2`. The
  resident set stayed where prefill left it — halved trades, doubled misses, exactly the bisect. S3=0 passed 24, kept
  `decode_rule` true, and looked fine: the stage was never at fault, the discriminator was.
- **Fix**: `decode` is now a parameter (decode calls `true`, prefill's two calls `false`), so no budget number can
  change the rule again; the rule itself is untouched — decayed `recent`, the `recent >= 2` floor, the `2 × coldest +
  2` lead that issue 44 measured at 82.4 % with S3 off.
- **Second fix, same class**: the histogram read was skipped every other call (`counts_parity`); it is now read on
  every call (~0.6 ms), so the score cannot starve. `d_uses` is never cleared and never decayed any more (the
  `decay_uses` kernel has no remaining launch site), so the delta against `seen` is exact and the decay applies only
  to the host `recent` — the reference's split (:5388-5397 accumulates, :3194-3195 decays `recent_`).
- **Diagnostic** `STRATA8GB_SWAPT=1`, one line a call: `[swapt] N decode= async= max= | cands= plan= traded=
  installed= pending= | residents= recent_sum= mean=` — candidates above the floor, what the lead rule took, what the
  budget let through, what the previous batch released, what is still copying, and the residents' recent use.
- **Budget** 48 → 64 MiB (17 experts a call, ~0.6 ms a token of host copy), so the ~13-14 trades a round the decode
  rule asks for are not throttled and 512 tokens clear 1000 trades. `STRATA8GB_SWAP_MIB` still overrides.

## Measured vs inferred
- **Measured (manager's bisect, master, 2K/512, 898 slots, deterministic)**: all off **82.43 %**, 47.0 misses, 1012
  swaps, 7.30 ms, 56.74 tok/s; S2=1 81.92 / 49.1 / 1028 / 7.66 / 55.28; **S3=1 69.42 / 82.4 / 511 / 11.61 / 48.15**;
  S4=1 82.62 / 48.1 / 1082 / 7.43 / 54.88. S2 and S4 stay off (neutral), S3 stays opt-in until the next round.
- **Inferred**: with the rule restored, S3=1 runs the decode rule at a 13-14 trade a round cadence — at or above the
  82.4 % baseline (S3 only adds trades); whether it reaches 86 % depends on the extra trades landing, which the SWAPT
  line shows as `installed` tracking `traded`. Not measured here.

## Untested risks
- Tier 0 is the first build; `decode=1` on the SWAPT line is the proof the fix took (it read 0 in the S3=1 bisect).
- The 46/86 fingerprint can move: residency decides CPU-vs-GPU for an expert and the two differ in the last bits.
- 64 MiB a call ≈ 4 ms of host copy a round; if `swap_ms` passes 1 ms/token set `STRATA8GB_SWAP_MIB=48`.

## Next step
Run `STRATA8GB_S3=1 STRATA8GB_SWAPT=1`: `decode=1` on every line, `cands` in the hundreds with `plan`/`traded` at
~13, `installed ≈ traded` of the previous call. `plan` far below `cands` means the lead rule limits (next A/B: its
kSwapMin); `installed` lagging means the install path is still the suspect.
