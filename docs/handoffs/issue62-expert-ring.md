# Issue #62 — the staging ring at per-expert granularity (worker: stager-worker; correctness pass: agent-prem)

## Decisions
- **The unit was wrong, not the depth.** The ring was 4 device banks of `stream_bank_exps` experts and the *window* was both the fill unit and the
  copy unit: a window's copies could not start until all of its experts were pinned, one event covered them all, and the narrow window needs
  `ceil(non-resident/8)` = 9.4 windows a visit against 4 banks. Ported the reference's unit: **one expert a slot, one copy an expert.**
- **Ported** (`perf500k/engine-src`): `issue_until` (prefill.cpp:4730-4753) — `sl = issued % ring`, `if (stage_live[sl]) cudaStreamWaitEvent(copy,
  used[..])`, one `cudaMemcpyAsync` per expert blob, `cudaEventRecord(copied[sl], copy)`; its budget rule `ring_bytes()`/`ring_slots()`
  (prefill.cpp:814-843), the ring as a **byte budget over the blob size**; `stage_pins()` (engine.cpp:2650) and `STAGE = 8` (prefill.cpp:321).
  Its `used` event is our `pf_ev_cmp`, its `copied` our `pf_ev_dma`.
- **Ring**: `n_slots = ring_depth * stream_bank_exps` single-expert slots, expert i of window w at `(w * bank + i) % n_slots`; `ring_depth` 4 by
  default (`STRATA8GB_STG_RING`), so the depth in **windows** is 4 at every width — the property the old ring had only at the wide window. The
  pinned side is one buffer of `2 * n_expert` single-expert slots, so the fill runs a visit ahead.
- **Fill**: a ticket an expert from an atomic, no barrier; each expert into pin slot `(seq_base + j) % n_pin`, then that slot's flag published as
  the expert's **sequence number** (monotone), so the copy waits `flag >= seq` for exactly one expert. One host fence a visit: copies leave
  `st_swap` in order, so the previous visit's last window's event covers every pin still in flight.
- **Copy**: one `cuMemcpyHtoDAsync` an expert gated by its own flag (a host read first, so the GPU wait kernel only runs when the fill is behind);
  one event a window for the compute; a slot is refilled only after the compute of the window that read it; and window `w + ring_depth` is issued
  **right after window w's kernels**, which is `issue_until` and what keeps the engine fed from a ring this small.
- **agent-prem: windows go out strictly in order through `issue_until(upto)`** (catch-up loop over both staged visits). The old watermark let a visit
  with fewer than `ring_depth` windows issue the next visit's window `d-n` first, jumping `pf_issued` past windows `0..d-n-1`: never copied, and their
  compute waited on a stale `pf_ev_dma` record (common at LEAN=0, where visits have 1-4 windows). Every `upto` is <= the last recorded compute + d,
  so each `cuStreamWaitEvent(pf_ev_cmp)` binds to the compute that actually read the slot — the issue-63 bank-overwrite race cannot recur.
- **agent-prem: pin fence** waits on the window before the *previous* visit (`pf_fence_base`): that is the newest window whose pins a fill can
  overwrite (n_pin = 2 x n_expert) and it is always issued; the old slot (previous visit's last window) could be unissued, binding an older record.
- **agent-prem: copies coalesced** over runs of contiguous ring slots whose pins are contiguous and all already filled (one `htod` a run); an
  expert whose fill is behind keeps the per-expert wait + copy. `STRATA8GB_STG_COALESCE=0` restores one copy an expert for the A/B.
- **agent-prem: fill kicked at the TOP of each visit** (closures hoisted out of the MoE block): the windows need only the resident mask, so
  visit k+1's fill now overlaps visit k's attention too. 503aa84 at 2K: copy span 1,928 ms ~= miss span 1,944 ms, coalescing never fired
  (no run was filled at issue time), host fence 208 ms. The pin fence is now exact (`pf_seq_hist`: the newest visit whose pins are overwritten).
  The report prints `fill behind N of M experts` (copies that had to wait on the GPU for their fill flag).
- **agent-prem: fill flags publish seq + 1.** Publishing seq made seq 0 (first expert of the process) read as filled while its pin was
  still zero; only GPU lag hid it. Kicking at the top (eac2251) exposed it: 2K [pfhash] 5cc24560 vs a04b2c5b, acceptance 40/99, decode 62%.
  Bisect at 7e77631: STG_KICK=top alone moves the hash, STG_FENCE=exact alone does not. Both stay behind switches until rechecked.
- **agent-prem: `STRATA8GB_PF_HASH=1`** prints `[pfhash] pos0 L rows h l1` per staged visit (FNV-1a of `d_delta` after the fixed-order sum). Diff LEAN=2 against LEAN=0.
- **Compute untouched**: same kernels, group tables and blob offsets inside a slot; only which slot holds an expert and when it is ready moved
  (`hg`/`hd` from the ring slot instead of `bank.ptr + ei*stride`). HybridMoECache, planner, dn buffer, drafter, attention, ZHA untouched.

## Measured vs inferred
- Staging VRAM: `LEAN=0` **501.75 MiB before and after** (4 x 32 x 3.92 -> 128 single-expert slots, unchanged on purpose); `LEAN=2` **125.44 MiB**
  (32 slots, depth 4 windows) against 4 banks for 9.4 windows a visit before. Pinned host RAM 1,003 MiB both, now 256 slots of 3.92.
- Slots: **955 at ctx 32768 (845 today)** and **1,008 at ctx 4096 (898 today)**, 376.31 MiB freed at 3.42 a slot. The load line prints `STG=<slots>x<MiB> VRAM (<slots>x<bank> window, depth <d>)+<pins>x<MiB> pin`.
- ctx 4096's 1,050 needs 520 MiB, more than the whole 501.75 MiB ring: this issue alone reaches ~1,044 at 0 slots, so 1,050 needs a second source of VRAM or a smaller planner stride. Flagged, not fixed.
- Expected 16K: the narrow window's 15-20 percent was the window being both units, and the depth in windows is now equal at both widths, so the
  narrow run should land on the wide one's figure. Falsifier: 16K over 16.5 s at `LEAN=2`, or `miss span` growing while `DMA ms` does not.

## Untested risks
- `cargo check` green in agent-prem's container. Tier 0, the LEAN=0/LEAN=2 `[pfhash]` diff, the 2K/16K pair and the 46/86 parity are its first check.
- If the hash differs only where slot counts differ, rerun LEAN=2 with `--vram-reserve-mib` raised by the freed MiB so both runs have equal slots.
- Lookahead is 4 windows at both widths: 501 MiB at `LEAN=0`, 125 MiB at `LEAN=2`. If 125 MiB is not enough in *time* the narrow run shows it as
  `miss span` growth, and `STRATA8GB_STG_RING=8` (251 MiB) is the one-run answer.

## agent-prem, after 4c0c507
- 4c0c507 recheck: 2K `[pfhash]` a04b2c5b... in all four KICK/FENCE combinations and at LEAN=2; test_round with both on: 48/81, 89.9% acceptance. 188fd1f makes `STG_KICK=top` and `STG_FENCE=exact` the defaults (`=moe` / `=prev` restore the old points) and the load line prints `kick= fence= coalesce=`.
- The exact fence did not move the LEAN=2 host fence (~1.1 s a 2K chunk) because it synced `pf_ev_dma[w % ring_depth]`: with 4 slots, an old window's slot already holds a newer window's record, so every fence waited for the newest copies. The fence now syncs its own event ring (`pf_ev_fence`, 256 deep, recorded per window). Falsifier: LEAN=2 host fence still ~1.1 s a chunk with `fence=exact` in the load line.

## Next step
- Manager: `STRATA8GB_STAGET=1` at `LEAN=2` for 16K and 2K, then `LEAN=0` for the no-regression check, then `STRATA8GB_STG_RING=8` if `miss span` shows the ring starving. The print names fill (wall, aggregate, threads busy, per thread), the DMA and its span, the miss span that holds the bank waits, and the host fence, so the stage that grew is named rather than inferred.
