# Issue #62 — the staging ring at per-expert granularity (worker: stager-worker)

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
  **right after window w's kernels**, which is `issue_until` and what keeps the engine fed from a ring this small. A watermark issues each window
  once, and each visit primes its first `ring_depth` windows so an all-resident visit cannot starve the next one.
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
- Nothing compiled here; `cargo check` requested on both commits. Tier 0, the 2K/16K pair and the 46/86 parity are its first check.
- Lookahead is 4 windows at both widths: 501 MiB at `LEAN=0`, 125 MiB at `LEAN=2`. If 125 MiB is not enough in *time* the narrow run shows it as
  `miss span` growth, and `STRATA8GB_STG_RING=8` (251 MiB) is the one-run answer.
- `issue_win` is a closure over `&mut EngineScratch` with no captures, called from the kick block and from inside the compute loop; the watermark
  is what keeps those two sites from issuing a window twice (a second issue would wait on its own compute event).

## Next step
- Manager: `STRATA8GB_STAGET=1` at `LEAN=2` for 16K and 2K, then `LEAN=0` for the no-regression check, then `STRATA8GB_STG_RING=8` if `miss span` shows the ring starving. The print names fill (wall, aggregate, threads busy, per thread), the DMA and its span, the miss span that holds the bank waits, and the host fence, so the stage that grew is named rather than inferred.
