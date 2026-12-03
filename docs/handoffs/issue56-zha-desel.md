# Issue #56 — deterministic ZHA decode chunk slots (worker: zhadesel)

## Decisions
- **Slots in ascending chunk index, per pass**: pass 1 takes every chunk with `pk > thr`, pass 2 the ties `pk == thr`
  not already taken, both in index order, capped at `max_sel`, sink still `sids[0] = 0` / `sm[0] = 1`,
  `sel_cnt = min(total, max_sel)`. The old code handed slots out with one `atomicAdd(&out_cnt, 1)` per qualifying
  chunk, so the slot order followed thread scheduling; `zha_exact_dec_multi_kernel` walks `sel_ids` in slot order
  (src/main.rs:9088) through an online softmax (`l_w`, `o_w`), so its sums rounded differently run to run.
  Ascending index is the reference's rule, checked in the pinned fork: `zha_cap_sel` keeps "the first B selected chunks
  by index -- a block-wide prefix sum of the bytes, deterministic whatever the ties"
  (reference/polystrata-v3speed/engine/src/poly/inkling2_zha.cu:303); `zha_select_tile3_kernel` caps the same way (:766).
- **Compaction: one warp, 32 chunks a ballot** — `q = (i < nf) && (pass ? pk[i]==thr && sm[1+i]==0 : pk[i]>thr)`,
  `bal = __ballot_sync`, `off = __popc(bal & ((1u<<lane)-1))`, `base = total + off`, write `sids[base] = 1+i` while
  `base < max_sel`, `total += __popc(bal)`, stop at `total >= max_sel`. `thr`, the scores, `B` and the attention
  arithmetic untouched; `out_cnt` deleted from the shared block (the loop guard is the cap now).
- **Test fixture forced by construction, not by the search**: scores 8+delta, delta = 0 on one chunk, -8 on forty
  tied, -100 elsewhere, -1024 on one. `hi-lo = 1024` exactly, so level-1 bins are integers; `B = max(min(16,15),
  min(15, lrint(0.04*8000))) = 15`, level 1 finds the ties' bin (1 above, 41 from it), level 2 its lower edge -8:
  `thr = -8` exactly, so pass 1 is the single chunk at 0 and pass 2 the ties, 16 slots with the sink.
- **Determinism asserted three ways, tolerance 0**: same input twice, all 8 KV groups, and a mirrored score order
  (chunk id 1 <-> 8000); `sel_ids`, `sel_cnt` and every `sel_mask` byte the kernel writes.

## Measured vs inferred
- **Checked in the tree**: the reference lines above, in the initialised `polystrata-v3speed` submodule; the slot-order
  walk at :9069; the launch shape (n_kv blocks of 1024, `max_chunks*4` shared memory, budget 0.04, min_chunks 16,
  stick 1.0, src/main.rs:17344); every anchor `count() == 1`; kernel braces/parens/brackets and whole-file counts equal HEAD's.
- **Not run**: nothing compiled or executed here — no rust toolchain, no GPU. `cargo check` was requested on the issue
  (commit 662afe0); it cannot compile the CUDA text, which NVRTC builds at run time.
- **Inferred cost**: `ceil(nf/32)` serial warp steps per pass (250 at nf = 8000, 1 at the 2K tier), early exit at the cap.

## Untested risks
- **NVRTC compile of the new device text**: `cargo check` cannot see it; Tier 0 `--self-test-cuda` proves it, and the
  new block fails first if `__ballot_sync`/`__popc` were used wrongly.
- **Tie-heavy contexts change content**: capped ties are the lowest indices now, not an arbitrary subset, so acceptance
  may land somewhere new (still reproducible); the fixture also pins B = 15, so a threshold change fails the ids assert.
- **Speed**: 31 warps idle during the scan, one ballot at the 2K tier; Tier 1 decode tok/s is the check against 57.

## Next step
If a 500K decode ever needs the scan cheaper: 32 consecutive chunks a lane plus a warp prefix (`nf/1024` steps, ~8 at
nf = 8000), same ascending rule and test — measured against this version before it is believed.
