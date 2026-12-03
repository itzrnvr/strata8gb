# Issue #52 — Deterministic MoE accumulation (worker: det)
## Decisions
- One fixed-order sum replaces both accumulations: `moe_sum_rows_kernel` ports `ink_moe_sum_rows_kernel`
  (`reference/polystrata-v3speed/engine/src/poly/inkling2.cu:1064-1078`), one thread per (row, channel),
  `k = 0..n_used-1` in the router's order, written as `__fadd_rn`/`__fmul_rn` so nvcc cannot contract it into an
  FMA — why: float adds are not associative, and both old paths accumulated in whatever order the hardware chose.
- The pack emits the inverse map `pf_inv[i] = p` beside `pf_rows/pf_wts/pf_eid` (`moe_pack_emit_kernel`) — why: `k`
  cannot be recovered from `p` (`pf_rows` gives the row only) and no existing array holds it.
- The fused down phase **plain-stores its unweighted** down output at its own packed slot `p`; the weight is applied
  in the sum (`s += w[base+k]*dn[inv[base+k]]`, the reference's product) — why: the store then needs no map read at
  all, and it is still exactly one `w*d` product per (pick, channel), the same operands as before.
- `moe_scatter_add_kernel` deleted, not kept as a fallback: the grouped prefill dn buffer is indexed by **packed**
  slot (`dy + off`), not in the router's order — the brief's assumption holds only for the *decode* grouped path,
  whose ids are htod'ed in original order (that path keeps `bell_sum_add_kernel`, untouched).
- `d_moe_dn_y` sized `max_rows*n_used*n_embd*4` (was `pf_pick_rows` = 8 rows on a fully fused model): the sum reads
  every pick. Cost **+143.4 MiB at `--prefill-batch 2048`** (the round's setting; 36.0 MiB at the default 512),
  ≈42 of the planner's 3.42 MiB expert slots; the reference allocates the same buffer (`rows*n_used*channels`).
- CPU Bell `hy` accumulation left unchanged: Barrier 2's tile owns 32 channels of *every* row, so one thread writes
  each element, serially over `u = 0..n_uniq` then `m = 0..gl` — already fixed order, no atomics, nothing to do.

## Measured vs inferred
- Measured, `cargo check` (rustc 1.100.1, aarch64 Mac): my tree's diagnostics are **identical to its base e3e7031's**
  — 3 pre-existing `x86_64`-only AVX2 errors + 1 pre-existing `unused_mut` — so no new Rust error or warning.
- Read, not run: the pack's `p` = the kernel's `off_tab[e]+p0+r`; every (pick, channel) store single-writer (the
  bijection is in the kernel comment); grouped prefill dn indexing; `d_delta`'s only pre-fill writer in the visit.
- Inferred: the sum pass costs +151 MB read and +151 MB store per visit against the 151 MB of atomics it replaces,
  ≈+20-25 ms per 2K prompt at 2048 rows, plus the same again from the ~42 lost slots.
## Untested risks
- NVRTC compiles the CUDA at runtime, so `cargo` proves nothing about it. `--self-test-cuda` (Tier 0) checks the sum
  against a CPU walk at tolerance 0 and across two pack orders, but the engine wiring is only proved by the 2K run.
- ZHA decode selection is still order-dependent and outside these regions: `zha_pick_select_dec_multi_kernel`
  (~8494-8620) hands out `sel_ids` slots with `atomicAdd(&out_cnt,1)` and the attention (~8348) runs its online
  softmax in that order. If two runs still differ, look there before the MoE.
- Residency moves results (GPU and CPU experts round differently, issue #44's note), so the ~42 fewer slots can move
  the text on their own — what must not move is run-to-run; `MoE planner: ... -> N slots` should read ≈42 lower.
- A wrong `inv` is still deterministic and still passes the pack-order test; only the 2K text parity catches it.

## Next step
Two 512-token greedy decodes on the 2K fixture, same binary, diff the text. If they differ the MoE is out of the
picture: make `sel_ids` fill in ascending chunk order (a prefix count instead of the atomic) and re-run.
