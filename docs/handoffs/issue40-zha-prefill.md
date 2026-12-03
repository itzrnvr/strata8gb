# issue #40 — full-attention prefill: dense flash, index work kept for decode

## Decisions
- The reference does NOT go dense for these layers: `poly/inkling2.cpp:2179` `through_index = zha_full(B)` (`= zha_on_ && !B.swa`, `inkling2.hpp:326`), `2181-2182` `zha_attention(il, n)`, `2236` skips `ink_attend_batch` (`2259`) — the tensor-core dense kernel serves the 40 windowed layers only.
- It is still the PROMPT path, never the decode one: `poly/inkling2_zha.cu:2434` `cached = ... rows == 1` and `2451` `few = rows <= 4` gate the answer-token kernels, while a prompt takes `zha_score_kernel<4>` + one top-B selection a 64-token tile (`zha_select_tile3_kernel`, `2616-2705`).
- State prefill must leave for decode is only the KV store plus summaries: `inkling2.cpp:3402` `store_q4` leaves, `3408` `store_q8` ring, `3448` `zha_build` summaries; the `ZhaCache` pool sits behind the same `rows == 1` guard, so a prompt never fills it.
- Went dense anyway (the brief's task 1, its fallback made moot by the next line) — our `VisitKv::Zha` keeps no dense ring (`d_recent_k/v` = `256+csz+512+16` = 848 rows, vs `VisitKv::FullDense`'s `max_context`), and one ring resize buys the exact computation with an already-measured kernel instead of new tensor-core ones (`zha_score_dec_multi_kernel`'s `qs[8][3][128]` shared scratch forbids a 64-row tile).
- `rows > 8` on a ZHA visit now runs the SWA visits' kernel selection (`ink_flash_tc` / `gqa3_tile` / `gqa3` / `ink_flash_exact`) with `window 0`, `ring = z.recent_ring`, `pos0`, `rows`: one launch a 64-row block instead of 5 an 8-row tile, `hi = pos0 + block end`, `lo = 0`, i.e. every key up to the row.
- Ring = `max(848, min(max_context, ZHA_DENSE_RING = 4096))` — the store writes row `pos % ring`, so ring >= the chunk never overwrites a key; 71 MiB over 8 visits, capped so the expert cache keeps the rest.
- `zha_store_q4` + `zha_build_chunk` stay on every call; score/select/tail/exact/pool_fill now run only for `rows <= 8` or a chunk past the ring (`pos0+rows > recent_ring`, the long-context fallback).
- Decode (`rows <= 8`) untouched, byte for byte.

## Measured vs inferred
- Verified by reading (no hardware here): every anchor `count()==1`; `{}`/`[]`/`()` nesting balance identical to `origin/master` (the 2 extra `)` are the `// 1)` / `// 3)` numbers); `kv_fmt 2` in `ink_tc_kv8` reads `n_kv*dim` codes + `n_kv*(dim/32)*2` scales = `Q8_0.k_row_bytes`, exactly what the b3 store writes for a `Zha` visit.
- Inferred, not measured: the 8 dense visits are `2.16e6` key pairs each against the SWA visits' `8.39e7` total, so ~60 ms at the SWA kernel's rate (~290 ms) → attn stage ~350 ms, 3.37 s → ~2.57 s, ~795 tok/s at 2K.

## Untested risks
- Compile: not built (no rust toolchain on this Mac) — Tier 0 is the check.
- VRAM: +71 MiB at `--max-context` 4096, and at 8192 (the cap) too; the expert cache is sized after it, so `bench/run_chat_ab.ps1` decode is the check.
- Text: dense differs from the old 16 %-chunk selection + unselected-chunk tail approximation, so output changes; the Tier 1 prose gate is the check and a change there is expected, not a regression.
- 16K: only the first 4096 positions go dense, the rest keep the tiles, so expect it ~unchanged at 28 s; Tier 2 shows it.

## Next step
Port the reference's prompt path (`poly/inkling2_zha.cu:2451,2592,2616`): summaries scored on tensor cores for 64-token tiles, one top-B selection a tile, then the staged exact+tail join — that is what makes long contexts fast without a context-sized ring, and the 8-row `qs[8][3][128]` scratch is the first thing to replace.
