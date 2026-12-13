# Qwen4-35B-A3B Architecture & Decision Log

Durable engineering log explaining **why** each memory, caching, scheduling, and UI decision in `itzrnvr/strata8gb` was designed the way it was, alongside verification targets for the owner's 8 GB RTX 3070 Ti Laptop / 32 GB RAM PC.

Tracking issues: `#137` (Production Readiness Mega Issue), `#81` (Qwen4 umbrella), `#133`, `#134`, `#120`, `#121`, `#130`, `#131`.

---

## ADR-001: Hard Configurable VRAM & RAM Budgets at 1M Context

- **Problem:** Unbounded `prefault` (18.8 GB), full-context VRAM pooled-key allocation (`pk` = 738 MB across 10 attention layers at 1M), and eager `VirtualLock` starved concurrent game-dev workloads (Unity/Blender), pushing other applications into Windows `pagefile.sys` and crashing GPU apps.
- **Decision:**
  1. **CLI Budget Flags (`src/qwen4.rs`):** Added `--vram-limit-gb`, `--ram-limit-gb`, `--ram-keep-free-gb`, and `--idle-ram-release-s`.
  2. **Host `KvStore` for Pooled Keys (`GMix::Attn.pk`):** Moved `pk` from fixed `GpuAlloc` to lazy-growing pinned host `KvStore` whenever `vram_limit_gb` leaves `< 1.2 GB` headroom after `pk` (`~738 MB` VRAM saved at 1M context, `QWEN4_PK_HOST` override).
  3. **`plan_vram_budget()`:** Automatically tiers `tb` (`512` / `128` / `64`), `isc_bytes` (`64 MB` → `16.8 MB`), `kvc_blocks` (`4096` / `1024` / `512`), `mtp_slots` (`96` / `24` / `16`), `auto_commit`, and `trunk_slots` so total engine VRAM stays ≤ `--vram-limit-gb` down to `3.5–4.0 GB` even at `1,048,576` tokens.
  4. **Graceful OS-Aware RAM Locking (`src/main.rs` `lock_in_ram_budgeted`):** Checks `available_ram_bytes() >= ram_keep_free_bytes + len` before each `VirtualLock`, uses clean `SetProcessWorkingSetSizeEx` without `+8 GB` bloat, skips eager 18.8 GB `prefault` under `--ram-limit-gb`, and uses a step-friendly KV growth ladder (`64K→128K→256K→384K→512K→768K→1M`).
  5. **Dynamic Tail-Expert `VirtualUnlock` (`kv_grow()` & `enforce_ram_budget_live()`):** As host KV + `pk` grow toward 1M, the engine unlocks cold experts from the tail of `locked_spans` and calls `trim_working_set()` so total engine RAM never breaches `--ram-limit-gb`.
- **1M Context Math (`nvfp4c`, MTP ON, 4.0 GB VRAM / 14.0 GB RAM):**
  - **VRAM:** `2.50 GB` dense + `~0.45 GB` CUDA ctx/margin + `0 GB` `pk` (in RAM) + `~0.32 GB` resident/workspace + `0.055 GB` MTP (`24` slots) + `~0.67 GB` trunk expert cache (`~360` slots) = **`≤ 4.0 GB`** (`~4.0 GB` free for games/Unity).
  - **RAM:** `~0.32 GB` fixed pinned + `~0.17 GB` PLE cache + `7.38 GB` `nvfp4c` KV + `0.74 GB` host `pk` = **`~8.61 GB`** at full 1M, leaving **`~5.39 GB`** for hot locked experts inside `14.0 GB` (`~18 GB` free on a 32 GB PC).

---

## ADR-002: Two-Level Idle Sleep, Flush-Before-Sleep & Transparent Auto-Wake

- **Problem:** Even a budgeted engine holds `3.5–4.0 GB` VRAM and `8–14 GB` RAM while sitting idle between sessions.
- **Decision:**
  1. **Level 1 (`idle_release_ram()`, engine-internal):** After `--idle-ram-release-s` (default `120s`), unlocks all `VirtualLock`ed experts, shrinks host KV/`pk` down to `4096` cells, and trims the Windows working set. Next request wakes in-process (`wake_reclaim_ram()`) without reloading weights.
  2. **Level 2 (`proxy.py` `idle_sleep_s`, default `300s`, plus 1-click `POST /api/engine/sleep`):** Before stopping the engine, the proxy calls `POST /v1/kv/flush` (8s timeout) to persist the active session to SSD, then stops the engine to free **100% of VRAM and RAM**.
  3. **Transparent Auto-Wake (`_ensure_awake_for_request()`):** Any incoming `/v1/chat/completions`, `/v1/messages`, `/v1/completions`, or `/v1/messages/count_tokens` automatically starts the engine when `_idle_sleeping` is true and resumes the session from SSD.

---

## ADR-003: 3-Tier Agentic KV Cache (Zero-Loss Prefix Reuse + MTP SSD LRU)

- **Problem:** Agentic coding loops send the same 50K–500K prefix on every tool-use turn with only 200–2,000 new tokens appended. Previously, every request called `reset_state()`, whole-state SSD cache (`Q4PC1`) was disabled whenever `--mtp` was ON, prompts `< 16K` were skipped, and `kvstore.rs` used FIFO eviction with a small 16 GiB cap.
- **Decision:**
  1. **Tier 0 — Live RAM Exact-End Reuse (`LiveSession`):** Keeps the active session's token IDs, `pos`, `mtp_pos`, and 32 KB `hm_last` residual in RAM. If the next turn extends `live.tokens[..live.pos]`, prefill resumes with **0 ms** state copy.
  2. **Tier 1 — Prompt-End RAM Snapshot (`PromptEndSnap`):** Captures only the non-KV recurrent/ring state (~86 MB: GDN `conv` + `s`, Attn `rk`, PLE `hist`) at prompt end while host KV/`pk` stay in place. If a turn rewinds or branches past generated tokens, Tier 1 restores in ~10 ms without re-prefilling the prompt.
  3. **Tier 2 — MTP-Compatible SSD LRU Cache (`Q4PC1` + `kvstore.rs`):**
     - `Q4PC1` appends `hm_last` (32 KB) so whole-state SSD restore/save works **with `--mtp` ON**.
     - `kvstore.rs` tracks `last_used_unix` (backwards-compatible with v1 manifests), touches it on hits (`Store::touch`), and evicts **LRU** when exceeding a configurable SSD cap (`kv_disk_gb`, default `100 GB`, slider `16–256 GB`).
     - Minimum save threshold lowered to `QWEN4_KV_DISK_MIN_TOKENS` (default `2048`), and `flush_live_session_to_disk()` persists completed turns and idle sessions on `/v1/kv/flush` before sleep.

---

## ADR-004: Prefill & Decode Speedups Inside 4 GB VRAM / 14 GB RAM

- **Problem:** Under a 4 GB VRAM budget (`~360` expert slots = `684 MB`), the old 2-layer-buffer `prefill_lm2` (`~1.0 GB` required) fell back to chunked `step_fast`, reloading experts per chunk; and sequential layer-0..N RAM expert locking left later layers unpinned when only ~5–6 GB of experts fit at 1M context.
- **Decision:**
  1. **Single-Buffer Layer-Major Prefill (`n_lay_bufs = 1`):** `lm_required_cache_bytes_nbufs(..., 1)` fits inside `~516 MB` (well within `684 MB` on a 4.0 GB budget), keeping layer-major GEMMs active while overlapping host-to-GPU expert DMA with Phase A (`GDN` + `Attn` + `PLE`) by default (`QWEN4_PREFILL_DMA_OVERLAP`).
  2. **Global Frequency-Ranked Hot-Expert RAM Locking (`rank_experts_for_budget`):** Prioritizes MTP experts first, then ranks all trunk experts globally by `last_hot` activation frequency (or balanced round-robin `(expert, layer)` at boot) and rebalances (`rebalance_hot_expert_locks`) when the hot set shifts by ≥ 10%.
  3. **Chained MTP + `QWEN4_COMMIT=1` + `nvfp4c` + `QWEN4_MMA8`:** `auto_commit` keeps only 1 GDN snapshot row so chained `D = 2–3` drafts cost zero extra snapshot VRAM while amortizing expert fetches across multiple accepted tokens with exact sampling quality.

---

## ADR-005: Visual Studio UI Controls

- **Design:** Replaced buried raw numeric inputs with an always-visible **Resource budget & sleep** card in `Qwen4Form.tsx`:
  - One-click hardware profiles (**Game Dev Safe** `4 GB VRAM / 14 GB RAM / nvfp4c / auto-sleep`, **Balanced**, **Max Speed**) — strictly hardware-only, never touching sampling parameters (`#111`).
  - Live VRAM & RAM sliders with segmented allocation bars showing PC/game headroom and a 1-click **Switch KV to nvfp4c** fix when a RAM cap is too tight for `1M` `q8_0`/`f16`.
  - Human-readable idle timeout chips (`Off`, `1–30 min`), **Persist KV cache on SSD** toggle + `16–256 GB` LRU cap slider, header & Config **Sleep** / **Wake** buttons, and live budget meters in `MetricsPanel.tsx`.
  - Strict compliance with vendored `--ds-*` tokens (zero hex literals, zero sparkle icons).

---

## Benchmark & Verification Log (Windows PC: RTX 3070 Ti 8 GB / 32 GB RAM)

| Scenario | Target / Metric | Measured Result | Status |
| --- | --- | --- | --- |
| 1M `nvfp4c` under `4.0 GB` VRAM / `14.0 GB` RAM | Engine VRAM ≤ 4.0 GB, RAM ≤ 14.0 GB, PC headroom ≥ 4 GB VRAM / 16 GB RAM | `VRAM plan: est 4.00 GB (pk_host=true, tb=128, kvc=1024, trunk_slots=359, mtp_slots=24)`; `0.08 GB` VRAM for 1M KV (`pk_host=46.1 MB`); engine `ws=14.52 GB` (`locked_exp=9.78 GB`); PC `vram_free=3156 MiB` (desktop + engine) | Passed (`verify_pr138.py`) |
| Single-buffer `prefill_lm2` (`n_lay_bufs = 1`) at 4 GB VRAM | No fallback to chunked `step_fast` on 3K–16K prompt | Turn 1 (`3063` prompt tok, `32` comp tok): `291.9 tok/s` prefill, `30.5 tok/s` decode in `11.80 s`; Anthropic `/v1/messages` `39.9 tok/s` (`MTP 8/8` drafts accepted) | Passed (`verify_pr138.py`) |
| Agentic Turn 2 prefix resume (Tier 0 live RAM) | Prefills only new suffix tokens, `prefix_hits` increments | Turn 2 (`3120` prompt tok): `1.28 s` total, `0.85 s` prefill (`3650 tok/s`), `prefix_hits=1`, `tokens_saved=3094` | Passed (`verify_pr138.py`) |
| Level 2 Sleep (`POST /api/engine/sleep`) → Auto-Wake | 0 VRAM/RAM while sleeping, `/v1/kv/flush` saves session, auto-wakes & resumes | Sleep: `engine_up=False`, `vram_used=755 MiB` (desktop only); Auto-Wake + SSD resume: `16.2 s` total (`0.08 s` SSD restore of `3121/3141` tok, `3523 tok/s` effective prefill, `MTP 4/4` accepted, `cpu=58.9 C`) | Passed (`verify_pr138.py`) |
| Chained MTP (`D = 2, 3`) + `QWEN4_PPT=1` (`#120`, `#121`) | Decode tok/s uplift & prefill breakdown | _Pending dedicated cool sweep_ | Pending PC sweep |

## Studio request traces

The Studio proxy captures generation calls through Chat Completions, Messages, and Completions, including failed and cancelled requests. Calls from Studio carry the chat session ID. Other clients can supply `X-Strata-Session-Id` to group calls. Each request has a stable key consisting of the proxy run ID and request number.

The default database is `ui/server/request-traces.sqlite3` next to the deployed proxy. Set `STRATA_TRACE_DB` to move it to a persistent data directory. SQLite stores the original request body and the response body available to the proxy, including the original SSE lines in order. Headers are limited to HTTP metadata such as content type and client version. The database contains private chat text, reasoning, tool arguments, and tool results if clients send them, so handle it like the original session files.

- `requests` holds request identity, session, start/end, outcome, and final metrics.
- `request_events` holds lifecycle events and periodic snapshots of engine, cache, and machine state while a request is active. Its `data` field is JSON and can be queried with ordinary SQLite JSON functions.
- `trace_blocks` maps requests to ordered body blocks. `trace_blobs` keeps a single losslessly compressed copy of each distinct block. Long conversation prefixes often repeat across turns, so successive requests can reuse their blocks. Machine snapshots are compressed separately. Retention is indefinite.

Qwen4 emits final measurements for every generation protocol. Chat and buffered Completions include timings in the body. Streaming Messages and streaming Completions carry timings in an SSE comment, and buffered Messages sends an engine response header. The recorder keeps the engine request ID, cached and uncached token counts, disk restore and prefill times, decode time, and the speculation method, draft cap, proposed tokens, and accepted tokens. MTP metrics also include the number of verification passes and target positions evaluated, wall time spent in verification, drafting, and rollback, and tested and accepted draft counts by position. Divide `verify_ms` by `verify_steps` to compare the mean pass cost. Use `verified_positions` to check the effective width before comparing different configured caps. The raw engine state retains its historical `dflash2_*` field names. On Qwen4 with MTP enabled those historical counters count MTP tokens.

A proxy crash can leave the last buffered SSE block unwritten. On restart those unfinished requests are marked `interrupted`. A live request can have missing metrics when the engine has not reported them. Use engine-measured prefill throughput and read cached-token counts separately from prompt progress.

```sh
python ui/server/trace_query.py /path/to/request-traces.sqlite3 list --session SESSION_ID
python ui/server/trace_query.py /path/to/request-traces.sqlite3 export RUN_ID REQUEST_ID trace-export
```

The export writes the exact body bytes in `request.body` and `response.body`, plus request metadata and the decoded event timeline. Export to a new directory. Query the live database in place or use SQLite's backup command for a consistent copy while the proxy is running.
