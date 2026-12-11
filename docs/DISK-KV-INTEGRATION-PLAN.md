# Disk KV cache — ordered integration plan (parent executes this, no re-read of the 4 reports)

Repo: `strata8gb-repo` (Mac control desk). Engine work/builds/runs: Windows PC only.
State when written: Agents A+B+C are already co-present in the working tree
(`src/kvstore.rs` untracked, `src/main.rs` +1, `src/qwen4.rs` +497, `src/qwen4_serve.rs` +126),
type-checks clean for the Windows target. Agent D was inventory/protocol only (no code).
Parent work remaining: one serve seam (B), one small save guard, then PC validation.
Phase-1 gate decision: whole-state (manifest) resume is `!use_mtp` only.
Chunk resume (C) already runs with MTP on. MTP whole-state is Phase 1b (D primary), below.

## 1. Per-agent outcome (one line each)

- A `kvstore` index/LRU — done, frozen API exact, no deviations: [prior result 1]; file `src/kvstore.rs` (666 lines), `mod kvstore;` at `src/main.rs:32`, standalone 9 tests pass, `cargo check --target x86_64-pc-windows-msvc` pass.
- B serve wiring phase 1 — done as log-only Phase 1 plus uncalled seam helpers: [prior result 3]; `src/qwen4_serve.rs:81` `kv_disk_from_env`, lookup `:393`, helpers `kv_try_restore :95` / `kv_save_prompt :121` compiled but not yet called (live resume needs the `qwen4.rs` seam, §3).
- C chunk checkpoints phase 2 — done, live in both CLI and serve prefill paths: [prior result 4]; `src/qwen4.rs` `KVCK_TOKENS=16384 :2214`, writer `prompt_cache_append_chunk :12828`, loader `prompt_cache_load_chunks :12893`, hooks `prefill_lm2 :13133/:13685`, serve `:11005`, CLI `:3993`.
- D MTP inventory + validation protocol — done, no code: [prior result 2]; recommendation and protocol are §4/§5 inputs, its 5 MTP edits are Phase 1b (§3 step 5), not Phase 1.

## 2. API mismatches and conflicts (resolved by this plan unless marked DEFER)

1. **B helpers vs serve seam (the one real blocker).** `kv_try_restore`/`kv_save_prompt`
   (`qwen4_serve.rs:95/:121`) return/take a `State`, but `serve_generate`
   (`qwen4.rs:10990`) creates its `State` privately and has no decode-from-`State` entry.
   Fix is the parent seam in §3 step 3 — signature change at the single caller
   `qwen4_serve.rs:513`. Until then a B "hit" logs and still full-prefills (correct, no speedup).
2. **C chunk restore already inside `serve_generate` (`qwen4.rs:11005`) vs B restore.**
   Two restores would fight over one `State`. Precedence (mirrors CLI `qwen4.rs:3985-3999`):
   B whole-state manifest restore first; chunk load only if B gave nothing.
   C discards whole-prompt chunk restores (no logits carried, `qwen4.rs:11008`) — keep that;
   only B's file carries saved logits, so only B can resume a whole prompt.
3. **Chunk format vs serve lookup — DEFER unification to a later phase.** C files are
   `chunk-<start>-<end>.kvchunk`, FNV-1a linked (`qwen4.rs:2221`), range-named, loader scans
   the dir itself (`:12900`); A/B files are SHA-256-chained `*.kvmanifest` + `<hex>.kvdata`
   with `Store::enforce_budget`. Phase 1: coexist in the same `QWEN4_KV_DISK_DIR` (disjoint
   names, no clash). Known cost: `enforce_budget` counts manifest bytes only, so chunk files
   (~4.5–4.9 GB per 413K prompt family, C estimate) sit outside `QWEN4_KV_DISK_GB` — ops must
   size/clean chunk dirs separately. Later phase decides one primary format (options: manifest
   index over chunk runs, or SHA-named chunks); do not rename chunk files in Phase 1.
4. **MTP decision → Phase 1 gate.** Keep B/CLI whole-state gate `fast && !use_mtp`
   (`qwen4_serve.rs:390`, CLI `qwen4.rs:3985/:4002/:4059`). MTP-on serve requests in Phase 1:
   B logs "skipped: MTP on" and passes no whole-state restore, but C chunk partial resume
   still runs inside `serve_generate` (env set) — trunk tokens stay exact, MTP acceptance is
   reported separately, token identity is **not** a Phase-1 pass criterion for MTP-on (§5).
   Enabling whole-state+MTP needs D-primary (§3 step 5) plus its crash fix
   (`last_len=1` on whole-prompt restore; `qwen4.rs:3925`/chained `10727` underflow per D).
5. **Contradiction to settle on PC (not blocking Phase 1): do chunk files contain MTP KV?**
   D: `state_buffers` loops all `r.layers` incl. MTP when resident (`qwen4.rs:12375-98`),
   and C's `state_buffers_named :12770` mirrors it, so MTP-on chunk writes should include
   `l40.kc/.vc/.rk/.pk`. C's loader comment (`:12887`) claims "state_buffers holds none".
   PC check: write chunks with `--mtp`, inspect buffer count/names in a chunk file, and read
   MTP acceptance-by-position; the loader already fail-safes (plan-length mismatch → 0).
6. **A↔B naming quirk (known, Phase 1 acceptable).** For an unaligned prompt length, B names
   the data file from `partial_hash` tail (`qwen4_serve.rs:133-138`) while A `record()` names
   the manifest from the last *full*-block hash. Two prompts sharing the full-block chain but
   differing in tail overwrite one manifest; the loser's `.kvdata` is orphaned (not counted by
   `total_bytes`, never evicted). Aligned lengths agree. Tracked in §6; fix belongs to the
   later-phase format unification, not Phase 1.
7. **Useless saves:** B `kv_save_prompt` records even when `blocks` is empty
   (prompt < 16384 tokens); A `find_longest` exact-full requires non-empty blocks, so such a
   manifest can never hit. Parent guard in §3 step 3b. B's lookup gate already requires
   `m.tokens >= BLOCK_TOKENS` (`qwen4_serve.rs:395`).
8. **Env read timing:** B reads `QWEN4_KV_DISK_DIR` once at startup (`qwen4_serve.rs:674`,
   `Store` built there, budget `QWEN4_KV_DISK_GB` default 16 GiB); C reads it per prefill via
   `kv_disk_dir()` (`qwen4.rs:2233`). Changing the env mid-run diverges the two — set it in the
   engine process env before start (proxy-managed start), never expect hot toggle.
9. **Restored-count source of truth:** seam must use `kv_try_restore`'s returned
   `restored` (verified by `prompt_cache_load`), never `manifest.tokens` — A semantics
   (exact-full → `manifest.tokens`, else `common*16384`) differ for partial/prefix cases.
10. **No signature drift A↔B:** B type-checks against landed A (`BLOCK_TOKENS`,
    `chain_hashes`, `partial_hash`, `manifest_name`, `Manifest` fields,
    `Store::{new,find_longest,record,enforce_budget}`, pub `dir`/`budget_bytes`) — verified by
    combined `cargo check` (§5 step M1). A's additive-only extras (`pub fn sha256`,
    derives) need no parent edit.

## 3. Exact merge order and minimal parent edits

Landing order (files are disjoint except step 3; each step must keep §5-M green):

1. **A first:** `src/kvstore.rs` + `mod kvstore;` (`src/main.rs:32`). Already in tree. No edit.
2. **C second:** `src/qwen4.rs` chunk format/hooks/tests. Already in tree. No edit for Phase 1.
3. **B third:** `src/qwen4_serve.rs` env store, lookup, helpers. Already in tree. Parent edits:
   - **3a. Seam signature (`src/qwen4.rs`, `serve_generate` ~`:10990`):** add one parameter
     `kv_restore: Option<(State, usize, Option<Vec<f32>>)>` (the `kv_try_restore` return) and
     one save callback `on_prompt_end: &mut dyn FnMut(&State, Option<&Vec<f32>>)`; update the
     single caller (`qwen4_serve.rs:513`). Inside `serve_generate`, in this order:
     (i) if `kv_restore` is `Some((st, restored, logits))` with `0 < restored <= ids.len()`:
     use that `st`; if `restored == ids.len()` require `logits.is_some()` (else drop to chunk/full)
     and set `last_len = 1`; skip chunk load and skip prefill of `ids[..restored]`;
     (ii) else existing C chunk load (`:11005`) unchanged;
     (iii) prefill only `ids[restored..]` via existing `prefill_lm2`/`step_fast` paths
     (lm_min 256 after any restore, as today);
     (iv) at the prompt-end point (right where `prefill_s` is taken, ~`:11060`, **before**
     `gt_decode(true)` and before decode mutates `st`): if `restored < ids.len()`, call
     `on_prompt_end(&st, logits.as_ref())` once. Do not call it when nothing was prefilled.
   - **3b. Caller (`src/qwen4_serve.rs` `handle_job` ~`:390-405`, call `:513`):** replace the
     log-only hit branch: on hit call `kv_try_restore(model, store, &m, &ids)` and pass its
     result (or `None` on mismatch/error) into `serve_generate`; pass a closure calling
     `kv_save_prompt(...)` only when `!use_mtp`. Keep the MTP-on log line but reword to
     "whole-state skipped: MTP on (chunk resume may still apply)". Inside `kv_save_prompt`
     add the empty-blocks guard: return without saving when `chain_hashes` is empty.
   - **3c. CLI:** no Phase-1 edit. CLI whole-state (`qwen4.rs:3985`) and chunk (`:3993`) paths
     stay as C/B left them; gates unchanged.
4. **Verify on PC (§5-P), commit Phase 1.** Only then consider step 5.
5. **Phase 1b — MTP whole-state (D primary recommendation), separate commit, only after
   Phase 1 passes:** drop `!use_mtp` at CLI gates `qwen4.rs:3799/:3807/:3846` (pre-C numbering;
   find the three `fast && !use_mtp` prompt-cache sites); prefix-save path calls
   `prefill_lm2(pre, false, true)` instead of `prefill_lm` (`:3809` area) so MTP cells fill
   before save; append `hm` row0 (32 KB) to the saved tail like logits (`:12432`) and `htod`
   it on load; whole-prompt restore sets `last_len=1`, `mtp_pos=pos-1`; remove `pc_skip==0`
   from `mtp_lm` (`:3823` area). Mirror the gate drop in serve 3a/3b. Fallback if this is
   rejected: accept draft-cold (zero MTP KV) — target tokens remain exact, report acceptance.

## 4. Seeded validation protocol (the only equivalence standard — never greedy)

Every arm: temperature **0.6**, `top_p` **0.95**, `top_k` **20**, fixed seed, 256 output tokens.
Pass = (i) `QWEN4_PFHASH=1` prefill-logits hash identical full-vs-restored, and (ii) completion
token ids token-identical restored-vs-full under the same seed (strict for MTP-off; for MTP-on
only after step 5). MTP acceptance reported separately (CLI by-position line / serve `acc`/`dr`).
Timing evidence: `restored N of M prompt tokens ... in Xs` and `(N from the prompt cache)`.

- **CLI arms (available pre-seam, validate C + existing whole-state):** binary flags
  `--temp 0.6 -n 256 --ctx 500000` (CLI seed is fixed by construction, top_p/top_k hardcoded
  at `qwen4.rs:3891`; there is no CLI seed flag). Arm A (write): add
  `--prompt-cache-prefix 16384 --prompt-cache <file>`; Arm B (restore): `--prompt-cache <file>`
  only. Chunk arm: `QWEN4_KV_DISK_DIR=<dir>` both runs (run 1 writes `chunk-*.kvchunk`,
  run 2 resumes); whole-prompt-at-boundary prompt must fall back to full, no crash.
- **Serve arms (post-seam):** `POST /v1/completions` (raw path defaults temperature 0.0 —
  send it explicitly) or `/v1/chat/completions` with
  `{"temperature":0.6,"top_p":0.95,"top_k":20,"seed":1234,"max_tokens":256,"mtp":false}`.
  Req1 = miss+save, Req2 = identical hit+restore, Req3 = prompt+suffix partial restore.
- **Prompt sizes:** 16K (in-window) mandatory; ~100K if the window allows. A 413K arm needs
  >3 min of prefill alone (~1,530 tok/s) and breaks the owner 3-minute window rule — needs
  explicit owner go-ahead, see §6.
- **Interrupted prefill (CLI):** run 1 killed/cut after a chunk flush at a 16K boundary
  (e.g. `--prompt-cache-prefix 294912` = 18 blocks under ~300K), retry same prompt + suffix;
  assert restored == last completed boundary from the checkpoint/restore logs, remainder
  prefilled, seeded completion identical to the uninterrupted full arm.

## 5. Verification sequence (Mac first, then PC windows)

### Mac (control desk — type-check and pure tests only, no GPU/model here)

- **M1 (already observed on the combined A+B+C tree, rerun after §3 edits):**
  `~/.cargo/bin/cargo check --target x86_64-pc-windows-msvc --tests` in `strata8gb-repo`
  → exit 0, `Finished dev profile`; pass = zero new warnings in `kvstore.rs` /
  `qwen4_serve.rs` / new `qwen4.rs` code (16 pre-existing warnings elsewhere are baseline).
- **M2:** `~/.cargo/bin/rustc --edition 2021 --test src/kvstore.rs -o /tmp/kvstore_test && /tmp/kvstore_test`
  → `9 passed; 0 failed` (observed).
- **M3:** C's pure `kv_chunk_tests` (`qwen4.rs:2305`) are compile-checked by M1 but not
  executed on this Mac; execute them on the PC with the engine test run if wanted.

### PC (owner windows: ≤3 min per window incl. stop/start, engine back inside the same
window, CPU cooled <72 °C before the next, stop/start only via the Studio proxy
`POST /api/engine/stop|reload|start`, never kill the owner's engine)

- **P1 build:** `strata8gb-q4/ps.sh q_build_nodown.ps1 -Branch <branch>` (renames the running
  exe, builds below normal priority), then proxy reload. Pass: build exit 0 with
  `[N/N] strata-poly.exe`-equivalent success line for this binary, server healthy and
  `managed=true` after reload; budget ~62 s NVRTC compile on a new binary's first start
  inside the window plan.
- **P2 CLI equivalence (§4 CLI arms, MTP off):** whole-state `--prompt-cache` arm and
  `QWEN4_KV_DISK_DIR` chunk arm, 16K prompt, `--temp 0.6 -n 256`, `QWEN4_PFHASH=1`.
  Pass: PFHASH identical arm A vs B; token ids identical; restore log shows the expected
  count (file tokens / last 16K boundary); env-unset run unchanged.
- **P3 serve equivalence (§4 serve arms, needs §3 seam + engine env `QWEN4_KV_DISK_DIR`
  set before proxy starts the engine):** Req1 miss+save (`*.kvdata` + `*.kvmanifest` appear),
  Req2 hit+restore, Req3 prompt+suffix partial. Pass: Req1/Req2/Req3 token ids identical to
  their full-prefill counterparts at temp 0.6 / top_p 0.95 / top_k 20 / seed 1234; PFHASH
  identical; hit log no longer says "resume seam pending"; no request errors.
- **P4 MTP-on observe (not a gate):** same serve prompt with `"mtp":true`. Pass = no crash,
  sane text, acceptance delta vs full reported (serve `acc`/`dr`, by-position log); also
  settle §2.5 (chunk buffer names/count with `--mtp`). Token identity required only after §3.5.
- **P5 interrupted prefill (§4):** pass = restored count equals last flushed 16K boundary,
  remainder prefilled, seeded completion token-identical to uninterrupted full arm.
- **P6 regression spot-check:** env unset → old behavior (one normal chat completion matches
  pre-change baseline); `cargo test --bin strata8gb` on PC green (AGENTS.md: ~30 s via
  `ps.sh q_test_all.ps1 -Branch origin/<branch>`).

## 6. Unresolved items carried forward (verbatim substance from the four reports)

From B [prior result 3]:

- "BLOCKER (parent follow-up, outside assigned file src/qwen4_serve.rs): live resume+save
  need an engine seam in src/qwen4.rs. serve_generate (:10773) is the only pub generate
  entry; it creates its State privately (reset_state+State::new :10782-83), prefills
  (:10790-10805), prompt-end point is prefill_s :10807, and decode uses private
  sample/Rng/Counts/cands (qwen4.rs:3451/3219/3348/3233) + private mtp_chain_generate
  (:10718) — no pub decode-from-State exists, so suffix prefill continuation cannot be done
  from qwen4_serve.rs without duplicating the sampler (rejected). Minimal seam: let
  serve_generate accept a restored (State, restored_count, cached_logits) from
  kv_try_restore, prefill only ids[restored..] via prefill_lm2 (lm_min 256 after restore,
  mirroring CLI qwen4.rs:3799-3848) or step_fast chunks, call kv_save_prompt at :10807 with
  the prompt-end logits when restored<prompt_len, keep fast&&!use_mtp gate. Until then
  kv_try_restore/kv_save_prompt are uncalled (crate #![allow(dead_code)]) and serve never
  populates the cache; a hit currently still full-prefills (correct output, no speedup)."
- "Seeded-sampling equivalence validation (temp 0.6, top_p 0.95, top_k 20; restored vs full
  prefill token-identical, draft acceptance separate) NOT run: no GPU/model on this Mac, PC
  run is parent's. Must pass before calling resume done."
- "Parent step-2 filename/manifest ambiguity resolved as: data file '<hex>.kvdata' (stem
  from manifest_name minus .kvmanifest), manifest.blocks = full-block chain hashes only,
  prompt_len in tokens (partial_hash used solely for the filename hash when unaligned) —
  per frozen find_longest semantics final sentence. Parent to confirm."
- "Parent to confirm sibling src/kvstore.rs matches frozen API exactly (our side
  type-checks against the landed file, but semantics e.g. find_longest covers-clause
  served-token counts and enforce_budget newest-only eviction were not re-audited here)."

From C [prior result 4]:

- "Seeded-sampling equivalence at temperature 0.6 (top_p 0.95, top_k 20) restored-vs-full-prefill
  NOT exercised: no ssh/GPU/PC run permitted in this task and this Mac has no NVIDIA GPU;
  validation standard needs a PC window (write chunks during a long prefill, kill/disconnect,
  restore, compare completions token-identical, report draft acceptance separately).
  Pure-logic tests were compile-checked for x86_64-pc-windows-msvc but not executed."
- "MTP caveat: restore with MTP on lacks MTP-layer KV for the restored prefix (state_buffers
  holds none, same as prompt_cache whole-state cache). Trunk tokens remain correct (verify
  decides), drafts may be poor/rejected until MTP KV refills; acceptance must be reported
  separately in the PC validation. Writes/restore intentionally not gated on !use_mtp so the
  owner server (--mtp) still resumes." (See §2.5 contradiction with D.)
- "Async chunk writer is a follow-up: v1 writes synchronously inside the prefill loop (GPU
  sync + dtoh + disk) at each 16K cadence point; measured pause cost unknown until PC run."
- "Chunk files are not counted by kvstore enforce_budget (manifest bytes only); a long-lived
  dir with chunk files from many prompts needs separate cleanup/eviction policy. Same-range
  overwrite across different prompts is safe (hash rejects) but destroys the older prompt's
  checkpoint."

From D [prior result 2]:

- "Exact n_head_kv/kpool values live in GGUF metadata (no model file in this workspace; not
  read) — MTP KV size given as exact formula + estimate derived from parent's 9.2KB/token,
  not a measured byte count."
- "Crash in Q2(c) is inferred from code (usize underflow at 3925/10727 with last_len=0); not
  executed — task forbade PC/ssh and GPU runs."
- "Serve-side cache wiring does not exist yet (serve_generate 10773-805 never calls
  prompt_cache_*; confirmed by search of qwen4_serve.rs) — protocol below assumes agents
  A/B wire the frozen kvstore API into both CLI and serve." (Superseded in part by B+C as
  landed; whole-state serve wiring is §3.)
- "Whether llama.cpp-style replay or PolyStrata reference forward_mtp (cited 10536) handles
  the hm seed differently was not inspected; recommendation rests only on this repo's code."

From A [prior result 1] (unresolved list was empty; these interpretation choices bind §3):

- "find_longest exact-full clause requires non-empty manifest.blocks (an empty-blocks
  manifest never matches vacuously) and restored=manifest.tokens in that case, else
  common*BLOCK_TOKENS; ties go to newest created_unix."
- "record() names the manifest file manifest_name(last block) and creates the dir; B must
  put the data file at dir.join(manifest.file); two manifests with the same last block hash
  overwrite the same .kvmanifest (inherent to the naming). Zero-block manifests fall back
  to a name from sha256(file)."
- "total_bytes() and enforce_budget freed bytes are sums of Manifest.bytes fields; eviction
  removes oldest (created_unix, then file name) manifest+data file and never the single
  newest."
- "Manifest::parse is strict: unknown line or malformed header/block returns None (such
  files are ignored by scans)."

Integration-level unresolved (this plan):

- §2.5 MTP-in-chunk contradiction (C comment vs D `state_buffers` reading) — settle at P4.
- §2.6 unaligned-prompt manifest overwrite / orphaned `.kvdata` leak — later-phase format fix.
- 413K seeded arm exceeds the 3-minute owner window (prefill alone ~4–5 min at ~1,530 tok/s);
  needs explicit owner go-ahead or a shorter proxy for the same claim.
- Synchronous chunk-write pause cost (C) unmeasured — read it from P2/P5 checkpoint timing logs.
- Serve engine env: `QWEN4_KV_DISK_DIR` must be present when the proxy launches the engine
  (B reads once at startup); the proxy launch env is the parent's ops step, not coded here.


